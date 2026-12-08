"""Command-line entry point: ``fadebench <step> ...``.

Steps, in the order of a full run:

    shift        residual translation between each Original and reference ROI
    colour       CIEDE2000 colour difference to the reference (per ROI)
    eligibility  ROI eligibility manifest (run with --core-only first)
    stain        estimated stain-vector geometry (per ROI)
    cellvit      nucleus-segmentation agreement from CellViT outputs (per ROI)
    embeddings   foundation-model embedding distance and its summaries
    summarise    recovery summaries of the colour, stain and CellViT measures
    run          all of the above in order

    demo         writes a small synthetic dataset to try the steps on (not a step)

Every step writes into one output folder (--out), one sub-folder per step.
"""

from __future__ import annotations

import os

# The worker processes are single-threaded; set this before numpy is imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Optional, Sequence  # noqa: E402

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from . import __version__  # noqa: E402
from . import cellvit, colour, demo, eligibility, embedding, shift, stain  # noqa: E402
from .layout import BASELINE, REFERENCE, index_roi_dir, read_slides, resolve_methods  # noqa: E402


def _warn(message: str) -> None:
    print(f"[fadebench] warning: {message}", file=sys.stderr)


def _is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower() == "true"


def _check_summary_inputs(out_dir: Path, methods: Sequence[str],
                          slides: Optional[pd.DataFrame]) -> list[str]:
    """Check everything the summaries need before any of them is written.

    Returns the measures to summarise. Warns about strata with fewer than two
    slides, whose bootstrap intervals are degenerate.
    """
    manifest_file = eligibility.manifest_path(out_dir)
    if not manifest_file.is_file():
        raise FileNotFoundError(f"{manifest_file} not found: run the eligibility step (full pass) first")
    manifest = pd.read_csv(manifest_file, dtype={"case_id": str, "group": str})
    if "eligible_core" not in manifest.columns:
        raise ValueError(f"{manifest_file} has no eligible_core column")
    core = manifest[_is_true(manifest["eligible_core"])]
    if core.empty:
        raise ValueError(f"{manifest_file}: no eligible ROI; nothing to summarise")
    if slides is not None:
        listed = dict(zip(slides["case_id"], slides["group"]))
        missing = sorted(set(core["case_id"]) - set(listed))
        if missing:
            raise ValueError(
                f"The slides table does not list {len(missing)} slide(s) with eligible ROIs, e.g. "
                f"{missing[0]}; give the table used for the eligibility step. Nothing written.")
        if "group" in core.columns:
            differ = sorted({c for c, g in zip(core["case_id"], core["group"]) if listed[c] != g})
            if differ:
                raise ValueError(
                    f"The slides table gives other groups than the eligibility manifest for "
                    f"{len(differ)} slide(s), e.g. {differ[0]}. Nothing written.")

    def population(column: str) -> int:
        if column not in manifest.columns:
            return -1
        return int(_is_true(manifest[column]).sum())

    conditions = [BASELINE, *methods]

    def tables_present(path_of, names: Sequence[str], label: str) -> None:
        absent = [str(path_of(out_dir, name)) for name in names if not path_of(out_dir, name).is_file()]
        if absent:
            raise FileNotFoundError(f"{label}: missing per-ROI table(s) {absent[:3]}; run that step for "
                                    "every method first. Nothing written.")

    measures: list[str] = []
    if colour.delta_e_path(out_dir, "original").is_file():
        tables_present(colour.delta_e_path, conditions, "colour")
        measures.append("colour")
    if stain.stain_table_path(out_dir, "reference").is_file():
        if min(population("eligible_stain_geometry_primary"),
               population("eligible_stain_geometry_all_finite")) > 0:
            tables_present(stain.stain_table_path, [REFERENCE, *conditions], "stain")
            measures.append("stain")
        else:
            _warn("stain vectors not summarised: the stain populations of the manifest are empty or "
                  "missing (run the full eligibility pass; or no reference ROI had identifiable "
                  "stain vectors)")
    if cellvit.cellvit_table_path(out_dir, "original").is_file():
        size = population("eligible_cellvit")
        if size > 0:
            tables_present(cellvit.cellvit_table_path, conditions, "cellvit")
            measures.append("cellvit")
        elif size < 0:
            _warn("CellViT tables found but not summarised: the manifest has no CellViT population "
                  "(the full eligibility pass was not run, or ran with --without-cellvit)")
        else:
            _warn("CellViT not summarised: no ROI is eligible for the CellViT measure")
    if not measures:
        raise FileNotFoundError(f"No per-ROI table to summarise under {out_dir}")

    populations = {"colour": "eligible_core", "stain": "eligible_stain_geometry_primary",
                   "cellvit": "eligible_cellvit"}
    for measure in measures:
        rows = manifest[_is_true(manifest[populations[measure]])]
        strata = {}
        if "severity_quartile" in rows.columns:
            strata["quartile"] = rows["severity_quartile"]
        if slides is not None:
            strata["group"] = rows["case_id"].map(dict(zip(slides["case_id"], slides["group"])))
        for label, keys in strata.items():
            counts = rows.assign(_stratum=keys.values).groupby("_stratum")["case_id"].nunique()
            few = {str(k): int(v) for k, v in counts.items() if v < 2}
            if few:
                _warn(f"{measure}: {label}(s) with fewer than 2 slides {few}; their bootstrap intervals "
                      "are degenerate (lower = upper = estimate) and do not describe uncertainty")
    return measures


def summarise(out_dir: Path, methods: Sequence[str], slides_csv: Optional[Path] = None) -> list[str]:
    """Write the recovery summaries of every measure whose per-ROI tables exist.

    All inputs are checked first, so that either every summary is written or
    none. The embedding summaries are written by the ``embeddings`` step itself
    (from full-precision values), so they are not recomputed here.
    """
    out_dir = Path(out_dir)
    slides = read_slides(slides_csv) if slides_csv is not None else None
    measures = _check_summary_inputs(out_dir, methods, slides)
    if "colour" in measures:
        colour.summarise_colour(out_dir, methods, slides)
    if "stain" in measures:
        stain.summarise_stain(out_dir, methods, slides)
    if "cellvit" in measures:
        cellvit.summarise_cellvit(out_dir, methods, slides)
    return measures


def roi_tile_size(roi_root: Path, slides: Optional[pd.DataFrame] = None) -> int:
    """Side length of the reference ROIs; they must all be square and of one size."""
    index = index_roi_dir(Path(roi_root) / REFERENCE)
    keep = None if slides is None else set(slides["case_id"])
    sizes = set()
    for (case_id, _x, _y), path in index.items():
        if keep is not None and case_id not in keep:
            continue
        try:
            with Image.open(path) as image:
                sizes.add(image.size)
        except (OSError, ValueError):
            continue  # an unreadable image is reported per ROI by the shift and colour steps
    if not sizes:
        raise ValueError(f"No readable reference ROI under {roi_root}")
    if len(sizes) > 1 or any(w != h for w, h in sizes):
        raise ValueError(
            f"The CellViT step needs square reference ROIs of one size; found {sorted(sizes)[:5]}. "
            "Run ROIs of each size from their own ROI root and output folder; non-square ROIs are "
            "not supported.")
    return sizes.pop()[0]


def _check_run_inputs(roi_root: Path, out_dir: Path, methods: Sequence[str],
                      qc_exclusions_csv: Optional[Path], cellvit_root: Optional[Path],
                      embeddings_root: Optional[Path], encoders: Optional[Sequence[str]],
                      workers: int) -> Optional[list[str]]:
    """Fail before any step runs if an input is missing or the output folder is in use.

    Returns the encoders to use when embeddings are given.
    """
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty: give a new output folder, so that no result "
                              "of an earlier run is mixed with this one")
    for condition in (REFERENCE, BASELINE, *methods):
        if not (roi_root / condition).is_dir():
            raise FileNotFoundError(f"No ROI folder {roi_root / condition}")
    if qc_exclusions_csv is not None and not Path(qc_exclusions_csv).is_file():
        raise FileNotFoundError(f"QC exclusion list not found: {qc_exclusions_csv}")
    if cellvit_root is not None:
        for condition in (REFERENCE, BASELINE, *methods):
            if not (Path(cellvit_root) / condition).is_dir():
                raise FileNotFoundError(f"No CellViT folder {Path(cellvit_root) / condition}")
    if embeddings_root is not None:
        names = embedding.resolve_encoders(Path(embeddings_root), encoders)
        embedding.check_embedding_files(Path(embeddings_root), names, methods)
        return names
    return None


def run_all(roi_root: Path, out_dir: Path, methods: Optional[Sequence[str]] = None,
            slides_csv: Optional[Path] = None, qc_exclusions_csv: Optional[Path] = None,
            tissue_floor: float = eligibility.DEFAULT_TISSUE_FLOOR,
            cellvit_root: Optional[Path] = None, embeddings_root: Optional[Path] = None,
            encoders: Optional[Sequence[str]] = None, workers: int = 8) -> None:
    """Run every step in the order of the study's pipeline, after checking every input."""
    roi_root, out_dir = Path(roi_root), Path(out_dir)
    methods = resolve_methods(roi_root, methods)
    slides = read_slides(slides_csv) if slides_csv is not None else None
    encoders = _check_run_inputs(roi_root, out_dir, methods, qc_exclusions_csv, cellvit_root,
                                 embeddings_root, encoders, workers)
    tile_size = roi_tile_size(roi_root, slides) if cellvit_root is not None else None
    print(f"[fadebench] methods: {', '.join(methods)}")

    print("[fadebench] 1/7 residual shift")
    shift.run_shift(roi_root, out_dir, slides=slides, workers=workers)
    print("[fadebench] 2/7 colour difference")
    colour.run_colour(roi_root, out_dir, methods=methods, slides=slides, workers=workers)
    print("[fadebench] 3/7 eligibility, core set")
    eligibility.run_eligibility(out_dir, methods, slides_csv=slides_csv,
                                qc_exclusions_csv=qc_exclusions_csv,
                                tissue_floor=tissue_floor, core_only=True)
    print("[fadebench] 4/7 stain-vector geometry")
    stain.run_stain(roi_root, out_dir, methods=methods, workers=workers)
    if cellvit_root is not None:
        print(f"[fadebench] 5/7 CellViT agreement ({tile_size}-px ROIs)")
        cellvit.run_cellvit(Path(cellvit_root), out_dir, methods=methods, tile_size=tile_size,
                            workers=workers)
    else:
        print("[fadebench] 5/7 CellViT agreement: skipped (no --cellvit)")
    print("[fadebench] 6/7 eligibility, all populations")
    eligibility.run_eligibility(out_dir, methods, slides_csv=slides_csv,
                                qc_exclusions_csv=qc_exclusions_csv,
                                tissue_floor=tissue_floor, core_only=False,
                                with_cellvit=cellvit_root is not None)
    if embeddings_root is not None:
        print("[fadebench] embeddings")
        embedding.run_embeddings(Path(embeddings_root), out_dir, encoders=encoders,
                                 methods=methods, slides=slides)
    print("[fadebench] 7/7 summaries")
    done = summarise(out_dir, methods, slides_csv)
    print(f"[fadebench] summarised: {', '.join(done)}; outputs in {out_dir}")


def _summarise_cli(args: argparse.Namespace) -> None:
    methods = resolve_methods(args.rois, args.methods)
    done = summarise(args.out, methods, args.slides)
    print(f"Summarised: {', '.join(done)}")


def _run_cli(args: argparse.Namespace) -> None:
    run_all(args.rois, args.out, methods=args.methods, slides_csv=args.slides,
            qc_exclusions_csv=args.qc_exclusions, tissue_floor=args.tissue_floor,
            cellvit_root=args.cellvit, embeddings_root=args.embeddings,
            encoders=args.encoders, workers=args.workers)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fadebench",
        description=(
            "FadeBench: test colour normalisation, or any other restoration of faded H&E "
            "slides, against the same sections destained and restained."
        ),
    )
    parser.add_argument("--version", action="version", version=f"fadebench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<step>")
    for module in (shift, colour, eligibility, stain, cellvit, embedding):
        module.register(sub)

    p = sub.add_parser("summarise", help="Recovery summaries of the colour, stain and CellViT measures.",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Output folder of the run.")
    p.add_argument("--methods", nargs="+", default=None,
                   help="Methods in order (default: the method folders under --rois, sorted).")
    p.add_argument("--rois", type=Path, default=None, help="ROI root, to discover the methods.")
    p.add_argument("--slides", type=Path, default=None, help="Slides table (case_id, group).")
    p.set_defaults(func=_summarise_cli)

    p = sub.add_parser("run", help="Run every step in order.",
                       formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--rois", type=Path, required=True,
                   help="ROI root with reference/, original/ and one folder per method.")
    p.add_argument("--out", type=Path, required=True, help="Output folder (new or empty).")
    p.add_argument("--methods", nargs="+", default=None,
                   help="Methods in order (default: the method folders under --rois, sorted).")
    p.add_argument("--slides", type=Path, default=None,
                   help="Slides table (case_id, group): restricts the run and sets the groups.")
    p.add_argument("--qc-exclusions", type=Path, default=None,
                   help="Curated QC exclusion list (case_id, x_coord, y_coord, reason).")
    p.add_argument("--tissue-floor", type=float, default=eligibility.DEFAULT_TISSUE_FLOOR,
                   help="Minimum reference tissue fraction of an eligible ROI.")
    p.add_argument("--cellvit", type=Path, default=None,
                   help="CellViT output root (<condition>/**/<case>_<x>_<y>_cells.json, contours in ROI "
                        "pixel coordinates); omit to skip. The ROI size is read from the reference images.")
    p.add_argument("--embeddings", type=Path, default=None,
                   help="Embedding root (<encoder>/embeddings_<condition>.h5); omit to skip.")
    p.add_argument("--encoders", nargs="+", default=None,
                   help="Encoders in order (default: the encoder folders under --embeddings, sorted).")
    p.add_argument("--workers", type=int, default=8, help="Worker processes.")
    p.set_defaults(func=_run_cli)

    demo.register(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
