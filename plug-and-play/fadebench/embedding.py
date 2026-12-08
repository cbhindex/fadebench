"""Foundation-model representation distance to the paired reference.

For every encoder, each ROI's embedding in a condition (the faded original or a
normalisation method) is compared with the embedding of the same ROI in the
reference condition, inside that encoder's own feature space:

    d_e(c, i) = 1 - cos( emb_e(condition c, ROI i), emb_e(reference, ROI i) )

The primary per-ROI quantity is the paired log distance ratio

    R_log = log2( d_e(original, i) / d_e(method, i) )

(positive = the normalised ROI sits closer to its reference than the original
does), with the raw cosine-distance difference ``R_cos = d_original - d_method``
as a within-encoder sensitivity.

Summaries are equal-WSI means (the mean of per-slide means, every slide pair
weighted equally) with a 2,000-replicate slide-cluster bootstrap interval,
overall, within each severity quartile and, when a slides table is given,
within each group. The baseline tables report the original's distance to the
reference per encoder, together with the different-WSI null distance: the mean
cosine distance over every ordered pair of reference ROIs from different
slides.

Inputs:

    <embeddings_root>/<encoder>/embeddings_<condition>.h5

one HDF5 file per encoder and condition (``reference``, ``original`` and one
per method), holding one float vector per ROI keyed ``<case_id>_<x>_<y>``. The
ROI population is the ``eligible_core`` set of the eligibility manifest
(``OUT/eligibility/roi_eligibility_manifest.csv``), with its ``group`` and
``severity_quartile`` columns. Every population key must be present in every
file; a missing key is an error.

Outputs (under ``OUT/embeddings/``):

- measurement: ``fm_recovery_roi.csv``, ``fm_baseline_distance_by_slide.csv``,
  ``fm_baseline_distance_summary.csv``;
- summaries: ``fm_recovery_by_slide.csv``, ``fm_recovery_overall_summary.csv``,
  ``fm_recovery_overall_cosine_sensitivity.csv``,
  ``fm_recovery_by_slide_and_quartile.csv``, ``fm_recovery_quartile_summary.csv``
  and, with a slides table, ``fm_recovery_group_summary.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import h5py
import numpy as np
import pandas as pd

from fadebench import layout

STEP_DIR = "embeddings"
ELIGIBILITY_DIR = "eligibility"
MANIFEST_FILE = "roi_eligibility_manifest.csv"
EMBEDDING_PREFIX = "embeddings_"
EMBEDDING_SUFFIX = ".h5"
CORE_COLUMN = "eligible_core"
QUARTILE_COLUMN = "severity_quartile"
GROUP_COLUMN = "group"
DEFAULT_GROUP = "all"

# Severity-quartile labels written by the eligibility step. Each label keeps its
# own bootstrap seed offset (its position here), whether or not it is present.
QUARTILES = ("Q1", "Q2", "Q3", "Q4")

BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 20_260_827
SEED_OFFSET_COSINE = 1
SEED_OFFSET_QUARTILE = 10
SEED_OFFSET_GROUP = 70

FLOAT_FORMAT = "%.8f"
SUMMARY_GROUPS = ["encoder", "method"]

FILES = {
    "roi": "fm_recovery_roi.csv",
    "baseline_distance_by_slide": "fm_baseline_distance_by_slide.csv",
    "baseline_distance": "fm_baseline_distance_summary.csv",
    "recovery_by_slide": "fm_recovery_by_slide.csv",
    "recovery_overall": "fm_recovery_overall_summary.csv",
    "recovery_overall_cosine": "fm_recovery_overall_cosine_sensitivity.csv",
    "recovery_by_slide_quartile": "fm_recovery_by_slide_and_quartile.csv",
    "recovery_by_quartile": "fm_recovery_quartile_summary.csv",
    "recovery_by_group": "fm_recovery_group_summary.csv",
}

SlidesArg = Union[None, str, Path, pd.DataFrame]


# ---------------------------------------------------------------------------
# Inputs: encoders, conditions, population
# ---------------------------------------------------------------------------
def embedding_path(embeddings_root: Path, encoder: str, condition: str) -> Path:
    """Path of one encoder x condition embedding file."""
    return Path(embeddings_root) / encoder / f"{EMBEDDING_PREFIX}{condition}{EMBEDDING_SUFFIX}"


def _conditions_in(folder: Path) -> list[str]:
    names = []
    for entry in sorted(folder.iterdir()):
        name = entry.name
        if entry.is_file() and name.startswith(EMBEDDING_PREFIX) and name.endswith(EMBEDDING_SUFFIX):
            names.append(name[len(EMBEDDING_PREFIX):-len(EMBEDDING_SUFFIX)])
    return names


def discover_encoders(embeddings_root: Path) -> list[str]:
    """Sub-folders of embeddings_root holding at least one embedding file, sorted."""
    root = Path(embeddings_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Embeddings root not found: {root}")
    found = sorted(entry.name for entry in root.iterdir()
                   if entry.is_dir() and _conditions_in(entry))
    if not found:
        raise ValueError(f"No encoder folders with {EMBEDDING_PREFIX}<condition>{EMBEDDING_SUFFIX} "
                         f"files under {root}")
    return found


def resolve_encoders(embeddings_root: Path, encoders: Optional[Sequence[str]]) -> list[str]:
    """Use the encoders given (in that order) or discover them from embeddings_root."""
    if encoders:
        names = list(encoders)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate encoder names: {names}")
        for name in names:
            if not (Path(embeddings_root) / name).is_dir():
                raise FileNotFoundError(f"Encoder folder not found: {Path(embeddings_root) / name}")
        return names
    return discover_encoders(embeddings_root)


def resolve_embedding_methods(embeddings_root: Path, encoders: Sequence[str],
                              methods: Optional[Sequence[str]]) -> list[str]:
    """Use the methods given (in that order) or discover them from the file names.

    Discovered methods are the conditions other than reference and original,
    sorted; every encoder folder must hold the same set.
    """
    if methods:
        return layout.resolve_methods(None, methods)
    found = None
    for encoder in encoders:
        names = set(_conditions_in(Path(embeddings_root) / encoder))
        names -= {layout.REFERENCE, layout.BASELINE}
        if found is None:
            found = names
        elif names != found:
            raise ValueError(
                f"Encoder folders hold different method files ({sorted(found)} vs "
                f"{sorted(names)} in {encoder}); give the methods explicitly")
    if not found:
        raise ValueError(f"No method embedding files under {embeddings_root}")
    return sorted(found)


def check_embedding_files(embeddings_root: Path, encoders: Sequence[str],
                          methods: Sequence[str]) -> None:
    """Fail fast if any encoder x condition file is missing."""
    conditions = [layout.REFERENCE, layout.BASELINE] + list(methods)
    missing = [str(embedding_path(embeddings_root, e, c))
               for e in encoders for c in conditions
               if not embedding_path(embeddings_root, e, c).is_file()]
    if missing:
        raise FileNotFoundError("Missing embedding file(s):\n  " + "\n  ".join(missing))


def manifest_path(out_dir: Path) -> Path:
    """Where the eligibility step writes its manifest."""
    return Path(out_dir) / ELIGIBILITY_DIR / MANIFEST_FILE


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    text = series.astype(str).str.strip().str.lower()
    unknown = ~text.isin({"true", "false", "1", "0"})
    if unknown.any():
        raise ValueError(f"Column {series.name!r} holds non-boolean values: "
                         f"{sorted(series[unknown].astype(str).unique())[:5]}")
    return text.isin({"true", "1"})


def roi_keys(frame: pd.DataFrame) -> pd.Series:
    """The embedding key ``<case_id>_<x>_<y>`` of every row."""
    return (frame["case_id"].astype(str)
            + "_" + frame["x_coord"].astype(np.int64).astype(str)
            + "_" + frame["y_coord"].astype(np.int64).astype(str))


def load_population(manifest: Union[str, Path, pd.DataFrame],
                    slides: SlidesArg = None) -> pd.DataFrame:
    """The eligible_core ROIs of the eligibility manifest, sorted by key.

    Returns the columns key, case_id, x_coord, y_coord, group, severity_quartile.
    The group is taken from the slides table when one is given, otherwise from
    the manifest's group column (``all`` when it has none).
    """
    if isinstance(manifest, pd.DataFrame):
        frame = manifest.copy()
    else:
        path = Path(manifest)
        if not path.is_file():
            raise FileNotFoundError(f"Eligibility manifest not found: {path}")
        frame = pd.read_csv(path, dtype={"case_id": str})
    missing = set(layout.ROI_KEY + [CORE_COLUMN, QUARTILE_COLUMN]) - set(frame.columns)
    if missing:
        raise ValueError(f"manifest is missing columns: {sorted(missing)}")
    frame = frame.loc[_as_bool(frame[CORE_COLUMN])].copy()
    if frame.empty:
        raise ValueError("The manifest has no eligible_core ROIs")
    frame["case_id"] = frame["case_id"].astype(str)
    frame["key"] = roi_keys(frame)
    if frame["key"].duplicated().any():
        raise ValueError(f"Duplicate ROI keys in the manifest: "
                         f"{frame.loc[frame['key'].duplicated(), 'key'].tolist()[:5]}")
    slides_table = _slides_frame(slides)
    if slides_table is not None:
        frame[GROUP_COLUMN] = layout.assign_groups(frame["case_id"], slides_table)
    elif GROUP_COLUMN in frame.columns:
        frame[GROUP_COLUMN] = frame[GROUP_COLUMN].astype(str)
    else:
        frame[GROUP_COLUMN] = DEFAULT_GROUP
    labels = set(frame[QUARTILE_COLUMN].dropna().astype(str)) - set(QUARTILES)
    if labels:
        raise ValueError(f"Unknown severity_quartile label(s) {sorted(labels)}; "
                         f"expected {list(QUARTILES)}")
    frame = frame.sort_values("key").reset_index(drop=True)
    return frame[["key", "case_id", "x_coord", "y_coord", GROUP_COLUMN, QUARTILE_COLUMN]]


def _slides_frame(slides: SlidesArg) -> Optional[pd.DataFrame]:
    if slides is None or isinstance(slides, pd.DataFrame):
        return slides
    return layout.read_slides(Path(slides))


# ---------------------------------------------------------------------------
# Per-encoder measurement
# ---------------------------------------------------------------------------
def _read_matrix(path: Path, keys: Sequence[str]) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        try:
            return np.stack([np.asarray(handle[k], dtype=np.float32) for k in keys])
        except KeyError as exc:  # a key the population expects is absent
            raise KeyError(f"{path}: missing ROI key {exc}") from exc


def _unit(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("non-finite or zero-norm embedding encountered")
    return matrix / norm


def null_distance_different_wsi(reference: np.ndarray, case: np.ndarray) -> float:
    """Mean cosine distance over every ordered pair of ROIs from different slides.

    ``reference`` holds unit-norm reference embeddings, one row per ROI, and
    ``case`` the slide of each row. With s_a the sum of slide a's unit vectors,
    the summed distance over the ROI pairs of slides a != b is n_a n_b - s_a . s_b.
    Returns NaN when there are fewer than two slides.
    """
    slide_order, slide_index = np.unique(case, return_inverse=True)
    slide_counts = np.bincount(slide_index, minlength=len(slide_order)).astype(np.float64)
    reference_sum = np.zeros((len(slide_order), reference.shape[1]), dtype=np.float64)
    np.add.at(reference_sum, slide_index, reference.astype(np.float64))
    pair_count = np.outer(slide_counts, slide_counts)
    pair_distance = pair_count - reference_sum @ reference_sum.T
    np.fill_diagonal(pair_count, 0.0)       # pairs within one slide are not unrelated
    np.fill_diagonal(pair_distance, 0.0)
    if pair_count.sum() == 0:
        return float("nan")
    return float(pair_distance.sum() / pair_count.sum())


def measure_encoder(embeddings_root: Path, encoder: str, population: pd.DataFrame,
                    methods: Sequence[str]) -> tuple[pd.DataFrame, float, dict[str, np.ndarray]]:
    """Paired distances of one encoder.

    Returns (roi_table, null_distance, distances): the per ROI x method table
    (encoder, method, key, case_id, group, severity_quartile, d_original,
    d_method, R_log, R_cos), the different-WSI null distance, and the per-ROI
    distance to the reference of every condition (original first).
    """
    keys = population["key"].tolist()
    case = population["case_id"].to_numpy().astype(str)

    reference = _unit(_read_matrix(embedding_path(embeddings_root, encoder, layout.REFERENCE), keys))
    null = null_distance_different_wsi(reference, case)

    distances: dict[str, np.ndarray] = {}
    for condition in [layout.BASELINE] + list(methods):
        matrix = _unit(_read_matrix(embedding_path(embeddings_root, encoder, condition), keys))
        distances[condition] = 1.0 - (matrix * reference).sum(1).astype(np.float64)
        del matrix
    del reference

    baseline = distances[layout.BASELINE]
    rows = []
    for method in methods:
        d_method = distances[method]
        rows.append(pd.DataFrame({
            "encoder": encoder,
            "method": method,
            "key": keys,
            "case_id": case,
            GROUP_COLUMN: population[GROUP_COLUMN].to_numpy(),
            QUARTILE_COLUMN: population[QUARTILE_COLUMN].to_numpy(),
            "d_original": baseline,
            "d_method": d_method,
            # positive = closer to the paired reference than the original
            "R_log": np.log2(baseline / d_method),
            # within-encoder sensitivity, same sign convention
            "R_cos": baseline - d_method,
        }))
    roi_table = pd.concat(rows, ignore_index=True)
    if not np.isfinite(roi_table["R_log"]).all():
        raise ValueError(f"{encoder}: non-finite log ratio (a zero distance?)")
    return roi_table, null, distances


def measure_embeddings(embeddings_root: Path, population: pd.DataFrame,
                       methods: Sequence[str], encoders: Sequence[str],
                       labels: Optional[Mapping[str, str]] = None,
                       verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-ROI distances for every encoder, in the order given.

    Returns (roi_table, null_table); null_table has one row per encoder with
    the column null_distance_different_wsi.
    """
    labels = dict(labels or {})
    roi_tables, nulls = [], []
    for encoder in encoders:
        label = labels.get(encoder, encoder)
        if verbose:
            print(f"  measuring {label} ...", flush=True)
        roi, null, distances = measure_encoder(embeddings_root, encoder, population, methods)
        roi_tables.append(roi)
        nulls.append({"encoder": encoder, "null_distance_different_wsi": null})
        if verbose:
            print(f"    baseline d(original, reference) mean={float(distances[layout.BASELINE].mean()):.4f} "
                  f"| different-WSI null={null:.4f}")
    return pd.concat(roi_tables, ignore_index=True), pd.DataFrame(nulls)


def baseline_distance_tables(roi: pd.DataFrame, null_table: pd.DataFrame
                             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The original's distance to the reference per encoder: per slide and summary.

    The summary's d_mean is the pooled ROI mean and d_mean_equal_wsi the mean
    of the per-slide means; it carries the different-WSI null distance.
    """
    first_method = roi["method"].iloc[0]          # d_original is the same for every method
    baseline = roi.loc[roi["method"].eq(first_method)]
    by_slide = (
        baseline.groupby(["encoder", "case_id"], as_index=False)
        .agg(n_rois=("d_original", "size"), d_mean=("d_original", "mean"),
             d_median=("d_original", "median"))
    )
    summary = (
        baseline.groupby("encoder", as_index=False)
        .agg(n_rois=("d_original", "size"), d_mean=("d_original", "mean"),
             d_median=("d_original", "median"), d_p05=("d_original", lambda s: s.quantile(0.05)),
             d_p95=("d_original", lambda s: s.quantile(0.95)))
        .merge(by_slide.groupby("encoder", as_index=False)
               .agg(n_slides=("d_mean", "size"), d_mean_equal_wsi=("d_mean", "mean")),
               on="encoder")
        .merge(null_table[["encoder", "null_distance_different_wsi"]], on="encoder")
    )
    return by_slide, summary


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------
def cluster_draws(n_slides: int, seed: int) -> np.ndarray:
    """Slide-cluster bootstrap draws: BOOTSTRAP_REPS rows of n_slides indices."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_slides, size=(BOOTSTRAP_REPS, n_slides))


def equal_wsi_mean(long: pd.DataFrame, value: str, groups: list[str], seed: int
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Equal-WSI mean (mean of per-slide means) with a slide-cluster bootstrap CI.

    Every summary row uses the same draws over the slides of ``long`` (sorted
    case_id), so every row must have a value for every slide. Returns the
    per-slide means and the per-group summary.
    """
    per_slide = (
        long.groupby(groups + ["case_id"], as_index=False)[value]
        .mean()
        .rename(columns={value: "estimate"})
    )
    slides = sorted(long["case_id"].astype(str).unique())
    draws = cluster_draws(len(slides), seed=seed)

    summary_rows = []
    for key, block in per_slide.groupby(groups, sort=False):
        values = (
            block.set_index(block["case_id"].astype(str))
            .reindex(slides)["estimate"].to_numpy(dtype=float)
        )
        if not np.isfinite(values).all():
            raise ValueError(f"{key}: a contributing WSI is missing")
        boot = values[draws].mean(axis=1)
        lower, upper = np.quantile(boot, [0.025, 0.975])
        row = dict(zip(groups, key if isinstance(key, tuple) else (key,)))
        row.update({
            "wsi_mean": float(values.mean()),
            "wsi_ci_lower": float(lower),
            "wsi_ci_upper": float(upper),
            "n_slides": int(len(slides)),
            "n_rois": int(block.shape[0] and long.groupby(groups).size().loc[key]),
            "bootstrap_reps": BOOTSTRAP_REPS,
        })
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary["significant"] = (summary["wsi_ci_upper"] < 0) | (summary["wsi_ci_lower"] > 0)
    # Fold change: how many times further from the paired reference.
    summary["fold_further"] = 2.0 ** (-summary["wsi_mean"])
    return per_slide, summary


def recovery_summaries(roi: pd.DataFrame, with_groups: bool) -> dict[str, pd.DataFrame]:
    """Equal-WSI summaries of the per-ROI table: overall, cosine, quartiles, groups."""
    out: dict[str, pd.DataFrame] = {}

    by_slide, overall = equal_wsi_mean(roi, "R_log", SUMMARY_GROUPS, BOOTSTRAP_SEED)
    out["recovery_by_slide"] = by_slide
    out["recovery_overall"] = overall

    _, overall_cos = equal_wsi_mean(roi, "R_cos", SUMMARY_GROUPS,
                                    BOOTSTRAP_SEED + SEED_OFFSET_COSINE)
    out["recovery_overall_cosine"] = overall_cos.drop(columns=["fold_further"])

    quartile_slide, quartile_summary = [], []
    for index, quartile in enumerate(QUARTILES):
        subset = roi.loc[roi[QUARTILE_COLUMN].eq(quartile)]
        if subset.empty:
            continue
        block_slide, block = equal_wsi_mean(
            subset, "R_log", SUMMARY_GROUPS, BOOTSTRAP_SEED + SEED_OFFSET_QUARTILE + index)
        block_slide.insert(0, QUARTILE_COLUMN, quartile)
        block.insert(0, QUARTILE_COLUMN, quartile)
        quartile_slide.append(block_slide)
        quartile_summary.append(block)
    if quartile_summary:
        out["recovery_by_slide_quartile"] = pd.concat(quartile_slide, ignore_index=True)
        out["recovery_by_quartile"] = pd.concat(quartile_summary, ignore_index=True)

    if with_groups:
        group_summary = []
        for index, group in enumerate(sorted(roi[GROUP_COLUMN].astype(str).unique())):
            subset = roi.loc[roi[GROUP_COLUMN].astype(str).eq(group)]
            _, block = equal_wsi_mean(
                subset, "R_log", SUMMARY_GROUPS, BOOTSTRAP_SEED + SEED_OFFSET_GROUP + index)
            block.insert(0, GROUP_COLUMN, group)
            group_summary.append(block)
        out["recovery_by_group"] = pd.concat(group_summary, ignore_index=True)
    return out


# ---------------------------------------------------------------------------
# Writing and drivers
# ---------------------------------------------------------------------------
def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, float_format=FLOAT_FORMAT)
    tmp.replace(path)
    print(f"  -> {path}")


def write_tables(tables: Mapping[str, pd.DataFrame], out_dir: Path) -> None:
    """Write the named tables to OUT/embeddings/ under their file names."""
    for name, table in tables.items():
        _write_table(table, Path(out_dir) / STEP_DIR / FILES[name])


def run_embeddings(embeddings_root: Path, out_dir: Path,
                   encoders: Optional[Sequence[str]] = None,
                   methods: Optional[Sequence[str]] = None,
                   slides: SlidesArg = None,
                   labels: Optional[Mapping[str, str]] = None,
                   summaries: bool = True,
                   manifest: Union[None, str, Path, pd.DataFrame] = None,
                   verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Measure every encoder and write the tables under OUT/embeddings/.

    Encoders default to the sub-folders of embeddings_root (sorted) and methods
    to the method files found there (sorted). The population is the
    eligible_core set of ``manifest`` (default: OUT's eligibility manifest).
    With ``summaries`` the recovery summaries are computed from the full-precision
    per-ROI values and written too; the group summary needs a slides table.
    """
    embeddings_root = Path(embeddings_root)
    encoders = resolve_encoders(embeddings_root, encoders)
    methods = resolve_embedding_methods(embeddings_root, encoders, methods)
    check_embedding_files(embeddings_root, encoders, methods)
    slides_table = _slides_frame(slides)
    population = load_population(manifest_path(out_dir) if manifest is None else manifest,
                                 slides_table)
    if verbose:
        print(f"population: {len(population):,} ROIs, "
              f"{population['case_id'].nunique()} slides; encoders {encoders}; methods {methods}")

    roi, null_table = measure_embeddings(embeddings_root, population, methods, encoders,
                                         labels=labels, verbose=verbose)
    by_slide, baseline = baseline_distance_tables(roi, null_table)
    tables: dict[str, pd.DataFrame] = {
        "roi": roi, "baseline_distance_by_slide": by_slide, "baseline_distance": baseline,
    }
    if summaries:
        tables.update(recovery_summaries(roi, with_groups=slides_table is not None))
    write_tables(tables, out_dir)
    return tables


def read_roi_table(out_dir: Path) -> pd.DataFrame:
    """Read OUT/embeddings/fm_recovery_roi.csv."""
    path = Path(out_dir) / STEP_DIR / FILES["roi"]
    if not path.is_file():
        raise FileNotFoundError(f"Per-ROI table not found: {path} (run the embeddings step first)")
    return pd.read_csv(path, dtype={"encoder": str, "method": str, "key": str, "case_id": str,
                                    GROUP_COLUMN: str, QUARTILE_COLUMN: str},
                       float_precision="round_trip")


def summarise_embeddings(out_dir: Path, methods: Optional[Sequence[str]] = None,
                         slides: SlidesArg = None,
                         encoders: Optional[Sequence[str]] = None) -> dict[str, pd.DataFrame]:
    """Recovery summaries from the per-ROI table OUT/embeddings/fm_recovery_roi.csv.

    ``methods`` and ``encoders`` restrict the summaries to those names (all by
    default). With a slides table the group column is re-assigned from it and
    the group summary is written. The per-ROI table holds 8 decimals, so these
    summaries can differ in the last written decimal from the ones
    run_embeddings computes from full-precision values.
    """
    roi = read_roi_table(out_dir)
    for column, names in (("method", methods), ("encoder", encoders)):
        if names:
            absent = sorted(set(names) - set(roi[column]))
            if absent:
                raise ValueError(f"{column}(s) {absent} not in the per-ROI table")
            roi = roi.loc[roi[column].isin(list(names))].reset_index(drop=True)
    slides_table = _slides_frame(slides)
    if slides_table is not None:
        roi[GROUP_COLUMN] = layout.assign_groups(roi["case_id"], slides_table)
    tables = recovery_summaries(roi, with_groups=slides_table is not None)
    write_tables(tables, out_dir)
    return tables


def _parse_labels(items: Optional[Sequence[str]]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for item in items or []:
        name, sep, label = item.partition("=")
        if not sep or not name or not label:
            raise ValueError(f"Encoder label {item!r} is not NAME=LABEL")
        labels[name] = label
    return labels


def _cli(args: argparse.Namespace) -> None:
    run_embeddings(
        embeddings_root=Path(args.embeddings),
        out_dir=Path(args.out),
        encoders=args.encoders,
        methods=args.methods,
        slides=Path(args.slides) if args.slides else None,
        labels=_parse_labels(args.encoder_labels),
        summaries=not args.no_summaries,
    )


def register(subparsers) -> None:
    """Add the ``embeddings`` subcommand."""
    parser = subparsers.add_parser(
        "embeddings",
        help="foundation-model representation distance to the paired reference",
        description=("Cosine distance of each ROI's embedding to its reference embedding, per "
                     "encoder; writes OUT/embeddings/fm_*.csv."),
    )
    parser.add_argument("--embeddings", required=True,
                        help="root with one sub-folder per encoder holding "
                             "embeddings_<condition>.h5")
    parser.add_argument("--out", required=True, help="output folder (reads eligibility/)")
    parser.add_argument("--encoders", nargs="+", default=None,
                        help="encoder folder names in order (default: all sub-folders, sorted)")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="method names in order (default: the method files found, sorted)")
    parser.add_argument("--slides", default=None,
                        help="slides table (case_id, group); adds the group summary")
    parser.add_argument("--encoder-labels", nargs="+", default=None, metavar="NAME=LABEL",
                        help="display labels for progress messages (default: folder name)")
    parser.add_argument("--no-summaries", action="store_true",
                        help="write only the per-ROI and baseline tables")
    parser.set_defaults(func=_cli)
