#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the canonical ROI eligibility manifest for the study's test set.

The image-level core set is defined before endpoint analysis: an ROI must have
a valid Delta-E row for the un-normalised baseline and every normalised
condition. Endpoint-specific flags are then layered on top of that core set so
that one endpoint's missing output never silently changes another endpoint's
analysis population.

This script only indexes existing outputs; it does not recompute experiments.
The Delta-E source is the registration-compensated, tissue-masked table set in
output/analysis/delta_e_registered/ (analysis/delta_e_batch.py); its
tissue_fraction drives the tissue floor and the Original's delta_e_mean defines
the severity quartiles.

Curated QC exclusions. ROIs listed in ``metadata/roi_qc_exclusions.csv``
(case_id, x_coord, y_coord, reason) leave
``eligible_core`` with ``core_exclusion_reason = qc_exclusion:<reason>``, and with
it every endpoint population and the severity quartiles. The list records image
artefacts found by inspection that the automatic rules do not catch, e.g. ROIs
whose tiles reach into black out-of-scan padding (more than 1% pure-black
pixels). On such tiles the black
pixels pass the optical-density tissue mask, so the tissue-masked ΔE00 measures
black against black.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = ["original", "reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]
ROI_KEY = ["case_id", "x_coord", "y_coord"]
STAIN_GEOMETRY_METRICS = [
    "theta_axis1_deg",
    "theta_axis2_deg",
    "delta_intra_axis_deg",
]
CELLVIT_METRICS = ["DQ", "SQ", "PQ", "DICE"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the ROI eligibility manifest of the study's test set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--workspace", default=str(PROJECT_ROOT))
    parser.add_argument("--split_csv", default=None)
    parser.add_argument(
        "--tissue_floor", type=float, default=0.10,
        help="Minimum reference tissue_fraction for eligible_core (a QC rule against near-empty ROIs).",
    )
    parser.add_argument("--stain_vectors_dir", default=None)
    parser.add_argument(
        "--cellvit_eval_dir",
        default=None,
        help="ROI-level CellViT evaluation directory (default <workspace>/output/evaluation_registered).",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help=(
            "First-build pass: write eligible_core and the severity strata without the "
            "stain-geometry and CellViT populations. analysis/stain_vectors.py and "
            "analysis/run_evaluation_registered.sh read this manifest and core list; rerun "
            "without --bootstrap once their outputs exist."
        ),
    )
    parser.add_argument(
        "--qc_exclusions_csv",
        default=None,
        help="Curated QC exclusion list (default <workspace>/metadata/roi_qc_exclusions.csv).",
    )
    parser.add_argument("--manifest_csv", default=None)
    parser.add_argument("--common_csv", default=None)
    parser.add_argument("--summary_json", default=None)
    return parser.parse_args()


def _resolve(value: str | None, default: Path) -> Path:
    return Path(value).expanduser().resolve() if value else default.resolve()


def _normalise_key_columns(df: pd.DataFrame, source: Path) -> pd.DataFrame:
    missing = [column for column in ROI_KEY if column not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing ROI key columns {missing}")
    out = df.copy()
    out["case_id"] = out["case_id"].astype(str)
    for column in ["x_coord", "y_coord"]:
        out[column] = pd.to_numeric(out[column], errors="raise").astype(int)
    if out.duplicated(ROI_KEY).any():
        examples = out.loc[out.duplicated(ROI_KEY, keep=False), ROI_KEY].head()
        raise ValueError(f"{source}: duplicate ROI keys\n{examples}")
    return out


def _key_set(df: pd.DataFrame) -> set[tuple[str, int, int]]:
    return set(map(tuple, df[ROI_KEY].itertuples(index=False, name=None)))


def _valid_error_column(df: pd.DataFrame) -> pd.Series:
    if "error" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["error"].fillna("").astype(str).str.strip().eq("")


def _read_delta_e(path: Path, test_cases: set[str]) -> pd.DataFrame:
    df = _normalise_key_columns(pd.read_csv(path), path)
    df = df[df["case_id"].isin(test_cases)].copy()
    values = pd.to_numeric(df["delta_e_mean"], errors="coerce")
    valid = _valid_error_column(df) & np.isfinite(values)
    df["delta_e_mean"] = values
    return df.loc[valid].reset_index(drop=True)


def _read_stain(
    path: Path,
    test_cases: set[str],
    metrics: Iterable[str],
) -> pd.DataFrame:
    df = _normalise_key_columns(pd.read_csv(path), path)
    df = df[df["case_id"].isin(test_cases)].copy()
    valid = _valid_error_column(df)
    for column in metrics:
        if column not in df.columns:
            raise ValueError(f"{path}: missing stain endpoint column {column}")
        valid &= pd.to_numeric(df[column], errors="coerce").notna()
    return df.loc[valid].reset_index(drop=True)


def _as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.fillna("").astype(str).str.lower().isin({"true", "1", "yes"})


def _read_cellvit(path: Path, test_cases: set[str]) -> pd.DataFrame:
    """Read an evaluation.py ROI-level table and mark evaluable rows."""
    df = pd.read_csv(path).rename(columns={"x_coords": "x_coord", "y_coords": "y_coord"})
    df = _normalise_key_columns(df, path)
    if "evaluable" not in df.columns:
        raise ValueError(f"{path}: missing the evaluable column written by evaluation.py")
    df = df[df["case_id"].isin(test_cases)].copy()
    for column in [*CELLVIT_METRICS, "nr_cell"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    finite = df[[*CELLVIT_METRICS, "nr_cell"]].notna().all(axis=1)
    df["_cellvit_evaluable"] = finite & _as_bool(df["evaluable"])
    return df


def _cohort(case_id: str) -> str:
    if case_id.startswith("SDR_"):
        return "cohort1"
    if case_id.startswith("A_"):
        return "cohort2"
    if case_id.startswith("case"):
        return "cohort3"
    return "unknown"


def _missing_reason(
    row: pd.Series,
    flag_prefix: str,
    labels: Iterable[str],
    reason_prefix: str,
) -> str:
    missing = [label for label in labels if not bool(row[f"{flag_prefix}{label}"])]
    return "" if not missing else f"{reason_prefix}:{','.join(missing)}"


def _composition(df: pd.DataFrame, mask: pd.Series) -> dict:
    subset = df.loc[mask]
    slide_counts = subset.groupby("case_id").size()
    return {
        "n_rois": int(len(subset)),
        "n_slides": int(subset["case_id"].nunique()),
        "by_cohort": {
            str(key): int(value)
            for key, value in subset.groupby("cohort").size().sort_index().items()
        },
        "rois_per_represented_slide": {
            "min": int(slide_counts.min()) if len(slide_counts) else 0,
            "median": float(slide_counts.median()) if len(slide_counts) else 0.0,
            "max": int(slide_counts.max()) if len(slide_counts) else 0,
        },
    }


@lru_cache(maxsize=4)
def _read_eligibility_manifest(path: str) -> pd.DataFrame:
    manifest = pd.read_csv(path)
    required = {*ROI_KEY, "eligible_core"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Eligibility manifest is missing columns: {missing}")
    if manifest.duplicated(ROI_KEY).any():
        raise ValueError("Eligibility manifest contains duplicate ROI keys")
    return manifest


def load_eligibility_manifest(workspace: Path) -> pd.DataFrame:
    """Load the canonical ROI manifest; fail loudly if it has not been built."""
    path = workspace / "metadata" / "roi_eligibility_manifest.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run: python analysis/roi_eligibility.py --workspace {workspace}"
        )
    return _read_eligibility_manifest(str(path)).copy()


def filter_eligible_rois(
    df: pd.DataFrame,
    workspace: Path,
    endpoint: str = "eligible_core",
) -> pd.DataFrame:
    """Filter a ROI-level frame against one manifest endpoint population."""
    manifest = load_eligibility_manifest(workspace)
    if endpoint not in manifest.columns:
        raise ValueError(f"Unknown eligibility endpoint: {endpoint}")
    missing = [column for column in ROI_KEY if column not in df.columns]
    if missing:
        raise ValueError(f"ROI table is missing key columns: {missing}")

    eligible = manifest.loc[manifest[endpoint].astype(bool), ROI_KEY]
    eligible_index = pd.MultiIndex.from_frame(eligible)
    table_keys = pd.MultiIndex.from_arrays(
        [
            df["case_id"].astype(str),
            pd.to_numeric(df["x_coord"], errors="raise").astype(int),
            pd.to_numeric(df["y_coord"], errors="raise").astype(int),
        ],
        names=ROI_KEY,
    )
    return df.loc[table_keys.isin(eligible_index)].reset_index(drop=True)


def build_manifest(
    split_csv: Path,
    delta_e_dir: Path,
    stain_vectors_dir: Path | None,
    cellvit_eval_dir: Path | None,
    tissue_floor: float,
    qc_exclusions_csv: Path,
) -> tuple[pd.DataFrame, dict]:
    split = pd.read_csv(split_csv)
    test_cases = set(split.loc[split["split"].eq("test"), "case_ID"].astype(str))
    if not test_cases:
        raise ValueError(f"{split_csv}: no test cases")

    delta_frames: dict[str, pd.DataFrame] = {}
    delta_keys: dict[str, set[tuple[str, int, int]]] = {}
    for method in METHODS:
        delta_frames[method] = _read_delta_e(delta_e_dir / f"delta_e_{method}.csv", test_cases)
        delta_keys[method] = _key_set(delta_frames[method])

    # The original/desres pairs define the candidate universe. A normaliser
    # can only remove an ROI from the joint comparison; it cannot add a new one.
    baseline = delta_frames["original"][ROI_KEY + ["delta_e_mean", "tissue_fraction"]].copy()
    baseline = baseline.rename(columns={"delta_e_mean": "baseline_delta_e_mean"})
    manifest = baseline.sort_values(ROI_KEY).reset_index(drop=True)
    manifest.insert(3, "cohort", manifest["case_id"].map(_cohort))
    candidate_index = pd.MultiIndex.from_frame(manifest[ROI_KEY])

    delta_flags = []
    for method in METHODS:
        column = f"has_delta_e_{method}"
        delta_flags.append(column)
        manifest[column] = candidate_index.isin(pd.MultiIndex.from_tuples(delta_keys[method]))
    has_all_images = manifest[delta_flags].all(axis=1)
    tissue_ok = pd.to_numeric(manifest["tissue_fraction"], errors="coerce").ge(tissue_floor)
    manifest["eligible_core"] = has_all_images & tissue_ok
    manifest["core_exclusion_reason"] = manifest.apply(
        lambda row: _missing_reason(row, "has_delta_e_", METHODS, "missing_image_output"),
        axis=1,
    )
    below = has_all_images & ~tissue_ok
    manifest.loc[below, "core_exclusion_reason"] = f"tissue_fraction_below_floor:{tissue_floor:g}"
    # Curated QC exclusions, applied after the automatic rules: an ROI already
    # excluded for a missing image or the tissue floor keeps that reason.
    qc = _normalise_key_columns(pd.read_csv(qc_exclusions_csv), qc_exclusions_csv)
    unknown = _key_set(qc) - _key_set(manifest)
    if unknown:
        raise ValueError(f"{qc_exclusions_csv}: keys not in the candidate set {sorted(unknown)[:5]}")
    reasons = qc.set_index(ROI_KEY)["reason"].astype(str)
    key_index = pd.MultiIndex.from_frame(manifest[ROI_KEY])
    qc_excluded = pd.Series(key_index.isin(reasons.index), index=manifest.index)
    newly = qc_excluded & manifest["eligible_core"]
    manifest.loc[newly, "core_exclusion_reason"] = [
        f"qc_exclusion:{reasons.loc[key]}" for key in key_index[newly.to_numpy()]
    ]
    manifest["eligible_core"] = manifest["eligible_core"] & ~qc_excluded

    core = manifest["eligible_core"]
    eligible_values = manifest.loc[core, "baseline_delta_e_mean"].astype(float)
    labels = ["Q1", "Q2", "Q3", "Q4"]
    manifest["severity_quartile"] = ""
    manifest.loc[core, "severity_quartile"] = pd.qcut(
        eligible_values, q=4, labels=labels
    ).astype(str)

    quartile_boundaries = {
        f"q{int(quantile * 100)}": float(eligible_values.quantile(quantile))
        for quantile in [0.25, 0.50, 0.75]
    }

    severity_specs = [(0.75, "global_upper_25pct"), (0.80, "global_upper_20pct"), (0.90, "global_upper_10pct")]
    thresholds = {}
    for quantile, column in severity_specs:
        threshold = float(eligible_values.quantile(quantile))
        thresholds[column] = threshold
        manifest[column] = core & manifest["baseline_delta_e_mean"].ge(threshold)

    if stain_vectors_dir is not None:
        # Matched-axis populations. Method-side collapsed/degenerate results
        # remain finite through the pre-specified penalty and are not exclusions.
        geometry_flags = []
        for method in METHODS:
            path = stain_vectors_dir / f"stain_vectors_{method}.csv"
            keys = _key_set(_read_stain(path, test_cases, STAIN_GEOMETRY_METRICS))
            column = f"has_stain_geometry_all_finite_{method}"
            geometry_flags.append(column)
            manifest[column] = candidate_index.isin(pd.MultiIndex.from_tuples(keys))
            if not (core & manifest[column]).any():
                raise SystemExit(f"{path}: no valid row of an eligible_core ROI. Nothing written.")

        reference_path = stain_vectors_dir / "stain_vectors_desres.csv"
        reference = _normalise_key_columns(pd.read_csv(reference_path), reference_path)
        reference = reference.loc[reference["case_id"].isin(test_cases)].copy()
        required_reference = {
            "reference_identifiable",
            "reference_qc_reason",
            *STAIN_GEOMETRY_METRICS,
        }
        missing_reference = sorted(required_reference - set(reference.columns))
        if missing_reference:
            raise ValueError(f"{reference_path}: missing columns {missing_reference}")
        reference_valid = _valid_error_column(reference)
        for column in STAIN_GEOMETRY_METRICS:
            reference_valid &= pd.to_numeric(reference[column], errors="coerce").notna()
        reference_index = pd.MultiIndex.from_frame(reference[ROI_KEY])
        identifiable_map = pd.Series(
            _as_bool(reference["reference_identifiable"]).to_numpy(),
            index=reference_index,
        )
        reason_map = pd.Series(
            reference["reference_qc_reason"].fillna("").astype(str).to_numpy(),
            index=reference_index,
        )
        valid_map = pd.Series(reference_valid.to_numpy(), index=reference_index)
        manifest["has_stain_geometry_reference_row"] = [
            bool(valid_map.get(key, False)) for key in candidate_index
        ]
        if not (core & manifest["has_stain_geometry_reference_row"]).any():
            raise SystemExit(f"{reference_path}: no valid row of an eligible_core ROI. Nothing written.")
        manifest["stain_geometry_reference_identifiable"] = [
            bool(identifiable_map.get(key, False)) and bool(valid_map.get(key, False))
            for key in candidate_index
        ]
        manifest["stain_geometry_reference_qc_reason"] = [
            str(reason_map.get(key, "reference_row_missing_or_invalid"))
            for key in candidate_index
        ]
        all_finite = core & manifest[geometry_flags].all(axis=1)
        primary = all_finite & manifest["stain_geometry_reference_identifiable"]
        manifest["eligible_stain_geometry_all_finite"] = all_finite
        manifest["eligible_stain_geometry_primary"] = primary
        manifest["stain_geometry_exclusion_reason"] = ""
        manifest.loc[~core, "stain_geometry_exclusion_reason"] = "not_core_eligible"
        nonidentifiable = core & ~manifest["stain_geometry_reference_identifiable"]
        manifest.loc[nonidentifiable, "stain_geometry_exclusion_reason"] = (
            "reference_nonidentifiable:"
            + manifest.loc[nonidentifiable, "stain_geometry_reference_qc_reason"].astype(str)
        )
        missing_geometry = core & manifest["stain_geometry_reference_identifiable"] & ~all_finite
        manifest.loc[missing_geometry, "stain_geometry_exclusion_reason"] = manifest.loc[
            missing_geometry
        ].apply(
            lambda row: _missing_reason(
                row,
                "has_stain_geometry_all_finite_",
                METHODS,
                "missing_or_invalid_stain_geometry",
            ),
            axis=1,
        )

    cellvit_summary = None
    if cellvit_eval_dir is not None:
        cellvit_flags = []
        cellvit_count_columns = []
        for method in METHODS:
            path = cellvit_eval_dir / f"evaluation_{method}_ROI_level.csv"
            cellvit = _read_cellvit(path, test_cases)
            evaluable = cellvit[cellvit["_cellvit_evaluable"]]
            keys = _key_set(evaluable)
            flag_column = f"has_cellvit_evaluable_{method}"
            cellvit_flags.append(flag_column)
            manifest[flag_column] = candidate_index.isin(pd.MultiIndex.from_tuples(keys))
            if not (core & manifest[flag_column]).any():
                raise SystemExit(f"{path}: no evaluable row of an eligible_core ROI. Nothing written.")
            count_column = f"cellvit_nr_cell_{method}"
            cellvit_count_columns.append(count_column)
            count_map = evaluable.set_index(ROI_KEY)["nr_cell"]
            manifest[count_column] = [count_map.get(key, np.nan) for key in candidate_index]

        has_all = manifest[cellvit_flags].all(axis=1)
        # evaluation.py marks an ROI evaluable only with a positive reference count,
        # and that count is the same for every method (one residual shift per ROI).
        counts = manifest.loc[has_all, cellvit_count_columns]
        if not (counts.nunique(axis=1).eq(1).all() and counts.gt(0).all(axis=None)):
            raise ValueError(
                f"{cellvit_eval_dir}: reference nuclei counts differ between methods or are not positive"
            )
        manifest["eligible_cellvit"] = core & has_all
        manifest["cellvit_exclusion_reason"] = ""
        manifest.loc[~core, "cellvit_exclusion_reason"] = "not_core_eligible"
        absent = core & ~has_all
        manifest.loc[absent, "cellvit_exclusion_reason"] = manifest.loc[absent].apply(
            lambda row: _missing_reason(
                row,
                "has_cellvit_evaluable_",
                METHODS,
                "absent_or_not_evaluable_in_cellvit",
            ),
            axis=1,
        )
        cellvit_summary = {
            "eligibility_rule": "core plus evaluable row in every condition plus consistent positive reference cell count",
            **_composition(manifest, manifest["eligible_cellvit"]),
        }

    # Integrity invariants: endpoint populations may only be subsets of core.
    for column in [
        "eligible_stain_geometry_all_finite",
        "eligible_stain_geometry_primary",
    ]:
        if column in manifest.columns and (manifest[column] & ~core).any():
            raise AssertionError(f"{column} is not a subset of eligible_core")
    if manifest.loc[core, ROI_KEY].duplicated().any():
        raise AssertionError("eligible_core contains duplicate ROI keys")
    if manifest.loc[core, "baseline_delta_e_mean"].isna().any():
        raise AssertionError("eligible_core contains missing baseline Delta-E")

    summary = {
        "definition": "test-set candidate original/desres pairs; core is intersection across all six scored image conditions",
        "test_cases": len(test_cases),
        "candidate_rois": int(len(manifest)),
        "eligible_core": _composition(manifest, core),
        "core_excluded": int((~core).sum()),
        "delta_e_measurement": "tissue_masked_reference_support",
        "delta_e_source_dir": str(delta_e_dir),
        "tissue_floor": float(tissue_floor),
        "core_excluded_by_tissue_floor": int((has_all_images & ~tissue_ok).sum()),
        "core_excluded_missing_images": int((~has_all_images).sum()),
        "core_excluded_by_qc_list": int(manifest["core_exclusion_reason"].astype(str).str.startswith("qc_exclusion:").sum()),
        "qc_exclusions_csv": str(qc_exclusions_csv),
        "cellvit_eval_dir": (str(cellvit_eval_dir) if cellvit_eval_dir is not None else None),
        "severity": {
            "basis": (
                "tissue-masked baseline_delta_e_mean (reference tissue support) on eligible_core; "
                "test-relative quartiles recut on this population"
            ),
            "quartile_boundaries": quartile_boundaries,
            "thresholds": thresholds,
            "strata": {
                column: _composition(manifest, manifest[column])
                for _, column in severity_specs
            },
        },
    }
    if stain_vectors_dir is not None:
        summary["eligible_stain_geometry_all_finite"] = {
            "interpretation": "sensitivity population with finite matched-axis metrics in all six scored conditions",
            **_composition(manifest, manifest["eligible_stain_geometry_all_finite"]),
        }
        summary["eligible_stain_geometry_primary"] = {
            "interpretation": "reference-identifiable matched-axis endpoint; method-side failures retained with pre-specified penalties",
            **_composition(manifest, manifest["eligible_stain_geometry_primary"]),
        }
    if cellvit_summary is not None:
        summary["eligible_cellvit"] = cellvit_summary
    return manifest, summary


def main() -> None:
    args = parse_args()
    workspace = Path(args.workspace).expanduser().resolve()
    split_csv = _resolve(args.split_csv, workspace / "train_val_test_split" / "train_val_test_split.csv")
    delta_e_dir = (workspace / "output" / "analysis" / "delta_e_registered").resolve()
    stain_vectors_dir = (
        None if args.bootstrap
        else _resolve(args.stain_vectors_dir, workspace / "output" / "analysis" / "stain_vectors")
    )
    cellvit_eval_dir = (
        None if args.bootstrap
        else _resolve(args.cellvit_eval_dir, workspace / "output" / "evaluation_registered")
    )
    qc_exclusions_csv = _resolve(args.qc_exclusions_csv, workspace / "metadata" / "roi_qc_exclusions.csv")
    manifest_csv = _resolve(
        args.manifest_csv, workspace / "metadata" / "roi_eligibility_manifest.csv"
    )
    common_csv = _resolve(
        args.common_csv, workspace / "metadata" / "common_eligible_rois.csv"
    )
    summary_json = _resolve(
        args.summary_json, workspace / "metadata" / "roi_eligibility_summary.json"
    )

    manifest, summary = build_manifest(
        split_csv, delta_e_dir, stain_vectors_dir, cellvit_eval_dir,
        tissue_floor=args.tissue_floor, qc_exclusions_csv=qc_exclusions_csv,
    )
    common_columns = [
        *ROI_KEY,
        "cohort",
        "baseline_delta_e_mean",
        "tissue_fraction",
        "severity_quartile",
        "global_upper_25pct",
        "global_upper_20pct",
        "global_upper_10pct",
    ]
    if "eligible_stain_geometry_primary" in manifest.columns:
        common_columns += [
            "eligible_stain_geometry_all_finite",
            "stain_geometry_reference_identifiable",
            "eligible_stain_geometry_primary",
        ]
    if "eligible_cellvit" in manifest.columns:
        common_columns.append("eligible_cellvit")

    for path in [manifest_csv, common_csv, summary_json]:
        path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_csv, index=False, float_format="%.8f")
    manifest.loc[manifest["eligible_core"], common_columns].to_csv(
        common_csv, index=False, float_format="%.8f"
    )
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote manifest: {manifest_csv}")
    print(f"Wrote common set: {common_csv}")
    print(f"Wrote summary: {summary_json}")


if __name__ == "__main__":
    main()
