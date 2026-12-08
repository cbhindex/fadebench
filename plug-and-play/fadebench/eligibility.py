"""ROI eligibility: the core set, severity strata and endpoint populations.

The image-level core set is defined before any endpoint analysis. A candidate
ROI is an (original, reference) pair with a valid colour-difference row for the
original condition; it enters ``eligible_core`` when it also has a valid
colour-difference row for every method, a reference tissue fraction of at
least the tissue floor, and is not on the curated QC exclusion list.
Endpoint-specific populations (stain geometry, CellViT) are then layered on top
of the core set, so that one endpoint's missing output never silently changes
another endpoint's population.

Severity strata are cut on ``eligible_core`` from the original condition's
mean colour difference (``baseline_delta_e_mean``): quartiles ``Q1``..``Q4``
and the upper 25 %, 20 % and 10 % of that population.

The step only indexes existing per-ROI tables under the output folder::

    OUT/colour/delta_e_<condition>.csv          (original and every method)
    OUT/stain/stain_vectors_reference.csv       (full pass)
    OUT/stain/stain_vectors_<condition>.csv     (full pass)
    OUT/cellvit/cellvit_<condition>_roi.csv     (full pass)

and writes ``OUT/eligibility/roi_eligibility_manifest.csv``,
``OUT/eligibility/common_eligible_rois.csv`` and
``OUT/eligibility/roi_eligibility_summary.json``. A first pass with
``core_only=True`` writes the core set and the severity strata, which the stain
and CellViT steps read; the full pass adds the endpoint populations.

The optional QC exclusion list is a CSV with the columns ``case_id``,
``x_coord``, ``y_coord`` and ``reason``; every listed ROI leaves
``eligible_core`` with ``core_exclusion_reason = qc_exclusion:<reason>``
unless an automatic rule already excluded it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .layout import BASELINE, REFERENCE, ROI_KEY, assign_groups, read_slides, resolve_methods

STEP_DIR = "eligibility"
COLOUR_DIR = "colour"
STAIN_DIR = "stain"
CELLVIT_DIR = "cellvit"
MANIFEST_NAME = "roi_eligibility_manifest.csv"
COMMON_NAME = "common_eligible_rois.csv"
SUMMARY_NAME = "roi_eligibility_summary.json"

DEFAULT_TISSUE_FLOOR = 0.10
STAIN_GEOMETRY_METRICS = [
    "theta_axis1_deg",
    "theta_axis2_deg",
    "delta_intra_axis_deg",
]
CELLVIT_METRICS = ["DQ", "SQ", "PQ", "DICE"]
QUARTILE_LABELS = ["Q1", "Q2", "Q3", "Q4"]
SEVERITY_SPECS = [
    (0.75, "global_upper_25pct"),
    (0.80, "global_upper_20pct"),
    (0.90, "global_upper_10pct"),
]
COMMON_CORE_COLUMNS = [
    *ROI_KEY,
    "group",
    "baseline_delta_e_mean",
    "tissue_fraction",
    "severity_quartile",
    "global_upper_25pct",
    "global_upper_20pct",
    "global_upper_10pct",
]
COMMON_STAIN_COLUMNS = [
    "eligible_stain_geometry_all_finite",
    "stain_geometry_reference_identifiable",
    "eligible_stain_geometry_primary",
]
COMMON_CELLVIT_COLUMNS = ["eligible_cellvit"]
FLOAT_FORMAT = "%.8f"

Key = tuple[str, int, int]


# ---------------------------------------------------------------------------
# File names under OUT
# ---------------------------------------------------------------------------

def delta_e_path(delta_e_dir: Path, condition: str) -> Path:
    """Per-ROI colour-difference table of one condition."""
    return Path(delta_e_dir) / f"delta_e_{condition}.csv"


def stain_vectors_path(stain_dir: Path, condition: str) -> Path:
    """Per-ROI stain-geometry table of one condition (or of the reference)."""
    return Path(stain_dir) / f"stain_vectors_{condition}.csv"


def cellvit_roi_path(cellvit_dir: Path, condition: str) -> Path:
    """Per-ROI CellViT agreement table of one condition."""
    return Path(cellvit_dir) / f"cellvit_{condition}_roi.csv"


def manifest_path(out_dir: Path) -> Path:
    """Location of the eligibility manifest under OUT."""
    return Path(out_dir) / STEP_DIR / MANIFEST_NAME


def common_path(out_dir: Path) -> Path:
    """Location of the core list (eligible_core rows) under OUT."""
    return Path(out_dir) / STEP_DIR / COMMON_NAME


def summary_path(out_dir: Path) -> Path:
    """Location of the eligibility summary JSON under OUT."""
    return Path(out_dir) / STEP_DIR / SUMMARY_NAME


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _read_table(path: Path) -> pd.DataFrame:
    """Read a per-ROI CSV, keeping case_id as text."""
    return pd.read_csv(path, dtype={"case_id": str})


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


def _key_set(df: pd.DataFrame) -> set[Key]:
    return set(map(tuple, df[ROI_KEY].itertuples(index=False, name=None)))


def _in_scope(df: pd.DataFrame, scope: set[str]) -> pd.DataFrame:
    return df[df["case_id"].isin(scope)].copy()


def _valid_error_column(df: pd.DataFrame) -> pd.Series:
    if "error" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["error"].fillna("").astype(str).str.strip().eq("")


def _read_delta_e(path: Path, scope: set[str]) -> pd.DataFrame:
    """Valid (error-free, finite delta_e_mean) colour-difference rows in scope."""
    df = _normalise_key_columns(_read_table(path), path)
    df = _in_scope(df, scope)
    values = pd.to_numeric(df["delta_e_mean"], errors="coerce")
    valid = _valid_error_column(df) & np.isfinite(values)
    df["delta_e_mean"] = values
    return df.loc[valid].reset_index(drop=True)


def _read_stain(path: Path, scope: set[str], metrics: Iterable[str]) -> pd.DataFrame:
    """Error-free stain-geometry rows in scope with every metric present."""
    df = _normalise_key_columns(_read_table(path), path)
    df = _in_scope(df, scope)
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


def _read_cellvit(path: Path, scope: set[str]) -> pd.DataFrame:
    """Read a per-ROI CellViT table and mark evaluable rows."""
    df = _read_table(path).rename(columns={"x_coords": "x_coord", "y_coords": "y_coord"})
    df = _normalise_key_columns(df, path)
    if "evaluable" not in df.columns:
        raise ValueError(f"{path}: missing the evaluable column")
    df = _in_scope(df, scope)
    for column in [*CELLVIT_METRICS, "nr_cell"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    finite = df[[*CELLVIT_METRICS, "nr_cell"]].notna().all(axis=1)
    df["_cellvit_evaluable"] = finite & _as_bool(df["evaluable"])
    return df


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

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
        "by_group": {
            str(key): int(value)
            for key, value in subset.groupby("group").size().sort_index().items()
        },
        "rois_per_represented_slide": {
            "min": int(slide_counts.min()) if len(slide_counts) else 0,
            "median": float(slide_counts.median()) if len(slide_counts) else 0.0,
            "max": int(slide_counts.max()) if len(slide_counts) else 0,
        },
    }


def _conditions(methods: Sequence[str]) -> list[str]:
    """The scored image conditions: the baseline followed by the methods in order."""
    return [BASELINE, *resolve_methods(None, methods)]


def build_manifest(
    delta_e_dir: Path,
    methods: Sequence[str],
    stain_dir: Optional[Path] = None,
    cellvit_dir: Optional[Path] = None,
    tissue_floor: float = DEFAULT_TISSUE_FLOOR,
    qc_exclusions_csv: Optional[Path] = None,
    slides: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, dict]:
    """Build the ROI eligibility manifest and its summary.

    Args:
        delta_e_dir: folder with ``delta_e_<condition>.csv`` for the baseline
            and every method.
        methods: method names in the order the columns are written.
        stain_dir: folder with ``stain_vectors_reference.csv`` and
            ``stain_vectors_<condition>.csv``; None skips the stain-geometry
            populations.
        cellvit_dir: folder with ``cellvit_<condition>_roi.csv``; None skips
            the CellViT population.
        tissue_floor: minimum reference tissue fraction for ``eligible_core``.
        qc_exclusions_csv: optional curated exclusion list (case_id, x_coord,
            y_coord, reason).
        slides: optional slides table (case_id, group). When given, only its
            slides are in scope and each ROI takes its slide's group; otherwise
            every slide of the baseline table is in scope with the group "all".

    Returns:
        The manifest (one row per candidate ROI, sorted by ROI key) and the
        summary dictionary.
    """
    conditions = _conditions(methods)
    delta_e_dir = Path(delta_e_dir)

    if slides is not None:
        scope = set(slides["case_id"].astype(str))
        if not scope:
            raise ValueError("The slides table lists no slide")
    else:
        baseline_path = delta_e_path(delta_e_dir, BASELINE)
        scope = set(_normalise_key_columns(_read_table(baseline_path), baseline_path)["case_id"])

    delta_frames: dict[str, pd.DataFrame] = {}
    delta_keys: dict[str, set[Key]] = {}
    for condition in conditions:
        delta_frames[condition] = _read_delta_e(delta_e_path(delta_e_dir, condition), scope)
        delta_keys[condition] = _key_set(delta_frames[condition])

    # The baseline/reference pairs define the candidate universe. A method can
    # only remove an ROI from the joint comparison; it cannot add a new one.
    baseline = delta_frames[BASELINE][ROI_KEY + ["delta_e_mean", "tissue_fraction"]].copy()
    baseline = baseline.rename(columns={"delta_e_mean": "baseline_delta_e_mean"})
    manifest = baseline.sort_values(ROI_KEY).reset_index(drop=True)
    if manifest.empty:
        raise ValueError(
            f"{delta_e_path(delta_e_dir, BASELINE)}: no valid row of a slide in scope; nothing to do"
        )
    manifest.insert(3, "group", assign_groups(manifest["case_id"], slides))
    candidate_index = pd.MultiIndex.from_frame(manifest[ROI_KEY])

    delta_flags = []
    for condition in conditions:
        column = f"has_delta_e_{condition}"
        delta_flags.append(column)
        manifest[column] = candidate_index.isin(pd.MultiIndex.from_tuples(delta_keys[condition]))
    has_all_images = manifest[delta_flags].all(axis=1)
    tissue_ok = pd.to_numeric(manifest["tissue_fraction"], errors="coerce").ge(tissue_floor)
    manifest["eligible_core"] = has_all_images & tissue_ok
    manifest["core_exclusion_reason"] = manifest.apply(
        lambda row: _missing_reason(row, "has_delta_e_", conditions, "missing_image_output"),
        axis=1,
    )
    below = has_all_images & ~tissue_ok
    manifest.loc[below, "core_exclusion_reason"] = f"tissue_fraction_below_floor:{tissue_floor:g}"

    # Curated QC exclusions, applied after the automatic rules: an ROI already
    # excluded for a missing image or the tissue floor keeps that reason.
    key_index = pd.MultiIndex.from_frame(manifest[ROI_KEY])
    if qc_exclusions_csv is not None:
        qc = _normalise_key_columns(_read_table(qc_exclusions_csv), qc_exclusions_csv)
        if "reason" not in qc.columns:
            raise ValueError(f"{qc_exclusions_csv}: missing the reason column")
        if slides is not None:
            qc = _in_scope(qc, scope)
        unknown = _key_set(qc) - _key_set(manifest)
        if unknown:
            raise ValueError(
                f"{qc_exclusions_csv}: keys not in the candidate set {sorted(unknown)[:5]}"
            )
        reasons = qc.set_index(ROI_KEY)["reason"].astype(str)
        qc_excluded = pd.Series(key_index.isin(reasons.index), index=manifest.index)
        newly = qc_excluded & manifest["eligible_core"]
        manifest.loc[newly, "core_exclusion_reason"] = [
            f"qc_exclusion:{reasons.loc[key]}" for key in key_index[newly.to_numpy()]
        ]
        manifest["eligible_core"] = manifest["eligible_core"] & ~qc_excluded

    core = manifest["eligible_core"]
    if not core.any():
        raise ValueError("No candidate ROI passes the core rules; nothing to do")
    eligible_values = manifest.loc[core, "baseline_delta_e_mean"].astype(float)
    manifest["severity_quartile"] = ""
    try:
        quartiles = pd.qcut(eligible_values, q=4, labels=QUARTILE_LABELS)
    except ValueError as error:
        raise ValueError(
            f"Cannot cut the {int(core.sum())} eligible ROIs into quartiles of the Original's colour "
            f"difference ({error}); more ROIs with distinct values are needed. Nothing written."
        ) from error
    manifest.loc[core, "severity_quartile"] = quartiles.astype(str)

    quartile_boundaries = {
        f"q{int(quantile * 100)}": float(eligible_values.quantile(quantile))
        for quantile in [0.25, 0.50, 0.75]
    }

    thresholds = {}
    for quantile, column in SEVERITY_SPECS:
        threshold = float(eligible_values.quantile(quantile))
        thresholds[column] = threshold
        manifest[column] = core & manifest["baseline_delta_e_mean"].ge(threshold)

    if stain_dir is not None:
        # Matched-axis populations. Method-side collapsed or degenerate results
        # stay finite through the stain step's penalty and are not exclusions.
        geometry_flags = []
        for condition in conditions:
            path = stain_vectors_path(stain_dir, condition)
            keys = _key_set(_read_stain(path, scope, STAIN_GEOMETRY_METRICS))
            column = f"has_stain_geometry_all_finite_{condition}"
            geometry_flags.append(column)
            manifest[column] = candidate_index.isin(pd.MultiIndex.from_tuples(keys))
            if not (core & manifest[column]).any():
                raise ValueError(f"{path}: no valid row of an eligible_core ROI. Nothing written.")

        reference_path = stain_vectors_path(stain_dir, REFERENCE)
        reference = _normalise_key_columns(_read_table(reference_path), reference_path)
        reference = reference.loc[reference["case_id"].isin(scope)].copy()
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
            raise ValueError(f"{reference_path}: no valid row of an eligible_core ROI. Nothing written.")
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
                conditions,
                "missing_or_invalid_stain_geometry",
            ),
            axis=1,
        )

    cellvit_summary = None
    if cellvit_dir is not None:
        cellvit_flags = []
        cellvit_count_columns = []
        for condition in conditions:
            path = cellvit_roi_path(cellvit_dir, condition)
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} not found: run the cellvit step first, or pass --without-cellvit "
                    "(with_cellvit=False) if no CellViT outputs are evaluated. Nothing written."
                )
            cellvit = _read_cellvit(path, scope)
            evaluable = cellvit[cellvit["_cellvit_evaluable"]]
            keys = _key_set(evaluable)
            flag_column = f"has_cellvit_evaluable_{condition}"
            cellvit_flags.append(flag_column)
            manifest[flag_column] = candidate_index.isin(pd.MultiIndex.from_tuples(keys))
            if not (core & manifest[flag_column]).any():
                raise ValueError(f"{path}: no evaluable row of an eligible_core ROI. Nothing written.")
            count_column = f"cellvit_nr_cell_{condition}"
            cellvit_count_columns.append(count_column)
            count_map = evaluable.set_index(ROI_KEY)["nr_cell"]
            manifest[count_column] = [count_map.get(key, np.nan) for key in candidate_index]

        has_all = manifest[cellvit_flags].all(axis=1)
        # An evaluable row needs a positive reference nuclei count, and that
        # count is the same for every condition of an ROI (one reference per ROI).
        counts = manifest.loc[has_all, cellvit_count_columns]
        if not (counts.nunique(axis=1).eq(1).all() and counts.gt(0).all(axis=None)):
            raise ValueError(
                f"{cellvit_dir}: reference nuclei counts differ between conditions or are not positive"
            )
        manifest["eligible_cellvit"] = core & has_all
        manifest["cellvit_exclusion_reason"] = ""
        manifest.loc[~core, "cellvit_exclusion_reason"] = "not_core_eligible"
        absent = core & ~has_all
        manifest.loc[absent, "cellvit_exclusion_reason"] = manifest.loc[absent].apply(
            lambda row: _missing_reason(
                row,
                "has_cellvit_evaluable_",
                conditions,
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
        "definition": (
            f"candidate {BASELINE}/{REFERENCE} pairs; core is the intersection across "
            "all scored image conditions"
        ),
        "conditions": list(conditions),
        "slides_in_scope": len(scope),
        "slides_table": slides is not None,
        "candidate_rois": int(len(manifest)),
        "eligible_core": _composition(manifest, core),
        "core_excluded": int((~core).sum()),
        "delta_e_measurement": "tissue_masked_reference_support",
        "delta_e_source_dir": delta_e_dir.name,
        "tissue_floor": float(tissue_floor),
        "core_excluded_by_tissue_floor": int((has_all_images & ~tissue_ok).sum()),
        "core_excluded_missing_images": int((~has_all_images).sum()),
        "core_excluded_by_qc_list": int(
            manifest["core_exclusion_reason"].astype(str).str.startswith("qc_exclusion:").sum()
        ),
        "qc_exclusions_csv": (Path(qc_exclusions_csv).name if qc_exclusions_csv is not None else None),
        "cellvit_eval_dir": (Path(cellvit_dir).name if cellvit_dir is not None else None),
        "severity": {
            "basis": (
                "tissue-masked baseline_delta_e_mean (reference tissue support) on eligible_core; "
                "quartiles cut on this population"
            ),
            "quartile_boundaries": quartile_boundaries,
            "thresholds": thresholds,
            "strata": {
                column: _composition(manifest, manifest[column])
                for _, column in SEVERITY_SPECS
            },
        },
    }
    if stain_dir is not None:
        summary["eligible_stain_geometry_all_finite"] = {
            "interpretation": "sensitivity population with finite matched-axis metrics in all scored conditions",
            **_composition(manifest, manifest["eligible_stain_geometry_all_finite"]),
        }
        summary["eligible_stain_geometry_primary"] = {
            "interpretation": "reference-identifiable matched-axis endpoint; method-side failures retained with pre-specified penalties",
            **_composition(manifest, manifest["eligible_stain_geometry_primary"]),
        }
    if cellvit_summary is not None:
        summary["eligible_cellvit"] = cellvit_summary
    return manifest, summary


def common_columns(manifest: pd.DataFrame) -> list[str]:
    """Columns of the core list for a manifest of either pass."""
    columns = list(COMMON_CORE_COLUMNS)
    if "eligible_stain_geometry_primary" in manifest.columns:
        columns += COMMON_STAIN_COLUMNS
    if "eligible_cellvit" in manifest.columns:
        columns += COMMON_CELLVIT_COLUMNS
    return columns


def write_outputs(out_dir: Path, manifest: pd.DataFrame, summary: dict) -> dict[str, Path]:
    """Write the manifest, the core list and the summary under OUT/eligibility."""
    paths = {
        "manifest": manifest_path(out_dir),
        "common": common_path(out_dir),
        "summary": summary_path(out_dir),
    }
    paths["manifest"].parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(paths["manifest"], index=False, float_format=FLOAT_FORMAT)
    manifest.loc[manifest["eligible_core"], common_columns(manifest)].to_csv(
        paths["common"], index=False, float_format=FLOAT_FORMAT
    )
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return paths


def run_eligibility(
    out_dir: Path,
    methods: Sequence[str],
    slides_csv: Optional[Path] = None,
    qc_exclusions_csv: Optional[Path] = None,
    tissue_floor: float = DEFAULT_TISSUE_FLOOR,
    core_only: bool = False,
    with_cellvit: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Build the manifest from the tables under OUT and write the step's outputs.

    ``core_only=True`` is the first pass (core set and severity strata only);
    the full pass also reads OUT/stain and, unless ``with_cellvit=False``,
    OUT/cellvit. Nothing is written when an input is missing or the core set is
    empty.
    """
    out_dir = Path(out_dir)
    slides = read_slides(slides_csv)
    manifest, summary = build_manifest(
        out_dir / COLOUR_DIR,
        methods,
        stain_dir=None if core_only else out_dir / STAIN_DIR,
        cellvit_dir=None if (core_only or not with_cellvit) else out_dir / CELLVIT_DIR,
        tissue_floor=tissue_floor,
        qc_exclusions_csv=qc_exclusions_csv,
        slides=slides,
    )
    write_outputs(out_dir, manifest, summary)
    return manifest, summary


# ---------------------------------------------------------------------------
# Helpers for the other steps
# ---------------------------------------------------------------------------

def _check_manifest(manifest: pd.DataFrame, source: str) -> pd.DataFrame:
    required = {*ROI_KEY, "eligible_core"}
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"{source}: eligibility manifest is missing columns: {missing}")
    if manifest.duplicated(ROI_KEY).any():
        raise ValueError(f"{source}: eligibility manifest contains duplicate ROI keys")
    return manifest


def load_eligibility_manifest(out_dir: Path) -> pd.DataFrame:
    """Load OUT/eligibility/roi_eligibility_manifest.csv; fail if it has not been built."""
    path = manifest_path(out_dir)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run: fadebench eligibility --out {out_dir}")
    return _check_manifest(_read_table(path), str(path))


def filter_eligible_rois(
    df: pd.DataFrame,
    manifest: Union[Path, str, pd.DataFrame],
    endpoint: str = "eligible_core",
) -> pd.DataFrame:
    """Keep the rows of an ROI-level frame that belong to one manifest population.

    Args:
        df: frame with the ROI key columns.
        manifest: the manifest itself, or the OUT folder to load it from.
        endpoint: a boolean population column of the manifest (for example
            ``eligible_core``, ``eligible_stain_geometry_primary`` or
            ``eligible_cellvit``).
    """
    if isinstance(manifest, pd.DataFrame):
        manifest = _check_manifest(manifest, "manifest")
    else:
        manifest = load_eligibility_manifest(Path(manifest))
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run_cli(args: argparse.Namespace) -> None:
    methods = resolve_methods(args.rois, args.methods)
    _, summary = run_eligibility(
        args.out,
        methods,
        slides_csv=args.slides,
        qc_exclusions_csv=args.qc_exclusions,
        tissue_floor=args.tissue_floor,
        core_only=args.core_only,
        with_cellvit=not args.without_cellvit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote manifest: {manifest_path(args.out)}")
    print(f"Wrote common set: {common_path(args.out)}")
    print(f"Wrote summary: {summary_path(args.out)}")


def register(subparsers: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Add the ``eligibility`` subcommand."""
    parser = subparsers.add_parser(
        "eligibility",
        help="Build the ROI eligibility manifest (core set, severity strata, endpoint populations).",
        description=(
            "Build OUT/eligibility/roi_eligibility_manifest.csv, common_eligible_rois.csv and "
            "roi_eligibility_summary.json from the per-ROI tables under OUT. Run with --core-only "
            "after the colour step, and again without it once the stain and cellvit steps are done."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True, help="Output folder of the run.")
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help="Normalisation methods, in order (default: the method folders under --rois, sorted).",
    )
    parser.add_argument(
        "--rois", type=Path, default=None,
        help="ROI root to discover the methods from when --methods is not given.",
    )
    parser.add_argument(
        "--slides", type=Path, default=None,
        help="Slides table (case_id, group): restricts the run to its slides and sets the groups.",
    )
    parser.add_argument(
        "--qc-exclusions", type=Path, default=None,
        help="Curated QC exclusion list (case_id, x_coord, y_coord, reason).",
    )
    parser.add_argument(
        "--tissue-floor", type=float, default=DEFAULT_TISSUE_FLOOR,
        help="Minimum reference tissue_fraction for eligible_core.",
    )
    parser.add_argument(
        "--core-only", action="store_true",
        help="First pass: core set and severity strata only (before the stain and cellvit steps).",
    )
    parser.add_argument(
        "--without-cellvit", action="store_true",
        help="Full pass without the CellViT population (no CellViT outputs were evaluated).",
    )
    parser.set_defaults(func=_run_cli)
    return parser
