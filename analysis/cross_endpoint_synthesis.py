"""Cross-endpoint synthesis (Figure 6) source tables.

The benchmark measures five stain normalisers four independent ways against the
same physically destained-restained paired reference:

  Figure 2  pixel colour fidelity            ΔE00 recovery
  Figure 3  estimated OD stain geometry      H-axis, E-axis, separation recovery
  Figure 4  CellViT output agreement         panoptic-quality recovery
  Figure 5  foundation-model representation  log2 distance-ratio recovery

Figure 4 is the only endpoint that measures what a downstream model does; the
other three measure how closely the image resembles the reference. Figure 6 asks
whether the second kind predicts the first, and what choosing a normaliser as if
it did returns on the task. One downstream task was tested, so any conclusion is
specific to that task, not a general law.

Design choices:

  * The unit of replication is the WSI, not the five methods. Inside each WSI the
    five methods are ranked on two endpoints and correlated; the WSIs are the
    replicates (``within_wsi_concordance``). The image-vs-image pairs are the
    positive control. A per-WSI correlation over five methods moves in steps of
    0.1, so a bootstrap interval of the median sits on those steps; each row
    therefore gives the WSI counts by sign with an exact sign test, the median
    without an interval, and the mean with its bootstrap interval.
  * Every within-WSI correlation is recomputed with each method left out in
    turn (``within_wsi_sensitivity``), so it can be checked whether a summary
    over WSIs rests on one method; the representation pair is also recomputed
    per encoder. The within-WSI analysis is reported in the text and tables and
    is not drawn.
  * Selection strategies are compared by PAIRED differences on a shared WSI
    resample (``selection_contrasts``), never by two marginal intervals side by
    side; the marginal interval of a fixed method is Figure 4's canonical one.
    ``selection_composition`` records which method each rule actually picks per
    WSI. Every image-based rule is also scored with each method left out of the
    candidates in turn. The selection analysis is reported in the text and
    tables and is not drawn.
  * Every interval is a 95% WSI-cluster bootstrap interval, including the
    Figure 5 row, whose per-WSI value is the mean over the five encoders (and,
    as a sensitivity, over the four pathology encoders). The per-encoder spread
    is kept as separate columns.
  * Units stay incommensurable and are never rescaled onto a shared axis.

The across-method rank correlation, the per-method rank gap and the
leave-one-out robustness checks are support tables for the text;
they are not drawn. The colour, stain-geometry and CellViT cells of the verdict
matrix are read from the canonical summary table each figure was drawn from, so
they cannot drift from the figures. The representation cells are estimated here,
as the equal-WSI mean of the encoder-averaged per-WSI value with its own
WSI-cluster bootstrap, because Figure 5 reports each encoder separately.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHODS = ["reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]

# The downstream endpoint. Everything else describes the image.
TASK = "cellvit"
FIDELITY = ["colour", "stain_H", "stain_E", "stain_sep", "representation"]

ENDPOINTS = [
    {"key": "colour", "figure": "2", "label": "Pixel colour (ΔE00)",
     "unit": "ΔE00 units", "measures": "image",
     "estimator": "median-of-WSI-medians", "population": "eligible_core"},
    {"key": "stain_H", "figure": "3", "label": "Stain geometry, H axis",
     "unit": "degrees", "measures": "image",
     "estimator": "median-of-WSI-medians", "population": "stain_geometry_primary"},
    {"key": "stain_E", "figure": "3", "label": "Stain geometry, E axis",
     "unit": "degrees", "measures": "image",
     "estimator": "median-of-WSI-medians", "population": "stain_geometry_primary"},
    {"key": "stain_sep", "figure": "3", "label": "Stain geometry, separation",
     "unit": "degrees", "measures": "image",
     "estimator": "median-of-WSI-medians", "population": "stain_geometry_primary"},
    {"key": "cellvit", "figure": "4", "label": "CellViT agreement (PQ)",
     "unit": "panoptic quality", "measures": "downstream model",
     "estimator": "equal-WSI mean", "population": "eligible_cellvit"},
    {"key": "representation", "figure": "5", "label": "FM representation",
     "unit": "log2 distance ratio", "measures": "image",
     "estimator": "per-WSI mean over 5 encoders, then equal-WSI mean",
     "population": "eligible_core"},
]
ENDPOINT_ORDER = [e["key"] for e in ENDPOINTS]

# Figure 5's encoders in its frozen order (foundation_model_recovery.py); the
# last is the ImageNet baseline, left out of the four-pathology-encoder
# sensitivity of the representation endpoint.
ENCODERS = ["uni_v2", "virchow", "conch_v15", "phikon_v2", "resnet50"]
IMAGENET_ENCODER = "resnet50"
PATHOLOGY_MEAN = "four pathology encoders"

STAIN_POPULATION = "primary"
BOOTSTRAP_REPS = 2_000
BOOTSTRAP_SEED = 20_260_911


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

# Figure 2 source tables (registration-compensated tissue-masked ΔE00).
COLOUR_DIR = "output/analysis/delta_e_registered"
# Figure 4 source tables (registration-compensated CellViT evaluation).
CELLVIT_DIR = "output/evaluation_registered"
# Figure 5 per-WSI table: R per encoder, method and WSI.
FM_BY_SLIDE = "output/analysis/embeddings/fm_recovery_by_slide.csv"

def _atomic_write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, float_format="%.8f")
    tmp.replace(path)
    print(f"  -> {path.relative_to(path.parents[2])}")


def _require(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"missing canonical endpoint table: {path}\n"
            "Rebuild the owning figure before running the synthesis."
        )
    return pd.read_csv(path)


def _bootstrap_mean(v: np.ndarray, rng) -> tuple[float, float]:
    """95% percentile interval of the mean over 2,000 WSI resamples."""
    draws = np.array([v[rng.integers(0, v.size, v.size)].mean() for _ in range(BOOTSTRAP_REPS)])
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


# ---------------------------------------------------------------------------
# The verdict matrix: figure tables read as-is; representation estimated here
# ---------------------------------------------------------------------------
def load_matrix(workspace: Path) -> pd.DataFrame:
    """One row per (endpoint, method) with its effect and 95% interval.

    Colour, stain-geometry and CellViT rows carry the effect and interval their
    own figure reports. Representation rows are estimated from the per-WSI
    Figure 5 table (see below). ``rank_within_endpoint`` orders the five methods
    on each endpoint by their effect (1 = largest); on an endpoint where every
    effect is negative, first place is the smallest loss.
    """
    rows = []

    colour = _require(workspace / COLOUR_DIR / "delta_e_recovery_overall_summary.csv")
    for _, r in colour.iterrows():
        rows.append({"endpoint": "colour", "method": r["method"],
                     "effect": r["wsi_median_recovery"],
                     "ci_lower": r["ci95_lower"], "ci_upper": r["ci95_upper"],
                     "interval_kind": "95% CI",
                     "n_rois": r["n_rois"], "n_slides": r["n_slides"]})

    stain = _require(workspace / "output/analysis/stain_vectors/stain_geometry_recovery_overall_summary.csv")
    stain = stain.loc[stain["population"].eq(STAIN_POPULATION)]
    mapping = {"H_recovery": "stain_H", "E_recovery": "stain_E",
               "separation_magnitude_recovery": "stain_sep"}
    for _, r in stain.iterrows():
        if r["endpoint"] not in mapping:
            continue
        rows.append({"endpoint": mapping[r["endpoint"]], "method": r["method"],
                     "effect": r["estimate"], "ci_lower": r["ci_low"], "ci_upper": r["ci_high"],
                     "interval_kind": "95% CI",
                     "n_rois": r["n_roi"], "n_slides": r["n_wsi"]})

    cellvit = _require(workspace / CELLVIT_DIR / "cellvit_pq_recovery_overall_summary.csv")
    for _, r in cellvit.iterrows():
        rows.append({"endpoint": "cellvit", "method": r["method"],
                     "effect": r["wsi_mean"], "ci_lower": r["wsi_ci_lower"],
                     "ci_upper": r["wsi_ci_upper"], "interval_kind": "95% CI",
                     "n_rois": r["n_rois"], "n_slides": r["n_slides"]})

    # The representation row collapses the five encoders that Figure 5 reports
    # separately. The per-WSI value is the mean over the
    # five encoders of that WSI's R (scale-free, so averaging across encoders is
    # legitimate); the effect is the equal-WSI mean of those values and the
    # interval a WSI-cluster bootstrap of it, the same kind as every other row. The per-encoder
    # spread is kept in separate columns. The ``*_without_resnet50`` columns
    # repeat the estimate over the four pathology encoders, with their own
    # bootstrap stream.
    fm = _require(workspace / "output/analysis/embeddings/fm_recovery_overall_summary.csv")
    fm_slide = _require(workspace / FM_BY_SLIDE)
    per_wsi = fm_slide.groupby(["method", "case_id"])["estimate"].mean()
    per_wsi_pathology = (fm_slide.loc[fm_slide["encoder"].ne(IMAGENET_ENCODER)]
                         .groupby(["method", "case_id"])["estimate"].mean())
    rng = np.random.default_rng(BOOTSTRAP_SEED + 5)
    rng_pathology = np.random.default_rng(BOOTSTRAP_SEED + 7)
    for method, block in fm.groupby("method"):
        v = per_wsi.loc[method].to_numpy(dtype=float)
        draws = np.array([v[rng.integers(0, v.size, v.size)].mean() for _ in range(BOOTSTRAP_REPS)])
        w = per_wsi_pathology.loc[method].to_numpy(dtype=float)
        w_lower, w_upper = _bootstrap_mean(w, rng_pathology)
        rows.append({"endpoint": "representation", "method": method,
                     "effect": float(v.mean()),
                     "ci_lower": float(np.percentile(draws, 2.5)),
                     "ci_upper": float(np.percentile(draws, 97.5)),
                     "interval_kind": "95% CI",
                     "encoder_min": float(block["wsi_mean"].min()),
                     "encoder_max": float(block["wsi_mean"].max()),
                     "effect_without_resnet50": float(w.mean()),
                     "ci_lower_without_resnet50": w_lower,
                     "ci_upper_without_resnet50": w_upper,
                     "n_rois": int(block["n_rois"].iloc[0]),
                     "n_slides": int(v.size)})

    cells = sorted((str(row["endpoint"]), str(row["method"])) for row in rows)
    expected = sorted((endpoint, method) for endpoint in ENDPOINT_ORDER for method in METHODS)
    finite = all(np.isfinite([row["effect"], row["ci_lower"], row["ci_upper"]]).all() for row in rows)
    if cells != expected or not finite:
        raise SystemExit("[synthesis] the summary tables do not give one finite estimate and interval for "
                         "every endpoint and method. Rebuild the owning figure tables. Nothing written.")
    matrix = pd.DataFrame(rows)
    meta = pd.DataFrame(ENDPOINTS).rename(columns={"key": "endpoint"})
    matrix = matrix.merge(meta, on="endpoint")
    matrix["direction"] = np.where(matrix["effect"] > 0, "improves", "worsens")
    matrix["interval_excludes_zero"] = (matrix["ci_lower"] > 0) | (matrix["ci_upper"] < 0)
    matrix["verdict"] = np.where(
        ~matrix["interval_excludes_zero"], "inconclusive",
        np.where(matrix["effect"] > 0, "improvement", "degradation"))
    matrix["rank_within_endpoint"] = (matrix.groupby("endpoint")["effect"]
                                      .rank(ascending=False, method="min").astype(int))
    matrix["endpoint"] = pd.Categorical(matrix["endpoint"], ENDPOINT_ORDER, ordered=True)
    matrix["method"] = pd.Categorical(matrix["method"], METHODS, ordered=True)
    return matrix.sort_values(["endpoint", "method"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Per-WSI values: the shared substrate for everything that carries uncertainty
# ---------------------------------------------------------------------------
def load_per_wsi(workspace: Path) -> tuple[dict[str, pd.Series], list[str]]:
    """Per-(method, WSI) value for every endpoint, on the WSIs common to all six.

    Each endpoint keeps its own per-WSI statistic, the one its figure aggregates:
    a WSI median for colour and stain geometry, a WSI mean for CellViT and (over
    encoders as well) for representation.
    """
    colour = _require(workspace / COLOUR_DIR / "delta_e_recovery_by_slide.csv")
    stain = _require(workspace / "output/analysis/stain_vectors/stain_geometry_recovery_by_slide.csv")
    stain = stain.loc[stain["population"].eq(STAIN_POPULATION)]
    cellvit = _require(workspace / CELLVIT_DIR / "cellvit_pq_recovery_by_slide.csv")
    fm = _require(workspace / FM_BY_SLIDE)

    values = {
        "colour": colour.set_index(["method", "case_id"])["recovery_median"],
        "stain_H": stain.loc[stain["endpoint"].eq("H_recovery")]
        .set_index(["method", "case_id"])["wsi_median_deg"],
        "stain_E": stain.loc[stain["endpoint"].eq("E_recovery")]
        .set_index(["method", "case_id"])["wsi_median_deg"],
        "stain_sep": stain.loc[stain["endpoint"].eq("separation_magnitude_recovery")]
        .set_index(["method", "case_id"])["wsi_median_deg"],
        "cellvit": cellvit.set_index(["method", "case_id"])["estimate"],
        # one value per (method, WSI): the mean over the five encoders
        "representation": fm.groupby(["method", "case_id"])["estimate"].mean(),
    }
    slides = sorted(set.intersection(*[
        {c for _, c in v.index} for v in values.values()]))
    return values, slides


def load_representation_by_encoder(workspace: Path) -> dict[str, pd.Series]:
    """Per-(method, WSI) representation R of each encoder alone, in Figure 5's
    order, then the mean over the four pathology encoders (``PATHOLOGY_MEAN``)."""
    fm = _require(workspace / FM_BY_SLIDE)
    out = {e: fm.loc[fm["encoder"].eq(e)].set_index(["method", "case_id"])["estimate"]
           for e in ENCODERS}
    out[PATHOLOGY_MEAN] = (fm.loc[fm["encoder"].ne(IMAGENET_ENCODER)]
                           .groupby(["method", "case_id"])["estimate"].mean())
    return out


def _matrix_from(values, slides) -> pd.DataFrame:
    """Recompute the 5 x 6 effect matrix from a (possibly resampled) WSI list."""
    out = {}
    for key, series in values.items():
        agg = np.median if key in ("colour", "stain_H", "stain_E", "stain_sep") else np.mean
        out[key] = {m: float(agg([series.loc[(m, s)] for s in slides])) for m in METHODS}
    return pd.DataFrame(out)[ENDPOINT_ORDER]


# ---------------------------------------------------------------------------
# Within-WSI concordance (text and tables), WSIs as replicates
# ---------------------------------------------------------------------------
def _pair_kind(a: str, b: str) -> str:
    return "image vs downstream" if TASK in (a, b) else "image vs image"


def _per_wsi_rho(series_a: pd.Series, series_b: pd.Series, slides,
                 methods=METHODS) -> np.ndarray:
    """Inside each WSI, the Spearman correlation of ``methods`` ranked on two
    endpoints; one value per WSI."""
    return np.array([
        spearmanr([series_a.loc[(m, s)] for m in methods],
                  [series_b.loc[(m, s)] for m in methods]).statistic
        for s in slides], dtype=float)


def _sign_test_p(positive: int, negative: int) -> float:
    """Exact two-sided sign test on the WSIs with a non-zero correlation."""
    n = positive + negative
    if not n:
        return float("nan")
    k = min(positive, negative)
    return float(min(1.0, 2.0 * sum(
        np.exp(_log_binom(n, j) - n * np.log(2.0)) for j in range(k + 1))))


def _rho_summary(per_slide: np.ndarray, rng) -> dict:
    """The summary over WSIs of one set of per-WSI correlations: the counts of
    WSIs with a positive and a negative correlation and their exact sign test,
    the median, and the mean with a 95% interval from 2,000 WSI resamples."""
    finite = per_slide[np.isfinite(per_slide)]
    draws = np.array([rng.choice(finite, finite.size).mean() for _ in range(BOOTSTRAP_REPS)])
    positive = int((finite > 0).sum())
    negative = int((finite < 0).sum())
    return {"n_wsi": int(finite.size), "n_positive": positive, "n_negative": negative,
            "sign_test_p": _sign_test_p(positive, negative),
            "median_rho": float(np.median(finite)), "mean_rho": float(finite.mean()),
            "mean_ci_lower": float(np.percentile(draws, 2.5)),
            "mean_ci_upper": float(np.percentile(draws, 97.5))}


def within_wsi_concordance(values, slides, seed: int = BOOTSTRAP_SEED) -> pd.DataFrame:
    """Inside each WSI, rank the five methods on two endpoints and correlate.

    The WSI is the replicate. The fidelity-vs-fidelity pairs act as a positive
    control: they check that the statistic detects agreement when agreement is
    present.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i, a in enumerate(ENDPOINT_ORDER):
        for b in ENDPOINT_ORDER[i + 1:]:
            rows.append({"endpoint_a": a, "endpoint_b": b, "pair_kind": _pair_kind(a, b),
                         **_rho_summary(_per_wsi_rho(values[a], values[b], slides), rng),
                         "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": seed})
    return pd.DataFrame(rows)


def within_wsi_sensitivity(values, slides, workspace: Path,
                           seed: int = BOOTSTRAP_SEED + 4) -> pd.DataFrame:
    """The within-WSI concordance recomputed three ways (column ``analysis``).

    * ``min ROIs per WSI``: the image-vs-task pairs on all WSIs (``subset`` 0)
      and on the WSIs with at least 10 and at least 100 ROIs. A per-WSI rank
      correlation computed from one or five ROIs is noise entered as a
      replicate.
    * ``leave one method out``: every pair, with the method named in ``subset``
      removed, so that four methods are ranked inside each WSI (steps of 0.2). A
      summary over WSIs that changes when one method is removed rests on that
      method.
    * ``representation by encoder``: representation vs the task with each
      encoder's own per-WSI R, and with the mean over the four pathology
      encoders, in place of the five-encoder mean.

    Each row carries the summary of ``within_wsi_concordance`` on its own
    bootstrap stream (``bootstrap_seed``).
    """
    colour = _require(workspace / COLOUR_DIR / "delta_e_recovery_by_slide.csv")
    n_rois = colour.groupby("case_id")["n_rois"].first()
    rng = np.random.default_rng(seed)
    rows = []

    def add(analysis, subset, a, b, series_a, series_b, keep, methods):
        rows.append({"analysis": analysis, "subset": subset,
                     "endpoint_a": a, "endpoint_b": b, "pair_kind": _pair_kind(a, b),
                     "n_methods": len(methods),
                     **_rho_summary(_per_wsi_rho(series_a, series_b, keep, methods), rng),
                     "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": seed})

    for min_rois in (0, 10, 100):
        keep = [s for s in slides if n_rois.get(s, 0) >= min_rois]
        for a in FIDELITY:
            add("min ROIs per WSI", str(min_rois), a, TASK, values[a], values[TASK], keep, METHODS)
    for left_out in METHODS:
        kept = [m for m in METHODS if m != left_out]
        for i, a in enumerate(ENDPOINT_ORDER):
            for b in ENDPOINT_ORDER[i + 1:]:
                add("leave one method out", left_out, a, b, values[a], values[b], slides, kept)
    for encoder, series in load_representation_by_encoder(workspace).items():
        add("representation by encoder", encoder, "representation", TASK,
            series, values[TASK], slides, METHODS)
    return pd.DataFrame(rows)


def _log_binom(n: int, k: int) -> float:
    from math import lgamma
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


# ---------------------------------------------------------------------------
# Selection (text and tables only): choosing a normaliser, scored on the downstream task
# ---------------------------------------------------------------------------
def _pick(series: pd.Series, slide: str, candidates) -> str:
    """The candidate with the largest value on ``slide`` (the first in method
    order on a tie)."""
    return max(candidates, key=lambda m: series.loc[(m, slide)])


def _image_rules(values) -> list[tuple[str, str, str, pd.Series, list[str]]]:
    """(rule, criterion, left-out method, values, candidates) of every per-WSI
    image-based rule: each image endpoint over all five methods, then over the
    other four with each method left out in turn."""
    rules = [(f"pick by {key}", key, "none", values[key], METHODS) for key in FIDELITY]
    rules += [(f"pick by {key} without {left_out}", key, left_out, values[key],
               [m for m in METHODS if m != left_out])
              for key in FIDELITY for left_out in METHODS]
    return rules


def _strategies(values, slides) -> dict[str, np.ndarray]:
    """Per-WSI downstream outcome of every selection strategy, aligned on ``slides``.

    Image-based rules are given ORACLE knowledge of each slide's own value on
    that image endpoint, chosen in sample. The differences between selection
    rules are in-sample estimates, not bounds. The rules with a method left out
    of the candidates follow the bounds.
    """
    task = values[TASK]
    out = {"do nothing": np.zeros(len(slides))}
    for m in METHODS:
        out[f"always {m}"] = np.array([task.loc[(m, s)] for s in slides], dtype=float)
    rules = _image_rules(values)
    for rule, _, left_out, series, candidates in rules:
        if left_out == "none":
            out[rule] = np.array([task.loc[(_pick(series, s, candidates), s)] for s in slides], dtype=float)
    out["per-WSI best on the task"] = np.array([max(task.loc[(m, s)] for m in METHODS) for s in slides])
    out["per-WSI worst on the task"] = np.array([min(task.loc[(m, s)] for m in METHODS) for s in slides])
    for rule, _, left_out, series, candidates in rules:
        if left_out != "none":
            out[rule] = np.array([task.loc[(_pick(series, s, candidates), s)] for s in slides], dtype=float)
    return out


def selection_composition(values, slides) -> pd.DataFrame:
    """Which method each rule actually picks, per WSI, as counts.

    Includes the task-oracle rule (the per-WSI best on the task itself) and its
    reverse (the per-WSI worst, picked as the largest negated value), so how
    often each method is the best or the worst on the task has a table of record.
    The rules with a method left out of the candidates follow them (``left_out``).
    """
    rows = []
    rules = [r for r in _image_rules(values) if r[2] == "none"]
    rules.append(("per-WSI best on the task", TASK, "none", values[TASK], METHODS))
    rules.append(("per-WSI worst on the task", TASK, "none", -values[TASK], METHODS))
    rules += [r for r in _image_rules(values) if r[2] != "none"]
    for rule, criterion, left_out, series, candidates in rules:
        picked = [_pick(series, s, candidates) for s in slides]
        for m in METHODS:
            rows.append({"rule": rule, "criterion": criterion, "left_out": left_out,
                         "picked_method": m,
                         "n_wsi": int(sum(p == m for p in picked)), "n_wsi_total": len(slides)})
    return pd.DataFrame(rows)


def selection_contrasts(values, slides, matrix: pd.DataFrame,
                        seed: int = BOOTSTRAP_SEED + 1) -> pd.DataFrame:
    """Paired differences between strategies on ONE shared WSI resample.

    Each replicate draws the WSIs once and evaluates every strategy on that same
    draw, so a difference between two strategies is a paired quantity and its
    interval reflects between-WSI variation of the difference, not of the two
    means separately. The marginal interval of each FIXED method is copied from
    Figure 4's canonical table rather than re-bootstrapped here; only the
    image-based rules and the bounds, which exist nowhere else, get a marginal
    interval from this script (``interval_source`` says which). ``left_out``
    names the method an image-based rule was not allowed to pick ("none" for
    every other row).
    """
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed)
    strat = _strategies(values, slides)
    canonical = matrix.loc[matrix["endpoint"].eq(TASK)].set_index("method")
    names = list(strat)
    n = len(slides)
    draws = np.array([rng.integers(0, n, n) for _ in range(BOOTSTRAP_REPS)])
    means = {k: np.array([v[d].mean() for d in draws]) for k, v in strat.items()}
    references = ["per-WSI best on the task", "always reinhard", "do nothing"]
    rows = []
    for name in names:
        v = strat[name]
        left_out = name.split(" without ", 1)[1] if " without " in name else "none"
        kind = ("baseline" if name == "do nothing" else "fixed method" if name.startswith("always")
                else "chosen by image fidelity" if name.startswith("pick by") and left_out == "none"
                else "chosen by image fidelity, one method left out" if name.startswith("pick by")
                else "bound")
        if kind == "fixed method":
            method = name.split(" ", 1)[1]
            lower, upper = float(canonical.at[method, "ci_lower"]), float(canonical.at[method, "ci_upper"])
            source = "Figure 4 canonical table"
        elif kind == "baseline":
            lower, upper, source = 0.0, 0.0, "identically zero"
        else:
            lower, upper = (float(np.percentile(means[name], 2.5)),
                            float(np.percentile(means[name], 97.5)))
            source = "WSI bootstrap, this script"
        row = {"strategy": name, "kind": kind, "left_out": left_out, "task_effect": float(v.mean()),
               "ci_lower": lower, "ci_upper": upper, "interval_source": source,
               "n_wsi_improved": int((v > 0).sum()), "n_wsi": n}
        for ref in references:
            tag = {"per-WSI best on the task": "vs_oracle", "always reinhard": "vs_reinhard",
                   "do nothing": "vs_nothing"}[ref]
            d = strat[ref] - v
            boot = means[ref] - means[name]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = float(wilcoxon(d).pvalue) if np.any(d != 0) else float("nan")
            row.update({f"{tag}_diff": float(d.mean()), f"{tag}_ci_lower": float(lo),
                        f"{tag}_ci_upper": float(hi), f"{tag}_excludes_zero": bool(lo > 0 or hi < 0),
                        f"{tag}_wilcoxon_p": p})
        row.update({"bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": seed})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Support table: across-method rank correlation with a paired-WSI bootstrap
# ---------------------------------------------------------------------------
def endpoint_concordance(values, slides, seed: int = BOOTSTRAP_SEED + 2) -> pd.DataFrame:
    """Across-method Spearman per endpoint pair, with a paired-WSI bootstrap.

    With five methods this statistic takes only 21 discrete values, so every row
    carries an interval and ``sign_stability``, the fraction of replicates with
    the sign of the observed value (for an observed value of exactly 0, the
    fraction of replicates that are exactly 0).
    """
    rng = np.random.default_rng(seed)
    observed = _matrix_from(values, slides)
    replicates = []
    for _ in range(BOOTSTRAP_REPS):
        draw = [slides[i] for i in rng.integers(0, len(slides), len(slides))]
        replicates.append(_matrix_from(values, draw))

    rows = []
    for i, a in enumerate(ENDPOINT_ORDER):
        for b in ENDPOINT_ORDER[i + 1:]:
            point = float(spearmanr(observed[a], observed[b]).statistic)
            draws = np.array([spearmanr(r[a], r[b]).statistic for r in replicates], dtype=float)
            draws = draws[np.isfinite(draws)]
            rows.append({
                "endpoint_a": a, "endpoint_b": b,
                "pair_kind": _pair_kind(a, b),
                "spearman": point,
                "ci_lower": float(np.percentile(draws, 2.5)),
                "ci_upper": float(np.percentile(draws, 97.5)),
                "sign_stability": float((np.sign(draws) == np.sign(point)).mean()),
                "n_methods": len(METHODS), "bootstrap_reps": int(draws.size),
                "bootstrap_seed": seed,
            })
    return pd.DataFrame(rows)


def reversal_stability(values, slides, seed: int = BOOTSTRAP_SEED + 3) -> pd.DataFrame:
    """For every method, how far its rank moves between the image and the task.

    Reported for all five methods, whether or not their ranks reverse. ``rank_gap`` is
    the task rank minus the mean image rank; positive means the method does
    better on the image than on the task.
    """
    rng = np.random.default_rng(seed)
    observed = _matrix_from(values, slides)
    rank_obs = observed.rank(ascending=False)
    draws = {m: [] for m in METHODS}
    for _ in range(BOOTSTRAP_REPS):
        draw = [slides[i] for i in rng.integers(0, len(slides), len(slides))]
        rank = _matrix_from(values, draw).rank(ascending=False)
        for m in METHODS:
            draws[m].append(float(rank.loc[m, TASK] - rank.loc[m, FIDELITY].mean()))
    rows = []
    for m in METHODS:
        v = np.array(draws[m], dtype=float)
        point = float(rank_obs.loc[m, TASK] - rank_obs.loc[m, FIDELITY].mean())
        rows.append({
            "method": m,
            "image_rank_mean": float(rank_obs.loc[m, FIDELITY].mean()),
            "task_rank": float(rank_obs.loc[m, TASK]),
            "rank_gap": point,
            "ci_lower": float(np.percentile(v, 2.5)),
            "ci_upper": float(np.percentile(v, 97.5)),
            "sign_stability": float((np.sign(v) == np.sign(point)).mean()) if point != 0 else float("nan"),
            "bootstrap_reps": BOOTSTRAP_REPS, "bootstrap_seed": seed,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robustness: does the answer survive dropping a cohort or an endpoint?
# ---------------------------------------------------------------------------
def robustness(values, slides, workspace: Path) -> pd.DataFrame:
    """Leave-one-cohort-out and leave-one-endpoint-out on the central comparison."""
    colour = _require(workspace / COLOUR_DIR / "delta_e_recovery_by_slide.csv")
    cohort_of = colour.drop_duplicates("case_id").set_index("case_id")["cohort"]
    rows = []

    def summarise(label, kind, subset_slides, fidelity_keys):
        m = _matrix_from(values, subset_slides)
        rank = m.rank(ascending=False)
        rows.append({
            "analysis": kind, "dropped": label, "n_wsi": len(subset_slides),
            "colour_vs_task": float(spearmanr(m["colour"], m[TASK]).statistic),
            "stain_sep_vs_task": float(spearmanr(m["stain_sep"], m[TASK]).statistic),
            "image_mean_rank_vs_task": float(
                spearmanr(rank[fidelity_keys].mean(axis=1), rank[TASK]).statistic),
        })

    summarise("none", "reference", slides, FIDELITY)
    for cohort in sorted(cohort_of.unique()):
        keep = [s for s in slides if cohort_of.get(s) != cohort]
        summarise(cohort, "leave-one-cohort-out", keep, FIDELITY)
    for drop in FIDELITY:
        summarise(drop, "leave-one-endpoint-out", slides, [k for k in FIDELITY if k != drop])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def build_analysis(workspace: Path, out_dir: Path) -> None:
    matrix = load_matrix(workspace)
    values, slides = load_per_wsi(workspace)
    print(f"cross-endpoint population: {len(slides)} WSIs common to all six endpoints")
    conclusive = int((matrix["verdict"] != "inconclusive").sum())
    print(f"  verdict matrix: {conclusive}/{len(matrix)} cells conclusive "
          f"({int((matrix['verdict'] == 'improvement').sum())} improvements, "
          f"{int((matrix['verdict'] == 'degradation').sum())} degradations)")

    print("  within-WSI concordance and its sensitivity analyses ...", flush=True)
    within = within_wsi_concordance(values, slides)
    within_sens = within_wsi_sensitivity(values, slides, workspace)
    print("  selection composition and paired contrasts ...", flush=True)
    composition = selection_composition(values, slides)
    contrasts = selection_contrasts(values, slides, matrix)
    print("  support tables: across-method concordance, rank gap, robustness ...",
          flush=True)
    across = endpoint_concordance(values, slides)
    gaps = reversal_stability(values, slides)
    robust = robustness(values, slides, workspace)

    out = {"matrix": matrix, "within_wsi_concordance": within,
           "within_wsi_sensitivity": within_sens,
           "selection_composition": composition, "selection_contrasts": contrasts,
           "endpoint_concordance": across,
           "rank_gap": gaps, "robustness": robust}
    filenames = {
        "matrix": "cross_endpoint_matrix.csv",
        "within_wsi_concordance": "cross_endpoint_within_wsi_concordance.csv",
        "within_wsi_sensitivity": "cross_endpoint_within_wsi_sensitivity.csv",
        "selection_composition": "cross_endpoint_selection_composition.csv",
        "selection_contrasts": "cross_endpoint_selection_contrasts.csv",
        "endpoint_concordance": "cross_endpoint_concordance.csv",
        "rank_gap": "cross_endpoint_rank_gap.csv",
        "robustness": "cross_endpoint_robustness.csv",
    }
    for key, filename in filenames.items():
        _atomic_write_table(out[key], out_dir / filename)


def main():
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build the Figure 6 cross-endpoint synthesis tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--workspace", default=str(project_root))
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    out_dir = workspace / "output" / "analysis" / "cross_endpoint"
    build_analysis(workspace, out_dir)


if __name__ == "__main__":
    main()
