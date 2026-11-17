#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared helpers for the FadeBench paper figure generators."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis._plot_style import METHOD_COLORS, METHOD_LABEL

__all__ = [  # METHOD_COLORS and METHOD_LABEL are re-exported to the figure modules
    "METHOD_COLORS", "METHOD_LABEL", "METHODS_WITH_PRED", "BOX_ROWS", "DEFAULT_COHORTS",
    "resolve_workspace", "resolve_split_csv", "test_cases", "filter_test", "out_path",
    "save_figure", "require_test_cases",
]


METHODS_WITH_PRED = ["reinhard", "macenko", "vahadane", "pix2pix", "stainnet"]
# desres is the paired reference and is not shown as a scored row.
# original is the un-normalised baseline shown beside each normaliser.
BOX_ROWS = ["original"] + METHODS_WITH_PRED
DEFAULT_COHORTS = ["all", "cohort1", "cohort2", "cohort3"]


def resolve_workspace(workspace: str | Path) -> Path:
    return Path(workspace).expanduser().resolve()


def resolve_split_csv(workspace: Path, split_csv: str | Path | None = None) -> Path:
    if split_csv:
        return Path(split_csv).expanduser().resolve()
    return workspace / "train_val_test_split" / "train_val_test_split.csv"


def test_cases(split_csv: Path) -> set[str]:
    df = pd.read_csv(split_csv)
    return set(df.loc[df["split"] == "test", "case_ID"].astype(str))


def filter_test(df: pd.DataFrame, cases: set[str], col: str = "case_id") -> pd.DataFrame:
    return df[df[col].astype(str).isin(cases)].reset_index(drop=True)


def out_path(topic_dir: Path, basename: str, cohort: str) -> Path:
    """Per-cohort variant: figure/<topic>/by_cohort/<basename>_<cohort>.pdf"""
    return topic_dir / "by_cohort" / f"{basename}_{cohort}.pdf"


def save_figure(fig, path: Path, tight_bbox: bool = True, bbox=None):
    """Save as vector PDF. ``tight_bbox=False`` keeps the exact ``figsize`` canvas
    (used where panels of one figure must tile without rescaling); ``bbox`` (a
    Bbox in inches) saves only that part of the canvas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), format="pdf",
                bbox_inches=bbox if bbox is not None else ("tight" if tight_bbox else None))
    plt.close(fig)
    print(f"  -> {path.relative_to(path.parents[1])}")


def require_test_cases(split_csv: Path) -> set[str]:
    cases = test_cases(split_csv)
    print(f"Test set: {len(cases)} cases")
    return cases

