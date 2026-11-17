#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper-figure entry point for the FadeBench stain-normalisation benchmark.

Runs the figure modules under analysis/figures/ (all, or those named with
--experiments). They write PDFs under figure/<topic>/ (Supplementary Figure 1's
per-cohort panels under figure/detection_quality/by_cohort/ and Supplementary
Figure 2 under figure/foundation_model/supp/). colour_fidelity,
stain_chemistry, detection_quality and qualitative_panel also write their source
tables under output/; foundation_model and cross_endpoint read the tables of
analysis/foundation_model_recovery.py and analysis/cross_endpoint_synthesis.py.

    python analysis/make_figures.py [--experiments colour_fidelity ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.figures import (  # noqa: E402
    colour_fidelity,
    cross_endpoint,
    detection_quality,
    foundation_model,
    qualitative_panel,
    stain_chemistry,
)
from analysis._plot_style import apply_paper_style  # noqa: E402
from analysis.figures.common import (  # noqa: E402
    DEFAULT_COHORTS,
    resolve_split_csv,
    resolve_workspace,
)


EXPERIMENTS = {
    "detection_quality": detection_quality.run,
    "colour_fidelity": colour_fidelity.run,
    "foundation_model": foundation_model.run,
    "stain_chemistry": stain_chemistry.run,
    "qualitative_panel": qualitative_panel.run,
    "cross_endpoint": cross_endpoint.run,  # last: it reads the cross_endpoint_synthesis.py tables
}


def parse_args():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Generate FadeBench paper figures.",
    )
    parser.add_argument("--workspace", default=str(PROJECT_ROOT), help="Project root.")
    parser.add_argument(
        "--split_csv",
        default=None,
        help="Split CSV; defaults to <workspace>/train_val_test_split/train_val_test_split.csv. "
             "Use the one the eligibility manifest was built with: with fewer test cases, "
             "colour_fidelity and detection_quality rewrite their tables and panels for that "
             "subset, stain_chemistry stops, and the other experiments do not read it.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        default=DEFAULT_COHORTS,
        choices=DEFAULT_COHORTS,
        help="Cohorts drawn in the per-cohort CellViT panels (Supplementary Figure 1; "
             "'all' means all three). The axis limits are taken from the cohorts of the "
             "run, so a subset replaces those cohorts' panels with limits that can differ "
             "from Supplementary Figure 1. Figure 3g and Supplementary Figure 2 always "
             "show every cohort.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        choices=["all", *EXPERIMENTS.keys()],
        help="Figure experiment(s) to generate.",
    )
    return parser.parse_args()


def selected_experiments(names: list[str]):
    if "all" in names:
        return EXPERIMENTS.items()
    return [(name, EXPERIMENTS[name]) for name in names]


def main():
    args = parse_args()
    apply_paper_style()
    workspace = resolve_workspace(args.workspace)
    split_csv = resolve_split_csv(workspace, args.split_csv)

    for name, run_func in selected_experiments(args.experiments):
        print(f"\n##### {name} #####")
        run_func(workspace, split_csv=split_csv, cohorts=args.cohorts)

    print(f"\nFigures saved under {workspace / 'figure'}")


if __name__ == "__main__":
    main()

