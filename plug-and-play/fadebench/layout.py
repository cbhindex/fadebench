"""Input layout shared by every step: ROI keys, file names and folders.

An ROI is identified by (case_id, x_coord, y_coord), where case_id names the
slide pair and (x_coord, y_coord) is the ROI's position in the slide. Every ROI
image is named ``<case_id>_<x>_<y>.<ext>`` and the same name is used in every
condition folder:

    <roi_root>/
        reference/      the restained (destained-restained) ROIs
        original/       the faded ROIs before any normalisation
        <method>/       one folder per normalisation method, same file names

CellViT outputs follow ``<cellvit_root>/<condition>/**/<case_id>_<x>_<y>_cells.json``
and embeddings ``<embeddings_root>/<encoder>/embeddings_<condition>.h5``, with
the same condition names.

An optional slides table (CSV with the columns ``case_id`` and ``group``)
assigns each slide pair to a group (for example a cohort); summaries are then
also reported per group.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd

ROI_KEY = ["case_id", "x_coord", "y_coord"]
REFERENCE = "reference"
BASELINE = "original"
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

_NAME_RE = re.compile(
    r"^(?P<case>.+?)_(?P<x>\d+)_(?P<y>\d+)\.(?:tif|tiff|png|jpg|jpeg)$",
    re.IGNORECASE,
)


def parse_roi_name(name: str) -> Optional[tuple[str, int, int]]:
    """Return (case_id, x, y) for an ROI file name, or None if it does not match."""
    match = _NAME_RE.match(name)
    if not match:
        return None
    return match.group("case"), int(match.group("x")), int(match.group("y"))


def roi_file_name(case_id: str, x: int, y: int, suffix: str = ".tif") -> str:
    return f"{case_id}_{int(x)}_{int(y)}{suffix}"


def index_roi_dir(path: Path) -> dict[tuple[str, int, int], Path]:
    """Map every ROI key found in one condition folder to its file."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"ROI folder not found: {path}")
    index: dict[tuple[str, int, int], Path] = {}
    unparsed: list[str] = []
    for entry in sorted(path.iterdir()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        key = parse_roi_name(entry.name)
        if key is None:
            if entry.suffix.lower() in IMAGE_SUFFIXES:
                unparsed.append(entry.name)
            continue
        if key in index:
            raise ValueError(f"Two files for ROI {key} in {path}: {index[key].name}, {entry.name}")
        index[key] = entry
    if unparsed:
        print(f"[fadebench] warning: {len(unparsed)} image file(s) in {path} are not named "
              f"<case_id>_<x>_<y>.<ext> and are ignored, e.g. {unparsed[0]}", file=sys.stderr)
    return index


def discover_methods(roi_root: Path, reference: str = REFERENCE,
                     baseline: str = BASELINE) -> list[str]:
    """Return the method folders under roi_root, in sorted order."""
    roi_root = Path(roi_root)
    if not roi_root.is_dir():
        raise FileNotFoundError(f"ROI root not found: {roi_root}")
    return sorted(
        entry.name for entry in roi_root.iterdir()
        if entry.is_dir() and entry.name not in {reference, baseline}
        and not entry.name.startswith(".")
    )


def resolve_methods(roi_root: Optional[Path], methods: Optional[Sequence[str]]) -> list[str]:
    """Use the methods given (in that order) or discover them from roi_root."""
    if methods:
        names = list(methods)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate method names: {names}")
        if REFERENCE in names or BASELINE in names:
            raise ValueError(f"'{REFERENCE}' and '{BASELINE}' are conditions, not methods")
        return names
    if roi_root is None:
        raise ValueError("Give --methods or an ROI root to discover them from")
    found = discover_methods(roi_root)
    if not found:
        raise ValueError(f"No method folders under {roi_root}")
    return found


_NA_LIKE = {"", "NA", "N/A", "n/a", "NaN", "nan", "-NaN", "-nan", "None", "null", "NULL",
            "#N/A", "#NA", "<NA>", "#N/A N/A", "1.#IND", "1.#QNAN", "-1.#IND", "-1.#QNAN"}


def read_slides(path: Optional[Path]) -> Optional[pd.DataFrame]:
    """Read the optional slides table (case_id, group), all values as text.

    Group names must contain a letter and must not read as a missing value
    (such as NA or None), so that they survive every table round trip.
    """
    if path is None:
        return None
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"case_id", "group"} - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks the column(s) {sorted(missing)}")
    frame = frame[["case_id", "group"]].copy()
    for column in ("case_id", "group"):
        frame[column] = frame[column].astype(str).str.strip()
    empty = frame["case_id"].eq("") | frame["group"].eq("")
    if empty.any():
        raise ValueError(f"{path} has {int(empty.sum())} row(s) with an empty case_id or group")
    bad = sorted({g for g in frame["group"] if g in _NA_LIKE or not any(ch.isalpha() for ch in g)})
    if bad:
        raise ValueError(f"{path}: group names must contain a letter and must not read as a "
                         f"missing value (e.g. cohort1, not 1 or NA); found {bad[:5]}")
    if frame["case_id"].duplicated().any():
        dup = frame.loc[frame["case_id"].duplicated(), "case_id"].tolist()
        raise ValueError(f"{path} lists a case_id more than once: {dup[:5]}")
    return frame


def group_lookup(slides: Optional[pd.DataFrame]) -> dict[str, str]:
    return {} if slides is None else dict(zip(slides["case_id"], slides["group"]))


def assign_groups(case_ids: Iterable[str], slides: Optional[pd.DataFrame],
                  default: str = "all") -> list[str]:
    """Group of each case_id; every slide gets `default` when no table is given."""
    lookup = group_lookup(slides)
    out = []
    for case_id in case_ids:
        if slides is None:
            out.append(default)
        elif case_id in lookup:
            out.append(lookup[case_id])
        else:
            raise ValueError(f"case_id {case_id!r} is not in the slides table")
    return out
