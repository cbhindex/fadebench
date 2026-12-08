# FadeBench plug-and-play package

FadeBench is a benchmarking framework that tests colour normalisation, and any
other method meant to restore faded H&E slides, against the same sections
destained and restained. This package runs the FadeBench evaluation at the four
measures on your own paired slides and your own methods. It is the study's
evaluation (the scripts in the repository root and `analysis/`), ported into one
installable package without the study's case names, methods or cohorts. It does
not include the study's synthesis across measures (Fig. 6), the
colour-difference curve (Fig. 2e), the tail strata, the foundation-model
null-ratio, displacement and directionality tables, the stain-vector calibration
check and its QC summary or the slide-age analysis, and it draws no figures.

For each region of interest (ROI), the faded Original and every method's output
are compared with the restained reference at four measures:

| Measure | Computed by the package from | Recovery (positive = closer to the reference than the Original) |
| --- | --- | --- |
| pixel colour | the ROI images (CIEDE2000, ΔE00, on a tissue mask, after removing the residual shift) | ΔE00(Original) − ΔE00(method) |
| stain vectors | the ROI images (H-like and E-like optical-density vectors matched to the reference's) | angle(Original) − angle(method) for each vector; for their separation, \|Δsep(Original)\| − \|Δsep(method)\|, where Δsep is the deviation from the reference's separation |
| nucleus segmentation | your CellViT outputs | PQ(method) − PQ(Original); DQ and SQ recovery per ROI only |
| foundation-model representation | your embeddings | log2 of the Original's over the method's cosine distance to the reference |

Recovery is summarised per slide and over slides, overall, within quartiles of
the Original's colour difference and, if you give a slides table, within each
group, with 95% intervals from 2,000 bootstrap resamples of slides. The estimate
over slides is the median of per-slide medians for colour and stain vectors, and
the mean of per-slide means for nucleus segmentation (also weighted by ROI) and
the representation.

The package does not register whole slides, cut ROIs, run any normalisation
method, run CellViT or run a foundation model: those outputs are its inputs. The
study's scripts for them are in the repository root (`registration.py`,
`roi_loading.py`, `colour_normalisation.py`, `stainnet_inference.py`,
`reconstruct_3000_pyramid_tiff.py`), in `utils/` (`roi_tiling.py`, which cuts
the tiles for the learned methods, and `pyramidal_tif.py` and
`cellvit_metadata_gen.py`, which prepare CellViT-Plus-Plus runs) and in
`analysis/extract_embeddings.py`. They read and write the study's file names
(`docs/pipeline.md`), not the layout below: rename their outputs to
`<case_id>_<x>_<y>`, with one case_id per pair, and run `pyramidal_tif.py` once
per condition.

## Install

Python 3.10 to 3.12. With conda (Anaconda or Miniconda), from the repository
root:

```bash
conda create -n fadebench-pnp python=3.10 pip
conda activate fadebench-pnp
pip install ./plug-and-play
fadebench --help
```

Without conda, a virtual environment of Python 3.10 to 3.12 (tested with 3.12)
does the same, for example `python3.12 -m venv ~/fadebench-venv`, then
`source ~/fadebench-venv/bin/activate` and the `pip install` line above. The
install takes the dependencies listed in `pyproject.toml`, within ranges that
keep numpy on its 1.x series; the versions the package was tested with are
listed under Reproducibility. In the study's `fadebench` conda environment (see
the repository README), which already holds them, use
`pip install --no-deps ./plug-and-play`: a full install there would add a
second OpenCV package next to the installed one.

## Try it on synthetic data

```bash
fadebench demo --out ~/fadebench-demo
fadebench run --rois ~/fadebench-demo/rois --slides ~/fadebench-demo/slides.csv \
    --cellvit ~/fadebench-demo/cellvit --embeddings ~/fadebench-demo/embeddings \
    --out ~/fadebench-demo/run
```

`fadebench demo` writes 24 synthetic ROIs (six slides in two groups, four ROIs
of 512 × 512 pixels each) in the input layout below: a reference drawn from a
simple model of H&E staining, a faded Original cut a few pixels away from it,
two stand-in methods (`od_rescale`, `grey_world`), CellViT-format nucleus
contours and two simple image descriptors in place of foundation-model
embeddings. It contains no patient data, and its results say nothing about any
real method: it shows what the inputs look like and what `run` writes.
`fadebench demo` takes under a minute and `run` under half a minute (with its
default of 8 worker processes); `fadebench demo --help` lists the options.

## Input

```text
<rois>/                         one image per ROI, named <case_id>_<x>_<y>.<ext> in every folder
    reference/                  the destained-restained ROIs
    original/                   the faded ROIs, as scanned
    <method>/                   one folder per method (any names), its output for each ROI
        <case_id>_<x>_<y>.tif   case_id names the slide pair; x, y its position in the slide

<cellvit>/                      optional: CellViT outputs, same folder names as <rois>
    <condition>/**/<case_id>_<x>_<y>_cells.json

<embeddings>/                   optional: one folder per foundation model
    <encoder>/embeddings_<condition>.h5   one 1-D vector per ROI, keyed <case_id>_<x>_<y>
```

- The reference and Original ROI of a pair must show the same tissue (registered
  whole slides, ROIs cut at the same coordinates); the package corrects only a
  small residual translation, the same for every method.
- Each method's output must keep the size and pixel grid of its Original ROI.
  Images can be TIFF, PNG or JPEG; image files not named
  `<case_id>_<x>_<y>.<ext>` are ignored with a warning, and hidden files (such
  as `._*`) are ignored.
- A CellViT file holds a `cells` list whose nuclei carry a `contour` in the
  ROI's pixel coordinates (CellViT run on each ROI as its own image). A missing
  file counts as an ROI with no nuclei, as CellViT writes no file for an empty
  image; the step prints how many there are for the Original and each method. An
  ROI without a reference file is left out of the nucleus measure.
  `fadebench run` reads the ROI size from the reference images, which must then
  be square and of one size; `fadebench cellvit` takes it as `--tile-size`
  (default 3000).

Optional tables:

- `--slides slides.csv` with the columns `case_id` and `group`: restricts the
  run to these slides and adds summaries per group (for example per cohort);
  group names must contain a letter and must not read as a missing value
  (`cohort1`, not `1`, `NA` or `None`);
- `--qc-exclusions qc.csv` with `case_id`, `x_coord`, `y_coord` and `reason`:
  ROIs to exclude for artefacts that the automatic rules do not catch.

## Run

```bash
fadebench run --rois <rois> --out <new-folder> \
    [--slides slides.csv] [--cellvit <cellvit>] [--embeddings <embeddings>] [--workers 8]
```

`run` first checks that every input folder, the QC list and every embedding file
are there, and needs a new or empty output folder. It then performs the steps
below in this order; each is also a command of its own
(`fadebench <step> --help`). If a step stops on a faulty input, correct it and
run that step and the later ones with their own commands on the same output
folder.

1. `shift`: residual translation between each Original and reference ROI;
2. `colour`: CIEDE2000 colour difference of the Original and of each method;
3. `eligibility --core-only`: the ROIs analysed (a scored image of the
   reference, the Original and every method, at least 10% tissue in the
   reference (`--tissue-floor`), not on the QC list) and the quartiles of the
   Original's colour difference among them;
4. `stain`: the stain vectors of the reference and of each condition;
5. `cellvit`: nucleus-segmentation agreement with the reference (if
   `--cellvit`);
6. `eligibility`: the populations of the stain and CellViT measures (run on its
   own without CellViT outputs, add `--without-cellvit`);
7. `embeddings` (if `--embeddings`) and `summarise`: the recovery summaries.

Methods are the folders under `<rois>` other than `reference` and `original`
(hidden folders excluded), in sorted order, unless `--methods` lists them.

## Output

```text
<out>/
    shift/residual_shift.csv
    colour/delta_e_<condition>.csv, delta_e_recovery_*.csv, baseline_delta_e_*.csv
    eligibility/roi_eligibility_manifest.csv, common_eligible_rois.csv, roi_eligibility_summary.json
    stain/stain_vectors_<condition>.csv, stain_geometry_recovery_*.csv, stain_separation_signed_*.csv
    cellvit/cellvit_<condition>_roi.csv, cellvit_*.csv, by_group/<table>_<group>.csv
    embeddings/fm_recovery_*.csv, fm_baseline_distance_*.csv
```

The `*_overall_summary.csv` tables hold each method's recovery over slides with
its 95% interval; `*_by_slide.csv` the per-slide values;
`*_quartile_summary.csv` and `*_group_summary.csv` (for CellViT,
`cellvit/by_group/`) the same within quartiles and groups. Columns and file
names follow `docs/outputs.md` of the repository, with `group` for `cohort`,
`reference` for `desres`, `cellvit_<condition>_roi.csv` for
`evaluation_<condition>_ROI_level.csv` and `by_group/` for `by_cohort/`;
`colour/delta_e_recovery_group_summary.csv` has no counterpart in the study.

The stain-vector tables give two populations: `primary`, the ROIs whose
reference stain vectors pass the identifiability check, and `all_finite`, which
also keeps those that fail it.
`stain_separation_signed_*` hold the signed separation deviation of the Original
and of each method, not a recovery. The embedding files must hold one 1-D vector
per ROI (for example the mean of its tile embeddings) for every ROI analysed.

## Assumptions and limits

- The restained section is an experimental reference, not a ground truth: it
  carries the variability of restaining. For nucleus segmentation and the
  foundation models, the reference is the model's own output on the restained
  ROI, so PQ measures agreement between two CellViT outputs, not accuracy
  against annotation.
- The pixel constants (blur, shift thresholds, downsampling) were set for
  3,000-pixel ROIs scanned at 40×; other sizes or magnifications may need other
  settings, which only the step commands take (`fadebench shift --help`,
  `fadebench colour --help`); the shift step's 2× downsampling and 1.5-pixel
  blur are fixed.
- Each method is compared with the Original; the package does not test one
  method against another.
- With fewer than two slides in a quartile or group, every bootstrap resample is
  the same slide and the interval collapses onto the estimate; `summarise` warns
  when this happens.

## Reproducibility

Every random step uses a fixed seed. Some seeds depend on names: the bootstrap
resamples slides in sorted `case_id` order, the stain-vector intervals derive
their seeds from the method, measure, quartile and group names, the per-group
foundation-model intervals from the sorted order of the groups, and the colour
step draws its pixel sample (up to 200,000 tissue pixels per ROI) with a seed
derived from the ROI key. Renaming slides, methods or groups can therefore
change the intervals and, slightly, the colour difference; `fadebench colour
--subsample-pixels 0` uses every tissue pixel.

The stain vectors are estimated with single-precision arithmetic whose last
digits can differ between machines: their angles can differ from the fourth
decimal place of a degree (other values of the fit by similar amounts), the
flags recording which estimated vector was matched to which can differ, and an
estimate on the edge of collapse can change status.

Tested on the study's data in its environment (Python 3.10, numpy 1.23.5, pandas
2.2.3, scipy 1.10.1, scikit-image 0.19.3, h5py 3.13, Pillow 9.4, OpenCV 4.11),
the package reproduces the study's foundation-model recovery and
baseline-distance tables exactly on all ROIs; on subsets of 50 to 66 ROIs from
three or four slides, its per-ROI tables of the residual shift, the colour
difference and the CellViT agreement to within the last written digit, and its
stain-vector tables to the precision above; and, from the study's per-ROI
tables, its eligibility manifest and its colour, stain-vector and CellViT
recovery summary tables exactly.

A full install (`pip install ./plug-and-play`) was tested on Linux (x86-64) in
new conda environments with Python 3.10, 3.11 and 3.12 and in a Python 3.12
virtual environment, for which pip chose numpy 1.26.4, pandas 2.3.3, scipy
1.13.1, scikit-image 0.24.0, h5py 3.16, Pillow 12.3 or 13.0 and
opencv-python-headless 4.11. In each, `fadebench demo` wrote the same synthetic
data, and `fadebench run` the same numbers in every output table, as in the
study's environment.

## Licence

MIT, as the rest of the repository ([LICENSE](../LICENSE)).
