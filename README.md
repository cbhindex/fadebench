# FadeBench

FadeBench is a dataset of paired whole-slide images (WSIs) of faded H&E slides,
and this repository holds the code of the stain-normalisation benchmark run on
it. Each faded archival slide (the Original) was destained and restained, and
the two slides of a pair are registered to each other. The code extracts paired
3000 × 3000 px regions of interest (ROIs), normalises the Original ROIs with
Reinhard, Macenko, Vahadane and StainNet (Pix2Pix outputs are made outside this
repository and stitched here), and scores the un-normalised Original and the
five normalised outputs against the paired destained-restained ROI at four
levels: pixel colour (registration-compensated, tissue-masked CIEDE2000, ΔE00),
estimated optical-density (OD) stain-basis geometry, CellViT nuclei output
agreement, and foundation-model representation. A cross-endpoint synthesis
relates the image-level endpoints to the CellViT endpoint. A separate step
relates the Original–desres ΔE00 of the cohort-1 slides to the year each slide
was stained.

## Reference convention

| Condition key | Meaning |
| --- | --- |
| `desres` | The destained-restained ROI: the paired experimental reference. It is a physically generated paired reference, not an absolute ground truth and not a pathologist annotation. For the CellViT and foundation-model endpoints the reference is the model output on the `desres` ROI. |
| `original` | The faded, un-normalised Original ROI: the baseline. It is scored against `desres` in the same way as every normaliser. |
| `reinhard`, `macenko`, `vahadane` | Classical normalisers (torch-staintools), applied to the Original. |
| `pix2pix`, `stainnet` | Learned normalisers, applied to 500 × 500 px tiles of the Original and stitched back into 3000 × 3000 px ROIs. |

These lower-case keys are used verbatim in every directory and file name
(`roi_3000_<condition>/`, `delta_e_<condition>.csv`, ...). Every "recovery"
quantity is signed so that a positive value means the normalised ROI is closer to
its paired reference than the Original is:

- colour: ΔE00(Original) − ΔE00(method);
- stain geometry: θ(Original) − θ(method) for each matched axis, and
  |Δseparation(Original)| − |Δseparation(method)|;
- CellViT: PQ(method) − PQ(Original) (likewise DQ and SQ);
- representation: R = log2(d(Original) / d(method)), where d is the cosine
  distance to the ROI's own `desres` embedding.

Cohorts are derived from the case-ID prefix: `SDR_<n>` → `cohort1`, `A_<n>` →
`cohort2`, `case<n>` → `cohort3`. The analysis uses only the cases with
`split == "test"` in the split CSV, except `analysis/slide_age.py`, which uses
every cohort-1 case (step 10).

## Repository layout

```text
.
├── README.md
├── environment.yml                    conda environment "fadebench" (Python 3.10 + requirements.txt)
├── requirements.txt                   pinned pip requirements
├── registration.py                    VALIS registration of WSI pairs (single pair or CSV batch)
├── roi_loading.py                     ROI extraction at Trident patch coordinates (single WSI or CSV batch)
├── train_val_test_split.py            copies files into train / val / test folders by case ID
├── colour_normalisation.py            Reinhard / Macenko / Vahadane normalisation (single image or directory)
├── stainnet_inference.py              StainNet inference over a directory of images
├── reconstruct_3000_pyramid_tiff.py   stitches Pix2Pix (512 px) and StainNet (500 px) tile outputs into 3000 px pyramidal ROIs
├── evaluation.py                      CellViT nuclei agreement (DQ, SQ, PQ, Dice) per ROI against desres
├── utils/
│   ├── img_registration.py            VALIS helpers used by registration.py
│   ├── roi_loading.py                 cuCIM patch reader used by roi_loading.py
│   ├── roi_tiling.py                  splits images into non-overlapping N × N tiles
│   ├── colour_normalisation.py        torch-staintools helpers used by colour_normalisation.py
│   ├── reconstruct.py                 stitching and pyramidal-BigTIFF helpers used by the reconstruction script
│   ├── pyramidal_tif.py               wraps ROI tiles listed in a CSV into pyramidal TIFFs for CellViT-Plus-Plus
│   ├── cellvit_metadata_gen.py        writes the CellViT-Plus-Plus metadata CSV for a folder of images
│   └── cellvit_metadata_filter.py     removes already-processed images from that metadata CSV
├── analysis/
│   ├── registration_residual.py       residual Original -> desres rigid shift per ROI, with NCC quality control
│   ├── delta_e_batch.py               registration-compensated, tissue-masked ΔE00 per ROI and condition
│   ├── run_delta_e_registered.sh      launcher for delta_e_batch.py (all six conditions)
│   ├── run_evaluation_registered.sh   launcher for evaluation.py (all six conditions)
│   ├── roi_eligibility.py             ROI eligibility manifest, endpoint populations and severity strata
│   ├── stain_vectors.py               matched OD stain-axis extraction (calibrate / reference / full)
│   ├── extract_embeddings.py          mean-pooled ROI embeddings for one encoder and one ROI directory
│   ├── foundation_model_recovery.py   representation tables from the embeddings
│   ├── cross_endpoint_synthesis.py    cross-endpoint tables from the per-endpoint tables
│   ├── slide_age.py                   staining year against the Original–desres ΔE00 of the cohort-1 slides
│   ├── ssim_batches_of_roi_pairs.py   SSIM of desres / Original ROI pairs across two folder trees
│   ├── analysis_utils/helper_ssim.py  SSIM helpers used by ssim_batches_of_roi_pairs.py
│   ├── make_figures.py                figure entry point; dispatches the modules in analysis/figures/
│   ├── _plot_style.py                 shared matplotlib style, method colours and labels
│   └── figures/
│       ├── common.py                  shared figure helpers (paths, test-set filter, PDF output)
│       ├── qualitative_panel.py       Figure 2a (example ROIs with ROI-level ΔE00 labels)
│       ├── colour_fidelity.py         Figure 2b–e and the colour tables
│       ├── stain_chemistry.py         Figure 3 and the stain-geometry tables
│       ├── detection_quality.py       Figure 4, Supplementary Figure 1 and the CellViT tables
│       ├── foundation_model.py        Figure 5 and Supplementary Figure 2
│       └── cross_endpoint.py          Figure 6
└── metadata/
    ├── roi_eligibility_manifest.csv   every candidate ROI with its eligibility flags (written by roi_eligibility.py)
    ├── common_eligible_rois.csv       the eligible_core ROIs (written by roi_eligibility.py)
    └── roi_qc_exclusions.csv          curated QC exclusion list (input to roi_eligibility.py)
```

`utils/`, `analysis/figures/` and `analysis/analysis_utils/` are Python packages
(`__init__.py`). The directories `data/` (the default data root),
`train_val_test_split/` (split CSV), `output/` (tables) and `figure/` (PDF
panels and the Figure 2a crops) are git-ignored; see
[Data layout](#data-layout) and [Outputs](#outputs). Run every command from the
repository root. Run `python <script> --help` for the full command-line
interface of any script.

## Installation

```bash
conda env create -f environment.yml    # creates the "fadebench" environment: Python 3.10, pip install -r requirements.txt
conda activate fadebench
# Trident is not on PyPI; roi_loading.py and analysis/extract_embeddings.py import it.
# Use commit 475e593 (0.0.5): later commits upgrade numpy and break torch-staintools.
git clone https://github.com/mahmoodlab/trident
cd trident && git checkout 475e593c635ce7bea14cebc68ee02e8b15fae190 && pip install -e . && cd ..
```

- `requirements.txt` pins the versions for a CUDA 12 system (numpy 1.23.5,
  torch 2.6.0, torch-staintools, timm, transformers, cuCIM/CuPy, OpenSlide,
  pyvips, OpenCV, matplotlib, seaborn, ...). `geopandas` is pinned so
  that installing Trident keeps the numpy 1.23.5 stack that torch-staintools
  needs.
- The `fadebench` environment runs every in-repository script except
  `registration.py`, which needs a VALIS environment of its own. CellViT-Plus-Plus
  runs in its own installation; this repository prepares its inputs and evaluates
  its outputs.
- Pix2Pix is trained and run, and StainNet is trained, outside this repository:
  `reconstruct_3000_pyramid_tiff.py` stitches the Pix2Pix tile outputs, and
  `stainnet_inference.py` applies a trained StainNet checkpoint.
- Set the data root once, e.g. `export FADEBENCH_DATA_ROOT=/path/to/data`
  (default `data/` under the repository root); the commands below use it.
- The two launchers (`analysis/run_delta_e_registered.sh`,
  `analysis/run_evaluation_registered.sh`) run the `python` of the active
  environment (they need OpenCV); set `PY` to use another interpreter and
  `WORKERS` to change the number of worker processes (default 12). Both launchers
  cap OpenMP / MKL / OpenBLAS / NumExpr at one thread per worker.
- `analysis/extract_embeddings.py` loads gated Hugging Face models; run
  `huggingface-cli login` with an approved token first.
- Figures use Arial when installed and fall back to Liberation Sans, Nimbus Sans,
  FreeSans or DejaVu Sans.

## Data layout

The analysis reads images, CellViT outputs and embeddings from a data root
(`FADEBENCH_DATA_ROOT`), by default `data/` under the repository root:

```text
$FADEBENCH_DATA_ROOT/
├── roi/
│   ├── roi_3000_desres/          {case_id}_{x}_{y}.tif   3000 × 3000 px RGB, one file per ROI
│   ├── roi_3000_original/        same file names
│   ├── roi_3000_reinhard/  roi_3000_macenko/  roi_3000_vahadane/
│   └── roi_3000_pix2pix/   roi_3000_stainnet/
├── cellvit_outputs/
│   ├── desres/                   {case_id}_{x}_{y}_cells.json
│   └── original/  reinhard/  macenko/  vahadane/  pix2pix/  stainnet/
└── embeddings/
    └── uni_v2/  virchow/  conch_v15/  phikon_v2/  resnet50/
        └── embeddings_{condition}.h5   condition in desres, original and the five normalisers
```

- ROI files are matched across conditions by file name; `{x}_{y}` are the ROI's
  slide coordinates. The case ID must match `SDR_<n>`, `A_<n>` or `case<n>`.
- A CellViT JSON holds a `cells` list; each cell carries a `contour` (a list of
  `[x, y]` points in 3000 px ROI coordinates, used as written) and a `centroid`.
  `evaluation.py` searches each condition folder recursively. A missing method
  JSON means that CellViT detected no nuclei.
- Each embedding file holds one dataset per ROI, keyed `{case_id}_{x}_{y}`, with a
  float32 vector (the mean of the tile embeddings) and the attributes `case_id`,
  `x`, `y`, `n_tiles`.
- The split CSV, expected at `train_val_test_split/train_val_test_split.csv`
  under the repository root (git-ignored, not distributed), has one row per case with the columns `case_ID` and `split`
  (`train` / `val` / `test`); other columns are ignored.
- The staining-year CSV of `analysis/slide_age.py`, expected at
  `metadata/slide_staining_year.csv` (git-ignored, not in this repository), has
  one row per cohort-1 case with the columns `slide_id`, `tumour_type` and
  `staining_year`.
- Figure 2a reads pre-cut crops from
  `figure/qualitative_candidates/<id>_<case_id>_<x>_<y>/crop1k_<i>_<condition>.png`
  (`<i>` = 1–7 in the order desres, original, reinhard, macenko, vahadane,
  pix2pix, stainnet); the three example ROIs and their folder ids are set in
  `SAMPLES` in `analysis/figures/qualitative_panel.py`.

Defaults and how to override them:

| Input | Default | Override |
| --- | --- | --- |
| Data root | `data/` under the repository root | environment variable `FADEBENCH_DATA_ROOT`, read by both launchers, `registration_residual.py`, `stain_vectors.py`, `foundation_model_recovery.py` and `slide_age.py` |
| ROI root | `<data root>/roi` | `--roi_root` (`registration_residual.py`, `stain_vectors.py`, `slide_age.py`); `--roi_root` of `delta_e_batch.py` and `--roi_dir` of `extract_embeddings.py` are required, with no default (`run_delta_e_registered.sh` passes `--roi_root`) |
| CellViT outputs | `<data root>/cellvit_outputs/<condition>/` | `--gt_dir` / `--pred_dir` of `evaluation.py`, required, with no default (`run_evaluation_registered.sh` passes them) |
| Embeddings | `<data root>/embeddings` | `--embeddings_dir` (`foundation_model_recovery.py`); `--out_h5` of `extract_embeddings.py` is required, with no default |
| Split CSV | `train_val_test_split/train_val_test_split.csv` | `--split_csv` (`registration_residual.py`, `roi_eligibility.py`, `make_figures.py`, `slide_age.py`); required, with no default, in `delta_e_batch.py` (`SPLIT=` in `run_delta_e_registered.sh` passes it); optional in `extract_embeddings.py`, which without it encodes every ROI in `--roi_dir` |
| Staining years | `metadata/slide_staining_year.csv` | `--year_csv` (`slide_age.py`) |
| Workspace (repository root holding `metadata/`, `output/`, `figure/`) | the repository root | `--workspace` (`roi_eligibility.py`, `stain_vectors.py`, `foundation_model_recovery.py`, `cross_endpoint_synthesis.py`, `make_figures.py`) |

## Data-production scripts

These scripts produce the registered slides, ROIs, normalised images (those of
Pix2Pix are stitched from tile outputs made outside this repository), CellViT
inputs and embeddings that the analysis reads. Each ends with an error status
when it finds nothing to process or cannot process any of it.

| Stage | Script(s) | Role |
| --- | --- | --- |
| Slide registration | `registration.py`, `utils/img_registration.py` | VALIS registration of one pair (`--mode single --ref --mov`) or of every pair in a CSV with the columns `original` and `destain_restain` (`--mode batch --srcdir --pairs_csv`). The destained-restained slide is the fixed reference and the Original is warped onto it; writes `registration_reports/` and `registered_slides/` (pyramidal OME-TIFF) under `--outdir`. |
| ROI extraction | `roi_loading.py`, `utils/roi_loading.py` | cuCIM patch extraction at Trident-generated `*_patches.h5` coordinates, for one WSI (`--mode single --wsi --coords`) or a CSV with the columns `wsi` and `coords` (`--mode batch`); writes `<out_dir>/<wsi_name>/<wsi_name>_<x>_<y>.tif`; `--mag` sets the read magnification for a 40× scan (pyramid level round(log2(40 / mag)); default 40, level 0). |
| Registration QC | `analysis/ssim_batches_of_roi_pairs.py`, `analysis/analysis_utils/helper_ssim.py` | SSIM between same-named desres (`--dir_a`) and Original (`--dir_b`) ROI files across two folder trees (multiprocessing); writes `basename, X_coord, Y_coord, SSIM` for the pairs above `--ssim_threshold` (default 0.6). The column layout matches the ROI-list format that `utils/pyramidal_tif.py` reads. |
| Tiling | `utils/roi_tiling.py` | Splits each image into non-overlapping `--tile_size` tiles (default 500) named `<name>_<x>_<y>.tif`, where `<x>`, `<y>` are the tile's top-left pixel offsets (x = column, y = row); edge remainders are dropped. |
| Split | `train_val_test_split.py` | Copies every `.tif` / `.tiff` file directly in `--src_dir` whose name starts with `<case_ID>_` into `--train_dir`, `--val_dir` or `--test_dir` according to a `case_ID, split` CSV. |
| Classical normalisation | `colour_normalisation.py`, `utils/colour_normalisation.py` | Reinhard / Macenko / Vahadane (`--method`) via torch-staintools, fitted once on `--target`; one image (`--mode single --source`) or a directory tree, whose hierarchy is mirrored (`--mode batch --input_dir --output_dir`). |
| StainNet inference | `stainnet_inference.py` | Applies a trained StainNet checkpoint (`--model_path`) to every image in `--input_dir`; the network is all 1 × 1 convolutions, so any image size works; writes PNGs (`--output_ext`) with the input stem. |
| ROI reconstruction | `reconstruct_3000_pyramid_tiff.py`, `utils/reconstruct.py` | Stitches per-method tile outputs back into 3000 × 3000 ROIs saved as pyramidal BigTIFF. `--naming pix2pix` reads `{stem}_{x}_{y}_fake_B.png` (512 px, resized to `--tile_out` 500); `--naming stainnet` reads `{stem}_{x}_{y}.<ext>` (500 px). Both presets read the `{x}_{y}` suffix as the tile's top-left pixel offset (x = column, y = row), as written by `utils/roi_tiling.py`. A row per ROI (ok / skipped and reason, missing tiles) goes to `--log_csv`. |
| CellViT inputs | `utils/pyramidal_tif.py` | Converts the ROI tiles listed in a CSV (`base, x, y[, ssim]`, header optional) into flat pyramidal TIFFs (JPEG, `--tile` 512, `--quality` 90), which CellViT-Plus-Plus takes as input. |
| CellViT metadata | `utils/cellvit_metadata_gen.py`, `utils/cellvit_metadata_filter.py` | Writes the CellViT-Plus-Plus metadata CSV (`path`, `slide_mpp` 0.25, `magnification` 40) for a folder of images; removes the rows whose four CellViT outputs (`_cells.json`, `_cells.geojson`, `_cell_detection.json`, `_cell_detection.geojson`) already exist in `--out_dir`. |
| Foundation-model embeddings | `analysis/extract_embeddings.py` | Embeds the ROIs of one directory (test cases only with `--split_csv`) with one encoder (`--model` `uni_v2`, `virchow`, `conch_v15`, `phikon_v2` or `resnet50`): 224 px tiles, the encoder's own eval transform, fp32, mean-pooled per ROI. Resumes: keys already in `--out_h5` are skipped. |

The embedding files the analysis expects are produced with one call per encoder
and condition:

```bash
DATA_ROOT=${FADEBENCH_DATA_ROOT:-data}
for model in uni_v2 virchow conch_v15 phikon_v2 resnet50; do
  for c in desres original reinhard macenko vahadane pix2pix stainnet; do
    python analysis/extract_embeddings.py --model "$model" \
      --roi_dir "$DATA_ROOT"/roi/roi_3000_"$c" \
      --out_h5 "$DATA_ROOT"/embeddings/"$model"/embeddings_"$c".h5 \
      --split_csv train_val_test_split/train_val_test_split.csv
  done
done
```

## Analysis pipeline

Run the steps in this order from the repository root. Each step reads the outputs
of the steps before it. A step that finds none of its inputs, or cannot read any
of them, stops with an error; it does not write an empty table.

### 1. Residual Original → desres shift

```bash
python analysis/registration_residual.py
```

Pairs every `roi_3000_original/*.tif` of a test case with the same file in
`roi_3000_desres/`, estimates one rigid translation per ROI and accepts or
rejects it by quality-control rules; the module docstring describes the
estimator and the rules. The rule thresholds are command-line options
(defaults: `--small_shift` 8 px, `--min_ncc_large` 0.75, `--min_gain_large`
0.05, `--max_shift` 500 px, `--slide_min_n` 3, `--slide_tol` 10 px,
`--slide_min_gain` 0.02). Writes
`output/analysis/registration_residual/residual_shift.csv` (`--out_csv`).

### 2. Registration-compensated, tissue-masked ΔE00

```bash
bash analysis/run_delta_e_registered.sh
```

The launcher runs, and appends its log to `output/analysis/delta_e_registered/run.log`:

```bash
python analysis/delta_e_batch.py \
  --roi_root $FADEBENCH_DATA_ROOT/roi \
  --out_dir output/analysis/delta_e_registered \
  --shift_csv output/analysis/registration_residual/residual_shift.csv \
  --split_csv train_val_test_split/train_val_test_split.csv \
  --methods original reinhard macenko vahadane pix2pix stainnet \
  --workers 12 --blur_sigma 2 --mask_beta 0.15
```

For every test ROI with a `roi_3000_desres/` image, and for each condition whose
image exists, the script scores ΔE00 on the reference tissue support after
applying the residual shift of step 1; the module docstring of
`delta_e_batch.py` describes the measurement. Up to `--subsample_pixels`
(200,000; 0 = all) support pixels are scored per ROI, an ROI with fewer than
1,000 support pixels gets no ΔE00 and the error `mask_below_min_pixels:<n>`,
the Gaussian low-pass uses OpenCV, and CIEDE2000 is computed with scikit-image.

Writes one table per condition, holding every scored ROI,
`output/analysis/delta_e_registered/delta_e_<condition>.csv`, sorted by
(`case_id`, `x_coord`, `y_coord`). `roi_eligibility.py` and the figure modules
read the ΔE00 tables from this directory, so keep `--out_dir` at
`output/analysis/delta_e_registered` when calling `delta_e_batch.py` directly.

### 3. Eligibility, bootstrap pass (core ROI list)

```bash
python analysis/roi_eligibility.py --bootstrap
```

Writes `metadata/roi_eligibility_manifest.csv`,
`metadata/common_eligible_rois.csv` and `metadata/roi_eligibility_summary.json`
with the core population and the severity strata only, without the
stain-geometry and CellViT populations. `stain_vectors.py` (step 5) reads the
manifest's `eligible_core` rows and the CellViT launcher (step 4) reads
`common_eligible_rois.csv`. `--manifest_csv`, `--common_csv` and `--summary_json`
change the three output paths, but the launchers, the figure modules and the other
analysis scripts read the default paths (`stain_vectors.py --manifest_csv` and
`evaluation.py --roi_manifest` accept another path). The rules, applied to the
test cases of the split CSV:

- candidate ROIs: every ROI with a valid `original` ΔE00 row (empty `error`,
  finite `delta_e_mean`);
- `eligible_core`: a valid ΔE00 row for `original` and all five normalisers, a
  reference `tissue_fraction` of at least `--tissue_floor` (0.10), and no entry
  in the curated QC exclusion list `metadata/roi_qc_exclusions.csv`
  (`--qc_exclusions_csv`; the file is required, and every key in it must be a
  candidate ROI);
- `severity_quartile`: quartiles of the Original's ΔE00
  (`baseline_delta_e_mean`) over `eligible_core`, Q1 lowest to Q4 highest; `global_upper_25pct`,
  `global_upper_20pct` and `global_upper_10pct` flag core ROIs at or above the
  75th, 80th and 90th percentile.

The script indexes existing tables only: it recomputes no ΔE00, stain vector,
CellViT output or embedding, and it stops on duplicate ROI keys.

### 4. CellViT nuclei agreement

```bash
bash analysis/run_evaluation_registered.sh
```

For each condition the launcher runs, and appends its log to
`output/evaluation_registered/run.log`:

```bash
python evaluation.py \
  --gt_dir $FADEBENCH_DATA_ROOT/cellvit_outputs/desres \
  --pred_dir $FADEBENCH_DATA_ROOT/cellvit_outputs/<condition> \
  --out_csv output/evaluation_registered/evaluation_<condition>_ROI_level.csv \
  --roi_manifest metadata/common_eligible_rois.csv --tile_size 3000 \
  --workers 12 --shift_csv output/analysis/registration_residual/residual_shift.csv
```

`evaluation.py` writes one row per ROI of `--roi_manifest`, also when the
reference JSON is absent; every ROI must have a row in `--shift_csv`, and the
script stops without writing when `--gt_dir` or `--pred_dir` holds no CellViT
JSON of any manifest ROI. Contours are rasterised to 3000 × 3000 label masks and
instances are matched at IoU ≥ 0.5 to give DQ, SQ, PQ = DQ × SQ and the binary
Dice. The module docstring describes how the reference contours are translated
by the residual shift and lists the `status` values of a row.

### 5. Estimated OD stain-basis geometry

```bash
# synthetic-mixture and regression self-check (writes nothing)
python analysis/stain_vectors.py --mode calibrate
# paired desres reference axes and reference-identifiability QC
python analysis/stain_vectors.py --mode reference --publish --batch_size 128 --workers 8
# the Original and the five normalisers on the fixed reference support
python analysis/stain_vectors.py --mode full --resume --publish --batch_size 128 --workers 8
```

`stain_vectors.py` reads the `eligible_core` rows (with `cohort` and
`severity_quartile`) of `--manifest_csv` (default
`metadata/roi_eligibility_manifest.csv`) and the ROI images under `--roi_root`.
Two matched OD axes are estimated with a Macenko-style two-dimensional SVD plane
on the reference tissue support (max-channel OD of `desres` > 0.15), and the same
support pixels are used for every condition. The two axes are ordered by fixed
H-like and E-like OD anchor directions, and each condition's axes are assigned
to the reference axes by minimum total angle. Reference-identifiability thresholds,
anchors and the calibration seed are module constants, recorded in every row; the thresholds and the seed are also
recorded in `stain_vector_qc_summary.json`. Method-side failures stay in the tables with a
pre-specified penalty instead of being excluded (a result without a direction is
scored as θ1 = θ2 = 90° with zero separation).

`--mode reference` and `--mode full` refuse to run unless the calibration passes.
Candidate tables are validated before publication (exactly the `eligible_core`
keys, unit axes, identical fixed-support pixel counts, and reference vectors
identical across the condition tables); `--publish` then replaces
`stain_vectors_<condition>.csv` with the validated candidate. Publication is
refused, and the candidates are kept, when an image is missing or an extraction
failed. `--batch_size` writes validated checkpoint parts, `--resume` reuses
complete parts, and `--replace_candidate` overwrites candidate files left by an
earlier run.
Publication requires exactly the `eligible_core` keys of the manifest it reads;
the figure module and `roi_eligibility.py` accept a superset, so repeat this step
whenever `eligible_core` gains ROIs.

### 6. Eligibility, full manifest

```bash
python analysis/roi_eligibility.py
```

Repeats step 3 and adds the populations of the stain-geometry and CellViT endpoints:

- `eligible_stain_geometry_all_finite`: core ROIs with finite matched-axis
  metrics (`theta_axis1_deg`, `theta_axis2_deg`, `delta_intra_axis_deg`) and an
  empty `error` in all six condition tables of `stain_vectors.py`, read from
  `output/analysis/stain_vectors/` (`--stain_vectors_dir`);
- `eligible_stain_geometry_primary`: all-finite ROIs whose `desres` reference
  axes are identifiable (`reference_identifiable` in `stain_vectors_desres.csv`);
- `eligible_cellvit`: a core ROI that is evaluable (`evaluable` true and finite
  DQ, SQ, PQ, Dice, `nr_cell`) in all six CellViT condition tables of
  `--cellvit_eval_dir` (default `output/evaluation_registered`); the script stops
  if the reference nuclei count of an ROI differs between the condition tables or
  is not positive.

`eligible_core` and the severity strata do not depend on these inputs, so they are
the same as in step 3.

### 7. Foundation-model representation tables

```bash
python analysis/foundation_model_recovery.py
```

Reads the ROI keys of `metadata/common_eligible_rois.csv` from every encoder ×
condition file under `<data root>/embeddings` (`--embeddings_dir`; a missing key
is an error) and writes the `fm_*.csv` tables to
`output/analysis/embeddings/` (`--out_dir`; the figure modules and the synthesis
read the default location). Per encoder, d is the cosine distance of a condition
embedding to the ROI's own `desres` embedding, and R = log2(d(Original) /
d(method)); R and the directionality terms are summarised as equal-WSI means
(mean of per-WSI means) with a 2,000-replicate WSI-cluster bootstrap. The null
ratio and the displacement decomposition are estimated differently (see
Outputs).

### 8. Figures 2–5 and Supplementary Figures 1–2

```bash
python analysis/make_figures.py --experiments qualitative_panel \
  colour_fidelity stain_chemistry detection_quality foundation_model
```

`make_figures.py` is the only figure command. `--experiments` takes any of
`qualitative_panel`, `colour_fidelity`, `stain_chemistry`,
`detection_quality`, `foundation_model`, `cross_endpoint`, or `all` (the
default). `--cohorts` (default `all cohort1 cohort2 cohort3`) selects the cohorts
of the per-cohort supplement of `detection_quality` (Supplementary Figure 1); `all`
there means all three cohorts. The axis limits of that supplement are taken from
the cohorts of the run, so a run with a subset replaces those cohorts' panels with
limits that can differ from Supplementary Figure 1. `--split_csv` overrides the
split CSV; use the one the eligibility manifest was built with: with fewer test
cases, `colour_fidelity` and `detection_quality` rewrite their tables and panels
for that subset, `stain_chemistry` stops, and the other experiments do not read
it. Besides the
PDFs, `colour_fidelity`, `stain_chemistry`, `detection_quality` and `qualitative_panel` write their
source tables (see [Outputs](#outputs)); `detection_quality` needs
`eligible_cellvit` in the manifest. Summaries use a 2,000-replicate
WSI-cluster bootstrap: the median of per-WSI medians for ΔE00 and stain
geometry, the equal-WSI mean (with the ROI-weighted mean in the same tables) for
CellViT PQ. The ΔE00 restricted cubic-spline fits use 1,000 replicates.

### 9. Cross-endpoint synthesis and Figure 6

```bash
python analysis/cross_endpoint_synthesis.py
python analysis/make_figures.py --experiments cross_endpoint
```

`cross_endpoint_synthesis.py` reads the summary and per-WSI tables written in
steps 7 and 8 (colour, stain geometry, CellViT, representation) and writes
`output/analysis/cross_endpoint/`. The `cross_endpoint` experiment draws Figure 6
from these tables, so run it after the synthesis. `--experiments all` runs every
experiment, `cross_endpoint` last, which stops if the synthesis tables do not
exist yet.

### 10. Slide age (cohort 1)

```bash
python analysis/slide_age.py
```

This step reads none of the outputs of steps 1–9, only the ROI images, the
split CSV and the staining-year CSV (see [Data layout](#data-layout)). For every
cohort-1 case of the split CSV (`train`, `val` and `test`), it pairs each
`roi_3000_original/` ROI with the same file in `roi_3000_desres/` and measures
the residual shift and the Original's ΔE00 against desres with the functions and
default settings of steps 1 and 2 (the slide-consistency rule is applied over
all ROI pairs of the case). An ROI is kept when it was measured without error,
its reference `tissue_fraction` is at least 0.10 and at most 1% of its pixels
are pure black (max RGB ≤ 10 after a resize to half size) in the Original and
in the reference; each case is
summarised by the median ΔE00 of its kept ROIs. Spearman's ρ relates the staining
year to this median within each tumour type and pooled within tumour types, with
percentile intervals from `--n_boot` (default 2,000) bootstrap resamples of cases
drawn within tumour types and a fixed seed. `--workers` (default 12) sets the
number of worker processes. The script stops without writing when an ROI
folder is missing, or when a cohort-1 case has no staining year, tumour type or
ROI pair, or is left without a usable ROI.
Writes `output/analysis/slide_age/` (`--out_dir`).

## Outputs

`output/` and `figure/` are written by the code, except the Figure 2a crops under
`figure/qualitative_candidates/` (an input, see [Data layout](#data-layout)); both
are git-ignored.

### `output/analysis/registration_residual/`

| File | Writer | Contents |
| --- | --- | --- |
| `residual_shift.csv` | `registration_residual.py` | One row per test Original/desres pair: `case_id`, `x_coord`, `y_coord`, `shift_dy`, `shift_dx`, `shift_px` (the shift to apply; zero unless accepted), `est_dy`, `est_dx` (raw estimate), `ncc_before`, `ncc_after`, `shift_status` (`accepted` / `accepted_slide_consistent` / `rejected` / `error`), `error`. `scipy.ndimage.shift(desres, (shift_dy, shift_dx))` aligns desres with the Original. |

### `output/analysis/delta_e_registered/`

| File | Writer | Contents |
| --- | --- | --- |
| `delta_e_<condition>.csv` | `delta_e_batch.py` | One row per test ROI with both the desres and the condition image. `delta_e_mean`, `delta_e_std`, `delta_e_median`; `L_mean_ref`, `L_mean_pred`, `a_mean_ref`, `a_mean_pred`, `b_mean_ref`, `b_mean_pred`; `tissue_pixel_count`, `tissue_fraction` (unshifted reference OD support), `he_violation_fraction` (share of the OD support with R < G); `mask_pixel_count` (shifted support inside the valid overlap), `n_sampled`, `mask_beta`, `tissue_fraction_registered`; `shift_dy`, `shift_dx`, `shift_status`, `blur_sigma`; `error` (empty when valid). |
| `run.log` | launcher | run log |
| `delta_e_recovery_roi.csv` | `colour_fidelity` | per core ROI × normaliser: `baseline_delta_e`, `method_delta_e`, `recovery_delta_e`, cohort and severity strata |
| `baseline_delta_e_by_slide.csv`, `baseline_delta_e_quantiles.csv` | `colour_fidelity` | Original ΔE00 per WSI and its distribution summary |
| `delta_e_recovery_by_slide.csv`, `delta_e_recovery_overall_summary.csv` | `colour_fidelity` | per-WSI median recovery; per method the median of WSI medians with its 95% WSI-cluster bootstrap interval and the pooled ROI median and mean |
| `delta_e_recovery_by_slide_and_quartile.csv`, `delta_e_recovery_quartile_summary.csv` | `colour_fidelity` | the same within each severity quartile |
| `delta_e_recovery_tail_by_slide.csv`, `delta_e_recovery_tail_sensitivity_summary.csv` | `colour_fidelity` | the same within the upper 25%, 20% and 10% baseline strata |
| `delta_e_recovery_continuous_summary.csv`, `delta_e_after_normalisation_continuous_summary.csv` | `colour_fidelity` | five-knot restricted cubic-spline fits of recovery and of the method's ΔE00 against the baseline ΔE00 |
| `fig2a_panel_labels.csv` | `qualitative_panel` | the ROI-level ΔE00 behind the Figure 2a labels (the panel prints them to one decimal), with the applied shift |

### `output/evaluation_registered/`

| File | Writer | Contents |
| --- | --- | --- |
| `evaluation_<condition>_ROI_level.csv` | `evaluation.py` | one row per manifest ROI: `case_id`, `x_coords`, `y_coords`, `DQ`, `SQ`, `PQ`, `DICE`, `nr_cell` (reference nuclei inside the overlap), `evaluable`, `status`, `error` |
| `run.log` | launcher | run log |
| `cellvit_agreement_roi.csv` | `detection_quality` | per `eligible_cellvit` ROI × condition: PQ, DQ, SQ, status, `no_detection`, `recovery_PQ`, `recovery_DQ`, `recovery_SQ` |
| `cellvit_baseline_pq_by_slide.csv` | `detection_quality` | Original PQ per WSI |
| `cellvit_pq_recovery_by_slide.csv`, `cellvit_pq_recovery_overall_summary.csv` | `detection_quality` | per-WSI PQ recovery; per method the equal-WSI mean and the ROI-weighted mean, each with a 95% WSI-cluster bootstrap interval |
| `cellvit_pq_recovery_by_slide_and_quartile.csv`, `cellvit_pq_recovery_quartile_summary.csv` | `detection_quality` | the same within each severity quartile |
| `cellvit_agreement_decomposition_summary.csv` | `detection_quality` | per metric (DQ, SQ, PQ) and condition: equal-WSI and ROI-weighted means with 95% WSI-cluster bootstrap intervals |
| `cellvit_no_detection_profile.csv` | `detection_quality` | `no_predicted_nuclei` rate per condition, pooled and as the equal-WSI mean (mean of per-WSI rates) with a 95% WSI-cluster bootstrap interval |
| `by_cohort/<table>_<cohort>.csv` | `detection_quality` | per-cohort versions of the baseline, recovery, overall, decomposition and no-detection tables |

### `output/analysis/stain_vectors/`

| File | Writer | Contents |
| --- | --- | --- |
| `stain_vectors_desres.csv` | `stain_vectors.py --mode reference` | per core ROI: reference axes `reference_axis{1,2}_{r,g,b}`, singular values, `reference_identifiable`, `reference_qc_reason`, `status`, plus algorithm and QC-threshold provenance columns |
| `stain_vectors_<condition>.csv` | `stain_vectors.py --mode full` | the reference columns plus `condition_axis{1,2}_{r,g,b}`, `theta_axis1_deg`, `theta_axis2_deg` (acute angle to the matched reference axis, 0–90°), `intra_axis_condition_deg`, `intra_axis_reference_deg`, `delta_intra_axis_deg` (separation difference), `assignment_swapped`, `method_failure`, `method_failure_penalized`, `status`, `error` |
| `stain_vector_qc_summary.json` | `stain_vectors.py` | summary of the last published mode: calibration payload, status counts (reference mode: identifiability counts; full mode: method-failure and axis-swap counts) and SHA-256 checksums of the tables and the script |
| `*.candidate.csv`, `*.candidate.part_<start>_<stop>.csv`, `stain_vector_qc_summary.candidate.json` | `stain_vectors.py` | unpublished candidates and checkpoint parts; parts are removed on `--publish` |
| `stain_geometry_recovery_roi.csv` | `stain_chemistry` | per core ROI × normaliser: Original and method angles, `recovery_H_deg`, `recovery_E_deg`, `recovery_separation_magnitude_deg`, failure flags |
| `stain_geometry_recovery_by_slide.csv`, `stain_geometry_recovery_overall_summary.csv` | `stain_chemistry` | per-WSI medians and their median with a 95% WSI-cluster bootstrap interval, for the `primary` and `all_finite` populations |
| `stain_geometry_recovery_by_slide_and_quartile.csv`, `stain_geometry_recovery_quartile_summary.csv` | `stain_chemistry` | the same within each severity quartile (primary population) |
| `stain_geometry_recovery_cohort_summary.csv` | `stain_chemistry` | the same within each cohort (primary population) |
| `stain_separation_signed_by_slide.csv`, `stain_separation_signed_overall_summary.csv` | `stain_chemistry` | signed separation deviation per condition |

### `output/analysis/embeddings/` (written by `foundation_model_recovery.py`)

| File | Contents |
| --- | --- |
| `fm_recovery_roi.csv` | per encoder × normaliser × ROI: `d_original`, `d_method`, `R_log`, `R_cos` (raw cosine-distance difference) |
| `fm_recovery_by_slide.csv`, `fm_recovery_overall_summary.csv` | per-WSI means of R and, per encoder and method, the equal-WSI mean with its 95% WSI-cluster bootstrap interval |
| `fm_recovery_overall_cosine_sensitivity.csv` | the same summary on the raw cosine-distance difference |
| `fm_recovery_by_slide_and_quartile.csv`, `fm_recovery_quartile_summary.csv` | the same within each severity quartile |
| `fm_recovery_cohort_summary.csv` | the same within each cohort |
| `fm_baseline_distance_by_slide.csv`, `fm_baseline_distance_summary.csv` | the Original's cosine distance to the reference per encoder (per WSI; pooled and equal-WSI summaries), with the different-WSI null distance |
| `fm_null_ratio_by_slide.csv`, `fm_null_ratio_summary.csv` | each condition's distance to the reference divided by the encoder's different-WSI null distance; the summary interval re-estimates the null in each bootstrap replicate |
| `fm_displacement_decomposition.csv` | per encoder and condition, the share of the mean squared displacement from the reference carried by the common offset (the mean displacement), bias-corrected, with a basic bootstrap interval; the point and both bounds are clipped to [0, 1] |
| `fm_directionality.csv` | per encoder × method, relative to the Original → reference gap: travel (distance moved), aim (cosine to the gap), share of the gap closed and the margin over the break-even aim (`required_aim` = travel / 2), each with an interval |

### `output/analysis/cross_endpoint/` (written by `cross_endpoint_synthesis.py`)

| File | Contents |
| --- | --- |
| `cross_endpoint_matrix.csv` | one row per endpoint × method: effect, 95% interval, unit, estimator, population, figure of origin and the method's rank on that endpoint (`rank_within_endpoint`, 1 = largest effect); colour, stain H, stain E, stain separation and CellViT are read from the owning figure's summary table; representation is estimated here as the equal-WSI mean of the encoder-averaged per-WSI value, with `encoder_min` / `encoder_max` and the same estimate over the four pathology encoders (`*_without_resnet50`) |
| `cross_endpoint_within_wsi_concordance.csv` | within each WSI, the rank correlation of the five methods between two endpoints, summarised over WSIs: counts of WSIs with a positive and a negative correlation, exact sign test, median, and mean with a bootstrap interval |
| `cross_endpoint_within_wsi_sensitivity.csv` | the same summary recomputed (`analysis`, `subset`): image-versus-CellViT on WSIs with at least 0, 10 and 100 ROIs; every pair with each method left out; representation-versus-CellViT per encoder and over the four pathology encoders |
| `cross_endpoint_selection_contrasts.csv`, `cross_endpoint_selection_composition.csv` | CellViT outcome of each selection strategy (no normalisation, each fixed method, a per-WSI choice by each image endpoint, also with each method left out of the candidates, and the per-WSI best and worst), as paired differences on a shared WSI resample, and the method each rule picks per WSI |
| `cross_endpoint_concordance.csv`, `cross_endpoint_rank_gap.csv`, `cross_endpoint_robustness.csv` | across-method rank correlation, per-method rank gap, and leave-one-cohort / leave-one-endpoint-out checks |

### `output/analysis/slide_age/` (written by `slide_age.py`)

| File | Contents |
| --- | --- |
| `slide_age_by_slide.csv` | one row per cohort-1 case: `slide_id`, `split`, `tumour_type`, `staining_year`, `n_roi_pairs`, `n_roi_used`, `n_excluded_tissue`, `n_excluded_black` (an ROI that fails both rules is counted under tissue), `n_roi_error`, `n_shift_rejected`, `baseline_delta_e_median` (the median ΔE00 of the kept ROIs) |
| `slide_age_summary.csv` | one row per stratum (`stratum_kind` `all`, `tumour_type` or `set`): the number of cases, the median and range of the staining year, the median and quartiles of `baseline_delta_e_median`, and Spearman's ρ with its 95% bootstrap interval (`spearman_rho`, `rho_ci_low`, `rho_ci_high`, `n_boot_valid`); for `all` the ρ is pooled within tumour types, and it is empty for `other` (several tumour types) and for the `set` rows |

### Figures

Every panel is a separate PDF with vector graphics and text (fonts embedded as
TrueType; the image tiles of Figure 2a are embedded as JPEG) for assembly
elsewhere; all are written on fixed canvases so that the panels of a figure
tile without rescaling. Figures 2–6 and Supplementary Figure 2 are drawn at printed size (170 mm wide); Supplementary Figure 1's panels are drawn at the same scale, 56.7 mm each (about 227 mm assembled).

| Experiment | Directory | PDF | Figure / panel |
| --- | --- | --- | --- |
| `qualitative_panel` | `figure/colour_fidelity/` | `qualitative_examples.pdf` | Figure 2a |
| `colour_fidelity` | `figure/colour_fidelity/` | `baseline_delta_e_distribution.pdf` | Figure 2b |
| | | `delta_e_recovery_overall.pdf` | Figure 2c |
| | | `delta_e_recovery_by_quartile.pdf` | Figure 2d |
| | | `delta_e_after_normalisation_by_baseline.pdf` | Figure 2e |
| `stain_chemistry` | `figure/stain_chemistry/` | `od_stain_geometry_schematic.pdf` | Figure 3a |
| | | `stain_vector_H_recovery_overall.pdf` | Figure 3b |
| | | `stain_vector_E_recovery_overall.pdf` | Figure 3c |
| | | `stain_separation_signed_deviation.pdf` | Figure 3d |
| | | `stain_separation_magnitude_recovery.pdf` | Figure 3e |
| | | `stain_geometry_recovery_by_quartile.pdf` | Figure 3f |
| | | `stain_geometry_recovery_by_cohort.pdf` | Figure 3g |
| `detection_quality` | `figure/detection_quality/` | `baseline_pq_distribution.pdf` | Figure 4a |
| | | `no_detection_profile.pdf` | Figure 4b |
| | | `pq_recovery_overall.pdf` | Figure 4c |
| | | `pq_recovery_by_quartile.pdf` | Figure 4d |
| | | `agreement_decomposition.pdf` | Figure 4e |
| | `figure/detection_quality/by_cohort/` | `{baseline_pq_distribution, no_detection_profile, pq_recovery_overall, agreement_decomposition}_<cohort>.pdf` | Supplementary Figure 1 (rows = cohorts) |
| `foundation_model` | `figure/foundation_model/` | `fm_recovery_overall.pdf` | Figure 5a |
| | | `fm_null_ratio.pdf` | Figure 5b |
| | | `fm_displacement_decomposition.pdf` | Figure 5c |
| | | `fm_recovery_by_quartile.pdf` | Figure 5d |
| | `figure/foundation_model/supp/` | `fm_baseline_distance_by_cohort.pdf` | Supplementary Figure 2a |
| | | `fm_recovery_by_cohort.pdf` | Supplementary Figure 2b |
| `cross_endpoint` | `figure/cross_endpoint/` | `cross_endpoint_fidelity_vs_task.pdf` | Figure 6 |

## Tracked metadata files

`metadata/roi_eligibility_manifest.csv` and `metadata/common_eligible_rois.csv`
are written by `analysis/roi_eligibility.py`; `metadata/roi_qc_exclusions.csv` is
curated by hand and read by it. ROIs are keyed by (`case_id`, `x_coord`,
`y_coord`).

### `roi_eligibility_manifest.csv`

One row per candidate ROI (test cases only), sorted by ROI key.

| Column(s) | Meaning |
| --- | --- |
| `case_id`, `x_coord`, `y_coord`, `cohort` | ROI key and cohort |
| `baseline_delta_e_mean`, `tissue_fraction` | the Original's ΔE00 and the reference tissue fraction, from `delta_e_original.csv` |
| `has_delta_e_<condition>` | a valid ΔE00 row exists for the condition |
| `eligible_core`, `core_exclusion_reason` | core flag; reason `missing_image_output:<conditions>`, `tissue_fraction_below_floor:<floor>` or `qc_exclusion:<reason>` |
| `severity_quartile`, `global_upper_25pct`, `global_upper_20pct`, `global_upper_10pct` | severity strata on `eligible_core` (empty / false outside it) |
| `has_stain_geometry_all_finite_<condition>` | a finite, error-free matched-axis row exists for the condition (full pass only) |
| `has_stain_geometry_reference_row`, `stain_geometry_reference_identifiable`, `stain_geometry_reference_qc_reason` | the `desres` reference row and its identifiability QC (full pass only) |
| `eligible_stain_geometry_all_finite`, `eligible_stain_geometry_primary`, `stain_geometry_exclusion_reason` | stain-geometry populations; reason `not_core_eligible`, `reference_nonidentifiable:<reason>` or `missing_or_invalid_stain_geometry:<conditions>` (full pass only) |
| `has_cellvit_evaluable_<condition>`, `cellvit_nr_cell_<condition>` | the condition's CellViT row is evaluable, and its reference nuclei count (full pass only) |
| `eligible_cellvit`, `cellvit_exclusion_reason` | CellViT population; reason `not_core_eligible` or `absent_or_not_evaluable_in_cellvit:<conditions>` (full pass only) |

### `common_eligible_rois.csv`

The `eligible_core` rows of the manifest with the columns `case_id`, `x_coord`,
`y_coord`, `cohort`, `baseline_delta_e_mean`, `tissue_fraction`,
`severity_quartile`, `global_upper_25pct`, `global_upper_20pct`,
`global_upper_10pct` and, after the full pass, `eligible_stain_geometry_all_finite`,
`stain_geometry_reference_identifiable`, `eligible_stain_geometry_primary` and
`eligible_cellvit`. It is the ROI list of the CellViT
launcher and of `foundation_model_recovery.py`.

### `roi_qc_exclusions.csv`

The curated list of ROIs removed from `eligible_core` for image artefacts that
the automatic rules do not catch (for example tiles that reach into black
out-of-scan padding, whose black pixels pass the OD tissue mask). Columns:
`case_id`, `x_coord`, `y_coord`, `reason` (copied into
`core_exclusion_reason` as `qc_exclusion:<reason>`), and the free-text `note` and
`decided`, which the code does not read. An ROI already excluded by an automatic
rule keeps that rule's reason.
