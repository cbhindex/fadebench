# FadeBench

[![FadeBench Explorer](https://img.shields.io/badge/FadeBench-Explorer-3B3F8F)](https://cbhindex.github.io/fadebench-explorer/)

FadeBench is a dataset of paired whole-slide images (WSIs) of faded H&E slides,
and this repository holds the code of the stain-normalisation benchmark run on
it. Each faded archival slide (the Original) was destained and restained, and
the two slides of a pair are registered to each other. The 3000 × 3000 px
regions of interest (ROIs) of the Original are normalised with five methods, and
the code compares the Original and each normalised ROI with the
destained-restained ROI at four levels: pixel colour (CIEDE2000, ΔE00),
estimated stain-vector geometry, CellViT nucleus segmentation and
foundation-model representation. A cross-endpoint synthesis relates the
image-level comparisons to the CellViT one, and a separate step relates the
cohort-1 colour difference to the year each slide was stained.

The [FadeBench Explorer](https://cbhindex.github.io/fadebench-explorer/) web
page compares regions of interest before and after restaining, with the five
normalisations and the CellViT nucleus outlines, and walks through the results
at the four levels.

## What is compared

File and directory names use seven condition keys: `desres`, the
destained-restained ROI, which is the paired experimental reference (not a
ground truth; for CellViT and the foundation models, the model's output on it);
`original`, the faded ROI, scored like every method; and the normalisers
`reinhard`, `macenko`, `vahadane`, `pix2pix` and `stainnet`. A recovery is
positive when a method is closer to the reference than the Original:

- colour: ΔE00(Original) − ΔE00(method);
- stain geometry: θ(Original) − θ(method) for each matched axis, and
  |Δseparation(Original)| − |Δseparation(method)|;
- CellViT: PQ(method) − PQ(Original) (likewise DQ and SQ);
- representation: log2(d(Original) / d(method)), d the cosine distance to the
  ROI's own `desres` embedding.

Case IDs `SDR_<n>`, `A_<n>` and `case<n>` are cohorts 1, 2 and 3.

## Installation

```bash
conda env create -f environment.yml    # creates the "fadebench" environment: Python 3.10, pip install -r requirements.txt
conda activate fadebench
# Trident is not on PyPI; roi_loading.py and analysis/extract_embeddings.py import it.
# Use commit 475e593 (0.0.5): later commits upgrade numpy and break torch-staintools.
git clone https://github.com/mahmoodlab/trident
cd trident && git checkout 475e593c635ce7bea14cebc68ee02e8b15fae190 && pip install -e . && cd ..
```

`requirements.txt` pins the versions for a CUDA 12 system. `registration.py`
needs a VALIS environment of its own, CellViT-Plus-Plus runs in its own
installation, and Pix2Pix and StainNet are trained outside this repository.
`analysis/extract_embeddings.py` loads gated Hugging Face models: run
`huggingface-cli login` first.

## Data

Set `export FADEBENCH_DATA_ROOT=/path/to/data` (default `data/` in the
repository). The analysis reads:

```text
$FADEBENCH_DATA_ROOT/
├── roi/roi_3000_<condition>/        {case_id}_{x}_{y}.tif, 3000 × 3000 px RGB
├── cellvit_outputs/<condition>/     {case_id}_{x}_{y}_cells.json
└── embeddings/<encoder>/            embeddings_<condition>.h5
```

and, in the repository (all git-ignored), the split CSV
`train_val_test_split/train_val_test_split.csv` (`case_ID`, `split`), for step 8
the Figure 2a crops under `figure/qualitative_candidates/` and, for step 10,
`metadata/slide_staining_year.csv`. The data-root files are made from the WSI
pairs by the data-production scripts (CellViT-Plus-Plus and Pix2Pix run outside
this repository); [docs/pipeline.md](docs/pipeline.md) gives their order,
commands and the file formats.

## Running the analysis

Run from the repository root, in this order. Steps 2–9 read the outputs of the
steps before them; step 10 reads only the ROI images and the two CSVs. A step
that finds none of its inputs, or cannot read any of them, stops with an error
and does not write an empty table. Steps 1–9 use the test cases of the split
CSV; step 10 uses every cohort-1 case.

```bash
python analysis/registration_residual.py           # 1. residual shift per ROI
bash   analysis/run_delta_e_registered.sh          # 2. colour difference (ΔE00)
python analysis/roi_eligibility.py --bootstrap     # 3. core ROI list
bash   analysis/run_evaluation_registered.sh       # 4. CellViT agreement
python analysis/stain_vectors.py --mode calibrate  # 5. stain geometry, three passes
python analysis/stain_vectors.py --mode reference --publish --batch_size 128 --workers 8
python analysis/stain_vectors.py --mode full --resume --publish --batch_size 128 --workers 8
python analysis/roi_eligibility.py                 # 6. full eligibility manifest
python analysis/foundation_model_recovery.py       # 7. representation
python analysis/make_figures.py --experiments qualitative_panel colour_fidelity \
  stain_chemistry detection_quality foundation_model   # 8. Figures 2–5, Supp. Figs 1–2
python analysis/cross_endpoint_synthesis.py        # 9. synthesis,
python analysis/make_figures.py --experiments cross_endpoint   # and Figure 6
python analysis/slide_age.py                       # 10. slide age (cohort 1)
```

Tables go to `output/` (the eligibility lists of steps 3 and 6 to `metadata/`)
and figure panels, one PDF each, to `figure/`. [docs/pipeline.md](docs/pipeline.md)
describes each step, and `python <script> --help` lists its options;
[docs/outputs.md](docs/outputs.md) lists the output files, their columns and the
figure panel each makes.

## Repository layout

```text
.             data-production scripts and evaluation.py (CellViT agreement)
├── utils/    data-production helpers and the tiling and CellViT-input scripts
├── analysis/ analysis steps 1–10, launchers, SSIM and embedding scripts
│   └── figures/  figure modules run by make_figures.py
├── metadata/ ROI eligibility lists and the curated QC exclusions
└── docs/     pipeline.md and outputs.md
```

## Citation

If you use this code or FadeBench, please cite:

```bibtex
@article{chai2026limits,
  title={Limits of colour normalisation for naturally faded archival slides revealed by restaining the same sections},
  author={Chai, Binghao and Mistry, Talisa and Oukrif, Dahmane and Baruch, Daniella and Oumlil, Fatine and Chen, Jianan and Flanagan, Adrienne M. and Rodriguez-Justo, Manuel and Glastonbury, Craig A. and Levine, Adam P.},
  journal={bioRxiv},
  pages={2026--12},
  year={2026},
  publisher={Cold Spring Harbor Laboratory}
}
```

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)), which also
covers the documentation and the ROI tables in `metadata/`. The FadeBench
whole-slide images are not part of this repository. Third-party software and
models used by the pipeline keep their own licences, some of which restrict
commercial use (for example Trident, CellViT-Plus-Plus and the UNI2-h and
CONCH v1.5 weights).
