# FadeBench

[![FadeBench Explorer](https://img.shields.io/badge/FadeBench-Explorer-3B3F8F)](https://cbhindex.github.io/fadebench-explorer/)

FadeBench is a benchmarking framework that tests colour normalisation, and any
other method meant to restore faded H&E slides, against the same sections
destained and restained. This repository holds the code of the study reported in
the paper cited below and a plug-and-play package that runs the FadeBench
evaluation on other paired slides. In the study, each faded archival slide (the
Original) was destained and restained, and the two whole-slide images (WSIs) of
a pair are registered to each other. The 3000 × 3000 px regions of interest
(ROIs) of the Original are normalised with five methods, and the code compares
the Original and each normalised ROI with the destained-restained ROI at four
measures: pixel colour (CIEDE2000, ΔE00), estimated stain-vector geometry,
CellViT nucleus segmentation and foundation-model representation. A
cross-endpoint synthesis relates the colour, stain-vector and representation
measures to the CellViT one, and a separate step relates the colour difference
of cohorts 1 and 3 to the year each slide was stained.

The [FadeBench Explorer](https://cbhindex.github.io/fadebench-explorer/) web
page compares 13 example regions of interest before and after restaining, with
the five normalisations and the CellViT nucleus outlines, and walks through the
results on the four measures.

## Plug-and-play package

[`plug-and-play/`](plug-and-play/README.md) is an installable package that runs
the FadeBench evaluation on other paired faded and restained ROIs and any
normalisation or restoration method, taking the methods' outputs, CellViT files
and embeddings as inputs. In tests on the study's data it reproduced the study's
tables of the four measures and their recovery summaries within the limits its
README states; the figures, the synthesis, the slide-age analysis and some
auxiliary tables are only in the scripts below. Its README gives the
installation (with conda or a virtual environment), a first run on synthetic
data, the input layout and the outputs.

## What is compared

The study's file and directory names use seven condition keys: `desres`, the
destained-restained ROI, which is the paired experimental reference (not a
ground truth; for CellViT and the foundation models, the model's output on it);
`original`, the faded ROI, scored like every method; and the normalisers
`reinhard`, `macenko`, `vahadane`, `pix2pix` and `stainnet`. A recovery is
positive when a method is closer to the reference than the Original;
[docs/pipeline.md](docs/pipeline.md#reference-convention) gives the recovery of
each measure and the cohort of each case-ID prefix.

## Installation

```bash
conda env create -f environment.yml    # creates the "fadebench" environment: Python 3.10, pip install -r requirements.txt
conda activate fadebench
# Trident is not on PyPI; roi_loading.py and analysis/extract_embeddings.py import it.
# Use commit 475e593 (0.0.5): later commits upgrade numpy and break torch-staintools.
git clone https://github.com/mahmoodlab/trident
cd trident && git checkout 475e593c635ce7bea14cebc68ee02e8b15fae190 && pip install -e . && cd ..
```

[docs/pipeline.md](docs/pipeline.md#installation-details) lists the separate
VALIS and CellViT-Plus-Plus environments and the Hugging Face login that
`analysis/extract_embeddings.py` needs.

## Data

The whole-slide images of the study are not publicly available. The study's
scripts read their inputs from a data root, set with
`export FADEBENCH_DATA_ROOT=/path/to/data` (default `data/` in the repository).
[docs/pipeline.md](docs/pipeline.md#data-layout) gives the input layout, the
file formats and the data-production scripts that make the inputs.

## Running the analysis

Run from the repository root, in this order;
[docs/pipeline.md](docs/pipeline.md#analysis-pipeline) gives each step's inputs,
population and stop rule.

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
python analysis/slide_age.py                       # 10. slide age (cohorts 1 and 3)
```

Tables go to `output/` (the eligibility lists of steps 3 and 6 to `metadata/`)
and figure panels, one PDF each, to `figure/`. [docs/pipeline.md](docs/pipeline.md)
describes each step and every file of the study's code;
[docs/outputs.md](docs/outputs.md) lists the output files, their columns and the
figure panel each makes.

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
covers the documentation, the plug-and-play package and the ROI tables in
`metadata/`. The whole-slide images of the study, the trained Pix2Pix and
StainNet models and the target image of the classical methods are not part of
this repository and are not publicly available. Third-party software and
models used by the pipeline keep their own licences, some of which restrict
commercial use (for example Trident, CellViT-Plus-Plus and the UNI2-h and
CONCH v1.5 weights).
