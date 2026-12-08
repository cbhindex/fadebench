"""FadeBench: a benchmarking framework for faded H&E slides.

FadeBench tests colour normalisation, and any other method meant to restore
faded slides, against the same sections destained and restained. For each pair
of regions of interest (ROIs) it compares the faded Original and every method's
output with the restained reference at four measures: pixel colour (CIEDE2000),
the estimated stain vectors, nucleus-segmentation agreement (from CellViT
outputs supplied by the user) and the distance between foundation-model
embeddings (supplied by the user). Recovery is the improvement over the faded
Original, summarised per slide and over slides with slide-level bootstrap
intervals.

Run ``fadebench --help`` for the command-line steps.
"""

__version__ = "0.1.0"
