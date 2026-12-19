# flood-super-resolution

PyTorch super-resolution pipeline for urban flood depth maps, built on the paper
**Comparative Evaluation of Deep Learning-Based Super-Resolution Models for Urban Flood Mapping**
(Choi et al., 2025, J. Flood Risk Management 18:e70144) and its original repository
[cyber-hydrology/Deep-Learning-Based-Super-Resolution-Model-for-Urban-Flood-Mapping](https://github.com/cyber-hydrology/Deep-Learning-Based-Super-Resolution-Model-for-Urban-Flood-Mapping)
([![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.16869741.svg)](https://doi.org/10.5281/zenodo.16869741)).

* `flood-sr/`: pipeline (ResUNet, EDSR, RCAN; PNG and D-Flow FM NetCDF input/output). See `flood-sr/README.md`.
* `Input/`: the paper's Portland PNG dataset, used to reproduce the paper.

The original TensorFlow notebooks were removed; they remain in the upstream repository and in this repository's git history.
