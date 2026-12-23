# Liquid Neural Networks for Biosignal Analysis

[![Run tests](https://github.com/bqy12346/bachelor_thesis_codes/actions/workflows/python-tests.yml/badge.svg)](https://github.com/bqy12346/bachelor_thesis_codes/actions/workflows/python-tests.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

Code for my bachelor thesis at ETH Zürich (Spring Semester 2026).

The project tests whether **liquid neural networks (LNNs)**, a family of continuous-time recurrent networks, are a useful alternative to CNNs and LSTMs for multi-label classification of 12-lead ECGs. Two LNNs with sparse Neural Circuit Policy (NCP) wiring, **CfC-NCP** and **LTC-NCP**, are compared with seven baselines on the public [PTB-XL](https://physionet.org/content/ptb-xl/) dataset.

![CfC-NCP architecture](cfc_ncp_architecture.png)

*The diagram shows a 64-motor-neuron configuration; the reported model uses 128.*

## Results

PTB-XL test set (fold 10). Recall is macro-averaged at a fixed threshold of 0.5. Best value per column in bold.

| Model | Super AUC | Super Recall | Sub AUC | Sub Recall | Rhythm AUC | Rhythm Recall |
|---|---:|---:|---:|---:|---:|---:|
| XResNet1d101 | 0.908 | 0.696 | 0.866 | 0.342 | 0.939 | 0.416 |
| Inception1d | 0.910 | 0.699 | 0.904 | 0.333 | 0.956 | 0.439 |
| ResNet-Wang | 0.907 | 0.695 | 0.906 | 0.331 | 0.916 | 0.377 |
| LSTM | **0.914** | 0.648 | **0.918** | 0.345 | 0.955 | 0.455 |
| GRU | 0.903 | 0.642 | 0.905 | 0.341 | 0.948 | 0.412 |
| CT-RNN | 0.608 | 0.095 | 0.612 | 0.015 | 0.621 | 0.083 |
| Wavelet + NN | 0.870 | 0.564 | 0.862 | 0.205 | 0.862 | 0.311 |
| LTC-NCP | 0.905 | 0.668 | 0.868 | 0.255 | 0.927 | 0.275 |
| **CfC-NCP** | 0.899 | **0.791** | 0.893 | **0.604** | **0.970** | **0.703** |

- CfC-NCP has the highest recall on all three tasks. Its AUC is the best on rhythm but below the LSTM on the two diagnostic tasks.
- CfC-NCP has 356,390 parameters, compared with 808,197 for the LSTM.
- On the superdiagnostic task, CfC-NCP trained in about 19 minutes and LTC-NCP in about 23 hours.

### How to read these numbers

- **Loss functions differ.** CfC-NCP is trained with a class-weighted loss; the CNN and RNN baselines and LTC-NCP are not. Class weighting raises recall at a fixed threshold, so the recall gap cannot be attributed to the architecture alone.
- **Checkpoint selection differs.** The LNNs use the best validation checkpoint, while the CNN and RNN baselines use the final epoch.
- **Single runs.** The table reports one training run per model, without confidence intervals.
- **The code has changed since.** The table was produced before the September 2026 changes to dropout and checkpoint selection, so retraining with the current code will not reproduce it exactly. See [CHANGELOG.md](CHANGELOG.md).
- **Cross-dataset results are under review.** The original evaluation read raw CPSC2018 values without converting them to millivolts. `transfer_eval.py` now converts them, but the scores are not listed here until the evaluation has been rerun.

## Repository structure

```text
code/
├── experiments/   # One run script per task, transfer evaluation, plots
├── models/        # CfC-NCP, LTC-NCP, ablation variants and baselines
├── configs/       # Baseline configurations
├── utils/         # Data loading, preprocessing and metrics
└── output/        # Stored results, ablations and early experiments (legacy/)
tests/             # Unit tests
ecg_env.yml        # Conda environment
get_datasets.sh    # Dataset download script
```

The model reported as CfC-NCP is [`cfc_ncp_full_model.py`](code/models/cfc_ncp_full_model.py), not `cfc_ncp_model.py`.

## Getting started

The repository is large because it includes stored outputs; a shallow clone is faster.

```bash
git clone --depth 1 https://github.com/bqy12346/bachelor_thesis_codes.git
cd bachelor_thesis_codes
conda env create -f ecg_env.yml
conda activate ecg_env
```

1. Download [PTB-XL](https://physionet.org/content/ptb-xl/) into `data/ptbxl/`. `get_datasets.sh` contains the original download commands for version 1.0.1.
2. In the run script you want to use, set `DATAFOLDER` to your `data/ptbxl/` path. Keep the trailing slash.
3. Start the experiment **from the `code/` directory**, because the output path is relative:

```bash
cd code
python experiments/run_superdiagnostic.py
```

`run_subdiagnostic.py` and `run_rhythm.py` work the same way. The `models` list in each script controls what is trained. LTC-NCP is enabled in `run_superdiagnostic.py` and is very slow; comment it out for a quicker run.

## Acknowledgments and license

This project builds on [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking), which provides the benchmark framework and most baseline models. Many thanks to its authors.

Released under the [GPL-3.0 License](LICENSE), like the original project.

## Author

Boxuan Yu
