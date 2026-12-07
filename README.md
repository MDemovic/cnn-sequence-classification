# Dilated CNN for Pulse Sequence Classification

Academic project by Martin Demovič for Machine Learning 2 — Homework Variant A.

## Overview

This project distinguishes regular and irregular gaps between pulses in noisy binary sequences using a compact one-dimensional convolutional neural network (CNN). Regular signals may include jitter and missing or extra pulses; the harder evaluation also includes variable-length sequences and intermittent irregularities.

## My contribution

I redesigned the provided two-layer baseline to use four convolutional layers with stride 1, increasing kernel sizes and dilations. This expands the receptive field without aggressive downsampling. I experimented with convolution settings, padding, channel counts, training duration and batch size. The final architecture uses ReLU activations, adaptive average pooling and a linear binary classifier. Training defaults were changed from 5 to 75 epochs and from batch size 32 to 64. I used ChatGPT primarily for debugging and padding calculations, as described in the original report.

| Layer | Channels (in → out) | Kernel | Dilation | Padding |
| --- | --- | ---: | ---: | ---: |
| Conv1d | 1 → 8 | 5 | 1 | 2 |
| Conv1d | 8 → 16 | 7 | 4 | 12 |
| Conv1d | 16 → 32 | 9 | 8 | 32 |
| Conv1d | 32 → 32 | 11 | 16 | 64 |

The final layer's padding is preserved exactly as submitted; it reduces the temporal length by 32 positions rather than preserving it. The adaptive pooling step permits variable-length inputs of sufficient length.

## Reported results

| Evaluation set | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| Easy | 99.63% | 0.9999 |
| Hard | 94.93% | 0.9488 |

Trainable parameters: **16,929**. These metrics are from the original coursework report, not a fresh evaluation. The supplied checkpoint has been checked against the model architecture, and inference was smoke-tested with input lengths 256, 1000 and 1500.

## Files

- `model.py` — submitted model architecture
- `train.py` — submitted training script, adapted from the course starter
- `model.pth` — submitted trained weights
- `report.pdf` — original coursework report
- `requirements.txt` — Python dependencies (unversioned)
- `fetch_course_files.py` — helper to retrieve course-provided scripts and optional datasets

## Getting started

Use a Python environment with PyTorch installed (Python 3.10+ recommended). From the repository directory:

```bash
python -m pip install -r requirements.txt
python fetch_course_files.py --data all
```

The helper downloads `generator.py`, `evaluate.py`, `eval_easy.json` and `eval_hard.json.gz`, then decompresses the hard test dataset. It leaves existing files untouched. Use `--data none` (the default) to fetch only the scripts, or `--data easy` / `--data hard` for one dataset.

Evaluate the supplied checkpoint before retraining:

```bash
python evaluate.py --data eval_easy.json
python evaluate.py --data eval_hard.json
```

To train from scratch:

```bash
python train.py
```

Training overwrites `model.pth`; back it up first if you want to retain the submitted checkpoint. GPU acceleration is used if CUDA is available. Random seeds are not fixed in the submitted implementation, so retraining may give different results.

## Attribution and publication

Original task, starter code, generator, evaluation script and evaluation datasets: [usamec/ml2 — hw1a](https://github.com/usamec/ml2/tree/master/hw1a). The submitted `model.py` and `train.py` are modifications of that starter code, not wholly independent implementations.

The upstream repository did not declare a license when checked. Original support files and datasets are not bundled and are excluded from Git by default; the helper retrieves them locally from the course repository. Confirm course policy and permission to publish the modified starter code and report before making this repository public. No license is asserted for the course materials.
