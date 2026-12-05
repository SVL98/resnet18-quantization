# ResNet-18 Quantization on Tiny ImageNet

A research implementation exploring model quantization for a Small-Stem
ResNet-18 on Tiny ImageNet-200. The project is organized as a
three-stage workflow: FP32 baseline training, post-training quantization
(PTQ), and quantization-aware training (QAT).

> **Research note:** Reported metrics in this repository are historical
> experiment outputs. They have not been independently reproduced as
> part of repository cleanup. In particular, the INT2--INT4 experiments
> use fake quantization with FP32 operators; they should not be
> described as native low-bit execution.

## Project overview

The objective is to study the accuracy and model-size implications of
quantizing a ResNet-18 model trained on Tiny ImageNet-200.

The workflow has three stages:

1.  **FP32 baseline:** Train a Small-Stem ResNet-18 and retain its
    checkpoint as the reference model.
2.  **Post-training quantization (PTQ):** Apply quantization after FP32
    training. See the PTQ module documentation and scripts for the exact
    implementation and supported configurations.
3.  **Quantization-aware training (QAT):** Train or fine-tune with
    simulated quantization effects. The available QAT experiments cover
    INT2, INT3, INT4 and INT8.

## Model architecture

The model is a Small-Stem ResNet-18 designed for 64 × 64 input images.

-   Initial convolution: 3 × 3, stride 1, 3 input channels and 64 output
    channels.
-   No initial max-pooling layer.
-   Four residual stages with channel widths 64, 128, 256 and 512.
-   Two basic residual blocks per stage.
-   Adaptive average pooling followed by a fully connected classifier.
-   The classifier outputs 200 classes.

The implementation is maintained in `qat/models/small_stem_resnet18.py` in
the QAT module. The model retains the parameter names used by the
experiment checkpoints.

## Dataset

Experiments use **Tiny ImageNet-200**:

-   200 classes.
-   64 × 64 RGB images.
-   100,000 training images.
-   10,000 validation images.

The dataset is not included in this repository. Obtain it separately and
configure the dataset path expected by the relevant training or
evaluation script. Do not commit the dataset to GitHub.

## Workflow

### 1. FP32 baseline

The FP32 model is the reference point for the quantization experiments.
The recorded QAT result files report baseline Top-1 accuracy of
approximately 63.3% and Top-5 accuracy of 83.16%.

Baseline training scripts, checkpoints and configuration should be kept
in the `baseline/` module when the integrated repository is assembled.

### 2. Post-training quantization (PTQ)

PTQ applies quantization to a model after its FP32 training stage. The
PTQ implementation belongs in the `ptq/` module.

Refer to that module's own README or script documentation for the exact
quantization scheme, calibration procedure, supported bit widths,
execution backend and commands. These details are intentionally not
inferred here.

### 3. Quantization-aware training (QAT)

The QAT implementation currently includes:

  ----------------------------------------------------------------------------------------------
  Precision               Script                   Configuration
  ----------------------- ------------------------ ---------------------------------------------
  INT8                    `quantize_int8_qat.py`   `experiments/qat/int8/qat_config.json`

  INT4                    `quantize_int4_qat.py`   `experiments/qat/int4/int4_qat_config.json`

  INT3                    `quantize_int4_qat.py`   `experiments/qat/int3/int3_qat_config.json`

  INT2                    `quantize_int4_qat.py`   `experiments/qat/int2/int2_qat_config.json`
  ----------------------------------------------------------------------------------------------

The INT2, INT3 and INT4 experiments share one script; the selected bit
width is supplied through its command-line interface.

The recorded INT2--INT4 configurations specify:

-   Per-channel symmetric weight quantization.
-   Per-tensor affine activation quantization.
-   20 training epochs.
-   Batch size 128.
-   Initial learning rate 0.001.
-   Momentum 0.9 and weight decay 0.0005.
-   Cosine annealing learning-rate scheduling.
-   Observer freezing at epoch 15.
-   Random seed 42.

The INT8 configuration records the same training schedule and identifies
symmetric per-channel weight quantization and per-tensor affine
activation quantization.

**Execution distinction:** The INT2--INT4 result metadata explicitly
states `FP32 operators with low-bit fake quantization` and
`native_low_bit_execution: false`. These experiments simulate low-bit
quantization effects during training; they do not demonstrate native
INT2, INT3 or INT4 arithmetic execution.

## Recorded QAT results

The following values are taken from the experiment result JSON/CSV files
in `results/qat/`. They are recorded results, not independently
reproduced measurements.

  Experiment     FP32 Top-1   QAT Top-1   QAT Top-5         Top-1 degradation
  ------------ ------------ ----------- ----------- -------------------------
  INT2               63.31%       0.50%       2.50%   62.81 percentage points
  INT3               63.31%      27.03%      49.03%   36.28 percentage points
  INT4               63.31%      56.58%      78.42%    6.73 percentage points
  INT8               63.30%      62.99%      83.21%    0.31 percentage points

The INT8 result file also records an INT8 state-dict size of
approximately 10.88 MB and a full-model size of approximately 10.88 MB.
These are the sizes recorded by that experiment; they should not be
interpreted as proof of a particular target-device runtime or memory
footprint.

### Result interpretation and limitations

-   INT8 has the smallest recorded Top-1 accuracy degradation among
    these QAT experiments.
-   INT4 retains substantially more accuracy than INT2 and INT3 in the
    recorded results.
-   INT2 and INT3 show large accuracy degradation and are not successful
    accuracy-preserving configurations in these runs.
-   The INT2--INT4 result files mark `repeated_evaluation_consistent` as
    `false` and `best_checkpoint_reproduced` as `false`. These are
    important validation limitations.
-   The INT2--INT4 results reference a common FP32 checkpoint hash. The
    INT8 result file does not provide that hash, so its checkpoint
    provenance should be checked separately before making direct
    cross-experiment claims.
-   No native low-bit execution, target-device latency, energy
    consumption or hardware memory measurements are claimed by the
    INT2--INT4 fake-quantization results.

## Repository organization

The intended integrated layout is:

``` text
resnet18-quantization/
├── README.md
├── .gitignore
├── requirements.txt
├── baseline/
│   ├── models/
│   ├── configs/
│   ├── scripts/
│   └── results/
├── ptq/
│   ├── configs/
│   ├── scripts/
│   └── results/
└── qat/
    ├── models/
    │   └── small_stem_resnet18.py
    ├── experiments/
    ├── logs/
    ├── results/
    ├── quantize_int8_qat.py
    ├── quantize_int4_qat.py
    └── recover_int8_model.py
```

This is the target organization for combining the existing baseline, PTQ
and QAT work. Keep the original experiment files and result artifacts
unchanged when moving them into this layout.

## Installation and execution

The exact installation commands and execution arguments depend on the
scripts and environment in each module. Consult the module-level
documentation and each script's `--help` output before running an
experiment.

Do not assume that a checkpoint, dataset or output path in one module is
valid in another. Configure paths explicitly and record the software
versions, hardware, random seed and configuration used for each run.

## Reproducibility and research practice

For transparent reporting:

-   Preserve the original configurations, logs and result files.
-   Keep datasets and large checkpoint files outside Git history;
    document how to obtain or provide them.
-   Record checkpoint hashes when comparing experiments.
-   Distinguish fake quantization from actual low-bit integer execution.
-   Report accuracy, model storage, runtime latency, energy and memory
    separately; do not infer hardware efficiency from bit width alone.
-   Re-run evaluation and verify checkpoint selection before describing
    results as reproduced.

## Current scope

This repository documents FP32 baseline training, PTQ and QAT
experiments on Tiny ImageNet-200. Repository cleanup and documentation
do not alter the original training methodology, hyperparameters or
recorded results.


## Citation

If you use this implementation in your research or academic work, please cite this repository and acknowledge the original publications relevant to the ResNet architecture, quantization methods, and Tiny ImageNet dataset.

Repository: https://github.com/SVL98/resnet18-quantization

The relevant references should be cited according to the specific methods and datasets used in your work..

## Detailed experimental results

See [RESULTS.md](RESULTS.md) for the recorded FP32, PTQ and QAT
accuracy comparisons, model storage measurements and experimental
limitations.
