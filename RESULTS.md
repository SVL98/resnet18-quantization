# Experimental Results

This document summarizes the recorded FP32, PTQ and QAT experiments
on Tiny ImageNet-200.

All values are taken from the experiment CSV and JSON files.
They are historical recorded results and have not been independently
reproduced during repository integration.

## 1. FP32 Baseline

| Architecture | Training epochs | Top-1 (%) | Top-5 (%) | Model storage (MiB) |
|---|---:|---:|---:|---:|
| Original ResNet-18 | 100 | 46.89 | 70.56 | 43.03 |
| Original ResNet-18 | 150 | 47.61 | 70.99 | 43.06 |
| Small-Stem ResNet-18 | 150 | 63.31 | 83.16 | 43.03 |

Source: `ptq/results/comparisons/master_results.csv`.

## 2. Post-Training Quantization

### 2.1 Standard INT8 PTQ

| Precision | Top-1 (%) | Top-5 (%) | Top-1 degradation (pp) | Model storage (MiB) |
|---|---:|---:|---:|---:|
| FP32 | 63.31 | 83.16 | 0.00 | 43.03 |
| W8A8 PTQ | 62.88 | 82.98 | 0.43* | 10.88 |

The master comparison file records a Top-1 degradation of 0.43
percentage points relative to its FP32 baseline. The individual INT8
PTQ result file reports a different FP32 evaluation of 63.29% Top-1
and 83.17% Top-5, with quantized accuracy of 62.88% and 82.98%.

*The master comparison reports 63.31% versus 62.88%, a difference
of 0.43 percentage points. The individual result reports 0.41 pp.

### 2.2 Low-bit PTQ

The individual PTQ experiments report the following results:

| Experiment variant | Precision | Top-1 (%) | Top-5 (%) | Top-1 degradation (pp) |
|---|---:|---:|---:|---:|
| Individual PTQ | INT4 | 28.36 | 51.03 | 34.93 |
| W4A4 PTQ | INT4 | 32.48 | 55.53 | 30.81 |
| W4A4 PTQ v2 | INT4 | 32.51 | 55.53 | 30.78 |
| Individual PTQ | INT3 | 1.72 | 5.90 | 61.57 |
| Individual PTQ | INT2 | 0.54 | 2.49 | 62.75 |

The INT4 variants are reported separately because they have different
recorded outcomes and should not be treated as one experiment.

Sources:
- `ptq/results/individual/int2/int2_ptq_results.csv`
- `ptq/results/individual/int3/int3_ptq_results.csv`
- `ptq/results/individual/int4/int4_ptq_results.csv`
- `ptq/results/individual/int4/w4a4_ptq_results.csv`
- `ptq/results/individual/int4/w4a4_ptq_v2_results.csv`

## 3. Quantization-Aware Training

| Precision | FP32 Top-1 (%) | QAT Top-1 (%) | QAT Top-5 (%) | Top-1 degradation (pp) |
|---|---:|---:|---:|---:|
| INT8 | 63.30 | 62.99 | 83.21 | 0.31 |
| INT4 | 63.31 | 56.58 | 78.42 | 6.73 |
| INT3 | 63.31 | 27.03 | 49.03 | 36.28 |
| INT2 | 63.31 | 0.50 | 2.50 | 62.81 |

Sources: `qat/results/qat/`.

### QAT execution details

The INT2, INT3 and INT4 experiment configurations explicitly specify
FP32 operators with low-bit fake quantization. They do not demonstrate
native INT2, INT3 or INT4 operator execution.

The INT2-INT4 result files also report:
- `repeated_evaluation_consistent: false`
- `best_checkpoint_reproduced: false`

These are validation limitations and should be considered when
interpreting the results.

## 4. PTQ and QAT comparison

| Precision | PTQ Top-1 (%) | QAT Top-1 (%) |
|---|---:|---:|
| INT8 | 62.88 | 62.99 |
| INT4 | 28.36* | 56.58 |
| INT3 | 1.72 | 27.03 |
| INT2 | 0.54 | 0.50 |

*The separate W4A4 PTQ variants report 32.48% and 32.51% Top-1.

These are recorded experiment outcomes, not a controlled comparison
with independently verified identical evaluation conditions. In
particular, the FP32 reference metrics differ slightly between
some PTQ and QAT result files.

## 5. Interpretation and limitations

- INT8 provides the strongest recorded accuracy retention in both
  PTQ and QAT experiments.
- INT4 QAT records higher accuracy than the individual INT4 PTQ result.
- INT3 shows substantial accuracy degradation in PTQ and QAT.
- INT2 has very low recorded accuracy in both approaches.
- INT2-INT4 QAT results use fake quantization with FP32 operators.
- Model storage figures are reported only where available and should
  not be interpreted as target-device RAM consumption.
- Recorded evaluation times are not sufficient by themselves to
  establish hardware speedup or energy efficiency.
- No target-device latency, energy or power measurements are claimed
  by these result files.
- The INT2-INT4 QAT evaluation-consistency flags require further
  investigation before claiming reproducibility.
