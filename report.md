# Self-Pruning Neural Network — Results Report

## 1. Why L1 on sigmoid gates drives sparsity
The sparsity loss is Σ σ(gᵢⱼ/τ). Minimising it pushes gate_scores toward −∞,
sigmoid maps that to 0, zeroing the weight. L1 maintains constant gradient ±1
all the way to zero (unlike L2 which fades near 0). Temperature annealing
prevents early gate collapse — gates stay soft during exploration, sharpen later.

## 2. Results
| λ | Test Accuracy (%) | Sparsity (%) |
|:--:|:-----------------:|:------------:|
| 0.00001 | 59.14 | 82.49 |
| 0.00010 | 52.80 | 96.33 | ← sweet spot
| 0.00050 | 50.40 | 82.69 |

## 3. Per-Layer Analysis (λ = 0.0001)
| Layer | Shape | Params | Sparsity | Gate Entropy | Final τ |
|:-----:|:-----:|-------:|:--------:|:------------:|:-------:|
| 1 | 1024×3072 | 3,145,728 | 99.9% | 0.0050 | 0.009 |
| 2 | 512×1024 | 524,288 | 99.4% | 0.0030 | 0.003 |
| 3 | 256×512 | 131,072 | 0.0% | 0.5023 | 0.052 |
| 4 | 10×256 | 2,560 | 0.0% | 0.6929 | 0.885 |

## 4. Unique Features
| Feature | Standard | This Submission |
|---------|----------|-----------------|
| Gate sharpness | Fixed sigmoid | Temperature-annealed sigmoid |
| λ per layer | Uniform | Scaled by parameter count |
| Diagnostics | Sparsity % only | + Gate entropy per layer |
| Gradient bug | Common (.detach()) | gates() vs gate_values() explicit |