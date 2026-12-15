# Roadmap

**Research question.** Methods that choose how much to compress each layer assume that per-layer losses add up. When does that assumption break, and does a cheap correction for layer pairs pick better compression settings?

On MNIST so far, losses add up when compression is mild and stop adding up when it is heavy. The phases below test this on bigger models, explain it, and use the explanation.

| Phase | Weeks | Goal | Compute |
| --- | --- | --- | --- |
| **0. Harden** | 1–2 | Rerun everything across 5 seeds. Bit-pack int4 so its file size is measured. Package the code with one config file. Add a Slurm job-array script for Amarel. | RTX 3060, first Amarel job |
| **1. CIFAR-10, ResNet-20** | 3–6 | Conv SVD (k×k conv into r channels, then a 1×1 conv) and conv quantization. Profiling and interaction grids across about 20 layers and 190 pairs. | 3060 for development, Amarel for grids |
| **2. Explain interactions** | 7–10 | Predict pair interaction as δ₁ᵀH₁₂δ₂ from Hessian-vector products, and compare against measurements. Check whether short fine-tuning erases interactions. | 3060 / Amarel |
| **3. Pair-aware selector** | 11–14 | Allocate SVD rank and bit width using per-layer plus pair terms. Compare at equal budget against uniform, the additive loss-based selector, and a HAWQ-style Hessian-trace selector. ResNet-20 and ResNet-56. | Amarel |
| **4. Scale check** | 15–18 | One small pretrained transformer (Pythia-160M or GPT-2 small), measured by perplexity. No pretraining. | Amarel, Colab |
| **5. Write-up** | 19–22 | Paper-style PDF report, polished README, a Colab notebook that reproduces the headline result. | — |

**Out of scope:** new compression methods (pruning, distillation), models above about 200M parameters, and training large models from scratch.

**Decision points**
- After Phase 1: if ResNet-20 pairs barely interact, the story becomes "the losses add up, and here is where that stops", and Phase 3 gets smaller.
- After Phase 2: if the second-order prediction misses the measurements, Phase 3 uses measured pair terms instead.

**Before Phase 2:** search the literature for prior work on cross-layer interaction in rank and bit allocation.

## Phase 0 checklist

- [x] 5-seed rerun of the existing experiments (validation and calibration only)
- [x] Bit-packing for int4 and int2
- [ ] Slurm job-array script for Amarel (needs `sinfo` output)
- [x] Package and single config file: folded into Phase 1, generalizing only what CIFAR needs

## Phase 1 checklist

- [x] ResNet-20 baseline on CIFAR-10 (92.22% validation, seed 0)
- [x] SVD and quantization for conv layers (first sweep: SVD much harsher than on the MLP)
- [x] Batch-norm recalibration on the calibration set (augmented; 75% rank SVD: 69.3% -> 89.7%)
- [x] Per-layer profiles (calibration and validation agree, rank correlation 0.94) and a first additivity check (compounding about 1.8x at 25-37.5% of rank)
- [x] Pairwise interaction grid (153 conv pairs x 9 rank combinations; strong pairs sit in the last stage; in loss, singles + pairs explain the compounding at 37.5-50% of rank)
- [x] Multi-seed check (5 seeds: compounding in all; singles + pairs give 79-105% of the loss increase at 37.5-50% of rank; pair pattern correlates r = 0.80 across seeds)
