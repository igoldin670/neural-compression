<p align="center">
  <img src="assets/hero.svg" alt="A weight matrix W approximated by the product of two thin matrices U and V, the idea behind low-rank SVD compression." width="100%">
</p>

# Neural Compression

**When I compress several layers of a network at once, is the accuracy loss bigger than the individual losses added together?** This project builds a small tool that picks how much to shrink each layer of a trained network and compares it fairly against shrinking every layer by the same amount.

> Work in progress. Every number below comes from code in this repo that ran on an RTX 3060 Laptop GPU.

**First result:** compressing layers 1 and 2 to rank 32 keeps **97.67% test accuracy** (original: **98.13%**) with **80% fewer parameters** and a file 5× smaller. It is faster on the GPU, but **slower on the CPU** at batch size 1.

**Interaction result:** when each layer alone costs under half a point, compressing both costs about what the two losses add up to (within ±0.3 points). Clear interactions show up only when one layer is compressed hard, and they go **both ways**: worse than additive when layer 2 is at rank 8, better than additive when layer 1 is at rank 8. Across 5 training seeds, the worse-than-additive cell (layer 1 at 16, layer 2 at 8) was positive every time (+1.0 to +7.3 points). The better-than-additive one appeared in only 3 of 5 seeds. [Across seeds](#across-5-training-seeds)

**Per-layer selection result:** choosing a rank for each layer **did not beat** uniform compression on accuracy at the same parameter budget. At the two largest budgets it found models **11% and 16% smaller** with the same validation accuracy, within ±0.2 points. A second selector that profiles layers by **loss** instead of accuracy picked **the same ranks as uniform** at 5 of 6 budgets. For this network, uniform rank is already close to the best this method can find. Across 5 seeds, the selector was never clearly better than uniform, and was clearly worse twice, both times at the r=16 budget.

**Quantization result:** 4-bit weights keep **98.08% test accuracy** (original: 98.13%). Across 5 seeds, int4 costs 0.05 validation points on average. With bit-packing, int4 is a **138.6 KB** file, 7.6× smaller than the original. SVD rank 32 plus 8-bit weights gives a **59.6 KB** file, 18× smaller than the original, with 97.30% validation accuracy. Neither version runs faster, because my layer converts the weights back to float on every call.

## Roadmap

- [x] Environment check
- [x] Train a small MLP on MNIST (train / calibration / validation split, fixed seeds)
- [x] SVD rank truncation and layer replacement for linear layers
- [x] Compare ranks: accuracy, parameters, file size, inference speed
- [x] Interaction test: are two layers' losses additive?
- [x] Automatic per-layer rank selection vs uniform, at equal size
- [x] Loss-based per-layer selection
- [x] Weight quantization (int8 down to int2), alone and on top of SVD
- [x] Rerun across 5 training seeds
- [x] Phase 1: ResNet-20 baseline on CIFAR-10
- [x] Phase 1: SVD and quantization for conv layers, first ResNet-20 sweep
- [x] Phase 1: batch-norm recalibration, per-layer profiles, additivity check and the 153-pair interaction grid on ResNet-20, across 5 seeds
- [ ] Next: see [ROADMAP.md](ROADMAP.md) (explaining interactions with second-order terms, a pair-aware selector)

## Baseline model

An MLP with three linear layers (784 → 256 → 256 → 10, 269,322 parameters), trained with Adam (lr 1e-3, batch 128) for 15 epochs. The checkpoint with the best validation accuracy is kept.

| Split | Images | Used for |
| --- | ---: | --- |
| Train | 50,000 | fitting weights |
| Calibration | 5,000 | held back for later per-layer tuning |
| Validation | 5,000 | choosing settings |
| Test | 10,000 | final results only (not touched yet) |

**Validation accuracy: 97.80%** (epoch 15). Two runs with the same seed gave byte-identical weights. [Training log](results/train.json)

## How the compression works

A linear layer stores a weight matrix W (out × in). SVD factors it as W = U·diag(S)·Vᵀ, with singular values sorted largest first. Keeping the top r gives the closest rank-r matrix to W. [compress.py](compress.py) stores that as two thin layers, `Linear(in, r)` then `Linear(r, out)`, and keeps the original bias.

The swap only saves space when r·(in + out) < in·out. The code refuses any rank that fails this check.

| Layer | Shape | Original weights | Ranks that save space |
| --- | --- | ---: | --- |
| 1 | 784 → 256 | 200,704 | r ≤ 192 |
| 2 | 256 → 256 | 65,536 | r ≤ 127 |
| 3 | 256 → 10 | 2,560 | r ≤ 9 (max rank is 10, so almost nothing to gain) |

## Rank sweep

Layers 1 and 2 are compressed to the same rank r. Layer 3 (256 → 10) is left alone. All accuracies are on the 5,000 validation images.

![Validation accuracy against parameter count. Accuracy stays at the original 97.8% down to rank 64, dips slightly at rank 32, then collapses at ranks 16 and 8.](assets/rank_sweep.png)

| Model | Val accuracy | Parameters | File size | GPU, 5,000 images | CPU, 1 image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 97.80% | 269,322 | 1,054.7 KB | 0.543 ms | 51.6 µs |
| Rank 120 | 97.80% | 189,322 | 742.7 KB | 0.447 ms | 78.6 µs |
| Rank 96 | 97.80% | 152,074 | 597.2 KB | 0.421 ms | 108.6 µs |
| Rank 64 | 97.84% | 102,410 | 403.2 KB | 0.366 ms | 175.6 µs |
| **Rank 32** | **97.32%** | **52,746** | **209.2 KB** | **0.305 ms** | **66.2 µs** |
| Rank 16 | 88.32% | 27,914 | 112.2 KB | 0.288 ms | 65.2 µs |
| Rank 8 | 56.66% | 15,498 | 63.7 KB | 0.306 ms | 63.7 µs |

**Choosing a rank.** The rule, fixed before looking at the test set: pick the smallest model whose validation accuracy is within 0.5 points of the original. That picked **rank 32**. The test set was then used once, for two models only:

| Model | Test accuracy |
| --- | ---: |
| Original | 98.13% |
| Rank 32 | 97.67% |

**What got worse:**
- **CPU speed at batch size 1.** Every compressed model is slower than the original (66–176 µs vs 52 µs). Each compressed layer becomes two matrix multiplies, and at one image the fixed cost per layer outweighs the smaller math. Rank 64 is the slowest. Repeated runs gave 167–175 µs, so this isn't noise. I haven't found out why that shape is slow.
- **Accuracy below rank 32.** It falls off a cliff: 88% at rank 16 and 57% at rank 8.

**Measurement notes:** GPU time is the average of 100 batches of 5,000 images after 10 warm-up batches. CPU time is the median of 3,000 single-image calls with PyTorch's default 14 threads. Validation differences under about 0.3 points are within noise for 5,000 images. Raw numbers: [results/sweep.json](results/sweep.json).

## Interaction test

**Question:** when I compress layers 1 and 2 together, is the accuracy drop bigger than the two separate drops added up?

For every pair of ranks (r1, r2), interaction = drop(both) − drop(layer 1 alone) − drop(layer 2 alone), in percentage points. Positive means worse than additive. Every model is scored on the same images, so I resampled those images 1,000 times to get a 95% interval for each cell (bootstrap). The grid was measured on the **calibration** set and repeated on **validation** as a check. The test set was not used.

![Two heatmaps of the interaction, calibration and validation. Nearly every cell is close to zero. Strong red cells sit in the layer-2-rank-8 column; strong blue cells sit in the layer-1-rank-8 row.](assets/interaction.png)

**Findings (each one significant on both sets unless noted):**

| Where | Interaction (calibration / validation) | Meaning |
| --- | --- | --- |
| Layer 2 at rank 8, layer 1 at rank 16, 24 or 32 | +3.3 / +4.3, +1.2 / +0.7, +0.9 / +0.4 | **Worse than additive.** Moderate damage to layer 1 is amplified when layer 2 is also crushed. |
| Layer 1 at rank 8, layer 2 at rank 16 or 24 | −3.5 / −3.0, −1.6 / −1.5 | **Better than additive.** With layer 1 at rank 8 (about 37 points lost), also compressing layer 2 *improved* accuracy by 3.4 points on calibration. I haven't investigated why. |
| Layer 1 at 16, layer 2 at 24 | −0.7 / −0.5 | Slightly better than additive. |
| Both layers at modest ranks (r1 ≥ 32, r2 ≥ 16): 24 cells | average +0.11 / +0.06 | **Close to additive.** Almost every cell is slightly positive, but no single cell is clearly different from 0 on both sets. Across 5 seeds this average ranges from −0.06 to +0.11, so the positive lean was specific to this seed. |

**Caveats:**
- **Some hits are flukes.** With 49 cells per set and 95% intervals, about 2–3 cells per set will look significant by chance. Four small calibration hits (+0.1 to +0.3) did not repeat on validation, so I don't count them.
- **The 24 cells share data.** They use the same original model and the same single-layer runs, so the near-universal positive sign is not 24 independent pieces of evidence.
- **The scope is narrow:** one trained model, one seed, two layers, and MNIST.

Raw numbers with intervals: [results/interaction.json](results/interaction.json).

## Per-layer rank selection

**How it works** ([per_layer.py](per_layer.py)):
1. **Profile on calibration.** Compress one layer at a time at each rank and record the accuracy drop.
2. **Predict by adding.** The predicted drop of a combination is the sum of its single-layer drops. The interaction test supports this when each drop is small.
3. **Search.** Try every combination of ranks for the 3 layers that fits in the budget, about 2,000 of them. Keep the one with the smallest predicted drop.
4. **Compare fairly.** Each budget is the exact size of a uniform model (the same rank for layers 1 and 2). Both methods are scored on validation, which the selector never sees. The test set was used once, at the end, for every model in the table.

![Accuracy difference between per-layer selection and uniform rank at six budgets. Two budgets pick the same ranks as uniform. One is +0.8 with an interval crossing 0. One is −0.3. The two largest are about 0 while using 11% and 16% fewer parameters.](assets/per_layer.png)

| Budget (uniform rank) | Per-layer ranks (layer 1, 2, 3) | Per-layer params | Val: uniform → per-layer | Difference [95% interval] | Test: uniform → per-layer |
| --- | --- | ---: | --- | --- | --- |
| r=8 (15,498) | 8, 8, full | 15,498 | 56.66 → 56.66 | same model | 57.55 → 57.55 |
| r=16 (27,914) | 20, 8, 8 | 27,546 | 88.32 → 89.16 | +0.84 [−0.14, +1.80] | 89.27 → 90.30 |
| r=24 (40,330) | 24, 24, full | 40,330 | 96.98 → 96.98 | same model | 97.06 → 97.06 |
| r=32 (52,746) | 40, 12, full | 50,826 | 97.32 → 97.00 | **−0.32** [−0.62, +0.00] | 97.67 → 97.56 |
| r=48 (77,578) | 48, 32, full | **69,386** | 97.74 → 97.70 | −0.04 [−0.18, +0.10] | 98.15 → 98.03 |
| r=64 (102,410) | 64, 32, full | **86,026** | 97.84 → 97.82 | −0.02 [−0.20, +0.16] | 98.12 → 98.10 |

**What went wrong: the prediction was always too optimistic.** At all 6 budgets, the real calibration drop of the chosen model was bigger than predicted. For example, at r=16 it predicted 5.42 points and got 7.86. At r=32 it predicted 0.34 and got 0.60. Two causes, both measured above:
- **Small positive interaction.** The interaction test found about +0.1 points of extra loss in the modest range, which the sum ignores.
- **Picking the lucky numbers (the "optimizer's curse").** Many single-layer drops are within the ±0.3-point noise. Some are even negative, meaning compressing the layer seemed to *help*. A search that hunts for the lowest predicted drop is drawn to exactly those lucky measurements, so it is fooled on average.

**What worked:** at large budgets, the selector saw that layer 2 can go to rank 32 at no measurable cost. It then spent fewer parameters overall instead of putting them where they don't help.

**Note on the test set:** I have now seen these test numbers. Any change to the selector should be judged on validation only. Otherwise the test set stops being an honest final check.

## Loss-based selection

Accuracy only changes when an image flips from right to wrong, so the accuracy profile above was mostly noise once each drop was small. [per_layer_loss.py](per_layer_loss.py) profiles each layer by its **cross-entropy loss increase** on calibration instead. The search and budgets are the same as before. Comparisons are on validation only: the test set was already used once for selection, so it isn't touched here.

![Validation accuracy difference from uniform for both selectors at six budgets. The loss-profiled selector sits exactly on zero everywhere except r=16, where both selectors chose the same ranks.](assets/per_layer_loss.png)

| Budget | Accuracy-profiled ranks | Loss-profiled ranks | Calibration loss increase, predicted → actual |
| --- | --- | --- | --- |
| r=8 | 8, 8, full | 8, 8, full | +1.94 → +2.71 |
| r=16 | 20, 8, 8 | 20, 8, 8 | +0.288 → +0.411 |
| r=24 | 24, 24, full | 24, 24, full | +0.0448 → +0.0506 |
| r=32 | 40, 12, full | **32, 32, full** (= uniform) | +0.0206 → +0.0208 |
| r=48 | 48, 32, full | **48, 48, full** (= uniform) | +0.0067 → +0.0074 |
| r=64 | 64, 32, full | **64, 64, full** (= uniform) | +0.0036 → +0.0031 |

**What changed:**
- **The r=32 loss is gone.** The loss profile shows layer 2 at rank 12 costs about 9× more than at rank 32 (+0.029 vs +0.003). The accuracy profile couldn't see that difference through the noise.
- **The size savings are gone too.** The accuracy profile said layer 2 at rank 32 was *better* than uncompressed (−0.12 points), so the old selector stopped there and left budget unused. The loss profile shows rank 64 is still slightly better than rank 32. That tiny gain isn't visible in accuracy, so the old "savings" came from noise.
- **The additive prediction is now accurate at modest compression,** within about 15% from r=24 up. It's still too optimistic under heavy compression: +1.94 predicted against +2.71 actual at r=8. That matches the large interactions found earlier.
- **The loss profile is smooth.** Going up in rank almost always lowers loss. The exceptions are ranks 1–3, where the model is already broken, and changes around 0.0001.

**Conclusion so far:** for this MLP, giving layers 1 and 2 the same rank is close to the best a sum-of-losses selector finds. Per-layer selection only helped at one budget (r=16), and that gain isn't statistically clear: +0.84 [−0.14, +1.80]. **It reversed across seeds:** the selector made the same choice (20, 8, 8) in all 5 seeds and averaged −2.43 points, including −7.24 and −4.80.

Raw numbers: [results/per_layer_loss.json](results/per_layer_loss.json).

## Quantization

[quantize.py](quantize.py) stores each weight as a small integer plus one float scale per output row: `scale = max|row| / (2^(bits−1) − 1)`, then `q = round(w / scale)`. On disk, 4-bit values are packed two per byte and 2-bit values four per byte. They are unpacked once when the model is built, and at inference the weights are rebuilt as `q × scale`. I wrote the rounding and the `QuantLinear` layer myself; PyTorch's quantization tools aren't used.

| Model | Val accuracy | File size (measured) | Packed size (calculated) | GPU, 5,000 images | CPU, 1 image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original fp32 | 97.80% | 1,054.7 KB | 1,052.0 KB | 0.540 ms | 51.7 µs |
| int8 | 97.80% | 269.9 KB | 266.6 KB | 0.541 ms | 169.3 µs |
| int6 | 97.80% | 269.9 KB | 201.0 KB | 0.558 ms | 168.9 µs |
| **int4** | **97.92%** | **138.6 KB** | 135.3 KB | 0.560 ms | 168.2 µs |
| int3 | 97.04% | 269.9 KB | 102.5 KB | 0.568 ms | 153.1 µs |
| int2 | 38.52% | 72.9 KB | 69.7 KB | 0.536 ms | 150.8 µs |
| SVD r32, fp32 | 97.32% | 209.2 KB | 206.0 KB | 0.305 ms | 67.4 µs |
| **SVD r32 + int8** | **97.30%** | **59.6 KB** | 55.3 KB | 0.396 ms | 143.9 µs |

**Choosing bits.** The same rule as the rank sweep: the fewest bits within 0.5 validation points of the original. That picked **int4**. Test set, used once: original **98.13%**, int4 **98.08%**. Rerunning after adding bit-packing recomputed these two test numbers and got the same results; nothing was chosen from them.

**What got worse or isn't real yet:**
- **No speedup. The CPU is about 3× slower** (150–170 µs against 52 µs). My layer rebuilds float weights on every call. Real int8 speed needs int8 matrix-multiply kernels, which this project doesn't use.
- **3-bit and 6-bit values aren't packed.** They would cross byte boundaries, so they still take one byte each and their files are the same size as int8. 8-, 4- and 2-bit files are packed and measured. Each measured file is about 3 KB bigger than the calculated size; that's PyTorch's file overhead.
- **Unpacking on every call was 3.5× slower still.** My first packed version unpacked the weights on every forward pass and took about 525 µs per image on the CPU. Unpacking once, when the model is built, brought it back to 150–170 µs.
- **2 bits breaks the model** (38.5%), and 3 bits costs about 0.8 points.

**SVD and quantization together look additive here.** On validation, SVD r32 alone lost 0.48 points, int8 alone lost 0.00, and both together lost 0.50. That's one data point with no interval, so it isn't proof.

Raw numbers: [results/quantize.json](results/quantize.json).

## Across 5 training seeds

All the results above come from one trained model (seed 0). [multi_seed.py](multi_seed.py) retrains with seeds 0–4 and reruns the rank sweep, quantization, interaction grid and loss-based selector. Only the starting weights and shuffle order change; the data split is the same for every seed. **Calibration and validation only: the test set is not used.** Seed 0 reproduces the original weights exactly. All 5 seeds take about 1 minute.

![Interaction across 5 seeds. The average over modest ranks stays near zero. The layer-1 rank 16 with layer-2 rank 8 cell is positive in every seed. The layer-1 rank 8 with layer-2 rank 16 cell is negative in 3 seeds and near zero in 2.](assets/seeds.png)

**Validation accuracy, mean ± standard deviation over 5 seeds**

| Model | Seed 0 alone | 5 seeds |
| --- | ---: | ---: |
| Original | 97.80% | 97.82 ± 0.06% |
| SVD r=64 | 97.84% | 97.75 ± 0.10% |
| SVD r=32 | 97.32% | 97.19 ± 0.13% |
| SVD r=16 | 88.32% | 89.35 ± 1.25% |
| int4 | 97.92% | 97.77 ± 0.10% |
| int3 | 97.04% | 97.17 ± 0.17% |
| int2 | 38.52% | 44.02 ± 12.34% |

**What held up**
- **Mild compression adds up.** The average interaction over the 24 modest-rank cells stayed between −0.06 and +0.11 points in every seed, on both sets.
- **Layer 2 at rank 8 makes things worse than additive.** The cell with layer 1 at 16 and layer 2 at 8 was positive in all 10 measurements (5 seeds × 2 sets), from +1.0 to +7.3 points.
- **Uniform rank is hard to beat.** Over 30 seed × budget comparisons, the loss-based selector was never clearly better than uniform.

**What didn't hold up**
- **Seed 0's int4 "gain" was luck.** On average int4 costs 0.05 points, not +0.12.
- **The better-than-additive cell isn't reliable.** With layer 1 at 8 and layer 2 at 16, it was −1.5 to −3.5 points in 3 seeds and within ±0.5 in the other 2.
- **The selector's r=16 result flips.** At that budget it always picks layer ranks (20, 8, 8), and validation accuracy versus uniform was +0.84, −7.24, −4.80, −0.80 and −0.14. The two big losses are clearly worse than uniform. Those ranks put layers 2 and 3 at rank 8, where the cell above shows the losses stop adding up, so the additive prediction underestimates the damage. **This is the failure the roadmap's pair-aware selector is meant to fix.**

Raw numbers: [results/seeds/](results/seeds/).

## Phase 1: CIFAR-10 with ResNet-20

The MNIST results come from a tiny 3-layer network. Phase 1 checks whether they hold on a real image model. [cifar.py](cifar.py) has the data and a ResNet-20 I wrote from the original ResNet paper's CIFAR design: 3 stages of 3 residual blocks with 16, 32 and 64 channels, and shortcuts with no weights (option A). It has **269,722 parameters**, almost the same as the MLP.

**Setup:**
- **Split:** the 50,000 training images become 40,000 train, 5,000 calibration and 5,000 validation, with a fixed seed. The 10,000 test images are not used yet.
- **Training:** SGD with Nesterov momentum 0.9, learning rate 0.1 decayed along a cosine curve to 0, weight decay 5e-4, batch 128, 160 epochs. Random crops and flips, done on the GPU.
- **Which weights are kept:** the final epoch, not the best one. Picking the best epoch on validation would make the validation numbers used later look slightly better than they are.

![Validation accuracy rises from 51% to 92.22% over 160 epochs, while training loss falls to 0.019.](assets/cifar_training.png)

**Result (seed 0):** **92.22% validation accuracy** after 160 epochs, in 15.2 minutes on the RTX 3060 Laptop GPU. The best epoch was 92.30% (epoch 152), so keeping the last one cost under 0.1 points. Training loss ended at 0.019, so the model fits its training images almost perfectly.

**Repeatability:** two 2-epoch runs with the same seed gave identical weights. I haven't repeated the full 160-epoch run.

For context only: the ResNet paper reports 91.25% *test* accuracy for ResNet-20, trained on 45,000 images with a different schedule. My number is validation accuracy, so the two aren't directly comparable.

[Training log](results/train_cifar.json)

### Compressing conv layers

A conv weight has shape (out, in, 3, 3). Each output channel is a dot product with a 3×3 patch across all input channels, so the weight is really a matrix of shape (out) × (in·9). [compress.py](compress.py) truncates that matrix with the same SVD code as before. The two factors become a 3×3 conv into r channels followed by a 1×1 conv back to `out` channels. Quantization flattens the same way and uses one scale per output channel. Tests check that a conv with truly low-rank weights is reproduced exactly, including with stride and padding.

**First sweep** ([sweep_cifar.py](sweep_cifar.py)). SVD on all 18 convs inside the residual blocks, keeping the same *fraction* of each conv's maximum rank. One fixed rank would mean different things for 16-, 32- and 64-channel layers. Quantization covers every conv and the final linear layer. **No fine-tuning, validation only.**

![Accuracy against saved file size. Quantization stays near 92% down to int4 at 187 KB. Plain SVD falls steeply, to 69% at 75% of rank. Batch-norm recalibration lifts SVD to 89.7% at 75% and 77% at 50%.](assets/cifar_sweep.png)

| Model | Val accuracy | + batch-norm recalibration | Parameters | File size (measured) | GPU, 1,000 images | CPU, 1 image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 92.22% | **92.20%** | 269,722 | 1,095.5 KB | 38.0 ms | 2.32 ms |
| SVD, 0.125 of rank | 9.96% | **10.98%** | 39,898 | 204.9 KB | 37.1 ms | 2.56 ms |
| SVD, 0.25 of rank | 10.00% | **24.88%** | 77,338 | 351.2 KB | 50.7 ms | 2.70 ms |
| SVD, 0.375 of rank | 24.72% | **55.32%** | 114,778 | 497.4 KB | 59.5 ms | 2.67 ms |
| SVD, 0.5 of rank | 26.14% | **76.96%** | 152,218 | 643.7 KB | 41.5 ms | 2.72 ms |
| SVD, 0.625 of rank | 47.92% | **86.20%** | 189,658 | 789.9 KB | 43.8 ms | 2.75 ms |
| SVD, 0.75 of rank | 69.32% | **89.70%** | 227,098 | 936.2 KB | 42.3 ms | 2.82 ms |
| int8 | 92.20% | **92.14%** | same as original | 317.9 KB | 38.4 ms | 3.39 ms |
| int6 (not packed) | 92.14% | **92.36%** | same as original | 317.9 KB | 38.3 ms | 2.93 ms |
| int4 | 89.96% | **91.40%** | same as original | 186.9 KB | 38.3 ms | 2.92 ms |
| int3 (not packed) | 79.44% | **88.20%** | same as original | 317.9 KB | 38.2 ms | 2.93 ms |
| int2 | 11.10% | **20.54%** | same as original | 121.3 KB | 38.2 ms | 2.93 ms |

**What this shows:**
- **SVD hurts ResNet-20 far more than it hurt the MLP.** Keeping 75% of every conv's rank drops accuracy from 92.22% to 69.32%. Keeping 25% or less gives about 10%, which is chance for 10 classes.
- **Quantization holds up much better.** int8 and int6 lose almost nothing, int4 costs 2.3 points, int3 costs 12.8, and int2 breaks the model.
- **No speedups, again.** Compressed models run at about the same speed or slower on both the GPU and the CPU. The CPU numbers are single-image medians and I haven't checked how noisy they are.

**Is it a bug?** I checked three layers by hand (a one-off check, not saved in the repo). Each conv compressed *alone* to 75% of its rank costs only about 1 point (91.1–91.3%). ResNet's conv weights just aren't very low-rank: at 75% of the rank, early layers keep only 91–95% of their weight "energy" (the sum of squared singular values). The last conv is the exception, keeping 99.2% at half its rank, and compressing it alone changes nothing. If 18 layers each cost about 1 point and the losses simply added, the drop would be about 18 points. The measured drop is 22.9. That's a first hint that the losses compound on a real network, but the next step measures every layer properly.

**Batch-norm recalibration.** Each conv is followed by batch norm, which stores a running mean and variance of the activations it saw in training. Compression shifts those activations, so the stored values go stale. `recalibrate_bn` in [cifar.py](cifar.py) resets them and re-measures them on the 5,000 calibration images. No weights change, and nothing is learned.

- **It recovers a lot of SVD's loss.** At 75% of rank, accuracy goes from 69.32% to **89.70%**. At 50% it goes from 26.14% to **76.96%**. int4 goes from 89.96% to **91.40%**.
- **First attempt: recalibrating on plain images was wrong.** It dropped the *uncompressed* model from 92.22% to 91.40%. During training, batch norm only ever saw augmented images (flipped and cropped with black borders), and the layers after it learned those statistics. Recalibrating on augmented calibration images leaves the original at 92.20%, and every model in the table uses that version. One fixed augmented copy of the calibration set, made from seed 0, is shared by all models.
- **SVD is still much harsher than on the MLP,** even after recalibration: about 2.5 points lost at 75% of rank, against no loss at half rank on the MLP. ResNet's conv weights are less low-rank.

From here on, every ResNet-20 experiment includes recalibration, so the interaction grid measures compression and not stale batch-norm statistics.

### Per-layer profiles and a first additivity check

[profile_cifar.py](profile_cifar.py) compresses one block conv at a time, at each fraction of its rank, recalibrates batch norm, and measures the drop against the recalibrated original (92.58% calibration, 92.20% validation). That's 108 single-layer models and 6 combined ones, in 75 seconds on the 3060.

![Heatmap of calibration accuracy drop for each of the 18 convs at each rank fraction. Most damage sits in the last stage: block 8 conv1 loses 29.6 points at 12.5% of rank, while block 8 conv2 loses nothing at 25% or more.](assets/cifar_profile.png)

**What the profiles show:**
- **Layers differ a lot.** At 12.5% of rank, the drop ranges from 1.2 points (block 0 conv1) to 29.6 points (block 8 conv1).
- **The last stage holds both extremes.** Block 8 conv1 is the most sensitive layer. Block 8 conv2 is almost free to compress, losing nothing at 25% of rank or more; 99% of its weight energy sits in half its rank.
- **The profiles are reliable.** Calibration and validation give the same ordering: rank correlation 0.94 for accuracy drop and 0.97 for loss increase, with a typical difference of 0.26 points. On MNIST the accuracy profile was mostly noise.
- **Weight error predicts damage only roughly.** The share of weight energy thrown away ranks the drops with correlation 0.87 (accuracy) and 0.90 (loss). That's useful, but it doesn't settle which layers to compress.

**Do the losses add up?** Compress all 18 convs at the same fraction, and compare the real drop with the sum of the 18 single-layer drops:

![Measured drop against the sum of single-layer drops. They match at 62.5% and 75% of rank, the measured drop is about twice the sum at 25% and 37.5%, and at 12.5% the sum passes the largest possible drop.](assets/cifar_additivity.png)

| Every conv at | Measured drop (calibration) | Sum of 18 single drops | Measured drop (validation) | Sum (validation) |
| --- | ---: | ---: | ---: | ---: |
| 75% of rank | 2.10 | 2.74 | 2.50 | 2.36 |
| 62.5% | 5.90 | 5.60 | 6.00 | 6.08 |
| 50% | 14.78 | 12.30 | 15.24 | 11.54 |
| 37.5% | **37.42** | 19.52 | **36.88** | 21.50 |
| 25% | **67.90** | 40.78 | **67.32** | 43.10 |
| 12.5% | 81.36 | 120.20 | 81.22 | 119.84 |

- **Mild compression adds up,** at 62.5% and 75% of rank, on both sets. That's the same as on MNIST.
- **Heavier compression compounds.** At 25–37.5% of rank, the real drop is about **1.7–1.9×** the sum on calibration, and 1.6–1.7× on validation. Loss tells the same story: at 25%, loss rises by 2.97, against a sum of 1.49.
- **At 12.5% the sum stops meaning anything.** It predicts a 120-point drop, more than the 82.6 points available above chance.
- **Unlike MNIST, I saw no better-than-additive cases** in this check. It only compressed every layer together, though; the pairwise grid will look at pairs.

This is one trained model (seed 0), and the uniform check has no confidence intervals yet.

Raw numbers: [results/profile_cifar.json](results/profile_cifar.json).

### Pairwise interaction grid

[grid_cifar.py](grid_cifar.py) compresses every pair of the 18 convs together: 153 pairs, each conv at 25%, 37.5% or 50% of its rank, so 1,377 pair models. That's where the compounding showed up. Each model gets batch-norm recalibration, and for each pair:

**interaction = drop(both) − drop(A alone) − drop(B alone)**

It's measured on calibration and validation, with a 95% bootstrap interval for each cell. The run takes 15.7 minutes on the 3060, and a second run gave identical numbers for all 1,377 cells.

![Three 18 by 18 heatmaps of pairwise interaction. At 25% of rank, a red cluster sits in the last stage: block 7 conv1 with block 8 conv1 is the darkest cell, at plus 9 points. At 37.5% the colors are faint, and at 50% almost flat.](assets/cifar_grid.png)

- **Strong interactions are rare and concentrated.** The largest is block 7 conv1 × block 8 conv1, both at 25% of rank: compressing both costs **9.0 points more** than the two separate costs added (7.5 on validation). The next ones also pair layers from the last stage, mostly involving block 6 conv2, block 7 conv1 and block 8 conv1. Those are the layers that are already the most sensitive alone.
- **36 cells are significantly worse than additive on both image sets.** If every interaction were zero, about 1 would be by chance. Only 1 cell is significantly *better* than additive on both, which is about what chance gives.
- **Most of the grid is noise in accuracy.** For the 1,332 cells under 1 point, calibration and validation agree at only r = 0.26.

![Calibration against validation for every cell. Accuracy interactions agree at r = 0.69, with most cells in a noisy blob around zero. Loss interactions agree at r = 0.91.](assets/cifar_grid_noise.png)

**Loss is the better measure here.** Loss interactions replicate at r = 0.91, against 0.69 for accuracy. Accuracy only changes when an image crosses the decision boundary, while loss moves with every image.

**Do pairs explain the compounding?** If interactions stop at pairs, the loss increase with every conv compressed should be: the sum of 18 single increases, plus the sum of 153 pairwise interactions.

| Every conv at | Measured loss increase | Singles only | Singles + pairs |
| --- | ---: | ---: | ---: |
| 50% of rank | 0.533 (val 0.580) | 0.324 (0.342) | **0.484** (0.549) |
| 37.5% | 1.424 (val 1.435) | 0.676 (0.690) | **1.418** (1.471) |
| 25% | 2.972 (val 2.964) | 1.488 (1.480) | 4.465 (4.787) |

- **At 37.5–50% of rank, pairs explain the compounding.** Adding the pair terms closes 77–99% of the gap that the singles left on calibration, and 87–105% on validation.
- **At 25%, pairs overshoot by half.** Terms involving three or more layers pull the total back down. Heavy damage saturates: a model can only get so wrong.
- **The same check in accuracy is useless.** The 153-pair sum predicts −18.4 at 50% of rank on calibration and +4.7 on validation. Each single-layer drop appears in 17 pairs, so its measurement noise is counted 17 times.

**What this means for Phase 3:** a selector can't assume the losses add up below about 50% of rank. Pair terms in loss are measurable, they replicate, and they explain the gap. A few pairs in the last stage carry most of it.

Raw numbers: [results/grid_cifar.json](results/grid_cifar.json).

### Across 5 seeds (ResNet-20)

Is this one model's quirk? [multi_seed_cifar.py](multi_seed_cifar.py) trains 4 more ResNet-20s with training seeds 1–4, then reruns the profiles and the full pair grid on each. The data split and calibration images stay fixed. It takes 2.2 hours on the 3060. The 5 models reach 91.90–92.48% validation accuracy after recalibration.

![Predicted over measured loss increase for 5 seeds. The sum of single-layer losses predicts 0.36 to 0.63 of the real increase at every fraction. Adding pairwise interactions gives 0.79 to 1.05 at 37.5% and 50% of rank, and overshoots to 1.26 to 1.79 at 25%.](assets/cifar_seeds.png)

**What holds in every seed:**
- **Compounding is real.** With every conv at 37.5% of rank, the real loss increase is 2.0–2.8× the sum of single-layer increases.
- **Pairs explain most of it.** Adding the 153 pair terms brings the prediction to 82–100% of the real loss increase at 37.5% of rank, and 79–105% at 50%. Validation gives 73–111% and 76–100%.
- **At 25% of rank, pairs always overshoot,** by 26–79%. Terms involving three or more layers pull the total back down.
- **Worse-than-additive cells are common; better-than-additive cells are not.** Each seed has 24–95 cells significantly worse than additive on both image sets, and 0–2 significantly better. That's about what chance would give.
- **The worst pair always involves block 8 conv1 at 25% of rank.** Its partner is block 7 conv1 in 2 seeds and block 6 conv2 in 3.

**What doesn't fully hold:**
- **Seed 0 was on the lucky side.** In seeds 2 and 3, pairs leave 17–18% of the loss increase unexplained at 37.5% of rank on calibration, and 20–27% on validation. So "singles plus pairs" is a good model, not an exact one.
- **The interaction pattern is mostly, not fully, shared between models.** Loss interactions correlate at r = 0.74–0.88 between seeds (mean 0.80). Within one model, calibration and validation agree at 0.90–0.94. Single-layer profiles are more stable, at 0.93–0.99 between seeds.

**What this means for Phase 3:** a pair-aware selector should measure pair terms on the model it's compressing, not reuse another model's. Interactions centered on block 8 conv1 are a safe thing to expect in advance.

Raw numbers: [results/seeds_cifar/](results/seeds_cifar/).

Raw numbers: [results/sweep_cifar.json](results/sweep_cifar.json).

## Run it

Needs an NVIDIA GPU with CUDA 13.2 drivers (CPU also works, slower).

```bash
conda create -n neuralcompression -c conda-forge --override-channels python=3.14
conda activate neuralcompression
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install matplotlib pytest
python check_env.py
python train.py      # about 10 s on an RTX 3060
python sweep.py      # about 1 min, uses model.pt from train.py
python interaction.py
python per_layer.py
python per_layer_loss.py
python quantize.py
python multi_seed.py   # about 1 min, retrains seeds 0-4 into models/
python train_cifar.py  # about 15 min on an RTX 3060 Laptop GPU
python sweep_cifar.py  # about 3 min, uses resnet20.pt
python profile_cifar.py  # about 75 s
python grid_cifar.py  # about 16 min
python multi_seed_cifar.py  # about 2.2 h, resumable
pytest -q
```
