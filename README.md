<p align="center">
  <img src="assets/hero.svg" alt="A weight matrix W approximated by the product of two thin matrices U and V, the idea behind low-rank SVD compression." width="100%">
</p>

# Neural Compression

**When I compress several layers of a network at once, is the accuracy loss bigger than the individual losses added together?** This project builds a small tool that picks how much to shrink each layer of a trained network and compares it fairly against shrinking every layer by the same amount.

> Work in progress. Results will appear here only after the code that produced them has run.

## Roadmap

- [x] Environment check
- [x] Train a small MLP on MNIST (train / calibration / validation split, fixed seeds)
- [ ] SVD rank truncation and layer replacement for linear layers
- [ ] Compare ranks: accuracy, parameters, file size, inference speed
- [ ] Later: quantization, automatic per-layer selection, CIFAR-10

## Baseline model

An MLP with three linear layers (784 → 256 → 256 → 10, 269,322 parameters), trained with Adam (lr 1e-3, batch 128) for 15 epochs. The checkpoint with the best validation accuracy is kept.

| Split | Images | Used for |
| --- | ---: | --- |
| Train | 50,000 | fitting weights |
| Calibration | 5,000 | held back for later per-layer tuning |
| Validation | 5,000 | choosing settings |
| Test | 10,000 | final results only (not touched yet) |

**Validation accuracy: 97.80%** (epoch 15). Two runs with the same seed gave byte-identical weights. [Training log](results/train.json)

## Run it

Needs an NVIDIA GPU with CUDA 13.2 drivers (CPU also works, slower).

```bash
conda create -n neuralcompression -c conda-forge --override-channels python=3.14
conda activate neuralcompression
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install matplotlib pytest
python check_env.py
python train.py      # about 10 s on an RTX 3060
pytest -q
```
