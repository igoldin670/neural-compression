<p align="center">
  <img src="assets/hero.svg" alt="A weight matrix W approximated by the product of two thin matrices U and V, the idea behind low-rank SVD compression." width="100%">
</p>

# Neural Compression

**When I compress several layers of a network at once, is the accuracy loss bigger than the individual losses added together?** This project builds a small tool that picks how much to shrink each layer of a trained network and compares it fairly against shrinking every layer by the same amount.

> Work in progress. Results will appear here only after the code that produced them has run.

## Roadmap

- [x] Environment check
- [ ] Train a small MLP on MNIST (train / calibration / validation split, fixed seeds)
- [ ] SVD rank truncation and layer replacement for linear layers
- [ ] Compare ranks: accuracy, parameters, file size, inference speed
- [ ] Later: quantization, automatic per-layer selection, CIFAR-10

## Run it

Needs an NVIDIA GPU with CUDA 13.2 drivers (CPU also works, slower).

```bash
conda create -n neuralcompression -c conda-forge --override-channels python=3.14
conda activate neuralcompression
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install matplotlib pytest
python check_env.py
```
