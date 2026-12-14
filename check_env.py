"""Print what this project needs from the machine, and flag anything missing."""
import importlib, platform, sys

print("python", sys.version.split()[0], platform.system())
for name in ["torch", "torchvision", "matplotlib", "pytest"]:
    try:
        print(f"{name:12s}", importlib.import_module(name).__version__)
    except ImportError:
        print(f"{name:12s} MISSING")

import torch
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, f"{p.total_memory / 2**30:.1f} GiB")
    x = torch.randn(1024, 1024, device="cuda")
    print("gpu matmul ok", bool(torch.isfinite(x @ x).all()))
