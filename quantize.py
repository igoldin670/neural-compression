"""Weight quantization: store each Linear weight as small integers plus one scale per output row.

    scale = max(|row|) / (2^(bits-1) - 1)        e.g. /127 for 8 bits
    q     = round(w / scale)                     packed: 2 values per byte at 4 bits, 4 at 2 bits
    w    ~= q * scale                            at inference

Usage: python quantize.py  (needs model.pt)  ->  results/quantize.json
Bits are compared on validation; the test set is used once, for the original and the chosen bits.
"""
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from compress import compress
from mnist import DEVICE, accuracy, load_splits, make_mlp, seed_everything
from sweep import cpu_us_per_image, file_bytes, gpu_ms_per_batch

BITS = [8, 6, 4, 3, 2]
MAX_VAL_DROP = 0.005


def quantize_tensor(w, bits):
    """Symmetric per-row quantization. Returns (int8 values, float scale per row)."""
    qmax = 2 ** (bits - 1) - 1
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
    q = (w / scale).round().clamp(-qmax, qmax).to(torch.int8)
    return q, scale


def _layout(bits):
    """Bits per slot, values per byte, offset that makes values unsigned."""
    slot = bits if 8 % bits == 0 else 8  # shortcut: 3- and 6-bit values take a whole byte; pack across bytes if they matter
    return slot, 8 // slot, 2 ** (bits - 1) - 1


def pack(q, bits):
    """int8 values in [-qmax, qmax] -> flat uint8 bytes, 8 // slot values per byte."""
    slot, k, qmax = _layout(bits)
    u = (q.flatten().to(torch.int32) + qmax)                       # now 0 .. 2*qmax, fits in `slot` bits
    u = torch.cat([u, u.new_zeros((-len(u)) % k)]).view(-1, k)     # pad so every byte is full
    shifts = torch.arange(k, device=u.device, dtype=torch.int32) * slot
    return (u << shifts).sum(1).to(torch.uint8)                    # byte = v0 | v1 << slot | ...


def unpack(packed, bits, shape):
    slot, k, qmax = _layout(bits)
    shifts = torch.arange(k, device=packed.device, dtype=torch.int32) * slot
    u = (packed.to(torch.int32)[:, None] >> shifts) & (2 ** slot - 1)
    return (u.flatten()[:shape.numel()] - qmax).to(torch.int8).view(shape)


class QuantLayer(nn.Module):
    """Quantized stand-in for an nn.Linear or nn.Conv2d: one scale per output row / channel."""

    def __init__(self, layer, bits):
        super().__init__()
        w = layer.weight.detach()
        q, scale = quantize_tensor(w.reshape(len(w), -1), bits)    # conv (out, in, k, k) -> (out, in*k*k)
        self.bits, self.shape, self.weight_shape = bits, q.shape, w.shape
        self.conv = (layer.stride, layer.padding, layer.dilation, layer.groups) if isinstance(layer, nn.Conv2d) else None
        self.register_buffer("packed", pack(q, bits))               # what gets saved to disk
        self.register_buffer("q", unpack(self.packed, bits, self.shape), persistent=False)  # unpacked once, like loading
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().clone())
        # q is not saved, so rebuild it whenever packed weights are loaded.
        self.register_load_state_dict_post_hook(lambda m, _: setattr(m, "q", unpack(m.packed, m.bits, m.shape)))

    def forward(self, x):
        # shortcut: dequantizes every call, so no speedup; real speed needs low-bit matmul kernels.
        w = (self.q.float() * self.scale).view(self.weight_shape)
        return F.conv2d(x, w, self.bias, *self.conv) if self.conv else F.linear(x, w, self.bias)


def quantize(model, bits):
    """Copy of model with every nn.Linear and nn.Conv2d (including SVD factors) replaced by QuantLayer."""
    model = copy.deepcopy(model)
    for parent in list(model.modules()):
        for name, child in parent.named_children():
            if isinstance(child, (nn.Linear, nn.Conv2d)):
                setattr(parent, name, QuantLayer(child, bits))
    return model


def packed_kb(model):
    """Calculated size if each quantized value took exactly `bits` bits (not what file_bytes measures)."""
    other = sum(t.numel() * t.element_size() for k, t in model.state_dict().items() if not k.endswith(".packed"))
    return (other + sum(m.q.numel() * m.bits / 8 for m in model.modules() if isinstance(m, QuantLayer))) / 1024


def measure(name, model, data):
    x_val, _ = data["val"]
    row = {"name": name, "val_acc": accuracy(model, *data["val"]),
           "file_kb": file_bytes(model) / 1024, "packed_kb": packed_kb(model),
           "gpu_ms_5000": gpu_ms_per_batch(model, x_val), "cpu_us_1": cpu_us_per_image(model, x_val)}
    print(f"{name:16s} val {row['val_acc']:.4f}  file {row['file_kb']:7.1f} KB  packed {row['packed_kb']:7.1f} KB  "
          f"gpu {row['gpu_ms_5000']:.3f} ms/5000  cpu {row['cpu_us_1']:.1f} us/img")
    return row


def main():
    seed_everything()
    data = load_splits()
    model = make_mlp().to(DEVICE)
    model.load_state_dict(torch.load("model.pt"))
    svd32 = compress(model, {0: 32, 2: 32})

    rows = [measure("original fp32", model, data)]
    quantized = {b: quantize(model, b) for b in BITS}
    rows += [measure(f"int{b}", quantized[b], data) for b in BITS]
    rows.append(measure("svd r32 fp32", svd32, data))
    rows.append(measure("svd r32 + int8", quantize(svd32, 8), data))

    base = rows[0]["val_acc"]
    ok = [b for b in BITS if rows[1 + BITS.index(b)]["val_acc"] >= base - MAX_VAL_DROP]
    chosen = min(ok) if ok else None

    # The only place the test set is touched.
    test = {"original fp32": accuracy(model, *data["test"])}
    if chosen:
        test[f"int{chosen}"] = accuracy(quantized[chosen], *data["test"])
    print("chosen on validation:", f"int{chosen}" if chosen else "none")
    print("test accuracy:", {k: round(v, 4) for k, v in test.items()})

    Path("results/quantize.json").write_text(json.dumps(
        {"max_val_drop": MAX_VAL_DROP, "rows": rows, "chosen_bits": chosen, "test_acc": test}, indent=2))


if __name__ == "__main__":
    main()
