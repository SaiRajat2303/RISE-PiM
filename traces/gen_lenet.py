#!/usr/bin/env python3
"""gen_lenet.py -- quantized LeNet-5 / MNIST: train, validate, emit LUT traces.

What this script produces (all regenerable, fixed seed):
  traces/lenet5/<layer>_mul.npz   multiplication-LUT index stream per layer
  traces/lenet5/<layer>_act.npz   activation-LUT index stream per layer
  traces/lenet5/meta.json         accuracies, bit-exactness check, encodings

Network: LeNet-5 (conv1 6@5x5 pad 2, avgpool, conv2 16@5x5, avgpool,
conv3 120@5x5, fc1 84, fc2 10), ReLU, trained FP32 then fine-tuned with
quantization-aware training to 4-bit weights / 5-bit activations (W4A5).

LUT operations (both 512-row LUTs = 9-bit index):
  MUL  idx = (wcode << 5) | a     wcode: 4-bit weight code, a: 5-bit unsigned
       activation. Two weight codes are emitted:
         'zz'  zigzag / sign-folded  (0,-1,+1,-2,+2,... -> 0,1,2,3,4,...)
         'tc'  two's complement      (w & 0xF)
       The LUT row order is whatever the code implies; zigzag puts the
       dominant small-magnitude weights at low row indices.
  ACT  idx = clamp(acc >> sh, 0, 511)   9-bit saturated pre-activation
       (negative sums clamp to code 0: ReLU maps them to zero anyway);
       LUT[idx] = ReLU + requantization to the next layer's 5-bit code.
       fc2 has no ACT lookup (logits are read out).

Queries are emitted in GEMV row-major order (per image: output channel,
output position, input taps) and cut into row-buffer batches by the flow.

Correctness (answers "no accuracy/correctness validation"): the LUT-driven
integer model is the reported model. Its outputs are compared bit-for-bit
against direct integer arithmetic on the same images; mismatches must be 0.

MNIST: place the four IDX .gz files in traces/_inputs/mnist/ (the script
downloads them through torchvision if they are missing).
"""
import argparse
import gzip
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MNIST = ROOT / "traces" / "_inputs" / "mnist"
OUT = ROOT / "traces" / "lenet5"
W_BITS, A_BITS, IDX_BITS = 4, 5, 9
A_MAX = (1 << A_BITS) - 1            # 31
W_MAX = (1 << (W_BITS - 1)) - 1      # 7  (symmetric, -7..7)
N_LUT = 1 << IDX_BITS                # 512 (activation LUT rows)
N_MUL = 1 << (W_BITS + A_BITS)       # multiplication LUT rows


def set_bits(w_bits, a_bits):
    """Re-target the quantizer (used for the wide-operand LUT study)."""
    global W_BITS, A_BITS, A_MAX, W_MAX, N_MUL
    W_BITS, A_BITS = w_bits, a_bits
    A_MAX = (1 << A_BITS) - 1
    W_MAX = (1 << (W_BITS - 1)) - 1
    N_MUL = 1 << (W_BITS + A_BITS)
LAYERS = ["conv1", "conv2", "conv3", "fc1", "fc2"]


# ----------------------------------------------------------------- data ----
def _idx(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic == 2051:
            r, c = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), np.uint8).reshape(n, r, c)
        return np.frombuffer(f.read(), np.uint8)


def load_mnist():
    names = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    if not all((MNIST / n).exists() for n in names):
        from torchvision import datasets          # downloads raw IDX files
        datasets.MNIST(str(MNIST / "_tv"), download=True)
        raw = MNIST / "_tv" / "MNIST" / "raw"
        for n in names:
            (MNIST / n).write_bytes((raw / n).read_bytes())
    return tuple(_idx(MNIST / n) for n in names)


# ---------------------------------------------------------------- model ----
class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def rnd(x):
    return RoundSTE.apply(x)


class QAct(nn.Module):
    """Clipped ReLU with learnable clip alpha; 5-bit when quant is on."""
    def __init__(self, alpha=4.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))
        self.quant = False

    def forward(self, x):
        a = self.alpha.abs() + 1e-3
        y = torch.minimum(F.relu(x), a)
        if self.quant:
            y = rnd(y / a * A_MAX) * a / A_MAX
        return y


def qweight(w, on):
    if not on:
        return w
    s = w.abs().max() / W_MAX
    return torch.clamp(rnd(w / s), -W_MAX, W_MAX) * s


class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, 10)
        self.act = nn.ModuleDict({k: QAct() for k in LAYERS[:-1]})
        self.quant = False

    def set_quant(self, on):
        self.quant = on
        for a in self.act.values():
            a.quant = on

    def pool(self, x, name):
        y = F.avg_pool2d(x, 2)
        if self.quant:                      # keep pooled value on the grid
            step = (self.act[name].alpha.abs() + 1e-3) / A_MAX
            y = torch.floor(y / step + 0.5).detach() * step + (y - y.detach())
        return y

    def forward(self, x):
        q = self.quant
        if q:
            x = torch.round(x * A_MAX) / A_MAX
        x = self.act["conv1"](F.conv2d(x, qweight(self.conv1.weight, q),
                                       self.conv1.bias, padding=2))
        x = self.pool(x, "conv1")
        x = self.act["conv2"](F.conv2d(x, qweight(self.conv2.weight, q),
                                       self.conv2.bias))
        x = self.pool(x, "conv2")
        x = self.act["conv3"](F.conv2d(x, qweight(self.conv3.weight, q),
                                       self.conv3.bias)).flatten(1)
        x = self.act["fc1"](F.linear(x, qweight(self.fc1.weight, q),
                                     self.fc1.bias))
        return F.linear(x, qweight(self.fc2.weight, q), self.fc2.bias)


def train(model, xtr, ytr, epochs, lr, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(xtr)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            F.cross_entropy(model(xtr[b]), ytr[b]).backward()
            opt.step()


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    hit = 0
    for i in range(0, len(x), 1000):
        hit += (model(x[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item()
    model.train()
    return hit / len(x)


# ------------------------------------------------- integer / LUT model ----
def zigzag(w):
    return (2 * np.abs(w) - (w < 0)).astype(np.int64)


def unzigzag(c):
    return np.where(c % 2 == 0, c // 2, -(c + 1) // 2)


def build_int_params(model):
    """Integer weights/biases, shifts and the two LUTs per layer."""
    P = {}
    s_in = 1.0 / A_MAX                                   # input scale
    for name in LAYERS:
        m = getattr(model, name)
        w = m.weight.detach().numpy().astype(np.float64)
        s_w = np.abs(w).max() / W_MAX
        wq = np.clip(np.round(w / s_w), -W_MAX, W_MAX).astype(np.int64)
        bq = np.round(m.bias.detach().numpy().astype(np.float64)
                      / (s_w * s_in)).astype(np.int64)
        p = dict(wq=wq, bq=bq)
        if name != "fc2":
            s_out = (abs(model.act[name].alpha.item()) + 1e-3) / A_MAX
            M = s_w * s_in / s_out
            sh = max(0, math.ceil(math.log2((A_MAX + 0.5) / (M * (N_LUT - 1)))))
            t = np.arange(N_LUT, dtype=np.float64)
            mid = t * (1 << sh) + ((1 << sh) - 1) / 2.0  # bucket midpoint
            p.update(sh=sh, M=M, act_lut=np.clip(np.floor(mid * M + 0.5),
                                                 0, A_MAX).astype(np.int64))
            s_in = s_out
        P[name] = p
    # one multiplication LUT serves every layer: LUT[(wcode<<5)|a] = w*a
    a = np.arange(1 << A_BITS)
    mul_zz = np.zeros(N_MUL, np.int64)
    mul_tc = np.zeros(N_MUL, np.int64)
    half = 1 << (W_BITS - 1)
    for c in range(1 << W_BITS):
        mul_zz[(c << A_BITS) | a] = unzigzag(np.array(c)) * a
        mul_tc[(c << A_BITS) | a] = (c - 2 * half if c >= half else c) * a
    return P, mul_zz, mul_tc


def patches(x, k, pad):
    """x: (B,C,H,W) int -> (B, P, C*k*k) with P = out_h*out_w."""
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    B, C, H, W = x.shape
    oh, ow = H - k + 1, W - k + 1
    s = x.strides
    v = np.lib.stride_tricks.as_strided(
        x, (B, C, oh, ow, k, k), s + s[2:], writeable=False)
    return v.transpose(0, 2, 3, 1, 4, 5).reshape(B, oh * ow, C * k * k), oh, ow


def pool_int(a):                                         # (B,C,H,W) codes
    B, C, H, W = a.shape
    s = a.reshape(B, C, H // 2, 2, W // 2, 2).sum(axis=(3, 5))
    return (s + 2) // 4


def run_int(P, x_codes, use_lut=None, sink=None):
    """Integer inference. use_lut=(mul_lut, code_fn) routes every multiply
    and every activation through the LUTs; sink(name, kind, idx) receives
    the LUT index streams. Returns (logits, per-layer activation codes)."""
    acts = {}
    a = x_codes                                          # (B,1,28,28)
    for name in LAYERS:
        p = P[name]
        wq = p["wq"]
        if name.startswith("conv"):
            k = wq.shape[2]
            X, oh, ow = patches(a, k, 2 if name == "conv1" else 0)
            Wm = wq.reshape(wq.shape[0], -1)             # (O, I)
        else:
            X = a.reshape(a.shape[0], 1, -1)
            Wm = wq
        if use_lut is None:
            # float64 matmul is exact here (|sum| << 2**53) and uses BLAS
            acc = (X.astype(np.float64) @ Wm.T.astype(np.float64)).astype(np.int64)
        else:
            mul_lut, code_fn = use_lut
            wc = code_fn(Wm)                             # (O,I)
            # (B, O, P, I): GEMV row-major emission order
            idx = (wc[None, :, None, :] << A_BITS) | X[:, None, :, :]
            if sink:
                sink(name, "mul", idx)
            acc = mul_lut[idx].sum(-1).transpose(0, 2, 1)   # (B,P,O)
        acc = acc + p["bq"]
        if name == "fc2":
            return acc.reshape(acc.shape[0], -1), acts
        t = np.clip(acc >> p["sh"], 0, N_LUT - 1)
        if sink and use_lut is not None:
            sink(name, "act", t.transpose(0, 2, 1))      # (B,O,P)
        y = p["act_lut"][t]                              # (B,P,O) 5-bit
        acts[name] = y
        if name.startswith("conv"):
            y = y.transpose(0, 2, 1).reshape(y.shape[0], -1, oh, ow)
            if name != "conv3":
                y = pool_int(y)
            a = y
        else:
            a = y.reshape(y.shape[0], -1)


# ----------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-epochs", type=int, default=4)
    ap.add_argument("--qat-epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mul-images", type=int, default=20)
    ap.add_argument("--act-images", type=int, default=1000)
    ap.add_argument("--min-batches", type=int, default=16)
    ap.add_argument("--w-bits", type=int, default=4)
    ap.add_argument("--a-bits", type=int, default=5)
    args = ap.parse_args()
    set_bits(args.w_bits, args.a_bits)

    torch.set_num_threads(int(__import__('os').environ.get('RISE_THREADS', '1')))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    xtr, ytr, xte, yte = load_mnist()
    xt = torch.tensor(xtr, dtype=torch.float32).unsqueeze(1) / 255.0
    yt = torch.tensor(ytr.astype(np.int64))
    xe = torch.tensor(xte, dtype=torch.float32).unsqueeze(1) / 255.0
    ye = torch.tensor(yte.astype(np.int64))

    model = LeNet5()
    train(model, xt, yt, args.fp_epochs, 1e-3, args.seed)
    acc_fp = accuracy(model, xe, ye)
    model.set_quant(True)
    train(model, xt, yt, args.qat_epochs, 3e-4, args.seed + 1)
    acc_qat = accuracy(model, xe, ye)

    P, mul_zz, mul_tc = build_int_params(model)
    x_codes = np.round(xte.astype(np.float64) / 255.0 * A_MAX).astype(np.int64)
    x_codes = x_codes[:, None]

    # (1) integer model accuracy on the full test set (direct arithmetic)
    logits = np.concatenate([run_int(P, x_codes[i:i + 500])[0]
                             for i in range(0, len(x_codes), 500)])
    acc_int = float((logits.argmax(1) == yte).mean())

    # (2) LUT-driven model on a subset: bit-exact vs direct arithmetic
    per_image = {}
    streams = {}

    def sink(name, kind, idx):
        streams.setdefault((name, kind), []).append(
            idx.reshape(idx.shape[0], -1).astype(np.uint32))

    n_chk = max(args.mul_images, 64)
    mism = 0
    for i in range(0, n_chk, 16):
        xb = x_codes[i:i + 16]
        ref_logits, ref_acts = run_int(P, xb)
        wmask = (1 << W_BITS) - 1
        for lut, fn in ((mul_zz, zigzag), (mul_tc, lambda w: w & wmask)):
            s = sink if (fn is zigzag) else None
            out, acts = run_int(P, xb, use_lut=(lut, fn), sink=s)
            mism += int((out != ref_logits).sum())
            mism += sum(int((acts[k] != ref_acts[k]).sum()) for k in acts)
    lut_agree = float((np.concatenate(
        [run_int(P, x_codes[i:i + 16], use_lut=(mul_zz, zigzag))[0]
         for i in range(0, n_chk, 16)]).argmax(1) == yte[:n_chk]).mean())

    # (3) activation streams need more images for small layers: direct path
    #     gives identical codes (just proven), so reuse it for speed.
    act_streams = {}

    def act_sink(name, t):
        act_streams.setdefault(name, []).append(
            t.reshape(t.shape[0], -1).astype(np.uint16))

    for i in range(0, args.act_images, 250):
        a = x_codes[i:i + 250]
        for name in LAYERS[:-1]:
            p = P[name]
            wq = p["wq"]
            if name.startswith("conv"):
                X, oh, ow = patches(a, wq.shape[2], 2 if name == "conv1" else 0)
                Wm = wq.reshape(wq.shape[0], -1)
            else:
                X, Wm = a.reshape(a.shape[0], 1, -1), wq
            acc = (X.astype(np.float64) @ Wm.T.astype(np.float64)).astype(np.int64)
            t = np.clip((acc + p["bq"]) >> p["sh"], 0, N_LUT - 1)
            act_sink(name, t.transpose(0, 2, 1))
            y = p["act_lut"][t]
            if name.startswith("conv"):
                y = y.transpose(0, 2, 1).reshape(y.shape[0], -1, oh, ow)
                a = pool_int(y) if name != "conv3" else y
            else:
                a = y.reshape(y.shape[0], -1)

    out = OUT if (W_BITS, A_BITS) == (4, 5) else \
        OUT.parent / f"lenet5_w{W_BITS}a{A_BITS}"
    out.mkdir(parents=True, exist_ok=True)
    per_batch = (8192 * 8) // IDX_BITS                   # 7281 elements/row
    per_batch_mul = (8192 * 8) // (W_BITS + A_BITS)
    meta = dict(seed=args.seed, w_bits=W_BITS, a_bits=A_BITS, lut_rows=N_LUT,
                mul_lut_rows=N_MUL, elems_per_row=per_batch,
                elems_per_row_mul=per_batch_mul, acc_fp32=acc_fp, acc_qat_float=acc_qat,
                acc_int_model=acc_int, lut_vs_int_mismatches=mism,
                lut_checked_images=n_chk, lut_subset_acc=lut_agree,
                shifts={k: P[k]["sh"] for k in LAYERS[:-1]}, streams={})
    for name in LAYERS:
        zz = np.concatenate(streams[(name, "mul")])[:args.mul_images]
        need = math.ceil(args.min_batches * per_batch_mul / zz.shape[1])
        if need > len(zz):                               # small layers: more
            extra = []                                   # images, same path
            for i in range(n_chk, n_chk + need - len(zz), 16):
                tmp = {}
                run_int(P, x_codes[i:i + 16], use_lut=(mul_zz, zigzag),
                        sink=lambda n_, k_, ix: tmp.setdefault((n_, k_), ix))
                ix = tmp[(name, "mul")]
                extra.append(ix.reshape(ix.shape[0], -1).astype(np.uint32))
            zz = np.concatenate([zz] + extra)[:need]
        flat = zz.reshape(-1)
        wc = flat >> A_BITS
        w = unzigzag(wc.astype(np.int64))
        tc = (((w & wmask) << A_BITS) | (flat & A_MAX)).astype(np.uint32)
        np.savez_compressed(out / f"{name}_mul.npz", idx=flat, idx_tc=tc,
                            n=N_MUL, per_batch=per_batch_mul)
        meta["streams"][f"{name}_mul"] = dict(images=int(len(zz)),
                                              queries=int(flat.size))
        if name != "fc2":
            t = np.concatenate(act_streams[name]).reshape(-1)
            np.savez_compressed(out / f"{name}_act.npz", idx=t, n=N_LUT,
                                per_batch=per_batch)
            meta["streams"][f"{name}_act"] = dict(images=args.act_images,
                                                  queries=int(t.size))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "streams"}))
    assert mism == 0, "LUT model disagrees with integer arithmetic"


if __name__ == "__main__":
    main()
