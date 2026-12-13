"""Fast, vectorised (torch) emulation of S1 block compression for experiments.

The bit-exact integer models live in ``hw.py``; this file reproduces the same
number system in floating point so whole networks can be trained and run with
S1 arithmetic on a CPU.  ``tests/test_model.py`` checks the two against each
other.

Main entry points
-----------------
quantize(x, cfg, dim=-1)        fake-quantise along ``dim`` (blocks of 16)
s1_linear(x, w, recipe)         linear layer whose three GEMMs (fwd, dgrad,
                                wgrad) each use S1 block arithmetic
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

BLOCK = 16

# value grids (magnitudes), in units of one scale step
_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


@dataclass(frozen=True)
class QCfg:
    """How one GEMM operand is compressed."""
    elem: str = "int4"        # int4 | fp4 | int2s | int8 | none
    block: int = BLOCK
    scale: str = "ue5m3"      # ue5m3 | e8m0 | fp32
    rotate: bool = False      # 16-point Walsh-Hadamard along the block dim
    random_signs: bool = False  # random +-1 diagonal before the rotation
    stochastic: bool = False  # stochastic rounding (else nearest-even)


NONE = QCfg(elem="none")
QMAX = {"int4": 7.0, "fp4": 6.0, "int2s": 1.5, "int8": 127.0}


def hadamard16(device=None, dtype=torch.float32) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=dtype, device=device)
    while h.shape[0] < 16:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / 4.0          # orthonormal; 1/4 is exact in hardware


def _scale_ue5m3(s_ideal: torch.Tensor) -> torch.Tensor:
    """Smallest (8+m)*2^k >= s_ideal, m in 0..7 (UE5M3 mantissa grid).

    The exponent range is handled by a per-tensor power-of-two (see
    ``_tensor_exp``), mirroring the S1 tensor descriptor, so it is not
    clamped here.
    """
    s = s_ideal.clamp_min(1e-30)
    k = torch.floor(torch.log2(s)) - 3
    m = torch.ceil(s / torch.exp2(k) - 1e-9) - 8
    bump = m >= 8
    k = torch.where(bump, k + 1, k)
    m = torch.where(bump, torch.zeros_like(m), m)
    m = m.clamp(0, 7)
    return (8 + m) * torch.exp2(k)


def _scale_e8m0(s_ideal: torch.Tensor) -> torch.Tensor:
    # power-of-two scale, rounded up so no element clips
    return torch.exp2(torch.ceil(torch.log2(s_ideal.clamp_min(1e-30))))


def _scale_e8m0_ocp(amax: torch.Tensor, elem: str) -> torch.Tensor:
    # OCP MX v1.0 rule: 2^(floor(log2 amax) - emax_elem); elements may saturate
    emax = {"fp4": 2, "int4": 2, "int8": 6, "int2s": 0}[elem]
    return torch.exp2(torch.floor(torch.log2(amax.clamp_min(1e-30))) - emax)


def _scale_e4m3(s_ideal: torch.Tensor) -> torch.Tensor:
    # FP8 E4M3 scale, round to nearest (NVFP4-style; elements may saturate)
    s = s_ideal.clamp_min(1e-30)
    e = torch.floor(torch.log2(s))
    return torch.round(s / torch.exp2(e) * 8) / 8 * torch.exp2(e)


def _round(y: torch.Tensor, stochastic: bool) -> torch.Tensor:
    if stochastic:
        return torch.floor(y + torch.rand_like(y))
    return torch.round(y)     # ties-to-even, as in the RTL


def _quant_grid(y: torch.Tensor, elem: str, stochastic: bool) -> torch.Tensor:
    """Round y (already divided by the block scale) onto the element grid."""
    if elem == "int4":
        return _round(y, stochastic).clamp(-7, 7)
    if elem == "int8":
        return _round(y, stochastic).clamp(-127, 127)
    if elem == "int2s":
        # levels {-1.5,-0.5,0.5,1.5}: shift by 0.5, round, shift back
        return (_round(y - 0.5, stochastic) + 0.5).clamp(-1.5, 1.5)
    if elem == "fp4":
        a = y.abs()
        step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
        q = _round(a / step, stochastic) * step
        return torch.sign(y) * q.clamp(max=6.0)
    raise ValueError(elem)


def quantize(x: torch.Tensor, cfg: QCfg, dim: int = -1) -> torch.Tensor:
    """Return dequantised S1 compression of ``x`` along ``dim``.

    If cfg.rotate, the result is returned *in the rotated basis* (the caller
    must rotate the other GEMM operand the same way); use ``rotate_back`` to
    return to the original basis.
    """
    if cfg.elem == "none":
        return x
    x = x.transpose(dim, -1)
    shape = x.shape
    n = shape[-1]
    pad = (-n) % cfg.block
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    xb = x.reshape(-1, x.shape[-1] // cfg.block, cfg.block).float()
    if cfg.rotate:
        assert cfg.block == 16
        xb = xb @ hadamard16(xb.device)
    amax = xb.abs().amax(-1, keepdim=True)
    s_ideal = amax / QMAX[cfg.elem]
    if cfg.scale == "ue5m3":
        s = _scale_ue5m3(s_ideal)
    elif cfg.scale == "e8m0":
        s = _scale_e8m0(s_ideal)
    elif cfg.scale == "e8m0_ocp":
        s = _scale_e8m0_ocp(amax, cfg.elem)
    elif cfg.scale == "e4m3":
        s = _scale_e4m3(s_ideal)
    else:
        s = s_ideal.clamp_min(1e-30)
    q = _quant_grid(xb / s, cfg.elem, cfg.stochastic)
    out = (q * s).reshape(x.shape)
    if pad:
        out = out[..., :n]
    return out.reshape(shape).transpose(dim, -1).to(x.dtype)


def rotate(x: torch.Tensor, dim: int = -1, signs: torch.Tensor | None = None):
    """Apply (D)H16 blockwise along ``dim`` (dim size must be a multiple of 16)."""
    x = x.transpose(dim, -1)
    shape = x.shape
    xb = x.reshape(*shape[:-1], shape[-1] // 16, 16)
    if signs is not None:
        xb = xb * signs.reshape(shape[-1] // 16, 16)
    xb = xb @ hadamard16(x.device, x.dtype)
    return xb.reshape(shape).transpose(dim, -1)


def _qgemm_operand(x: torch.Tensor, cfg: QCfg, dim: int, signs):
    """Rotate (optionally) then compress a GEMM operand along its K dim."""
    if cfg.elem == "none":
        return x
    if cfg.rotate:
        # both operands of a GEMM must see the same D*H, so the caller draws
        # one sign vector per GEMM and passes it to both
        x = rotate(x, dim, signs)
        cfg = replace(cfg, rotate=False)
    return quantize(x, cfg, dim)


@dataclass(frozen=True)
class Recipe:
    """Compression of the three GEMMs of a linear layer y = x @ w.T."""
    fwd_x: QCfg = NONE
    fwd_w: QCfg = NONE
    bwd_dy: QCfg = NONE      # dgrad:  dx = dy @ w      (K = out_features)
    bwd_w: QCfg = NONE
    wg_dy: QCfg = NONE       # wgrad:  dw = dy.T @ x    (K = tokens)
    wg_x: QCfg = NONE

    def __post_init__(self):
        for a, b in ((self.fwd_x, self.fwd_w), (self.bwd_dy, self.bwd_w),
                     (self.wg_dy, self.wg_x)):
            if a.rotate != b.rotate:
                raise ValueError("both operands of a GEMM must be rotated, or neither")


class _S1Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2, w, recipe: Recipe):
        ctx.save_for_backward(x2, w)
        ctx.recipe = recipe
        signs = None
        xq = _qgemm_operand(x2, recipe.fwd_x, -1, signs)
        wq = _qgemm_operand(w, recipe.fwd_w, -1, signs)
        return xq @ wq.t()

    @staticmethod
    def backward(ctx, dy):
        x2, w = ctx.saved_tensors
        r = ctx.recipe
        # dgrad: reduction over out_features (dim -1 of dy, dim 0 of w)
        rs = r.bwd_dy.random_signs or r.bwd_w.random_signs
        signs_o = _rand_signs(dy.shape[-1], dy.device) if rs else None
        dyq = _qgemm_operand(dy, r.bwd_dy, -1, signs_o)
        wq = _qgemm_operand(w, r.bwd_w, 0, signs_o)
        dx = dyq @ wq
        # wgrad: reduction over tokens (dim 0 of dy and x)
        t = dy.shape[0]
        rs = r.wg_dy.random_signs or r.wg_x.random_signs
        signs_t = _rand_signs(t, dy.device) if rs else None
        dyq2 = _qgemm_operand(dy, r.wg_dy, 0, signs_t)
        xq2 = _qgemm_operand(x2, r.wg_x, 0, signs_t)
        dw = dyq2.t() @ xq2
        return dx, dw, None


def _rand_signs(n: int, device) -> torch.Tensor:
    return (torch.randint(0, 2, (n,), device=device) * 2 - 1).float()


def s1_linear(x: torch.Tensor, w: torch.Tensor, recipe: Recipe) -> torch.Tensor:
    shape = x.shape
    y = _S1Linear.apply(x.reshape(-1, shape[-1]), w, recipe)
    return y.reshape(*shape[:-1], w.shape[0])


# ----------------------------------------------------------------------------
# Named recipes used throughout the experiments
# ----------------------------------------------------------------------------
def recipe(name: str) -> Recipe:
    if name == "fp32":
        return Recipe()
    if name in ("s1", "s1_fp32m"):
        # S1 default: INT4 everywhere, UE5M3/16, Hadamard on every GEMM,
        # stochastic rounding on gradients, random signs on the wgrad rotation
        f = QCfg("int4", rotate=True)
        g = QCfg("int4", rotate=True, stochastic=True)
        wg = QCfg("int4", rotate=True, random_signs=True, stochastic=True)
        wgx = QCfg("int4", rotate=True, random_signs=True)
        return Recipe(f, f, g, f, wg, wgx)
    if name == "s1_fp4":
        f = QCfg("fp4", rotate=True)
        g = QCfg("fp4", rotate=True, stochastic=True)
        wg = QCfg("fp4", rotate=True, random_signs=True, stochastic=True)
        wgx = QCfg("fp4", rotate=True, random_signs=True)
        return Recipe(f, f, g, f, wg, wgx)
    if name == "s1_nosr":
        f = QCfg("int4", rotate=True)
        wg = QCfg("int4", rotate=True, random_signs=True)
        return Recipe(f, f, f, f, wg, wg)
    if name == "s1_norot":
        f = QCfg("int4")
        g = QCfg("int4", stochastic=True)
        return Recipe(f, f, g, f, g, f)
    if name == "mxfp4":
        # naive baseline: OCP-MX-style FP4, power-of-two scale per 32, RNE,
        # no rotation, no stochastic rounding
        f = QCfg("fp4", block=32, scale="e8m0")
        return Recipe(f, f, f, f, f, f)
    raise ValueError(name)


RECIPES = ["fp32", "s1", "s1_fp4", "s1_nosr", "s1_norot", "mxfp4", "s1_fp32m"]


def bf16_round(x: torch.Tensor, stochastic: bool) -> torch.Tensor:
    """Round fp32 -> bf16 (returned as fp32), nearest-even or stochastic."""
    if not stochastic:
        return x.to(torch.bfloat16).float()
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, device=x.device)
    bits = (bits + noise) & ~0xFFFF
    return bits.view(torch.float32)


def snr_db(x: torch.Tensor, y: torch.Tensor) -> float:
    return 10 * math.log10(float((x ** 2).mean() / ((x - y) ** 2).mean()))
