"""Consistency tests for the S1 golden model.

Run:  python -m pytest model/tests -q
"""

import os
import random
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from s1 import hw  # noqa: E402

rng = random.Random(1234)


def e2m1_value(code):
    s = -1 if code & 8 else 1
    e = (code >> 1) & 3
    m = code & 1
    if e == 0:
        return s * 0.5 * m
    return s * 2.0 ** (e - 1) * (1 + 0.5 * m)


def test_decode_tables():
    for c in range(16):
        assert hw.decode_elem(c, hw.FMT_FP4) / 2 == e2m1_value(c)
        assert hw.decode_elem(c, hw.FMT_INT4) == (c - 16 if c >= 8 else c)
        assert hw.decode_elem(c, hw.FMT_U4) == c
        assert hw.decode_elem(c, hw.FMT_S4H) == (c - 16 if c >= 8 else c)
        assert hw.decode_elem(c, hw.FMT_INT2S) in (-3, -1, 1, 3)
        assert -16 <= hw.decode_elem(c, hw.FMT_FP4) <= 15


def exact_elem(code, fmt):
    return Fraction(hw.decode_elem(code, fmt)) * Fraction(2) ** hw.FMT_OFF[fmt]


def exact_scale(s):
    e, m = hw.ue5m3_fields(s)
    return Fraction(8 + m) * Fraction(2) ** (e - 18)


@pytest.mark.parametrize("fa,fb", [(0, 0), (1, 1), (0, 1), (2, 0), (3, 4), (4, 3)])
def test_bdu16_exact(fa, fb):
    for _ in range(300):
        a = [rng.randrange(16) for _ in range(16)]
        b = [rng.randrange(16) for _ in range(16)]
        sa, sb = rng.randrange(256), rng.randrange(256)
        v, e = hw.bdu16(a, b, fa, fb, sa, sb)
        ref = sum(exact_elem(x, fa) * exact_elem(y, fb) for x, y in zip(a, b))
        ref *= exact_scale(sa) * exact_scale(sb)
        assert Fraction(v) * Fraction(2) ** e == ref


def test_int8_by_nibbles():
    """INT8 x INT8 dot product == 4 nibble passes through the same BDU."""
    for _ in range(200):
        a8 = [rng.randrange(-128, 128) for _ in range(16)]
        b8 = [rng.randrange(-128, 128) for _ in range(16)]
        sa, sb = 15 << 3, 15 << 3            # UE5M3 1.0 = e15 m0
        hi = lambda v: (v >> 4) & 0xF        # noqa: E731
        lo = lambda v: v & 0xF               # noqa: E731
        acc = hw.Xacc()
        for fa, ga in ((hw.FMT_S4H, hi), (hw.FMT_U4, lo)):
            for fb, gb in ((hw.FMT_S4H, hi), (hw.FMT_U4, lo)):
                acc.add(*hw.bdu16([ga(v) for v in a8], [gb(v) for v in b8], fa, fb, sa, sb))
        assert acc.value() == sum(x * y for x, y in zip(a8, b8))


def test_xacc_accuracy_and_fp32():
    for trial in range(300):
        acc = hw.Xacc()
        exact = Fraction(0)
        peak = Fraction(0)
        n = rng.randrange(1, 64)
        for _ in range(n):
            v = rng.randrange(-(1 << 20), 1 << 20)
            e = rng.randrange(-40, 30)
            acc.add(v, e)
            exact += Fraction(v) * Fraction(2) ** e
            peak = max(peak, abs(exact), abs(Fraction(v) * Fraction(2) ** e))
            if acc.m:
                assert hw.sig_bits(acc.m) == hw.XACC_NORM_L
        got = Fraction(acc.m) * Fraction(2) ** acc.e
        # each step truncates below the 38-bit mantissa of the larger operand,
        # so the error is bounded relative to the largest intermediate value
        assert abs(got - exact) <= n * peak * Fraction(2) ** -35
        bits = acc.fp32_bits()
        assert bits == int(np.float32(acc.value()).view(np.uint32))


def test_xacc_cancellation():
    acc = hw.Xacc()
    acc.add(12345, 3)
    acc.add(-12345, 3)
    assert acc.m == 0 and acc.fp32_bits() == 0
    acc.add(7, -2)
    assert acc.value() == 7 / 4


def test_fwht16_matches_matrix():
    h = np.array([[1]])
    while h.shape[0] < 16:
        h = np.block([[h, h], [h, -h]])
    assert (h @ h == 16 * np.eye(16)).all()
    for _ in range(200):
        x = [rng.randrange(-32767, 32768) for _ in range(16)]
        mask = rng.randrange(1 << 16)
        d = np.array([-1 if (mask >> i) & 1 else 1 for i in range(16)])
        ref = (np.array(x) * d) @ h
        assert list(ref) == hw.fwht16(x, mask)
        assert all(abs(v) < (1 << 19) for v in hw.fwht16(x, mask))


@pytest.mark.parametrize("fmt", [hw.FMT_INT4, hw.FMT_FP4])
def test_scale_search_equivalence(fmt):
    cases = list(range(1, 1 << 13)) + [rng.randrange(1, (1 << 19) + 1) for _ in range(30000)]
    cases += [1 << 19, (1 << 19) - 1]
    for amax in cases:
        eblk = rng.randrange(-30, 10)
        assert hw.choose_scale(amax, eblk, fmt) == hw.choose_scale_lzc(amax, eblk, fmt)


@pytest.mark.parametrize("fmt", [hw.FMT_INT4, hw.FMT_FP4])
def test_quant16_rne_error_bound(fmt):
    qmax = hw.QMAX[fmt]
    for _ in range(2000):
        bits = rng.choice([4, 10, 16, 19])
        x = [rng.randrange(-(1 << bits) + 1, 1 << bits) for _ in range(16)]
        eblk = rng.randrange(-20, 4)
        codes, s = hw.quant16(x, eblk, fmt)
        deq = hw.dequant_block(codes, s, fmt)
        sv = hw.ue5m3_value(s)
        amax = max(abs(v) for v in x) * 2.0 ** eblk
        if amax and (s >> 3) not in (0, 31):     # away from the clamped ends
            # scale is the smallest UE5M3 >= amax/qmax
            assert sv * qmax >= amax * (1 - 1e-12)
            assert sv * qmax < amax * 1.125 + 1e-30
        if (s >> 3) == 31:
            continue                              # saturated scale: clipping expected
        for xi, di in zip(x, deq):
            xv = xi * 2.0 ** eblk
            # worst-case grid step is 1 (int4) or 2 (fp4) scale units
            step = 1.0 if fmt == hw.FMT_INT4 else 2.0
            assert abs(xv - di) <= 0.5 * step * sv * (1 + 1e-3) + 1e-30


def test_quant16_stochastic_is_unbiased():
    x = [rng.randrange(-30000, 30000) for _ in range(16)]
    for fmt in (hw.FMT_INT4, hw.FMT_FP4):
        acc = np.zeros(16)
        trials = 3000
        state = [hw.lane_seed(99, i) for i in range(16)]
        for _ in range(trials):
            state = [hw.xorshift32(s) for s in state]
            codes, s = hw.quant16(x, -10, fmt, hw.RND_STOCH, state)
            acc += np.array(hw.dequant_block(codes, s, fmt))
        mean = acc / trials
        ref = np.array(x) * 2.0 ** -10
        sv = hw.ue5m3_value(s)
        assert np.abs(mean - ref).max() < 0.08 * sv


def test_fakequant_matches_hw():
    torch = pytest.importorskip("torch")
    from s1 import fakequant as fq
    for fmt, elem in ((hw.FMT_INT4, "int4"), (hw.FMT_FP4, "fp4")):
        xs, ref = [], []
        for _ in range(500):
            x = [rng.randrange(-(1 << 16), 1 << 16) for _ in range(16)]
            codes, s = hw.quant16(x, -12, fmt)
            xs.append([v * 2.0 ** -12 for v in x])
            ref.append(hw.dequant_block(codes, s, fmt))
        got = fq.quantize(torch.tensor(xs, dtype=torch.float64), fq.QCfg(elem)).numpy()
        agree = np.isclose(got, np.array(ref), rtol=1e-9, atol=0).mean()
        assert agree > 0.999, agree


def test_aacc_accuracy_and_fp32():
    for _ in range(300):
        n = rng.randrange(1, 200)
        eref = rng.randrange(-38, 35)
        acc = hw.Aacc()
        exact = Fraction(0)
        for k in range(n):
            v = rng.randrange(-(1 << 20) + 1, 1 << 20)
            e = eref - rng.choice([0, 0, 1, 2, 5, 13, 30, 70])
            acc.add(v, e, eref, first=(k == 0))
            exact += Fraction(v) * Fraction(2) ** e
        assert not acc.ovf
        got = Fraction(acc.acc) * Fraction(2) ** (eref - hw.AACC_G)
        # floor truncation: < 1 LSB of the anchored grid per block
        assert exact - got >= 0 and exact - got < n * Fraction(2) ** (eref - hw.AACC_G)
        ref = np.float32(float(acc.acc) * 2.0 ** (eref - hw.AACC_G))
        assert hw.fx_to_fp32_bits(acc.acc, eref - hw.AACC_G) == int(ref.view(np.uint32))


def test_aacc_anchor_violation_flag():
    acc = hw.Aacc()
    acc.add(5, 3, 2, first=True)
    assert acc.ovf
    acc.add(5, 1, 2, first=True)
    assert not acc.ovf


def test_tile_gemm_matches_float():
    for _ in range(20):
        R, C, K = 3, 5, rng.randrange(1, 9)
        fa, fb = rng.choice([0, 1, 2]), rng.choice([0, 1, 2])
        A = [[([rng.randrange(16) for _ in range(16)], rng.randrange(60, 200)) for _ in range(R)] for _ in range(K)]
        B = [[([rng.randrange(16) for _ in range(16)], rng.randrange(60, 200)) for _ in range(C)] for _ in range(K)]
        out, ovf, _, _ = hw.tile_gemm(A, B, fa, fb)
        assert not ovf
        for r in range(R):
            for c in range(C):
                ref = sum(np.dot(hw.dequant_block(*A[k][r], fa), hw.dequant_block(*B[k][c], fb)) for k in range(K))
                got = hw.fp32_from_bits(out[r][c])
                assert abs(got - ref) <= 1e-5 * max(1.0, abs(ref)) + 2.0 ** -20 * max(
                    hw.ue5m3_value(A[k][r][1]) * hw.ue5m3_value(B[k][c][1]) for k in range(K)) * 4096
