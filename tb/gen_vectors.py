"""Generate RTL test vectors from the bit-exact golden model (model/s1/hw.py).

Writes build/vec/*.hex (one vector per line, fields concatenated MSB-first)
and build/vec/counts.vh with the number of vectors per file.
"""

import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
from s1 import hw  # noqa: E402

OUT = os.path.join(ROOT, "build", "vec")
rng = random.Random(2026)


def pack(fields):
    """fields: list of (value, bits) MSB-first -> hex string."""
    v, n = 0, 0
    for val, bits in fields:
        v = (v << bits) | (val & ((1 << bits) - 1))
        n += bits
    return format(v, "0%dx" % ((n + 3) // 4))


def pack_lanes(vals, bits):
    """lane i at [bits*i +: bits]."""
    v = 0
    for i, x in enumerate(vals):
        v |= (x & ((1 << bits) - 1)) << (bits * i)
    return v


def write(name, lines):
    with open(os.path.join(OUT, name + ".hex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines)


# ---------------------------------------------------------------------------
def gen_bdu(n=6000):
    fmts = [0, 1, 2, 3, 4]
    lines = []
    for t in range(n):
        fa, fb = rng.choice(fmts), rng.choice(fmts)
        if t < 200:     # extremes: max-magnitude codes, extreme scales
            a = [rng.choice([7, 8, 15]) for _ in range(16)]
            b = [rng.choice([7, 8, 15]) for _ in range(16)]
            sa, sb = rng.choice([0, 255]), rng.choice([0, 255])
        else:
            a = [rng.randrange(16) for _ in range(16)]
            b = [rng.randrange(16) for _ in range(16)]
            sa, sb = rng.randrange(256), rng.randrange(256)
        v, e = hw.bdu16(a, b, fa, fb, sa, sb)
        lines.append(pack([(fa, 4), (fb, 4), (sa, 8), (sb, 8),
                           (pack_lanes(a, 4), 64), (pack_lanes(b, 4), 64),
                           (v, 24), (e, 8)]))
    return write("bdu", lines)


def gen_xacc(nseq=500):
    lines = []
    acc = hw.Xacc()
    for s in range(nseq):
        length = rng.randrange(1, 40)
        kind = rng.random()
        prev = None
        for i in range(length):
            first = 1 if i == 0 else 0
            r = rng.random()
            if r < 0.05:
                v, e = 0, rng.randrange(-128, 128)
            elif r < 0.12 and prev is not None:
                v, e = -prev[0], prev[1]            # exact cancellation
            elif kind < 0.3:
                v = rng.randrange(-(1 << 20), 1 << 20)
                e = rng.randrange(-128, 128)       # wild exponents
            else:
                v = rng.randrange(-(1 << 20), 1 << 20) >> rng.randrange(0, 20)
                e = rng.randrange(-40, 10)
            prev = (v, e)
            if first:
                acc.clear()
            acc.add(v, e)
            lines.append(pack([(first, 4), (v, 24), (e, 8),
                               (acc.m, 40), (acc.e, 12), (acc.fp32_bits(), 32)]))
    return write("xacc", lines)


def gen_fwht(n=2000):
    lines = []
    for t in range(n):
        if t < 50:
            x = [rng.choice([32767, -32767]) for _ in range(16)]
        else:
            x = [rng.randrange(-32767, 32768) for _ in range(16)]
        flip = rng.randrange(1 << 16)
        y = hw.fwht16(x, flip)
        lines.append(pack([(flip, 16), (pack_lanes(x, 16), 256), (pack_lanes(y, 20), 320)]))
    return write("fwht", lines)


def gen_rng(steps=300):
    seed = 0x1234ABCD
    st = [hw.lane_seed(seed, i) for i in range(16)]
    lines = [pack([(pack_lanes(st, 32), 512)])]
    for _ in range(steps):
        st = [hw.xorshift32(s) for s in st]
        lines.append(pack([(pack_lanes(st, 32), 512)]))
    with open(os.path.join(OUT, "rng_seed.hex"), "w") as f:
        f.write("%08x\n" % seed)
    return write("rng", lines)


def gen_quant(n=8000):
    lines = []
    cover = {}
    for t in range(n):
        fmt = rng.choice([hw.FMT_INT4, hw.FMT_FP4])
        mode = rng.choice([hw.RND_NEAREST, hw.RND_STOCH])
        r = rng.random()
        if r < 0.02:
            x = [0] * 16
        elif r < 0.05:
            x = [rng.choice([-(1 << 19), (1 << 19) - 1]) for _ in range(16)]
        else:
            # block max spread log-uniformly so every scale mantissa is hit
            amax = max(1, int(2.0 ** rng.uniform(0, 19)))
            if rng.random() < 0.5:
                x = [rng.randint(-amax, amax) for _ in range(16)]
            else:
                x = [max(-amax, min(amax, int(rng.gauss(0, amax / 3)))) for _ in range(16)]
            if rng.random() < 0.2:   # one outlier
                x[rng.randrange(16)] = rng.randrange(-(1 << 19), 1 << 19)
        if t < 300:
            eblk = rng.choice([-128, -60, 40, 127])
        else:
            eblk = rng.randrange(-40, 20)
        rnd = [rng.randrange(1 << 32) for _ in range(16)]
        codes, scale = hw.quant16(x, eblk, fmt, mode, rnd)
        cover[(fmt, scale & 7)] = cover.get((fmt, scale & 7), 0) + 1
        rnd10 = [(w >> 22) & 0x3FF for w in rnd]
        lines.append(pack([(fmt, 4), (mode, 4), (eblk, 8), (pack_lanes(rnd10, 10), 160),
                           (pack_lanes(x, 20), 320), (pack_lanes(codes, 4), 64), (scale, 8)]))
    worst = min(cover.get((f, m), 0) for f in (0, 1) for m in range(8))
    print("quant16 coverage: min vectors per (fmt, scale mantissa) = %d" % worst)
    assert worst >= 100, cover
    return write("quant", lines)


def gen_aacc(nseq=500):
    lines = []
    acc = hw.Aacc()
    for _ in range(nseq):
        length = rng.randrange(1, 60)
        eref = rng.randrange(-38, 35)
        bad = rng.random() < 0.05            # some sequences violate the anchor
        for i in range(length):
            v = rng.randrange(-(1 << 20) + 1, 1 << 20) >> rng.choice([0, 0, 4, 12])
            e = eref - rng.choice([0, 0, 1, 3, 9, 17, 40, 70])
            if bad and rng.random() < 0.2:
                e = min(eref + 1, 127)
                v >>= 6
            acc.add(v, e, eref, first=(i == 0))
            lines.append(pack([(1 if i == 0 else 0, 4), (v, 24), (e, 8), (eref, 8),
                               (acc.acc, 48), (int(acc.ovf), 4),
                               (hw.fx_to_fp32_bits(acc.acc, eref - hw.AACC_G), 32)]))
    return write("aacc", lines)


def gen_tile(ntest=200, R=4, C=4):
    lin, lout = [], []
    for t in range(ntest):
        kb = rng.randrange(1, 13)
        fa, fb = rng.choice([0, 1, 2, 3, 4]), rng.choice([0, 1, 2, 3, 4])
        A = [[([rng.randrange(16) for _ in range(16)], rng.randrange(40, 216)) for _ in range(R)]
             for _ in range(kb)]
        B = [[([rng.randrange(16) for _ in range(16)], rng.randrange(40, 216)) for _ in range(C)]
             for _ in range(kb)]
        out, ovf, axm, bxm = hw.tile_gemm(A, B, fa, fb)
        assert not ovf
        for _ in range(max(0, C - kb)):   # tile ends must be >= C cycles apart (drain)
            lin.append(pack([(0, 20), (0, R * 72 + 32), (0, C * 72 + 32)]))
        for k in range(kb):
            a_bits = pack_lanes([pack_lanes(A[k][r][0], 4) for r in range(R)], 64)
            b_bits = pack_lanes([pack_lanes(B[k][c][0], 4) for c in range(C)], 64)
            lin.append(pack([(1, 4), (1 if k == 0 else 0, 4), (1 if k == kb - 1 else 0, 4),
                             (fa, 4), (fb, 4),
                             (a_bits, R * 64), (pack_lanes([A[k][r][1] for r in range(R)], 8), R * 8),
                             (pack_lanes(axm, 7), 32),
                             (b_bits, C * 64), (pack_lanes([B[k][c][1] for c in range(C)], 8), C * 8),
                             (pack_lanes(bxm, 7), 32)]))
        for c in range(C):
            lout.append(pack([(c, 4), (pack_lanes([out[r][c] for r in range(R)], 32), R * 32)]))
    write("tile_in", lin)
    write("tile_out", lout)
    return len(lin), len(lout)


def main():
    os.makedirs(OUT, exist_ok=True)
    counts = {
        "N_BDU": gen_bdu(),
        "N_XACC": gen_xacc(),
        "N_FWHT": gen_fwht(),
        "N_RNG": gen_rng(),
        "N_QUANT": gen_quant(),
        "N_AACC": gen_aacc(),
    }
    counts["N_TILE_IN"], counts["N_TILE_OUT"] = gen_tile()
    with open(os.path.join(OUT, "counts.vh"), "w") as f:
        for k, v in counts.items():
            f.write("`define %s %d\n" % (k, v))
    print("vectors:", ", ".join("%s=%d" % kv for kv in counts.items()))


if __name__ == "__main__":
    main()
