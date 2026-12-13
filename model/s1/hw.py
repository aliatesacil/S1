"""Bit-exact golden model of the S1 datapath blocks.

Every function here mirrors one RTL module in ``rtl/`` and is the reference the
RTL testbenches are checked against.  Everything is integer arithmetic on
Python ints so there is no floating-point ambiguity.

Blocks
------
decode_elem   <-> rtl/s1_decode.v    4-bit code -> 5-bit signed integer "q"
bdu16         <-> rtl/s1_bdu16.v     16-lane block dot product with UE5M3 scales
Xacc          <-> rtl/s1_xacc.v      extended-precision block accumulator + FP32 out
fwht16        <-> rtl/s1_fwht16.v    16-point Walsh-Hadamard rotation w/ sign flips
xorshift32    <-> rtl/s1_rng.v       per-lane random source for stochastic rounding
quant16       <-> rtl/s1_quant16.v   block compressor: amax -> scale -> codes

Number system ("S1Q" = S1 quantized block)
------------------------------------------
A block is 16 elements sharing one 8-bit UE5M3 scale.  Every element format
decodes to a small signed integer q in [-16, 15] plus a per-format power-of-two
offset, so a single 5x5-bit integer multiplier serves all formats:

  fmt  name   bits  q                          value of element
  ---  -----  ----  -------------------------  -----------------
  0    INT4   4     sext(code)  (-8..7)        q
  1    FP4    4     E2M1 x 2 -> +-{0,1,2,3,4,6,8,12}   q / 2
  2    INT2S  2     2*code - 3  (-3,-1,1,3)    q / 2
  3    U4     4     code        (0..15)        q          (INT8 low nibble)
  4    S4H    4     sext(code)  (-8..7)        q * 16     (INT8 high nibble)

UE5M3 scale (unsigned, 8 bits, no special values):
  s = 2^(e-15) * (8+m)/8 = (8+m) * 2^(e-18),  e = code[7:3], m = code[2:0]
"""

from __future__ import annotations

# ----------------------------------------------------------------------------
# Element formats
# ----------------------------------------------------------------------------
FMT_INT4, FMT_FP4, FMT_INT2S, FMT_U4, FMT_S4H = 0, 1, 2, 3, 4
FMT_NAMES = {FMT_INT4: "INT4", FMT_FP4: "FP4", FMT_INT2S: "INT2S",
             FMT_U4: "U4", FMT_S4H: "S4H"}
# power-of-two offset of each element format (value = q * 2^off)
FMT_OFF = {FMT_INT4: 0, FMT_FP4: -1, FMT_INT2S: -1, FMT_U4: 0, FMT_S4H: 4}
# E2M1 magnitude codes -> value * 2
FP4_MAG2 = [0, 1, 2, 3, 4, 6, 8, 12]
FP4_MAG2_TO_CODE = {v: i for i, v in enumerate(FP4_MAG2)}


def sext(v: int, bits: int) -> int:
    """Sign-extend the low ``bits`` of v."""
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def to_unsigned(v: int, bits: int) -> int:
    return v & ((1 << bits) - 1)


def decode_elem(code: int, fmt: int) -> int:
    """4-bit code -> q (signed int in [-16, 15]).  Mirrors s1_decode.v."""
    code &= 0xF
    if fmt == FMT_INT4 or fmt == FMT_S4H:
        return sext(code, 4)
    if fmt == FMT_FP4:
        mag = FP4_MAG2[code & 7]
        return -mag if code & 8 else mag
    if fmt == FMT_INT2S:
        return 2 * (code & 3) - 3
    if fmt == FMT_U4:
        return code
    raise ValueError(f"bad fmt {fmt}")


def ue5m3_fields(s: int) -> tuple[int, int]:
    return (s >> 3) & 0x1F, s & 7


def ue5m3_value(s: int) -> float:
    e, m = ue5m3_fields(s)
    return (8 + m) * 2.0 ** (e - 18)


# ----------------------------------------------------------------------------
# BDU16: block dot-product unit
# ----------------------------------------------------------------------------
BDU_V_BITS = 21   # signed width of the scaled block sum
BDU_E_BITS = 8    # signed width of the block exponent


def bdu16(a_codes, b_codes, fmt_a, fmt_b, sa, sb):
    """Dot product of one 16-element block pair.

    Returns (V, E) such that  sum_i a_i*b_i  ==  V * 2^E  exactly, where
      V = (sum_i qa_i*qb_i) * (8+ma)*(8+mb)          (21-bit signed)
      E = ea + eb - 36 + off(fmt_a) + off(fmt_b)     (8-bit signed)
    """
    assert len(a_codes) == 16 and len(b_codes) == 16
    acc = 0
    for ca, cb in zip(a_codes, b_codes):
        acc += decode_elem(ca, fmt_a) * decode_elem(cb, fmt_b)
    ea, ma = ue5m3_fields(sa)
    eb, mb = ue5m3_fields(sb)
    v = acc * (8 + ma) * (8 + mb)
    e = ea + eb - 36 + FMT_OFF[fmt_a] + FMT_OFF[fmt_b]
    assert -(1 << (BDU_V_BITS - 1)) <= v < (1 << (BDU_V_BITS - 1))
    assert -(1 << (BDU_E_BITS - 1)) <= e < (1 << (BDU_E_BITS - 1))
    return v, e


# ----------------------------------------------------------------------------
# XACC: extended-precision accumulator
# ----------------------------------------------------------------------------
XACC_M_BITS = 40      # two's-complement mantissa register width
XACC_E_BITS = 10      # signed exponent register width
XACC_NORM_L = 38      # normalised: significant bits (excluding sign) == 38


def sig_bits(x: int) -> int:
    """Number of significant (non-sign) bits of a two's-complement value."""
    return x.bit_length() if x >= 0 else (~x).bit_length()


def _normalise(m: int, e: int) -> tuple[int, int]:
    if m == 0:
        return 0, 0
    sh = sig_bits(m) - XACC_NORM_L
    if sh > 0:
        return m >> sh, e + sh          # arithmetic shift == floor
    return m << (-sh), e + sh


class Xacc:
    """Accumulates a stream of (V, E) block results.  Mirrors s1_xacc.v.

    State (m, e) holds the value m * 2^e with m either 0 or normalised so that
    sig_bits(m) == 38, i.e. m in [2^37, 2^38) or m in [-2^38, -2^37).
    One accumulate step:
      1. normalise the incoming V (exact left shift)
      2. align: shift the operand with the smaller exponent right (floor)
      3. add (39-bit + sign result)
      4. renormalise (right shift by <=1, or left shift)
    """

    def __init__(self):
        self.m = 0
        self.e = 0

    def clear(self):
        self.m, self.e = 0, 0

    def add(self, v: int, e: int):
        if v == 0:
            return
        mi, ei = _normalise(v, e)
        if self.m == 0:
            self.m, self.e = mi, ei
            return
        ma, ea = self.m, self.e
        if ea >= ei:
            d = min(ea - ei, 63)
            mi >>= d
            et = ea
        else:
            d = min(ei - ea, 63)
            ma >>= d
            et = ei
        s = ma + mi
        self.m, self.e = _normalise(s, et)
        if self.m == 0:
            self.e = 0
        assert -(1 << (XACC_E_BITS - 1)) <= self.e < (1 << (XACC_E_BITS - 1))

    def value(self) -> float:
        return float(self.m) * 2.0 ** self.e

    def fp32_bits(self) -> int:
        return xacc_to_fp32_bits(self.m, self.e)


def xacc_to_fp32_bits(m: int, e: int) -> int:
    """Round-to-nearest-even conversion of m*2^e to IEEE-754 binary32 bits.

    Flush-to-zero below the normal range, +-inf above it.  Mirrors the output
    stage of s1_xacc.v.
    """
    if m == 0:
        return 0
    sign = 1 if m < 0 else 0
    mag = -m if sign else m
    L = mag.bit_length()            # 38, or 39 only for m == -2^38
    sh = L - 24
    mant = mag >> sh
    rem = mag & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (mant & 1)):
        mant += 1
    exp_unb = e + L - 1
    if mant == (1 << 24):
        mant >>= 1
        exp_unb += 1
    biased = exp_unb + 127
    if biased >= 255:
        return (sign << 31) | (0xFF << 23)
    if biased <= 0:
        return sign << 31
    return (sign << 31) | (biased << 23) | (mant & 0x7FFFFF)


# ----------------------------------------------------------------------------
# AACC: anchored fixed-point accumulator (inside the tensor tile)
# ----------------------------------------------------------------------------
AACC_G = 16          # guard bits below the anchor
AACC_W = 48          # accumulator width


class Aacc:
    """Anchored accumulator.  Mirrors s1_aacc.v.

    All block products of one output satisfy e <= eref (eref comes from the
    row/column max block exponents in the tensor descriptors), so
        acc += (v << G) >> (eref - e)          (arithmetic shift == floor)
    and the result is acc * 2^(eref - G).
    """

    def __init__(self):
        self.acc = 0
        self.ovf = False

    def add(self, v: int, e: int, eref: int, first: bool = False):
        d = eref - e
        neg = d < 0
        d = 0 if neg else min(d, 63)
        c = (v << AACC_G) >> d
        if first:
            self.acc, self.ovf = c, neg
        else:
            self.acc += c
            self.ovf |= neg
        assert -(1 << (AACC_W - 1)) <= self.acc < (1 << (AACC_W - 1))


def fx_to_fp32_bits(acc: int, ex: int) -> int:
    """RNE conversion of acc * 2^ex to binary32 bits (FTZ, +-inf on overflow).

    Mirrors s1_fx2fp32.v.
    """
    if acc == 0:
        return 0
    sign = 1 if acc < 0 else 0
    mag = -acc if sign else acc
    L = mag.bit_length()
    if L > 24:
        sh = L - 24
        mant = mag >> sh
        rem = mag & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if rem > half or (rem == half and (mant & 1)):
            mant += 1
    else:
        mant = mag << (24 - L)
    exp_unb = ex + L - 1
    if mant == (1 << 24):
        mant >>= 1
        exp_unb += 1
    biased = exp_unb + 127
    if biased >= 255:
        return (sign << 31) | (0xFF << 23)
    if biased <= 0:
        return sign << 31
    return (sign << 31) | (biased << 23) | (mant & 0x7FFFFF)


def eff_exp(scale: int, fmt: int) -> int:
    """Effective block exponent x = e_scale + off(fmt) (what s1_decode16 emits)."""
    return ((scale >> 3) & 0x1F) + FMT_OFF[fmt]


def tile_gemm(a_blocks, b_blocks, fmt_a, fmt_b):
    """Reference for s1_tile: one R x C output tile over K-blocks.

    a_blocks[k][r] = (codes[16], scale), b_blocks[k][c] = (codes[16], scale).
    Returns (fp32_bits[r][c], ovf, a_xmax[r], b_xmax[c]).
    """
    R, C = len(a_blocks[0]), len(b_blocks[0])
    axm = [max(eff_exp(a_blocks[k][r][1], fmt_a) for k in range(len(a_blocks))) for r in range(R)]
    bxm = [max(eff_exp(b_blocks[k][c][1], fmt_b) for k in range(len(b_blocks))) for c in range(C)]
    out, ovf = [[0] * C for _ in range(R)], False
    for r in range(R):
        for c in range(C):
            acc = Aacc()
            eref = axm[r] + bxm[c] - 36
            for k in range(len(a_blocks)):
                (ca, sa), (cb, sb) = a_blocks[k][r], b_blocks[k][c]
                acc.add(*bdu16(ca, cb, fmt_a, fmt_b, sa, sb), eref, first=(k == 0))
            out[r][c] = fx_to_fp32_bits(acc.acc, eref - AACC_G)
            ovf |= acc.ovf
    return out, ovf, axm, bxm


def fp32_from_bits(b: int) -> float:
    import struct
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


# ----------------------------------------------------------------------------
# FWHT16: Walsh-Hadamard rotation
# ----------------------------------------------------------------------------
FWHT_IN_BITS = 16
FWHT_OUT_BITS = 20


def fwht16(x, flip_mask: int = 0):
    """Unnormalised 16-point Sylvester Walsh-Hadamard transform of D*x.

    D = diag(+-1) from flip_mask (bit i set -> negate x[i]).  The orthonormal
    transform is this result * 1/4, which S1 folds into the block exponent
    (exactly, because 16 is a power of 4).  Inputs are symmetric 16-bit
    (-32767..32767) so every output fits 20-bit signed.  Mirrors s1_fwht16.v.
    """
    assert len(x) == 16
    assert all(-32767 <= xi <= 32767 for xi in x)
    v = [(-xi if (flip_mask >> i) & 1 else xi) for i, xi in enumerate(x)]
    h = 1
    while h < 16:
        for i in range(0, 16, 2 * h):
            for j in range(i, i + h):
                a, b = v[j], v[j + h]
                v[j], v[j + h] = a + b, a - b
        h *= 2
    return v


# ----------------------------------------------------------------------------
# Random source for stochastic rounding
# ----------------------------------------------------------------------------
GOLDEN = 0x9E3779B9


def xorshift32(x: int) -> int:
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= x >> 17
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def lane_seed(seed: int, lane: int) -> int:
    s = (seed + lane * GOLDEN) & 0xFFFFFFFF
    return s if s else 1


# ----------------------------------------------------------------------------
# QUANT16: block compressor
# ----------------------------------------------------------------------------
Q_IN_BITS = 20
RECIP = [round(65536 / (8 + m)) for m in range(8)]   # 2^16 / (8+m)
QMAX = {FMT_INT4: 7, FMT_FP4: 6}
RND_NEAREST, RND_STOCH = 0, 1


def choose_scale(amax: int, eblk: int, fmt: int) -> tuple[int, int]:
    """Smallest UE5M3 scale s with QMAX*s >= amax * 2^eblk.

    Returns (scale_code, k) where k = e - 18 - eblk after clamping e to 0..31.
    Written exactly as the RTL comparator bank evaluates it.
    """
    qmax = QMAX[fmt]
    if amax == 0:
        return 0, 0 - 18 - eblk
    c7 = qmax * 15
    k = -7
    while (c7 << (k + 7)) < (amax << 7):     # smallest k with c7*2^k >= amax
        k += 1
    m = 0
    while ((qmax * (8 + m)) << (k + 7)) < (amax << 7):
        m += 1
    e = k + 18 + eblk
    if e > 31:
        e, m = 31, 7
    elif e < 0:
        e, m = 0, 0
    return (e << 3) | m, e - 18 - eblk


def choose_scale_lzc(amax: int, eblk: int, fmt: int) -> tuple[int, int]:
    """Same result as choose_scale, computed the way the RTL does it.

    Normalise amax to its top 8 bits a8 (128..255) plus a sticky bit, at
    leading-one position p.  Then  C*2^k >= amax  <=>  C*2^j >= a8.sticky with
    j = k - p + 7, and j is always 1 or 2 because C in [48, 105].  So the
    scale search is 16 small constant comparisons instead of a k-loop.
    """
    qmax = QMAX[fmt]
    if amax == 0:
        return 0, 0 - 18 - eblk
    p = amax.bit_length() - 1
    if p >= 7:
        a8 = amax >> (p - 7)
        sticky = 1 if amax & ((1 << (p - 7)) - 1) else 0
    else:
        a8 = amax << (7 - p)
        sticky = 0

    def ge(c):          # c >= a8 + sticky*epsilon
        return c > a8 or (c == a8 and not sticky)

    j = 1 if ge((qmax * 15) << 1) else 2
    m = next(mm for mm in range(8) if ge((qmax * (8 + mm)) << j))
    k = j + p - 7
    e = k + 18 + eblk
    if e > 31:
        e, m = 31, 7
    elif e < 0:
        e, m = 0, 0
    return (e << 3) | m, e - 18 - eblk


def _round_div(t: int, sticky: int, sh: int, mode: int, r: int) -> int:
    """Round non-negative (t + sticky*epsilon) / 2^sh to an integer.

    sticky: 1 if bits below t's LSB were discarded (so t is not exact).
    r     : 10 random bits for stochastic rounding.
    """
    if mode == RND_STOCH:
        # dither uniform in [0, 2^sh) taken from the top bits of r (10 bits)
        dither = (r << sh) >> 10
        return (t + dither) >> sh
    q = t >> sh
    rem = t & ((1 << sh) - 1)
    half = 1 << (sh - 1)
    if rem > half or (rem == half and (sticky or (q & 1))):
        q += 1
    return q


def quant16(x, eblk: int, fmt: int, mode: int = RND_NEAREST, rnd=None):
    """Compress 16 integers (value x_i * 2^eblk) into one S1Q block.

    x    : 16 signed ints, |x| < 2^19 (20-bit two's complement)
    eblk : signed block exponent of the input
    fmt  : FMT_INT4 or FMT_FP4
    mode : RND_NEAREST (ties-to-even) or RND_STOCH
    rnd  : 16 random 32-bit words (one per lane) for stochastic rounding

    Returns (codes[16], scale_code).  Mirrors s1_quant16.v.
    """
    assert fmt in (FMT_INT4, FMT_FP4)
    if rnd is None:
        rnd = [0] * 16
    amax = max(abs(v) for v in x)
    scale, k = choose_scale(amax, eblk, fmt)
    m = scale & 7
    sh = max(k + 7, 0)
    codes = []
    for i, v in enumerate(x):
        sign = 1 if v < 0 else 0
        mag = -v if sign else v
        p = mag * RECIP[m]
        t = p >> sh                          # |y| * 2^9 (floor)
        st = 1 if p & ((1 << sh) - 1) else 0  # sticky: discarded bits
        r = (rnd[i] >> 22) & 0x3FF           # top 10 random bits
        if fmt == FMT_INT4:
            q = min(_round_div(t, st, 9, mode, r), 7)
            code = to_unsigned(-q, 4) if sign else q
        else:
            if t < 1024:                     # |y| < 2   : step 0.5
                h = _round_div(t, st, 8, mode, r)
            elif t < 2048:                   # |y| < 4   : step 1
                h = 2 * _round_div(t, st, 9, mode, r)
            else:                            # |y| >= 4  : step 2
                h = 4 * _round_div(t, st, 10, mode, r)
            h = min(h, 12)
            code = FP4_MAG2_TO_CODE[h] | (sign << 3 if h else 0)
        codes.append(code)
    return codes, scale


def dequant_block(codes, scale, fmt) -> list[float]:
    s = ue5m3_value(scale) * 2.0 ** FMT_OFF[fmt]
    return [decode_elem(c, fmt) * s for c in codes]
