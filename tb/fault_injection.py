"""Fault injection: check that the testbenches catch deliberate RTL bugs.

Each fault edits one line of a copy of the RTL; the listed testbench must FAIL
on the faulty copy.  Run after `make vectors`:   python3 tb/fault_injection.py
"""

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TB_DEPS = {
    "bdu16": ["s1_bdu16.v", "s1_decode16.v", "s1_decode.v"],
    "aacc": ["s1_aacc.v", "s1_fx2fp32.v"],
    "xacc": ["s1_xacc.v"],
    "fwht16": ["s1_fwht16.v"],
    "rng": ["s1_rng.v"],
    "quant16": ["s1_quant16.v"],
    "tile": ["s1_tile.v", "s1_decode.v", "s1_decode16.v", "s1_bdu16.v", "s1_aacc.v", "s1_fx2fp32.v"],
}

# (description, file, original text, faulty text, testbenches that must fail)
FAULTS = [
    ("reciprocal ROM entry 5041 -> 5040", "s1_quant16.v", "recip = 14'd5041;", "recip = 14'd5040;", ["quant16"]),
    ("sticky bit dropped from nearest-even rounding", "s1_quant16.v",
     "((rem == half) && (st || q0[0]))", "((rem == half) && q0[0])", ["quant16"]),
    ("UE5M3 scale search: sticky ignored", "s1_quant16.v",
     "wire        sticky = p_ge7 && ((amax1 & lowm) != 20'd0);", "wire        sticky = 1'b0;", ["quant16"]),
    ("INT8 high-nibble exponent offset 4 -> 3", "s1_decode16.v", "3'd4:       off = 7'sd4;",
     "3'd4:       off = 7'sd3;", ["bdu16", "tile"]),
    ("FP4 decode: 6 -> 7", "s1_decode.v", "3'd5: mag = 5'd6;", "3'd5: mag = 5'd7;", ["bdu16", "tile"]),
    ("BDU exponent bias 36 -> 35", "s1_bdu16.v", "- 8'sd36;", "- 8'sd35;", ["bdu16"]),
    ("AACC arithmetic shift made logical", "s1_aacc.v", "(vx <<< G) >>> dsh", "(vx <<< G) >> dsh", ["aacc", "tile"]),
    ("FP32 converter rounds ties up", "s1_fx2fp32.v", "((rem == half) && mant0[0])", "(rem == half)",
     ["aacc"]),
    ("XACC FP32 view rounds ties up", "s1_xacc.v", "((rem == half) && mant0[0])", "(rem >= half)", ["xacc"]),
    ("XACC alignment shift saturates at 31", "s1_xacc.v", "(dabs > 12'd63) ? 6'd63", "(dabs > 12'd31) ? 6'd31",
     ["xacc"]),
    ("FWHT butterfly operand order swapped", "s1_fwht16.v", "assign l3[i] = l2_r[i-4] - l2_r[i];",
     "assign l3[i] = l2_r[i] - l2_r[i-4];", ["fwht16"]),
    ("xorshift shift 17 -> 15", "s1_rng.v", "(x1 >> 17)", "(x1 >> 15)", ["rng"]),
]


def run_tb(tb, rtl_dir, workdir):
    exe = os.path.join(workdir, "sim_" + tb)
    srcs = [os.path.join(ROOT, "tb", "tb_%s.v" % tb)] + [os.path.join(rtl_dir, f) for f in TB_DEPS[tb]]
    subprocess.run(["iverilog", "-g2012", "-I", os.path.join(ROOT, "build", "vec"), "-o", exe] + srcs,
                   check=True, capture_output=True)
    out = subprocess.run(["vvp", "-n", exe], cwd=os.path.join(ROOT, "tb"), capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.startswith("tb_")]
    return line[-1] if line else "no result"


def main():
    ok = True
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for desc, fname, orig, bad, tbs in FAULTS:
            rtl = os.path.join(tmp, "rtl")
            if os.path.exists(rtl):
                shutil.rmtree(rtl)
            shutil.copytree(os.path.join(ROOT, "rtl"), rtl)
            path = os.path.join(rtl, fname)
            src = open(path).read()
            if src.count(orig) != 1:
                print("cannot apply fault '%s' (pattern found %d times)" % (desc, src.count(orig)))
                ok = False
                continue
            open(path, "w").write(src.replace(orig, bad))
            for tb in tbs:
                res = run_tb(tb, rtl, tmp)
                caught = "FAIL" in res
                ok &= caught
                rows.append((desc, tb, caught, res))
                print("%-48s tb_%-8s %s   [%s]" % (desc, tb, "caught" if caught else "MISSED", res))
    print("all faults detected" if ok else "SOME FAULTS WERE NOT DETECTED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
