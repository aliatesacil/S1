# Training with S1 arithmetic: byte-level transformer

4-layer, d=128, 4 heads, context 256, batch 16, 1000 steps, AdamW, same seed and data order.
Corpus: Python standard-library sources (byte level), 95/5 train/val split.
Validation loss in nats per byte (lower is better). Every linear layer runs fwd, dgrad and
wgrad GEMMs in the listed number format; attention softmax/score math stays in floating
point (it runs on the S1 vector unit).


Recipes: `fp32` reference; `s1` = S1 default (INT4 + H16 + UE5M3/16 in all three GEMMs,
stochastic rounding of gradients, random-sign H16 on wgrad, BF16 master weights with
stochastic rounding, LM head in block INT8); `s1_fp4` = same with FP4 elements; `s1_nosr` =
no stochastic rounding; `s1_norot` = no Hadamard rotation; `s1_fp32m` = S1 GEMMs with FP32
master weights (isolates the BF16-master cost); `mxfp4` = naive OCP-MX-style FP4 (power-of-two
scale per 32, nearest rounding, no rotation, FP32 master); `fp32_seed1` = FP32 with another
seed (run-to-run noise).

| Recipe | Final val loss | vs FP32 | Bits per byte |
|---|---:|---:|---:|
| fp32 | 1.8421 | - | 2.658 |
| fp32_seed1 | 1.8347 | -0.4% | 2.647 |
| s1 | 1.9140 | +3.9% | 2.761 |
| s1_fp32m | 1.9164 | +4.0% | 2.765 |
| s1_fp4 | 1.9289 | +4.7% | 2.783 |
| s1_nosr | 1.9185 | +4.1% | 2.768 |
| s1_norot | 1.9291 | +4.7% | 2.783 |
| mxfp4 | 1.9887 | +8.0% | 2.869 |
