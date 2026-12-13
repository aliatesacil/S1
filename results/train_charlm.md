# Training with S1 arithmetic: byte-level transformer

4-layer, d=128, 4 heads, context 256, batch 16, 1000 steps, AdamW, same seed and data order.
Corpus: Python standard-library sources (byte level), 95/5 train/val split.
Validation loss in nats per byte (lower is better). Every linear layer runs fwd, dgrad and
wgrad GEMMs in the listed number format; attention softmax/score math stays in floating
point (it runs on the S1 vector unit).

| Recipe | Final val loss | vs FP32 | Bits per byte |
|---|---:|---:|---:|
| fp32 | 1.8421 | - | 2.658 |
| s1 | 1.9140 | +3.9% | 2.761 |
| s1_fp4 | 1.9289 | +4.7% | 2.783 |
| s1_nosr | 1.9185 | +4.1% | 2.768 |
| s1_norot | 1.9291 | +4.7% | 2.783 |
| mxfp4 | 1.9887 | +8.0% | 2.869 |
| fp32_seed1 | 1.8347 | -0.4% | 2.647 |
