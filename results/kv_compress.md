# Reasoning compression: KV-cache experiment

Model: FP32 byte-level transformer from `train_charlm.py` (4 layers, head_dim 32,
context 256). The KV cache is emulated per (query, key) pair: a key/value's storage
format depends on its age, as the S1 Reasoning Compression Engine stores it.
Tier boundaries at this context: newest 16 tokens INT8, ages 16-63 INT4, older INT2S.
Bits/elem = stored bits per cached K/V element including the UE5M3 scale byte
(0.5 bit/elem), averaged over all (query, key) pairs and counting evicted tokens as 0.

| Cache format | Val loss (nats/byte) | vs BF16 | Bits / elem | Compression vs BF16 |
|---|---:|---:|---:|---:|
| BF16 cache (reference) | 1.8546 | +0.00% | 16.00 | 1.0x |
| INT8 everywhere | 1.8546 | +0.00% | 8.50 | 1.9x |
| INT4, no rotation | 1.8699 | +0.83% | 4.50 | 3.6x |
| INT4 + Hadamard | 1.8725 | +0.96% | 4.50 | 3.6x |
| INT2S, no rotation | 2.0968 | +13.06% | 2.50 | 6.4x |
| INT2S + Hadamard | 2.1245 | +14.56% | 2.50 | 6.4x |
| Tiered 8/4/2 | 1.8594 | +0.26% | 3.86 | 4.1x |
| Tiered 8/4/2 + Hadamard | 1.8589 | +0.23% | 3.86 | 4.1x |
| Tiered 8/4 | 1.8557 | +0.06% | 4.98 | 3.2x |
| Eviction only, keep 75% (accumulated score) | 1.8911 | +1.97% | 12.06 | 1.3x |
| Eviction only, keep 75% (mean score) | 1.8762 | +1.17% | 12.06 | 1.3x |
| Eviction only, keep 50% (accumulated score) | 2.0020 | +7.95% | 8.09 | 2.0x |
| Eviction only, keep 50% (mean score) | 1.9697 | +6.21% | 8.09 | 2.0x |
| Tiered 8/4/2 + keep 75% (mean score) | 1.8837 | +1.57% | 3.07 | 5.2x |
| Tiered 8/4/2 + keep 50% (mean score) | 1.9855 | +7.06% | 2.28 | 7.0x |
