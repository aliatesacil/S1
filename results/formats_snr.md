# Number-format study: signal-to-noise ratio (dB, higher is better)

Each tensor is compressed and decompressed; SNR = 10 log10(signal / error energy).
Blocks run along the last dimension (the GEMM reduction dimension). +H16 = 16-point
Walsh-Hadamard rotation before compression, as the S1 compressor applies it.
Every 6 dB is one bit of effective precision.

| Format | bits/elem | Gaussian | Laplace | Student-t (3) | Outlier channels | Model weights | Model activations | Model gradients |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MXFP4 (OCP: FP4, /32, E8M0) | 4.25 | 18.77 | 17.94 | 16.92 | 15.21 | 18.74 | 18.06 | 18.10 |
| NVFP4-like (FP4, /16, E4M3) | 4.50 | 20.44 | 20.66 | 20.85 | 20.92 | 20.34 | 20.45 | 20.67 |
| S1 FP4 (/16, UE5M3) | 4.50 | 19.98 | 20.01 | 19.99 | 19.73 | 19.90 | 19.86 | 20.08 |
| S1 FP4 + H16 | 4.50 | 19.97 | 19.89 | 19.66 | 18.41 | 19.97 | 19.86 | 19.87 |
| S1 INT4 (/16, UE5M3) | 4.50 | 20.64 | 19.17 | 18.22 | 17.90 | 20.99 | 19.42 | 20.40 |
| **S1 INT4 + H16 (default)** | 4.50 | 20.65 | 20.99 | 21.60 | 24.38 | 20.65 | 20.92 | 20.96 |
| INT4 /16 pow2 scale + H16 | 4.50 | 17.63 | 18.09 | 18.70 | 21.49 | 17.76 | 17.98 | 18.06 |
| S1 INT2S + H16 (KV, oldest tier) | 2.50 | 7.51 | 7.84 | 8.39 | 10.61 | 7.51 | 7.77 | 7.81 |
| S1 INT8 (/16, UE5M3) | 8.50 | 45.87 | 44.33 | 43.02 | 40.89 | 46.23 | 44.75 | 45.18 |
