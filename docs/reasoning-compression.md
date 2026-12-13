# Compressing reasoning: the S1 Reasoning Compression Engine

## 1. Why the KV cache is the thing to compress

A reasoning model "thinks" by generating long token sequences, often thousands to tens of
thousands of tokens before the answer. Each generated token must read the key and value
vectors of every earlier token. That **KV cache** is the model's working memory for the
chain of thought, and on a low-cost device it is the bottleneck:

| 8B-class model (GQA, 8 KV heads × 128) | 4K-token thought | 32K-token thought |
|---|---:|---:|
| Weights, S1Q4 | 5.0 GB | 5.0 GB |
| KV cache, BF16 | 0.54 GB | **4.29 GB** |
| KV share of DRAM traffic per token | 10 % | **46 %** |

At 32K tokens the cache is as large as the weights and nearly half of all DRAM traffic. The
weights are already 4-bit. Compressing them further with entropy coding gains only 3–8 %
(4-bit codes carry 3.6–3.9 bits of entropy), so S1 spends its "compression effort" on the
reasoning memory instead.

## 2. What the RCE does

The Reasoning Compression Engine manages the KV cache as **paged, compressed, ageing**
memory. It sits between the attention datapath and DRAM.

```
 new K,V (per token, per layer)
        |
        v
 [ RCU: (optional H16 rotation) -> compress ]  --> INT8 page (newest window)
                                                         |  ages past W8
                                                         v
                                       [ RCU: re-compress ] --> INT4 page
                                                         |  ages past W4
                                                         v
                                       [ RCU: re-compress ] --> INT2S page  (2.5 bits/elem)
                                                         |
                                     optional: evict least-attended old pages

 attention datapath: reads pages in their stored format (all formats decode to 5-bit q)
                     and accumulates per-token attention mass for the eviction policy
```

| Mechanism | Hardware | Default |
|---|---|---|
| **Paging** | pages of 16 tokens × all KV heads of one layer; page table in L2; DMA gathers pages | on |
| **Precision tiering by age** | background re-compression through the cluster RCUs (INT8 → INT4 → INT2S, block of 16 along head_dim + UE5M3 scale) | on: W8 = 128, W4 = 1024 tokens |
| **Rotation** | H16 along head_dim on append; Q rotated on the fly; V's rotation folded into the output projection | per-model option (see §4) |
| **Attention-mass tracking** | 16-bit saturating counter per token per KV head, updated from softmax output; birth step per page | on |
| **Eviction** | keep the recent window, then old pages ranked by *mean* attention mass (mass ÷ age); page freed to the allocator | off by default; budget per sequence |

Because every element format decodes to the same 5-bit integer, a single attention GEMM
reads INT8, INT4 and INT2S pages at full rate. No unpacking pass is needed, and the
compressed cache is the cache the datapath computes on.

## 3. Measured: quality versus bits

`model/experiments/kv_compress.py` loads the trained FP32 byte-level model and replays the
validation set with the KV cache emulated exactly per (query, key) pair: a key's stored format
depends on its age at the moment it is read, as the RCE would store it. Tier windows are scaled
to the 256-token context: newest 16 tokens INT8, ages 16–63 INT4, older INT2S.

| Cache format | Val loss (nats/byte) | vs BF16 | Bits / elem | Compression |
|---|---:|---:|---:|---:|
| BF16 (reference) | 1.8546 | – | 16.00 | 1.0× |
| INT8 everywhere | 1.8546 | +0.00 % | 8.50 | 1.9× |
| INT4 everywhere | 1.8699 | +0.83 % | 4.50 | 3.6× |
| INT2S everywhere | 2.0968 | +13.06 % | 2.50 | 6.4× |
| **Tiered 8/4/2 by age** | **1.8594** | **+0.26 %** | **3.86** | **4.1×** |
| Tiered 8/4 by age | 1.8557 | +0.06 % | 4.98 | 3.2× |
| Eviction only, keep 75 %, accumulated mass (H2O-style) | 1.8911 | +1.97 % | 12.06 | 1.3× |
| Eviction only, keep 75 %, mean mass | 1.8762 | +1.17 % | 12.06 | 1.3× |
| Eviction only, keep 50 %, mean mass | 1.9697 | +6.21 % | 8.09 | 2.0× |
| Tiered 8/4/2 + keep 75 % (mean) | 1.8837 | +1.57 % | 3.07 | 5.2× |

(Full table including the rotation variants: `results/kv_compress.md`.)

What the data says:

1. **Recent tokens need precision; old tokens need presence.** Compressing *every* token to
   2 bits costs 13 % loss. Compressing only the tokens older than 64 positions to 2 bits costs
   0.26 %, even though most (query, key) pairs fall in the 2-bit tier. Tiering by age is the
   core mechanism of the RCE.
2. **Eviction is expensive at this scale.** Dropping tokens hurts more than storing them in
   2 bits: keeping 75 % of the tokens costs more loss than tiering at 4× compression.
   Normalising the attention score by age ("mean mass") is clearly better than the
   accumulated-mass rule of H2O-style eviction, which favours early tokens simply because more
   queries have seen them. The RCE therefore uses mean mass, and eviction is opt-in.
3. **Rotation does not help the KV cache of this model.** INT4 with or without Hadamard
   rotation is within 0.13 %. The keys of this small model have no strong outlier channels
   (measured: the largest per-channel RMS of K is at most 2.1× the median, in every head).
   Rotation is kept as a per-model switch, for models whose calibration shows outlier
   channels in K.

Caveat: this is a 4-layer model at 256 tokens. Attention in long (32K) reasoning traces is
generally sparser, which favours eviction more than measured here. The tier windows and
budgets are runtime parameters so they can be tuned per model.

## 4. What it buys on S1

From `results/perf.md` (LPDDR4X, 34 GB/s; tier windows W8 = 128, W4 = 1024):

| 8B model, 32K-token reasoning trace | KV cache | bits/elem | decode tokens/s |
|---|---:|---:|---:|
| BF16 cache | 4.29 GB | 16.0 | 3.1 |
| S1Q4 everywhere | 1.21 GB | 4.5 | 4.8 |
| **RCE tiered** | **0.69 GB** | **2.58** | **5.3** |
| RCE tiered + keep 75 % | 0.53 GB | 1.97 | 5.4 |

| 3B model, 8K tokens per trace | KV cache | aggregate tokens/s |
|---|---:|---:|
| 4 parallel traces, BF16 | 3.76 GB | 18.9 |
| 4 parallel traces, RCE tiered | 0.66 GB | 41.0 |
| 16 parallel traces, BF16 | 15.0 GB | does not fit in 16 GB |
| **16 parallel traces, RCE tiered** | **2.64 GB** | **93.9** |

Parallel reasoning (sampling several chains of thought and voting, tree search, multiple
agents) multiplies the KV cache, not the weights. That is where compressed reasoning memory
pays off most: it decides whether the workload fits on an affordable device at all.

## 5. Hardware cost

The RCE reuses the cluster RCUs for all compression; it adds only control and bookkeeping:

| Item | Size |
|---|---|
| Page table (256K pages × 4 B: 128K live tokens of an 8B-class model) | 1 MB of the 4 MB L2 |
| Attention-mass counters (16-bit per token per KV head, for 32K × 8 heads × 32 layers) | 16 MB in DRAM, cached per active page |
| Re-compression bandwidth (worst case, every token crosses two tiers once) | < 1 % of RCU throughput during decode |
| Control (allocator, ageing scheduler) | microcoded on a cluster sequencer |

## 6. Interface

| Command | Effect |
|---|---|
| `KV_APPEND seq, layer, k, v` | compress (and optionally rotate) one token's K/V into the newest page |
| `ATTN q, seq, layer, out` | attention over all live pages of a sequence, any mix of formats; updates mass counters |
| `KV_AGE seq` | re-compress pages that crossed a tier boundary (normally automatic) |
| `KV_POLICY seq, W8, W4, keep, score` | per-sequence tiering windows, eviction budget and score rule |
| `KV_FORK seq, new` / `KV_FREE seq` | copy-on-write fork for parallel reasoning branches; release pages |

`KV_FORK` lets parallel reasoning branches share their common prefix pages, so a tree of
thoughts costs only the divergent suffixes.
