# Round 1: thirty minutes on one Trainium2 chip

Round 1 scored bpb only: one Trainium2 chip, a 30-minute training budget, held-out ClimbMix text.

**Result:** 0.9508 bpb, **6th** on the final board.

## The file

| File | SHA-256 |
|---|---|
| `submission/train.py` (924,274 bytes) | `c924a4a29e612b03d3e74342f4c6c069aa70448b315f48390f2d2cafcc69a75b` |

This package (`--f278`) scored 0.9446 on the public validation set on my machine. The held-out score ran about
0.006 above my local number on every pair I checked, which matches the board's 0.9508.

Launch (also in `submission/LAUNCH.txt`), next to the starter kit's `round1/prepare.py`:

```bash
NEURON_LOGICAL_NC_CONFIG=1 torchrun --standalone --nproc_per_node=8 train.py --device-type neuron --no-eval-public --f278
```

`--f278` expands to 65 measured switches, listed in [PRESET.txt](PRESET.txt).

## What it is

- **Model.** A depth-8, width-768 transformer with a ReLU² MLP of ratio 10, XSA, document masking, partial rotary
  embeddings, and a small hashed n-gram table (131,072 rows, orders 2 and 3) gated on the block input. Muon + AdamW,
  196,608-token batches, an exponential moving average of the weights for the final model.
- **Speed.** Throughput was most of the game in Round 1. It rose from 94k to 338k tokens/s while the model grew, and
  reached about 362k in this package. [../docs/THROUGHPUT.md](../docs/THROUGHPUT.md) lists the changes that got it
  there, each measured on its own.
- **NKI kernels.** The package holds 45 hand-written NKI kernels for the block's forward and backward, the loss head,
  the embedding gradient and the optimizer, some with FP8 weight-gradient matmuls. They are indexed in
  [KERNELS.md](KERNELS.md).

Much of what carried into Round 2 was learned here: one compiled program per block, the embedding gradient by
`index_add_`, a fused Q/K/V projection, and the habit of measuring one change at a time.

## What did not work

Each row is a full 30-minute run against a matched base, scored on the public validation set on my machine. A positive
Δ bpb is worse. The same code and seed repeated to about 0.0003 bpb. Across seeds, the standard deviation was 0.0003
to 0.0016, so differences under about 0.003 are not resolved.

| Change | Δ bpb | Note |
|---|---:|---|
| **Learning rates and schedule** | | |
| all learning rates x1.3 | +0.0067 | batches of 65,536 tokens |
| all learning rates x1.15 | +0.0060 | |
| all learning rates x0.85 | +0.0074 | the default rates sat at the optimum |
| AdamW-group learning rates x1.41 | +0.0046 | the mid-run gap overstated the final one by 20-30% |
| Muon learning rate 0.030 instead of the tuned value | +0.0053 | |
| Muon cooldown over 90% of the run, learning-rate floor 0 | +0.0042 | lower training loss, higher bpb |
| Muon cooldown over 60%, all learning rates x0.9 | +0.0077 | bundled |
| shorter warmups (momentum 90 steps, learning rate 10) | +0.0071 | |
| longer momentum warmup (360 steps) | +0.0017 | |
| 1-sqrt cooldown | +0.0015 | bundled with a kernel change |
| learning-rate floor 0.20 with an EMA half-life of 400 | +0.004 | |
| **Batch and size** | | |
| batches of 393k tokens instead of 262k | +0.0060 | |
| batches of 131k tokens instead of 196k | +0.0010 | |
| MLP ratio 12 instead of 8 | +0.0022 | |
| MLP ratio 6 instead of 8 | +0.0053 | despite 5.7% more speed |
| MLP ratio 11 instead of 10 | +0.0032 | |
| width 1152 with MLP ratio 4 | +0.011 | too slow for its size |
| width 896 | +0.0060 | |
| depth 6 | +0.0101 | scored from the saved checkpoint |
| **Architecture** | | |
| multi-token prediction head (weight 0.1) | +0.0372 | 5.8% slower |
| U-Net skips | −0.0004 / +0.0036 | two pairs |
| backout at layer 5 | +0.0005 | |
| gated previous-token mix | +0.0005 | |
| parallel attention and MLP | - | 21% slower in a probe; the full run did not start |
| conditional-computation MLP | +0.14 | 14% fewer FLOPs per token, but each step 3.9x slower; against an earlier run of its base |
| three replacements for Muon's update | +0.039 to +0.069 | against earlier runs of their base |
| **The n-gram table** | | |
| one more bigram table | −0.0002 | tie |
| wider n-gram embedding (192) | +0.0010 | lower training loss: the extra capacity memorized |
| n-gram orders 2, 3, 4, 5 | +0.0016 | |
| 8,192 buckets; 262,144 buckets | −0.0005 / 0.0000 | two pairs on different bases; no gain |
| weight decay 0.03 on the table | +0.0012 | the best value was about 0.005 |
| **Data** | | |
| unseen documents saved for the end of training | +0.0023 | |
| reshuffled second-epoch replay | +0.0013 | |
| long documents packed as pieces | +0.0026 | |
| evaluator-style continuous rows instead of whole-document rows | +0.0041 | |
| seed picked by its early training loss | +0.0001 | it led by 0.009 nats early |
| **Kernels and numerics** | | |
| FP8 in the forward MLP | +0.0006 | |
| NKI block backward | +0.0004 | mean of three seed pairs, though 4% more steps |
| fused output head, soft-cap and cross-entropy | +0.0016 | 10% faster |
| fused MLP kernel | - | half the compiler's speed |
| two other NKI MLP kernels | - | 5-6% slower |
| compiler flags -O2 and -O3 | - | no faster |
| designs that never trained | - | one program needed 25.6M instructions, over the compiler's limit; others compiled for longer than the 900 s start-up allowance |
