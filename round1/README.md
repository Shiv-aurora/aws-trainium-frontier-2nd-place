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
