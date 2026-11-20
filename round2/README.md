# Round 2: four hours on sixteen Trainium2 chips

**Result:** 0.6734 bpb and 0.3666 CORE on the final board, **2nd of the 10 finalists** (composite 0.0248, lower is
better). The same code scored 0.6731 and 0.3562 when I trained and scored it on my own server.

## The scored files

| File | SHA-256 |
|---|---|
| `submission/train.py` (1,028,451 bytes) | `82d6e9d15e2b6eea0a93f5cd698e0d5b01315f6beff350fa8e550ad846a19944` |
| `submission/inference.py` | `4a4217976d93bcb7ac4b98f578d779d009bd121e918c9d851887d70643904be9` |

These are byte for byte the files the organizers trained and scored. Launch (also in `submission/LAUNCH.txt`), next
to the starter kit's `round2/prepare.py`:

```bash
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --preset r2-cand-f39
```

`train.py` is one file with many switches; the scored code had a 1 MiB limit. The preset `r2-cand-f39` turns on 87
of them:

- [RECIPE.md](RECIPE.md) lists each switch with the help text the parser declares for it. Ids such as `R2-K146`
  inside the help texts are my experiment numbers.
- [PRESET.txt](PRESET.txt) gives the same switches as one command line.
- [../docs/TECHNIQUES.md](../docs/TECHNIQUES.md) explains the methods, and [../docs/CODE-MAP.md](../docs/CODE-MAP.md)
  gives the line numbers of each.

## What one run does

- Trains 11,330 steps of 1,048,576 tokens (11.88B tokens) in 14,135 s, at 842k tokens/s.
- Keeps an n-gram table (280M rows x 256 values, 143 GB) and a sign memory (10 billion rows x 64 bits, 80 GB) in host
  memory, and trains both by gradient.
- Scans the training shards once for passages seen six or seven times and stores them (up to 1.07 GB).
- Mixes question layouts and bracket documents cut from the corpus's own text into the stream (about 2.5% of
  characters), with answer tokens weighted 12x.
- Saves a 121 GB checkpoint: the network, the table at 4 bits per value, the memory, and the passage store.
  `inference.py` loads it for the competition's scorer.

## Results

[results/](results/) holds every run the harness scored for me, the matched pairs, the per-task scores, the five
runs of the final code and the final board. [../docs/RESULTS.md](../docs/RESULTS.md) describes each file and what
the numbers show.
