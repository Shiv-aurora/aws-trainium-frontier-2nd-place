# AWS Trainium Frontier: 2nd place

**Training a language model from scratch in four hours on sixteen Trainium2 chips.**

![Round 2: 2nd of 10](https://img.shields.io/badge/Round_2-2nd_of_10_finalists-2a78d6)
![Hardware: 16 Trainium2](https://img.shields.io/badge/hardware-trn2.48xlarge_%C2%B7_16_Trainium2-555555)
![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-555555)

This is my entry to the AWS Trainium Frontier Competition (September to November 2026). Every entrant trained a
language model from random weights on Trainium2 within a fixed time and was scored on the result. This repository
holds the exact Round 2 files the organizers trained and scored, my Round 1 package, the scores of every run I
sent, and matched-pair measurements of what each part of the recipe changed.

| | Round 1 | Round 2 |
|---|---|---|
| Hardware | 1 Trainium2 chip | one trn2.48xlarge: 16 Trainium2 chips, 64 ranks |
| Time budget | 30 minutes | 4 hours |
| Scored on | bits per byte (bpb) on held-out text | bpb, and CORE: centered accuracy on 22 few-shot tasks |
| Model | 8 x 768 transformer + hashed n-gram table | 24 x 1536 transformer (832M) + 225 GB of tables in host memory |
| Training speed | about 362k tokens/s | 842k tokens/s, 42% of peak bf16 FLOPs |
| Result | 0.9508 bpb, **6th** | 0.6734 bpb, 0.3666 CORE, **2nd of 10** |

**Paper.** *Dissociating Held-Out Loss and Few-Shot Accuracy in Small-Budget Language Model Pretraining*
(Shivam Arora, Villanova University), arXiv preprint, December 2026. The paper uses the matched pairs in this
repository to show that host-memory tables lower bpb without changing CORE, while format-aligned data raises CORE at
constant bpb.

Lower bpb is better; higher CORE is better. Round 2 ranked the finalists on a composite of the two scores (lower
is better): mine was 0.0248.

<p align="center">
  <img src="assets/fig0_final_board.png" alt="The ten Round 2 finalists by validation bpb and CORE; this entry is second" width="760">
  <br>
  <sub>The final Round 2 board. No entry beat this one on both scores at once.</sub>
</p>

## Main findings

- **Host-memory tables lowered bpb without a detectable change in CORE.** The server has 2 TiB of DRAM that standard
  training leaves idle. I used it for tables
  trained by the loss gradient: a 143 GB n-gram embedding table and an 80 GB memory of ten billion rows. Widening the
  table's rows lowered bpb by 0.009 and adding the memory by 0.023; CORE changed by −0.001 and −0.004.
- **Format-aligned text raised CORE without changing bpb.** Laying out about 2.5% of the corpus's own text the way few-shot evaluations lay out
  questions, with answer tokens weighted 12x in the loss, raised CORE by 0.066 to 0.076 in four pairs of runs,
  with bpb within 0.002. Four tasks with short, fixed-format answers account for 93-98% of that gain.
- **Changes to the network moved both.** More tokens, document masking and the model's shape moved bpb and CORE
  together. Within each class, the slope of the CORE change on the bpb change is +0.04 (95% interval −0.46 to +0.54)
  for ten table changes, against −0.83 (−1.11 to −0.55) for two 12-layer pairs that differ only in their token
  budget. Ten network changes give −1.30 (−1.60 to −1.00), but three large regressions drive that number.
- **Single runs are noisy.** The same code scored between 0.349 and 0.367 CORE across four scored runs, so one pair
  of runs cannot resolve a CORE change below about 0.022. I judged changes on full four-hour runs, with that noise in
  view.
- **Most of what I tried did not help.** More of each working component, more recall, data selection, other constructed text,
  and changes to the network and optimizer: [docs/RESULTS.md](docs/RESULTS.md#what-did-not-work) lists each one against a
  matched base, with the causes of the clear losses.

<p align="center">
  <img src="assets/fig1_loss_vs_answers.png" alt="Change in bpb against change in CORE for matched pairs of full runs" width="860">
  <br>
  <sub>Each point is a pair of full four-hour runs that differ by one component. Open circles also change a second
  component; open squares are the third-place entry's own published numbers.</sub>
</p>

## What is in this repository

```
round2/
  submission/        the exact scored files: train.py, inference.py, SHA256SUMS, LAUNCH.txt
  RECIPE.md          all 87 switches of the scored preset, with the help text train.py declares for each
  PRESET.txt         the same switches as one command line
  results/           every scored run, matched pairs, what did not work, per-task scores, the noise runs, the board
round1/
  submission/        the Round 1 package (one chip, 30 minutes)
  KERNELS.md         index of the 45 NKI kernels in it
  PRESET.txt         the switches its preset expands to
docs/
  TECHNIQUES.md      how each part of the recipe works
  RESULTS.md         what each part changed, the noise, and everything that did not work
  THROUGHPUT.md      how the step got fast on Trainium2
  CODE-MAP.md        where each technique lives in train.py, by line
scripts/             rebuild RECIPE.md, PRESET.txt, CODE-MAP.md, KERNELS.md, the figures and the result tables
assets/              the figures
```

The training script is one file of 16,532 lines because the scored code had a 1 MiB limit. Start with
[docs/TECHNIQUES.md](docs/TECHNIQUES.md), then use [docs/CODE-MAP.md](docs/CODE-MAP.md) to find each part in the code.

## The recipe on one screen

- **Network.** A dense transformer: 24 layers of width 1536, 12 heads of 128, ReLU² MLP, rotary embeddings,
  QK-norm, a shared value-embedding table, logit soft-cap 15. 832M parameters. Exclusive self-attention (XSA) in
  every layer; attention kept inside each document.
- **Optimizer.** Muon for the hidden matrices and AdamW for the rest, with nanochat's rules for learning rates and
  weight decay. Batches of 1,048,576 tokens; 11.9B tokens in four hours.
- **A schedule in seconds.** Every schedule keys on elapsed time, not steps, so the warm-down ends when the four hours
  do, whatever the machine's speed that day.
- **Parameters in host memory.**
  - An n-gram embedding table of 280M rows, read through hashes of each token's last 2 and 3 tokens and added to the
    attention values of four layers. Trained with a row-wise adaptive update on the host. 143 GB in bf16 while
    training, 36 GB at 4 bits in the checkpoint.
  - A one-touch sign memory of ten billion rows of 64 sign bits, keyed on the last 8 tokens. A row whose two halves
    agree is a hit, so it stores no tags. Rows are overwritten with gradient signs once per step.
  - A store of passages the training text repeats (up to 1.07 GB), mixed into the loss as a learned copy distribution.
- **Format-aligned text from the corpus itself.** Question-and-answer pairs found in training documents, laid out as
  few-shot documents (2% of characters); bracket runs cut from training documents into input/output pairs (last
  quarter of the run); answer tokens weighted 12x. No evaluation data and no generated text.
- **Speed.** One compiled program per block, a flat optimizer sharded over 64 ranks, and every piece of host work
  (tokenizing, table reads and updates, the checkpoint pack) overlapped with device work. All matmuls in bf16.

## Results

| The final recipe, trained and scored by | bpb | CORE |
|---|---|---|
| the competition's harness (the leaderboard row) | 0.6734 | 0.3666 |
| the harness, three more runs of the same code | 0.6818 to 0.6819 | 0.3493 to 0.3544 |
| my own server, same evaluation code | 0.6731 | 0.3562 |

For scale: the competition's starter model scores about 0.797 bpb and 0.208 CORE (as measured by the third-place
entrant), and my first full four-hour run scored 0.724 and 0.284.

[docs/RESULTS.md](docs/RESULTS.md) has every matched pair, the per-task breakdown, the noise analysis and every change
that did not work, each against a matched base. The raw numbers are in [round2/results/](round2/results/).

## Running it

The scored code expects the competition's environment: the organizers' starter kit (its `prepare.py`, tokenizer and
ClimbMix shards), which is not included here.

```bash
# Round 2: one trn2.48xlarge, next to the kit's round2/prepare.py
cd round2/submission
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --preset r2-cand-f39

# Round 1: one Trainium2 chip, next to the kit's round1/prepare.py
cd round1/submission
NEURON_LOGICAL_NC_CONFIG=1 torchrun --standalone --nproc_per_node=8 train.py --device-type neuron --no-eval-public --f278
```

- **Software** on the Round 2 machine: Deep Learning AMI Neuron (Ubuntu 24.04), PyTorch 2.11, torch-neuronx 2.11.3,
  neuronx-cc 2.26.6360.0, NKI 0.5.0, Neuron runtime 2.34.10.
- **Memory.** Round 2 sizes its tables to the host's free memory at start-up and needs the whole machine: about 225
  GB of tables in DRAM, and about 121 GB of disk for the checkpoint.
- **Check the files** against the scored ones:

```bash
cd round2/submission && shasum -a 256 -c SHA256SUMS
```

The final Round 2 checkpoint (121 GB) is not hosted here.

## Lessons

- **Match the change to the score.** Host-memory tables lowered bpb but not CORE; format-aligned text raised CORE but
  not bpb; only changes to the network, or more tokens through it, moved both.
- **Judge on full-length runs.** A recurrent-core variant that led a transformer variant of the recipe by 0.0055 bpb
  after 300 steps finished at 0.709 bpb and 0.306 CORE, against the recipe's 0.673 and 0.356. Several architecture
  verdicts also flipped with scale.
- **Measure the noise before reading a result.** CORE's standard deviation across runs of the same code was about
  0.008, so the difference between two single runs has a standard deviation of about 0.011, and one pair cannot
  resolve a CORE change under about 0.022.
- **Throughput is still a lever.** The third-place entry ran 1.45x more tokens per second with FP8 NKI kernels. If
  the 12-layer token relation holds at this scale, that is worth roughly 0.012 bpb and 0.010 CORE.

## Acknowledgments

Compute for this work was provided by AWS through the AWS Trainium Frontier Competition. Thanks to the organizers
for the machines and the evaluation harness, and to the third-place entrant for publishing their per-component
numbers ([Danishlynx/trainium-frontier-them-bones](https://github.com/Danishlynx/trainium-frontier-them-bones)).
The model and optimizer follow designs from [nanochat](https://github.com/karpathy/nanochat) and
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), and the n-gram table follows nanochat pull
request #854. I built this with heavy use of AI coding agents (Anthropic's Claude).

This is an independent competition entry. It is not an official AWS repository and is not endorsed by AWS. AWS,
Trainium and Neuron are trademarks of Amazon.com, Inc. or its affiliates.

## Citation

```bibtex
@misc{arora2026trainium,
  author       = {Shivam Arora},
  title        = {Training a Language Model from Scratch in Four Hours on Trainium2:
                  2nd place, AWS Trainium Frontier Competition},
  year         = {2026},
  howpublished = {\url{https://github.com/Shiv-aurora/aws-trainium-frontier-2nd-place}}
}
```

## License

Apache-2.0. The training scripts started from the competition's starter kit (Apache-2.0, copyright Amazon). See
[LICENSE](LICENSE) and [NOTICE](NOTICE).
