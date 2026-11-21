# Throughput on Trainium2

Under a fixed time, throughput is tokens. In two pairs of 12-layer models that differed only in their time budget, an
e-fold of tokens was worth about 0.03 bpb and 0.027 CORE ([RESULTS.md](RESULTS.md)); no such pair exists at the final
scale. This page lists what made the step fast on the Neuron stack (PyTorch/XLA through
torch-neuronx). [CODE-MAP.md](CODE-MAP.md) gives the line numbers.

## Round 1: one chip, one change at a time

On one Trainium2 chip, with a 30-minute budget and a depth-8, width-768 model, I measured changes one at a time.
The changes in the table compound to about 2.7x. Over the course of development throughput rose from 94k to 338k
tokens/s (3.6x), including smaller changes not measured in isolation, and later reached about 362k.

| Change | What it removes | Speed-up |
|---|---|---:|
| compile the optimizer step | per-parameter eager launches | 1.13x |
| one compiled program per block, forward and backward | one large whole-model program | 1.27x |
| embedding gradient by `index_add_` | a one-hot x gradient matmul, 247 GMAC per update | 1.13x |
| fuse the Q, K, V and gate projections | several small matmuls | 1.23x |
| rotary as qC + flip(q)S | split-and-concatenate copies | 1.05 to 1.07x |
| sum micro-batch gradients in one compiled pack | 561 → 156 launches per update | 1.08x |
| hand-written NKI block programs | compiler-generated backward and attention | 1.18x |

All but the last leave the arithmetic unchanged or change only rounding. Most of the gain came from removing work
that the compiler or runtime adds around the math: per-parameter launches, host synchronizations, layout copies, an
embedding backward lowered to a dense one-hot matmul, and many small matmuls. Hand-written NKI programs for the block
added 18% on top. Changes to the numerics gained less: FP8 weight-gradient matmuls added 2.5%.

The 45 NKI kernels of the final Round 1 package are indexed in [round1/KERNELS.md](../round1/KERNELS.md).

## Round 2: sixteen chips

The final run sustained 842k tokens/s on 64 ranks of two NeuronCores each: 1.25 s per 1,048,576-token step.

Counting 6N FLOPs per token for the 731M parameters outside the embedding lookups, plus 12·L·d·T for attention
(PaLM's convention), that is 4.46 PFLOP/s: 42% of the server's dense bf16 peak, or 38% if attention FLOPs are halved
for causality. Training took 98% of the charged four hours. The rest went to writing the 121 GB checkpoint (151 s) and
a safety margin.

What made it fast:

- **Graphs.** One compiled program per block, forward and backward. The block weights' gradients accumulate inside
  the backward program, straight into a flat buffer.
- **Optimizer.**
  - one flat, padding-free parameter layout, sharded over the 64 ranks;
  - Muon and AdamW updates as one compiled program per group;
  - weights all-gathered in bf16, and Muon gradients reduce-scattered in bf16;
  - all of a step's optimizer scalars written to the device in one transfer;
  - every collective rehearsed once before training starts.
- **Host work off the critical path.**
  - The next batch is prefetched and tokenized in pieces at host idle points, and host-to-device writes do not block.
  - Table rows for the next micro-batch are read while the device runs the current one.
  - Each step's table update is applied in pieces between the next step's forward launches, so a row can miss at
    most one step's update.
- **Stragglers.** Synchronous training waits for the slowest chip, and a chip at its power limit slows down. The
  ranks of such a chip drop the last micro-batch of every third to eighth step.
- **The save.** All ranks pack the table to 4 bits in parallel and write their slices of the checkpoint through a
  memory map. The run measures the save at start-up and stops training in time for it.

## Step time and host dependence

On a variant of the final recipe, with the host in its default state, the step (median 1.255 s) was four micro-batches
of 289 ms of chip work each plus a 75 ms optimizer phase. The host-side table update (242 ms a step, in 72 slices),
the table read-ahead (28 ms) and the copy of memory rows to the chips (25 ms) all overlapped with chip work.

The step still depends on the host. Binding every rank's host memory to one of the two CPU sockets lengthened the
optimizer phase from 75 to 273 ms and the step by 15.5%, with the chips' work unchanged. 96 CPU-bound processes on the
192 vCPUs cut throughput by 25% in short runs. Parameters in host memory tie the token count, and so both scores, to
host conditions that the harness neither controlled nor reported.

## The gap that remained

The third-place entry ran 1.45x more tokens per second (0.86 s per step, 0.71B active parameters) with hand-written
FP8 NKI kernels for attention, the MLP and the loss head. If the 12-layer token relation holds at this scale, that
is worth roughly 0.012 bpb and 0.010 CORE. All matmuls in my final run were bf16.
