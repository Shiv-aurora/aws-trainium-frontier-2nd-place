# Results

What each part of the recipe changed, measured with matched pairs of full four-hour runs.

- [The final recipe](#the-final-recipe)
- [Effects of each component](#effects-of-each-component)
- [The format gain by task](#the-format-gain-by-task)
- [Sources of the table gains](#sources-of-the-table-gains)
- [Measurement noise](#measurement-noise)
- [What did not work](#what-did-not-work)
- [The data files](#the-data-files)

## The final recipe

Trained for four hours, the recipe reaches 0.6731 bpb and 0.3562 CORE on my server. The competition's harness
trained and scored the same code four times: its first run gave 0.6734 and 0.3666 (the leaderboard row), and the
four average 0.6797 and 0.3552.

For scale, the competition's starter model scores 0.797 and 0.208 (measured by the third-place entrant on their
machine), and my first full run, a dense model with a narrow n-gram table, scored 0.724 and 0.284.

<p align="center">
  <img src="../assets/fig3_core_tasks_final.png" alt="Centered accuracy of the final recipe on each CORE task" width="420">
  <br>
  <sub>The final recipe on each CORE task (my server; CORE 0.3562).</sub>
</p>

## Effects of each component

Each row is a pair of full four-hour runs. Each arm is a single run, so I read only changes larger than twice the
standard deviation of the difference between two single runs, measured [below](#measurement-noise): about 0.012 bpb
and 0.022 CORE. Rows come from different stages of development, so only the difference within a row is comparable.

| Change | Δ bpb | Δ CORE | Note |
|---|---:|---:|---|
| **Host-memory tables** | | | |
| n-gram table rows, 64 → 256 values | −0.009 | −0.001 | with nanochat's optimizer rules |
| add the one-touch memory (10^10 rows) | −0.023 | −0.004 | |
| n-gram rows, 256 → 512 values | −0.001 | −0.016 | |
| n-gram rows, 256 → 512 values, bundled with case-folded hash keys † | +0.010 | −0.016 | the final recipe keeps the case-folded keys |
| third-place entry: two tables (2^30 and 2^32 rows) | −0.049 | −0.012 | self-reported |
| **Format-aligned text** | | | |
| question layouts (2% of characters) | +0.001 | +0.033 | |
| bracket documents (0.5%) | +0.007 | +0.023 | |
| answer weight 1 → 8 | −0.001 | +0.008 | |
| all three, harness pair | +0.002 | +0.066 | |
| all three, second harness pair | +0.001 | +0.070 | with a passage-store change |
| all three, own pair 1 | −0.001 | +0.072 | per task below |
| all three, own pair 2 | - | +0.076 | arms differ elsewhere too; per task below |
| answer weight 8 → 12 | +0.000 | +0.002 | |
| third-place entry: re-laid text and data selection | −0.003 | +0.053 | self-reported |
| **The network** | | | |
| document masking | −0.014 | +0.017 | with a passage-store change |
| shape 26x1664 → 24x1536 (+27% tokens) † | −0.006 | +0.002 | |
| shape 24x1536 → 22x1408 (more tokens) † | +0.000 | +0.000 | |
| depth 24 → 22 at width 1536 (+21% tokens) | +0.006 | −0.018 | |
| token budget only, per e-fold of tokens | −0.031 to −0.034 | +0.024 to +0.030 | two pairs of 12-layer models that differ only in their time budget; no such pair at the final scale |
| third-place entry: throughput | −0.035 | +0.037 | self-reported |
| third-place entry: recipe and shape | −0.033 | +0.048 | self-reported |

"Harness" pairs were trained and scored by the competition's harness; "own" pairs on my server with the same
evaluation code. † Both arms of these pairs also trained on a small share of program-generated exercises, which the
final recipe does not use. The run labels of both arms of every pair are in
[round2/results/ablations.tsv](../round2/results/ablations.tsv).

Three patterns:

- **Host-memory tables lowered bpb without a detectable change in CORE.** Widening the n-gram rows from 64 to 256 values gained 0.009 bpb
  and adding the memory 0.023 more, while CORE moved by −0.001 and −0.004, inside its noise. Rows of 512 values gave
  no further gain in either pair that tried them. The third-place entry's two tables (an n-gram table
  of 2^30 rows and an output-side table of 2^32 rows keyed on 16 tokens, over 800 GB together) lowered bpb by 0.049
  and CORE by 0.012.
- **Format-aligned text raised CORE and left bpb unchanged.** Question layouts alone raised CORE by 0.033 and bracket
  documents by 0.023; answer weighting alone (+0.008) is within the noise. All three together raised CORE by 0.066 and 0.070 in two
  harness pairs, and by 0.072 and 0.076 in two pairs I trained and scored myself, while bpb moved by at most 0.002
  where comparable.
- **Changes to the network moved both.** Document masking gave −0.014 bpb and +0.017 CORE. Under a fixed time,
  shape trades parameters for tokens. Two pairs of 12-layer models that differed only in their time budget gave
  −0.031 and −0.034 bpb and +0.024 and +0.030 CORE per e-fold of training tokens.

Single pairs are noisy, so the classes are compared by fitting ΔCORE = β·Δbpb through the origin within each class,
with the CORE noise of a pair difference (0.011): β = +0.04 (95% interval −0.46 to +0.54) for ten table changes,
against −0.83 (−1.11 to −0.55) for the two 12-layer token pairs. Ten network and optimizer changes give −1.30 (−1.60 to
−1.00), but three large regressions (the collapsed residual scalars, twice, and the recurrent core) drive that number;
the seven moderate network changes alone give −0.54 (−1.98 to +0.89), which the pairs do not resolve.
[scripts/class_slopes.py](../scripts/class_slopes.py) lists every pair it uses or leaves out and writes
[round2/results/class_slopes.tsv](../round2/results/class_slopes.tsv).

## The format gain by task

<p align="center">
  <img src="../assets/fig2_format_tasks.png" alt="Change in each task's centered accuracy when format-aligned text is added" width="420">
  <br>
  <sub>Change in each task's centered accuracy when the format-aligned text is added, in two pairs of full runs
  (pair 1 has document masking in both arms, pair 2 in neither).</sub>
</p>

In both pairs four tasks carry the gain: dyck languages (+0.75 and +0.74 centered accuracy), CommonsenseQA (+0.49,
+0.44), BoolQ (+0.21, +0.28) and SQuAD (+0.10, +0.10). Together they account for 98% and 93% of the change in CORE.
The other 18 tasks changed by between −0.084 and +0.060, and the knowledge-heavy tasks (ARC, HellaSwag, PIQA,
OpenBookQA) by at most 0.034.

Without the format text the model scored at chance on CommonsenseQA (0.01 and 0.10 centered) and BoolQ (0.03 and
−0.06), and close to zero on dyck (0.06 to 0.08). These are the tasks with the shortest answers: CommonsenseQA and
BoolQ are scored on a single answer token, a letter or a yes/no, and dyck's answers average 1.9 tokens. The pattern is
consistent with the text teaching the model to give an answer in the evaluation's form rather than adding knowledge. No
control with shuffled answers was run, and the overlap between the collected question-answer pairs and the evaluation
items was not measured.

## Sources of the table gains

The validation text comes from the same web corpus as the training text, so part of the tables' gain could be recall
of text that recurs across web pages. On a 1M-token sample of the public validation stream (1,684 documents), 37
documents (2.05% of the bytes) have at least a quarter of their tokens in runs of 32 or more tokens predicted with loss
under 0.1 nats by the final recipe. Most are syndicated science press releases. Taking them out raises the final
recipe's bpb by 0.010, an n-gram-table model's by 0.006 and a dense model's by 0.003. The n-gram table's own gain over
the dense model (0.020 bpb) keeps 88% of its size on the remaining documents. So recall of near-duplicated documents
explains part of the memory's and the passage store's gain, and little of the n-gram table's.

Why lower bpb from the tables does not raise CORE is a hypothesis, not a measurement: the tables mostly improve tokens
fixed by the local context, which all candidate answers in a multiple-choice comparison share, and CORE's
language-modeling tasks continue new text the tables are unlikely to hold. The third-place entrant reached a similar
reading of their tables: their entry, with the largest tables, had the lowest bpb of the ten finalists and placed
third on the combined score.

## Measurement noise

| The final recipe, trained and scored by | bpb | CORE |
|---|---:|---:|
| my server | 0.6731 | 0.3562 |
| the harness, run 1 (the leaderboard row) | 0.6734 | 0.3666 |
| the harness, run 2 (five days later) | 0.6818 | 0.3505 |
| the harness, run 3 | 0.6819 | 0.3544 |
| the harness, run 4 | 0.6818 | 0.3493 |

Harness runs 2 to 4 agree in bpb to 0.0002, yet spread 0.005 in CORE. Run 1's lower bpb fits about a quarter more
tokens in the same four hours; the harness reports no step counts, so this is not verified. CORE's standard deviation
over the four harness runs is 0.008 (95% interval 0.0045 to 0.029 from four runs).

Two lessons follow.

- **One pair of runs cannot resolve a CORE change below about 0.022.** The difference between two single runs has a
  standard deviation of about 0.011 CORE. Most changes I tried after the recipe settled were of size 0.002 to 0.005,
  well inside that.
- **bpb is precise but tied to the machine's speed.** bpb depends on the token count, so a pair is clean only when
  both arms ran on the same machine state.

## What did not work

The harness scored 33 more full-length variants after the final recipe, I ran others on my own server, and short probes
screened many more. Several lowered bpb by up to 0.011 against the final code on the same machine, but none raised CORE
beyond the noise.

How to read the table:

- Each row is a pair of full four-hour runs. H = trained and scored by the competition's harness; S = trained and scored
  on my server with the same evaluation code.
- The harness machine ran slower after the final recipe's first run. So a change made directly on the final code is
  read against the mean of that code's three later harness runs (0.6818 / 0.3514), not against its first.
- Most CORE differences lie inside the standard deviation of a pair (about 0.011). I read those as no gain, not as
  losses.

The run labels of both arms of every row are in
[round2/results/did_not_work.tsv](../round2/results/did_not_work.tsv).

| Change | Δ bpb | Δ CORE | Run | Note |
|---|---:|---:|:-:|---|
| **More of what worked** | | | | |
| n-gram rows, 256 → 512 values | −0.001 | −0.016 | H | also in the table above |
| n-gram table with 1.5x the rows | −0.002 | 0.000 | H | on a variant without memory or store |
| n-gram table learning rate x30 | +0.003 | 0.000 | H | |
| memory with 4x the rows (4×10^10) | 0.000 | +0.005 | S | |
| the same, on the harness machine | +0.036 | −0.020 | H | its 320 GB of rows spilled from shared memory to disk |
| question layouts at 4% of characters instead of 2% | +0.002 | +0.002 | H | |
| question layouts at 5% instead of 2% | +0.002 | −0.007 | H | earlier base |
| answer weight 12 → 16 | 0.000 | +0.001 | H | |
| **More recall** | | | | |
| memory written from a pass over training text at the end of the run | −0.010 | −0.009 | H | |
| passage store: scan speed and anchor settings | −0.003 | −0.002 | H | |
| memory and store replaced by hashed n-gram input embeddings | +0.034 | +0.001 | H | base differs slightly |
| hashed n-gram input embeddings added | +0.005 | - | S | at matched steps; bundled with a second change |
| **Data selection** | | | | |
| documents the store saw 2-7 times but did not keep | −0.002 | +0.002 | H | second pair −0.001 / −0.001 |
| repeated text first | −0.007 | −0.018 | H | bundled with memory withholding, which the recipe keeps |
| quality-filtered documents, last quarter | +0.014 | −0.008 | S | harness, with a factual score: +0.003 / −0.007 |
| explanatory documents, selected and repeated, last quarter | +0.011 | −0.002 | S | harness: +0.009 / −0.007 |
| question-answer documents, late in the run | +0.016 | −0.011 | S | two harness mixes: +0.013 / −0.010 and +0.024 / −0.018; all bundled with other data changes |
| **Other made text and objectives** | | | | |
| multiple-choice twins of the corpus's short-answer pairs | −0.001 | −0.007 | H | |
| continuation documents (2%, last quarter) | +0.001 | +0.009 | H | inside the noise |
| four more layout kinds | +0.001 | −0.006 | H | with a document selection |
| fill-in-the-middle on half the documents | +0.012 | −0.001 | H | base differs slightly |
| loss masked at each document's first token | 0.000 | −0.002 | H | |
| **Network and optimizer** | | | | |
| depth 24 → 22 at width 1536 (+21% tokens) | +0.006 | −0.018 | H | also in the table above |
| depth grown from 12 to 24 layers at 35% of the run | −0.003 | −0.005 | H | |
| recurrent core (639M) in place of the transformer | +0.036 | −0.050 | S | |
| weight decay on the residual scalars, with an attention window | +0.046 | −0.060 | S | harness: +0.041 / −0.054 |
| 256-token attention window for the first 60% of the run | +0.003 | +0.004 | S | |
| cosine warm-down instead of linear | +0.004 | −0.011 | S | |
| half the batch, twice the steps (+7% tokens) | +0.012 | +0.001 | S | |
| gate on each head's attention output | +0.001 | −0.014 | H | with answer weight 6 |
| rotary on half the dimensions with a key offset, and a lookup layer | +0.003 | −0.013 | H | |
| **Speed** | | | | |
| NKI kernel for the output head and loss | 0.000 | −0.002 | H | +1.7% tokens/s |

### What the failures say

- **More of what worked did not help.** Each working component had saturated at the recipe's setting: wider rows, more
  rows, a higher table learning rate, more memory, more question layouts and a higher answer weight all stayed inside
  the noise or lowered CORE.
  - The larger memory was also fragile. On my server it changed nothing. On the harness machine its 320 GB of rows
    spilled from shared memory to disk, and the run lost 0.036 bpb and 0.020 CORE.
- **More recall moved loss, not answers.**
  - Writing the memory from a pass over the training text at the end of the run lowered bpb by 0.010 and CORE by 0.009.
  - Replacing the memory and the passage store with hashed n-gram input embeddings cost 0.034 bpb and left CORE
    unchanged.
  - Added beside the n-gram table, the same embeddings gave nothing at full length, plausibly because the table already
    keys the same short contexts. On a small rig their gain fell from 0.055 bpb at 7M training tokens to 0.005 at 115M.
- **No rule for choosing training documents raised CORE.**
  - The late selections raised bpb by 0.009 to 0.024.
  - Question-answer documents sent as they occur did not raise CORE. The same kind of content, re-laid in the
    evaluation's format, did.
- **Other made text and objectives did not help.** One later change raised CORE by more than a pair's standard deviation:
  bracket documents laid out with Input/Output labels, closing brackets counted as answers (+0.013 CORE at unchanged
  bpb). It was not replicated.
- **The largest loss was a setting, not an idea.**
  - Weight decay of 4.0 on the residual scalars, at that group's learning rate, shrinks them by 2.8% a step. They fell
    from 1.10 to 0.02 within 500 steps, so the 24 layers barely composed.
  - An 800-step GPU proxy had shown the same change as a 0.009 bpb gain.

### Stopped by short probes

These designs never reached a full run:

| Design | What the probe showed |
|---|---|
| product-key memory layer | 18% slower, no lower loss |
| dense MLP eight times wide, standing in for a mixture of experts | 34% slower; net +0.0065 bpb at 3,000 steps |
| causal depthwise convolutions in each block | 24% slower; the gain of a 12-layer proxy fell from 0.017 to 0.009 bpb between 800 and 2,400 steps, and its CORE gain vanished |
| differential attention | 15% slower, net worse |
| attention removed from 11 of the 24 layers | 15% faster, +0.010 bpb at 1,000 steps |
| depth-scaled layer norm | +0.27 nats by step 300 |
| batches of 2M tokens | no faster |
| a gated difference of two causal attention reads added to the residual stream | clean 300-step probe, then NaN at step 697 of a full run |
| FP8 through the compiler's cast | an isolated MLP forward 1.44x faster, a training step only 2.3% faster; the backward cast added nothing |
| scoring documents in a helper thread inside the training process | step time 1.21 s → 2.35 s |
| CORE scored with a 4,096-token context | 2.2x the scoring time, CORE 0.001 lower |

### Short runs as a filter

- After 300 steps, a recurrent-core variant read 0.0055 bpb below a transformer variant of the recipe. Four 300-step
  runs of the same design read between −0.006 and +0.010 against it.
- At full length it scored 0.709 bpb and 0.306 CORE, against the recipe's 0.673 and 0.356.
- The store-complement selection read −0.005 bpb on a 3,000-step proxy and nothing at full length.
- Two of the clear losses showed early in quantities a probe can log, but my probes did not gate on them:
  - the residual scalars had collapsed by step 500;
  - the memory's placement depended on the free memory of the machine that ran it.
- Step time, which every probe did gate on, caught the slow designs.
- In the one-chip setting of Round 1, SwiGLU beat ReLU² at an MLP ratio of 2 and lost at 8, and all-global attention
  won at one stage and lost at another.

### Round 1 (one chip)

The one-chip round, scored on bpb alone, showed the same saturation. Moving tuned settings lost in both directions:
learning rates, cooldown, warmup, batch size and MLP ratio. Additions from the speedrun literature gave nothing,
including U-Net skips, backout, a gated previous-token mix and a parallel block. A multi-token prediction head cost
0.037 bpb. A wider n-gram embedding lowered training loss but raised bpb. Several hand-written NKI kernels were slower
than the compiler's code. [round1/README.md](../round1/README.md#what-did-not-work) lists about forty such runs.

### Tried, but not in the final recipe

Two more methods were tested and left out of the final recipe: the count store exceeds the setting's size limit, and
the setting does not allow program-generated training data. Their measurements fit the pattern above:

- **A store of next-token counts for 8-token contexts, gathered during the run.** It lowered bpb by 0.014 on its first
  test and by 0.090 at its largest, with CORE unchanged (−0.005, then 0.000, the latter with other changes).
- **Program-generated exercises** (bracket closing, operators, lists, sums). They raised CORE by 0.036 at unchanged bpb
  (+0.001).

## The data files

All scores are bpb (lower is better) and CORE (higher is better).

| File | What it holds |
|---|---|
| [`all_scored.tsv`](../round2/results/all_scored.tsv) | Every run the competition's harness trained and scored for me, in the order I sent them. `entry` is my run label. Runs whose label ends in `g` used methods I treated as a gray area under the rules (for example an in-run count store or program-generated exercises), and most L1 runs from L1-6 on also trained on a small share of program-generated exercises. The final recipe uses neither. The pairs above use such runs only in the rows marked †, where both arms carried the same exercises. |
| [`ablations.tsv`](../round2/results/ablations.tsv) | The matched pairs above, with the run labels of both arms and a note for every pair that changed more than one thing. Built by `scripts/make_figures.py`. |
| [`did_not_work.tsv`](../round2/results/did_not_work.tsv) | Every full-length change in [What did not work](#what-did-not-work), with the run labels of both arms and a note for every pair that changed more than one thing. Built by `scripts/did_not_work.py`. |
| [`noise.tsv`](../round2/results/noise.tsv) | The final code trained and scored five times: once on my server, four times by the harness. |
| [`core_tasks_final.tsv`](../round2/results/core_tasks_final.tsv) | Per-task accuracy and centered accuracy of the final recipe (my server). |
| [`core_tasks_format_pairs.tsv`](../round2/results/core_tasks_format_pairs.tsv) | Per-task centered accuracy for the two own pairs, with and without the format-aligned text. |
| [`final_board.tsv`](../round2/results/final_board.tsv) | The final Round 2 leaderboard (top 10). |
| [`independent_ladder.tsv`](../round2/results/independent_ladder.tsv) | The per-component numbers the third-place entry published. |

Rebuild `ablations.tsv` and the figures from these files with `python3 scripts/make_figures.py`, and `did_not_work.tsv` with
`python3 scripts/did_not_work.py`.
