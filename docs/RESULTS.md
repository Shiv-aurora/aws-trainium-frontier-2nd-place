# Results

What each part of the recipe bought, measured with matched pairs of full four-hour runs.

- [The final recipe](#the-final-recipe)
- [What each component buys](#what-each-component-buys)
- [Where the format gain lands](#where-the-format-gain-lands)
- [Why the tables buy loss but not answers](#why-the-tables-buy-loss-but-not-answers)
- [Measuring under noise](#measuring-under-noise)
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

## What each component buys

Each row is a pair of full four-hour runs. Each arm is a single run, so I read only changes larger than the noise
measured [below](#measuring-under-noise): about 0.008 bpb and 0.015 CORE at two standard deviations. Rows come from
different stages of development, so only the difference within a row is comparable.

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
| one e-fold more training tokens | −0.04 to −0.06 | +0.025 to +0.030 | across runs of the same code |
| third-place entry: throughput | −0.035 | +0.037 | self-reported |
| third-place entry: recipe and shape | −0.033 | +0.048 | self-reported |

"Harness" pairs were trained and scored by the competition's harness; "own" pairs on my server with the same
evaluation code. † Both arms of these pairs also trained on a small share of program-generated exercises, which the
final recipe does not use. The run labels of both arms of every pair are in
[round2/results/ablations.tsv](../round2/results/ablations.tsv).

Three patterns:

- **Tables lowered loss and never raised accuracy.** Widening the n-gram rows from 64 to 256 values gained 0.009 bpb
  and adding the memory 0.023 more, while CORE moved by −0.001 and −0.004, inside its noise. Rows of 512 values gave
  no further gain in either pair that tried them. The third-place entry's two tables (an n-gram table
  of 2^30 rows and an output-side table of 2^32 rows keyed on 16 tokens, over 800 GB together) bought 0.049 bpb and
  cost 0.012 CORE.
- **Format-aligned text raised accuracy and left loss alone.** Question layouts alone raised CORE by 0.033, bracket
  documents by 0.023 and an answer weight of 8 by 0.008. All three together raised CORE by 0.066 and 0.070 in two
  harness pairs, and by 0.072 and 0.076 in two pairs I trained and scored myself, while bpb moved by at most 0.002
  where comparable.
- **Changes to the network moved both.** Document masking gave −0.014 bpb and +0.017 CORE. Under a fixed time,
  shape trades parameters for tokens. Across runs of the same code that processed different numbers of tokens
  (machines of different speed, shortened budgets), bpb fell by 0.04 to 0.06 and CORE rose by 0.025 to 0.030 per
  e-fold of training tokens.

So the exchange rate between bpb and CORE depends on the mechanism, not on the model: about −0.1 to −0.25 points of
CORE per point of bpb for tables, no bpb change at all for format text, and +0.5 to +1.5 for changes to the network.

## Where the format gain lands

<p align="center">
  <img src="../assets/fig2_format_tasks.png" alt="Change in each task's centered accuracy when format-aligned text is added" width="420">
  <br>
  <sub>Change in each task's centered accuracy when the format-aligned text is added, in two pairs of full runs
  (pair 1 has document masking in both arms, pair 2 in neither).</sub>
</p>

In both pairs four tasks carry the gain: dyck languages (+0.75 and +0.74 centered accuracy), CommonsenseQA (+0.49,
+0.44), BoolQ (+0.21, +0.28) and SQuAD (+0.10, +0.10). Together they account for 98% and 93% of the change in CORE.
No other task moved by more than 0.06 in both pairs, and the knowledge-heavy tasks (ARC, HellaSwag, PIQA, OpenBookQA)
did not move.

Without the format text the model scored at chance on CommonsenseQA (0.01 and 0.10 centered) and BoolQ (0.03 and
−0.06), and close to zero on dyck (0.06 to 0.08). These are the tasks with the shortest answers: CommonsenseQA and
BoolQ are scored on a single answer token, a letter or a yes/no, and dyck's answers average 1.9 tokens. What the text
taught was how to give an answer in the evaluation's form. A small model's few-shot score measures format competence
as much as knowledge.

## Why the tables buy loss but not answers

The validation text comes from the same web corpus as the training text, and web text repeats itself: boilerplate,
templates, near-duplicate pages, quotations. The tables store how such text continues:

- the n-gram table, for frequent short contexts;
- the memory, for rarer eight-token ones;
- the passage store, for whole recurring passages.

Held-out text shares many of those continuations. CORE prompts are new text in fixed formats, whose answers rarely
continue an eight-token context seen in training, so the memory has little to recall.

Where a table predicts a token well, it also takes over the network's gradient on that token. That is why the memory
is withheld from most sequences early in the run. The third-place entrant reached the same reading of their tables:
their entry, with the largest tables, had the lowest bpb of the ten finalists and placed third on the combined score.

## Measuring under noise

| The final recipe, trained and scored by | bpb | CORE |
|---|---:|---:|
| my server | 0.6731 | 0.3562 |
| the harness, run 1 (the leaderboard row) | 0.6734 | 0.3666 |
| the harness, run 2 (five days later) | 0.6818 | 0.3505 |
| the harness, run 3 | 0.6819 | 0.3544 |
| the harness, run 4 | 0.6818 | 0.3493 |

Harness runs 2 to 4 agree in bpb to 0.0002, yet spread 0.005 in CORE. Run 1's lower bpb fits more steps in the same
four hours (the harness reports no step counts). CORE's standard deviation over the four harness runs is 0.008.

Two lessons follow.

- **One pair of runs cannot resolve a CORE change below about 0.015.** Most changes I tried after the recipe settled
  were of size 0.002 to 0.005, so their verdicts were coin flips.
- **bpb is precise but tied to the machine's speed.** bpb depends on the token count, so a pair is clean only when
  both arms ran on the same machine state.

## What did not work

- **Short runs as a filter.** A variant that beat the recipe by 0.0055 bpb after 300 steps scored 0.709 bpb and 0.306
  CORE at full length, against 0.673 and 0.356. Every decision in the final recipe was made on full-length runs.
- **Wider n-gram rows.** 512 values per row instead of 256: −0.001 bpb and −0.016 CORE alone, and +0.010 bpb and
  −0.016 CORE in a pair that also changed the hash keys.
- **Trading depth for tokens past 24 layers.** 22 layers at width 1536 read 21% more tokens and lost 0.006 bpb and
  0.018 CORE; 22 x 1408 tied.
- **A larger answer weight.** 8 → 12 changed nothing measurable (the final recipe kept 12).
- **Verdicts that did not transfer.** In the one-chip setting of Round 1, SwiGLU beat ReLU² at an MLP ratio of 2 and
  lost at 8, and all-global attention won at one stage and lost at another.

## The data files

All scores are bpb (lower is better) and CORE (higher is better).

| File | What it holds |
|---|---|
| [`all_scored.tsv`](../round2/results/all_scored.tsv) | Every run the competition's harness trained and scored for me, in the order I sent them. `entry` is my run label. Runs whose label ends in `g` used methods I treated as a gray area under the rules (for example an in-run count store or program-generated exercises), and most L1 runs from L1-6 on also trained on a small share of program-generated exercises. The final recipe uses neither. The pairs above use such runs only in the rows marked †, where both arms carried the same exercises. |
| [`ablations.tsv`](../round2/results/ablations.tsv) | The matched pairs above, with the run labels of both arms and a note for every pair that changed more than one thing. Built by `scripts/make_figures.py`. |
| [`noise.tsv`](../round2/results/noise.tsv) | The final code trained and scored five times: once on my server, four times by the harness. |
| [`core_tasks_final.tsv`](../round2/results/core_tasks_final.tsv) | Per-task accuracy and centered accuracy of the final recipe (my server). |
| [`core_tasks_format_pairs.tsv`](../round2/results/core_tasks_format_pairs.tsv) | Per-task centered accuracy for the two own pairs, with and without the format-aligned text. |
| [`final_board.tsv`](../round2/results/final_board.tsv) | The final Round 2 leaderboard (top 10). |
| [`independent_ladder.tsv`](../round2/results/independent_ladder.tsv) | The per-component numbers the third-place entry published. |

Rebuild `ablations.tsv` and the figures from these files with `python3 scripts/make_figures.py`.
