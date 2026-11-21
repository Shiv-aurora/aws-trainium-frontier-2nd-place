"""Write round2/results/did_not_work.tsv: the Round 2 changes measured at full length that did not beat their base.

Rows scored by the competition's harness are computed from round2/results/all_scored.tsv. The harness machine ran
slower from 24 Oct on, so a change made directly on the final code is read against the mean of that code's three
later harness runs (L2-19R, L2-19R2, L2-19R3), not against its first run. Rows measured on my own server carry their
scores here, with the run labels of both arms. Each arm is a single run: CORE changes under about 0.015 are inside
the noise (round2/results/noise.tsv).

Run from the repository root:  python3 scripts/did_not_work.py
"""
import csv
import statistics

R = "round2/results/"
scored = {r["entry"]: r for r in csv.DictReader(open(R + "all_scored.tsv"), delimiter="\t")}
LATER = ("L2-19R", "L2-19R2", "L2-19R3")


def harness(entry):
    if entry == "final-later":
        return (statistics.mean(float(scored[e]["official_bpb"]) for e in LATER),
                statistics.mean(float(scored[e]["official_core"]) for e in LATER))
    r = scored[entry]
    return float(r["official_bpb"]), float(r["official_core"])


BUNDLED = "bundled with other changes, so the difference is not this change's alone"

# (group, change, base run, run with the change, note), scored by the harness.
HARNESS = [
    ("more of what worked", "n-gram rows of 512 values instead of 256", "L2-5", "L2-4", ""),
    ("more of what worked", "n-gram rows of 512 values instead of 256, with case-folded hash keys", "L1-17", "L1-18",
     "both arms also trained on program-generated exercises; the final recipe keeps the case-folded keys"),
    ("more of what worked", "n-gram table with 1.5x the rows (420M)", "L3-6b", "L3-7",
     "on a variant without the memory and the passage store"),
    ("more of what worked", "n-gram table learning rate x30", "final-later", "L2-38", ""),
    ("more of what worked", "memory with 4x the rows (4e10)", "final-later", "L2-35T",
     "the harness machine spilled the 320 GB of rows from shared memory to disk; on my server the same change "
     "measured 0.0000 / +0.0046 (see below)"),
    ("more of what worked", "question layouts at 4% of characters instead of 2%", "final-later", "L3-2", ""),
    ("more of what worked", "question layouts at 5% of characters instead of 2%", "L1-7", "L1-8", "earlier base"),
    ("more of what worked", "answer weight 12 instead of 8", "L2-17", "L2-19", "kept in the final recipe"),
    ("more of what worked", "answer weight 16 instead of 12", "final-later", "L3-1", ""),
    ("more of what worked", "question layouts at 4% and answer weight 16 together", "L2-37", "L3-10",
     "on the continuation-documents variant"),
    ("more recall", "memory written from a pass over training text at the end of the run", "final-later", "L3-3",
     "also adds a scoring-time guard against non-finite values, which does not change the model"),
    ("more recall", "passage store: scan speed and anchor settings", "L3-27", "L3-28", ""),
    ("more recall", "memory and passage store replaced by hashed n-gram input embeddings", "final-later", "L3-6b",
     BUNDLED),
    ("more recall", "made documents kept out of the memory", "L1-11", "L1-13", ""),
    ("data selection", "documents the passage store saw 2-7 times but did not keep", "final-later", "L2-42", ""),
    ("data selection", "documents the passage store saw 2-7 times but did not keep (second pair)", "L3-3", "L3-5", ""),
    ("data selection", "repeated text first, with the memory withheld from 75% of sequences", "L1-4", "L1-5",
     BUNDLED + "; the final recipe keeps the memory withholding"),
    ("data selection", "quality-filtered documents with a factual-text score, last quarter", "L3-10", "L3-19", ""),
    ("data selection", "explanatory documents selected and repeated, last quarter", "L3-17", "L3-18", ""),
    ("data selection", "question-answer documents at a high share from 66% of the run", "L3-44", "L3-53", BUNDLED),
    ("data selection", "question-answer documents in the last quarter", "L3-44", "L3-54", BUNDLED),
    ("other made text and objectives", "multiple-choice twins of the corpus's short-answer pairs, answers weighted 2",
     "L2-5", "L2-6", ""),
    ("other made text and objectives", "continuation documents, 2% of characters in the last quarter", "final-later",
     "L2-37", "inside the noise"),
    ("other made text and objectives",
     "more layout kinds (passage turns, link cuts, repeated question-answer rows, group marks)", "L3-10", "L3-11",
     BUNDLED),
    ("other made text and objectives", "fill-in-the-middle on 50% of documents", "L3-44", "L3-55",
     "the base differs slightly: it also uses a linear warm-down and drops retrieved notes"),
    ("other made text and objectives", "loss masked at each document's first token", "L2-17", "L2-24T", ""),
    ("network and optimizer", "depth 22 instead of 24 at width 1536 (+21% tokens)", "L2-17", "L2-25T", ""),
    ("network and optimizer", "progressive depth: 12 layers grown to 24 at 35% of the run", "L3-28", "L3-29", ""),
    ("network and optimizer",
     "weight decay 4.0 on the residual scalars, with a 256-token attention window for 60% of the run", "L3-17",
     "L3-20", "the residual scalars fell from 1.10 to 0.02 within 500 steps"),
    ("network and optimizer", "per-head attention-output gate at 64x learning rate, with answer weight 6", "L3-30L",
     "L3-40", BUNDLED),
    ("network and optimizer", "half rotary with a key offset, with a lookup layer", "L1-7", "L1-10", BUNDLED),
    ("network and optimizer",
     "product-key memory layer, 1-sqrt warm-down, three format variants, a second document selection, retrieved "
     "notes and an NKI loss kernel", "L3-40", "L3-44",
     BUNDLED + "; the run also turned progressive depth and the attention window off"),
    ("network and optimizer", "larger pool for packing related documents", "L3-67", "L3-70", ""),
    ("speed", "NKI kernel for the output head and loss", "final-later", "L2-36T", "+1.7% tokens per second"),
]

# Measured on my own server, both arms full four-hour runs scored with the same evaluation code:
# (group, change, base run, base bpb, base CORE, run with the change, bpb, CORE, note).
OWN = [
    ("more of what worked", "memory with 4x the rows (4e10)", "S5162", 0.67296, 0.35906, "S5637", 0.67295, 0.36366,
     ""),
    ("more recall", "hashed n-gram input embeddings, with a long-document filter", "S6394D (adjusted)", 0.6704, None,
     "S6974", 0.67513, 0.35112,
     "the base lost steps to a faulty host, so its bpb is adjusted to the arm's step count; CORE not comparable"),
    ("data selection", "quality-filtered documents, last quarter", "S7632", 0.67564, 0.35573, "S7590", 0.68991,
     0.34762, ""),
    ("data selection", "explanatory documents selected and repeated, last quarter", "S7632", 0.67564, 0.35573,
     "S7527", 0.68634, 0.35369, ""),
    ("data selection", "question-answer documents late in the run", "S10216", 0.67242, 0.35502, "S10759", 0.68813,
     0.34446, BUNDLED),
    ("network and optimizer", "recurrent core (639M) in place of the transformer", "S6084", 0.67309, 0.35625,
     "F11251", 0.70934, 0.30608,
     "led a transformer variant of the recipe by 0.0055 bpb after 300 steps; four 300-step runs of the same design "
     "read -0.006 to +0.010 against it"),
    ("network and optimizer",
     "weight decay 4.0 on the residual scalars, with a 256-token attention window for 60% of the run", "S7632",
     0.67564, 0.35573, "S8157B", 0.72133, 0.29586, "the residual scalars fell from 1.10 to 0.02 within 500 steps"),
    ("network and optimizer", "256-token attention window for the first 60% of the run", "f140 line", 0.6718, 0.3524,
     "S8449", 0.67442, 0.35640, ""),
    ("network and optimizer", "cosine warm-down over the last half instead of linear", "S5017", 0.67477, 0.36017,
     "S5188", 0.67869, 0.34922, ""),
    ("network and optimizer", "half the batch (524,288 tokens) and twice the steps", "S8279", 0.66969, 0.35314,
     "S8338", 0.68137, 0.35388, "+6.9% tokens"),
]

def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}".replace("-0.0000", "0.0000")
    return str(v)


rows = []
for group, change, a, b, note in HARNESS:
    (ba, ca), (bb, cb) = harness(a), harness(b)
    rows.append([group, change, "harness", "mean of L2-19R, L2-19R2, L2-19R3" if a == "final-later" else a, b,
                 ba, ca, bb, cb, bb - ba, cb - ca, note])
for group, change, a, ba, ca, b, bb, cb, note in OWN:
    rows.append([group, change, "my server", a, b, ba, ca, bb, cb, bb - ba, None if ca is None else cb - ca, note])

order = ["more of what worked", "more recall", "data selection", "other made text and objectives",
         "network and optimizer", "speed"]
rows.sort(key=lambda r: order.index(r[0]))
cols = ["group", "change", "measured_by", "base_run", "new_run", "base_bpb", "base_core", "new_bpb", "new_core",
        "d_bpb", "d_core", "note"]
with open(R + "did_not_work.tsv", "w") as f:
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(fmt(v) for v in r) + "\n")
print(f"wrote {R}did_not_work.tsv ({len(rows)} rows)")
