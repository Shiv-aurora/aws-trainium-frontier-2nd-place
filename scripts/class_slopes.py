"""Fit how CORE moves with bpb inside each class of intervention: round2/results/class_slopes.tsv.

For the pairs of one class, fit d_core = beta * d_bpb through the origin. CORE noise of a pair difference is taken as
sqrt(2) times the standard deviation of the four harness runs of the final code (round2/results/noise.tsv); bpb noise
is ignored (it is an order of magnitude smaller relative to the spread of d_bpb). The 95% interval is beta +- 1.96 SE.

A pair enters a class only if every change in it belongs to that class ("clean"). Pairs bundled with a change of
another class are fitted separately ("with bundled"), so the reader can see what they do to the estimate.

The token relation comes from two pairs of 12-layer models that differed only in their time budget (1.0 -> 3.1B and
0.9 -> 2.7B tokens; same code and flags): bpb 0.9232 -> 0.8891 and 0.9158 -> 0.8786, CORE 0.1380 -> 0.1644 and
0.1316 -> 0.1642 (per e-fold of tokens: -0.0311 and -0.0339 bpb, +0.0241 and +0.0297 CORE). Its CORE noise is
sqrt(2) x 0.0051, the standard deviation across seeds of that 12-layer model.

Run from the repository root:  python3 scripts/class_slopes.py
"""
import csv
import math
import statistics

R = "round2/results/"
noise = list(csv.DictReader(open(R + "noise.tsv"), delimiter="\t"))
sd_run = statistics.stdev(float(r["core"]) for r in noise if r["run"].startswith("harness"))
SIGMA = math.sqrt(2) * sd_run

pairs = {}
for f in ("ablations.tsv", "did_not_work.tsv"):
    for r in csv.DictReader(open(R + f), delimiter="\t"):
        if r["d_core"] == "":
            continue
        pairs[(r["base_run"], r["new_run"])] = (float(r["d_bpb"]), float(r["d_core"]), r["change"])

LATER = "mean of L2-19R, L2-19R2, L2-19R3"
# (class, base, new, clean?, why).  clean = every change in the pair belongs to the class.
CLASSES = [
    ("tables", "L1-1", "L1-2", False, "n-gram rows 64 -> 256, bundled with nanochat's optimizer rules"),
    ("tables", "L1-2", "L1-3", True, "add the sign memory"),
    ("tables", "L2-5", "L2-4", True, "n-gram rows 256 -> 512"),
    ("tables", "L1-17", "L1-18", True, "n-gram rows 256 -> 512 with case-folded keys"),
    ("tables", "L3-6b", "L3-7", True, "n-gram table with 1.5x the rows"),
    ("tables", LATER, "L2-38", True, "n-gram learning rate x30"),
    ("tables", "S5162", "S5637", True, "memory with 4x the rows (own server)"),
    ("tables", LATER, "L3-3", True, "memory written from an end-of-run pass"),
    ("tables", "L3-27", "L3-28", True, "passage-store scan settings"),
    # Removes the memory and the passage store and adds hashed n-gram input embeddings: every change is a host-memory
    # change (the network, the n-gram table, the format text and the speed switches are kept), so it is in-class.
    ("tables", LATER, "L3-6b", True, "memory and store replaced by hashed n-gram input embeddings"),
    ("tables", "L1-11", "L1-13", True, "made documents kept out of the memory"),
    ("network", "L2-16", "L2-17", False, "document masking, bundled with a passage-store change"),
    ("network", "L1-16", "L1-17", True, "26x1664 -> 24x1536"),
    ("network", "L1-18", "L1-19", True, "24x1536 -> 22x1408"),
    ("network", "L2-17", "L2-25T", True, "24 -> 22 layers"),
    ("network", "L3-28", "L3-29", True, "progressive depth"),
    ("network", "L3-17", "L3-20", True, "residual-scalar weight decay with an attention window"),
    ("network", "S6084", "F11251", True, "recurrent core"),
    ("network", "S7632", "S8157B", True, "residual-scalar weight decay with an attention window (own server)"),
    ("network", "f140 line", "S8449", True, "256-token attention window"),
    ("network", "S5017", "S5188", True, "cosine warm-down"),
    ("network", "S8279", "S8338", True, "half the batch, twice the steps"),
]
COLLAPSED = {("L3-17", "L3-20"), ("S7632", "S8157B")}
LARGE = COLLAPSED | {("S6084", "F11251")}  # the two collapsed runs and the recurrent core
LEAN = (LATER, "L3-6b")
# The in-run count store, which the competition's rules excluded: three harness pairs whose changes are all
# host-memory changes (L1-22g adds the store; L1-23g enlarges it and returns the n-gram table to 256 values;
# L1-25g removes the memory and enlarges the store). Used only in a sensitivity row.
STORE = [("L1-20", "L1-22g"), ("L1-22g", "L1-23g"), ("L1-24g", "L1-25g")]
# Left out, with the reason: L2-35T (memory x4 on the harness: rows spilled from shared memory, a throughput loss);
# S6974 (no comparable CORE); L1-7 -> L1-10, L3-30L -> L3-40, L3-40 -> L3-44 (changes of two classes);
# L3-67 -> L3-70 (a data-loader change); L1-23g -> L1-24g and L1-25g -> L1-26g (speed changes bundled in).

scored = {r["entry"]: r for r in csv.DictReader(open(R + "all_scored.tsv"), delimiter="\t")}
for a, b in STORE:
    pairs[(a, b)] = (float(scored[b]["official_bpb"]) - float(scored[a]["official_bpb"]),
                     float(scored[b]["official_core"]) - float(scored[a]["official_core"]), "count store")


def fit(rows, sigma=SIGMA):
    sxy = sum(x * y for x, y in rows)
    sxx = sum(x * x for x, y in rows)
    return sxy / sxx, sigma / math.sqrt(sxx)


def row(cls, name, xy, sigma=SIGMA):
    beta, se = fit(xy, sigma)
    xs = [x for x, _ in xy]
    return [cls, name, len(xy), f"{min(xs):+.4f}", f"{max(xs):+.4f}", f"{beta:+.2f}", f"{se:.2f}",
            f"{beta - 1.96 * se:+.2f}", f"{beta + 1.96 * se:+.2f}"], beta, se


def xy_of(keys):
    return [pairs[k][:2] for k in keys]


tables = [(c[1], c[2]) for c in CLASSES if c[0] == "tables" and c[3]]
tables_all = [(c[1], c[2]) for c in CLASSES if c[0] == "tables"]
network = [(c[1], c[2]) for c in CLASSES if c[0] == "network" and c[3]]
network_all = [(c[1], c[2]) for c in CLASSES if c[0] == "network"]

out = []
r, bt, st = row("tables", "clean pairs", xy_of(tables)); out.append(r)
out.append(row("tables", "with bundled", xy_of(tables_all))[0])
out.append(row("tables", "clean, without the lean pair", xy_of([k for k in tables if k != LEAN]))[0])
out.append(row("tables", "clean, with the count-store pairs (excluded by the rules)", xy_of(tables + STORE))[0])
out.append(row("network", "clean pairs", xy_of(network))[0])
out.append(row("network", "with bundled", xy_of(network_all))[0])
out.append(row("network", "clean, without the collapsed configuration", xy_of([k for k in network if k not in COLLAPSED]))[0])
out.append(row("network", "clean, moderate changes only (no collapse, no recurrent core)",
               xy_of([k for k in network if k not in LARGE]))[0])

TOKENS = [(0.8891 - 0.9232, 0.1644 - 0.1380), (0.8786 - 0.9158, 0.1642 - 0.1316)]
SIGMA12 = math.sqrt(2) * 0.0051
r, bk, sk = row("tokens", "12-layer pairs, time budget only", TOKENS, SIGMA12); out.append(r)
d, sd = bt - bk, math.sqrt(st ** 2 + sk ** 2)
out.append(["tables minus tokens", "difference of slopes", "", "", "", f"{d:+.2f}", f"{sd:.2f}",
            f"{d - 1.96 * sd:+.2f}", f"{d + 1.96 * sd:+.2f}"])

cols = ["class", "pairs", "n", "min_d_bpb", "max_d_bpb", "slope_dcore_per_dbpb", "se", "lo95", "hi95"]
with open(R + "class_slopes.tsv", "w") as f:
    f.write("\t".join(cols) + "\n")
    for r in out:
        f.write("\t".join(str(v) for v in r) + "\n")
print(f"CORE sd of one run {sd_run:.4f}; of a pair difference {SIGMA:.4f}; 12-layer pair {SIGMA12:.4f}")
for r in out:
    print("\t".join(str(v) for v in r))
for k in tables + STORE + network:
    x, y, ch = pairs[k]
    print(f"  {x:+.4f} {y:+.4f}  {ch}")
