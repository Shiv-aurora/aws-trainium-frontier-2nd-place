"""Build round2/results/ablations.tsv and draw the figures in assets/ (matplotlib only).

Inputs, all in round2/results/:
  all_scored.tsv                 every full 4-hour run scored by the competition's harness
  core_tasks_format_pairs.tsv    per-task CORE of two full-length pairs, format text off / on
  core_tasks_final.tsv           per-task CORE of the final recipe (our own full-length run)
  independent_ladder.tsv         the per-component ladder another entrant published (self-reported)
  final_board.tsv                the final Round 2 leaderboard (top 10)

Run from the repository root:  python3 scripts/make_figures.py
"""
import csv
import math
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

R = "round2/results/"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# Categorical slots 1-4 of the reference palette, in fixed order (validated: CVD and normal-vision separation pass;
# slots 3 and 4 sit under 3:1 contrast on white, so every point they draw is also in ablations.tsv and most are labelled).
FAMILY = {
    "host memory": "#2a78d6",
    "format text": "#eb6834",
    "architecture and size": "#1baf7a",
    "throughput": "#eda100",
}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 8.5, "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

# ---------------------------------------------------------------- the ablation table (ablations.tsv and Figure 1)
scored = {r["entry"]: r for r in csv.DictReader(open(R + "all_scored.tsv"), delimiter="\t")}

# (family, change, base run, run with the change, note). Each pair differs by the named change only, unless the
# note says otherwise. Runs are full 4-hour runs scored by the competition's harness.
EXERCISES = "both arms also trained on a small share of program-generated exercises (not in the final recipe)"
PAIRS = [
    ("host memory", "n-gram table rows 64 -> 256 values", "L1-1", "L1-2",
     "bundled with nanochat's optimizer rules"),
    ("host memory", "add the one-touch memory (10B rows)", "L1-2", "L1-3", ""),
    ("host memory", "n-gram rows 256 -> 512 values", "L2-5", "L2-4", ""),
    ("host memory", "n-gram rows 256 -> 512 values + canonical keys", "L1-17", "L1-18", EXERCISES),
    ("format text", "question layouts (2% of characters)", "L1-3", "L1-4", ""),
    ("format text", "bracket documents (0.5%)", "L1-4", "L1-7", ""),
    ("format text", "answer weight 1 -> 8", "L1-7", "L1-11", ""),
    ("format text", "all three, rebuilt data pipeline", "L2-6", "L2-7", ""),
    ("format text", "all three, second base", "L2-10", "L2-16", "bundled with a passage-store admission change"),
    ("format text", "answer weight 8 -> 12", "L2-17", "L2-19", ""),
    ("architecture and size", "document masking", "L2-16", "L2-17",
     "bundled with a passage-store admission change"),
    ("architecture and size", "26x1664 -> 24x1536 (+27% tokens)", "L1-16", "L1-17", EXERCISES),
    ("architecture and size", "24x1536 -> 22x1408 (more tokens)", "L1-18", "L1-19", EXERCISES),
    ("architecture and size", "24 -> 22 layers at width 1536 (+21% tokens)", "L2-17", "L2-25T", ""),
]
rows = []
for fam, change, a, b, note in PAIRS:
    ra, rb = scored[a], scored[b]
    ba, ca, bb, cb = (float(ra["official_bpb"]), float(ra["official_core"]),
                      float(rb["official_bpb"]), float(rb["official_core"]))
    rows.append(dict(family=fam, change=change, source="harness", base_run=a, new_run=b,
                     base_bpb=ba, base_core=ca, new_bpb=bb, new_core=cb, d_bpb=bb - ba, d_core=cb - ca, note=note))

fp = {r["task"]: r for r in csv.DictReader(open(R + "core_tasks_format_pairs.tsv"), delimiter="\t")}
for k, label, note in (("pair1", "all three, chip pair 1", ""),
                       ("pair2", "all three, chip pair 2", "the two runs also differ in other components, so their bpb is not comparable")):
    bb0, bb1 = float(fp["val_bpb"][k + "_without_centered"]), float(fp["val_bpb"][k + "_with_centered"])
    c0, c1 = float(fp["CORE"][k + "_without_centered"]), float(fp["CORE"][k + "_with_centered"])
    rows.append(dict(family="format text", change=label, source="own full-length run", base_run=k + "_without",
                     new_run=k + "_with", base_bpb=bb0, base_core=c0, new_bpb=bb1, new_core=c1,
                     d_bpb=bb1 - bb0, d_core=c1 - c0, note=note))

with open(R + "ablations.tsv", "w") as f:
    cols = ["family", "change", "source", "base_run", "new_run", "base_bpb", "base_core", "new_bpb", "new_core",
            "d_bpb", "d_core", "note"]
    f.write("\t".join(cols) + "\n")
    for r in rows:
        f.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")

ind = list(csv.DictReader(open(R + "independent_ladder.tsv"), delimiter="\t"))

# ---------------------------------------------------------------- Figure 1: change in CORE against change in bpb
noise = [r for r in csv.DictReader(open(R + "noise.tsv"), delimiter="\t") if r["run"].startswith("harness")]
# Twice the standard deviation of the difference between two single runs, from the four harness runs of the final code.
NB = 2 * math.sqrt(2) * statistics.stdev(float(r["bpb"]) for r in noise)
NC = 2 * math.sqrt(2) * statistics.stdev(float(r["core"]) for r in noise)
# Pairs that also change a second component (see the notes in ablations.tsv).
SECOND = {"n-gram table rows 64 -> 256 values", "n-gram rows 256 -> 512 values + canonical keys",
          "all three, second base", "document masking"}
DISPLAY = {"host memory": "host-memory tables", "format text": "format-aligned data",
           "architecture and size": "network and size", "throughput": "throughput"}

fig, ax = plt.subplots(figsize=(7.0, 2.85))
ax.add_patch(Rectangle((-NB, -NC), 2 * NB, 2 * NC, facecolor="#f1f0ec", edgecolor="none", zorder=0))
ax.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
ax.axvline(0, color=MUTED, linewidth=0.6, zorder=1)
# Token budget alone: two pairs of 12-layer models that differed only in their time budget gave -0.0325 bpb and
# +0.0269 CORE per e-fold of tokens (scripts/class_slopes.py).
TOK = 0.0269 / 0.0325
ax.plot([0, 0.066], [0, 0.066 * TOK], color=INK2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
ax.text(0.0655, 0.0585, "token budget only\n(12-layer pairs)", fontsize=7, color=INK2, ha="right", va="bottom")

for r in rows:
    if r["change"].endswith("pair 2"):  # its arms differ in other components too, so its bpb is not comparable
        continue
    marker = "o" if r["source"] == "harness" else "D"
    color = FAMILY[r["family"]]
    if r["change"] in SECOND:
        ax.scatter(-r["d_bpb"], r["d_core"], s=30, marker=marker, facecolors="white", edgecolors=color,
                   linewidths=1.5, zorder=3)
    else:
        ax.scatter(-r["d_bpb"], r["d_core"], s=34, marker=marker, color=color, edgecolors="white", linewidths=1.2,
                   zorder=3)
for r in ind:
    ax.scatter(-float(r["d_bpb"]), float(r["d_core"]), s=40, marker="s", facecolors="white",
               edgecolors=FAMILY[r["family"]], linewidths=1.6, zorder=3)

def label(x, y, text, dx=4, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha,
                va="center", zorder=4)

by = {r["change"]: r for r in rows}
r = by["add the one-touch memory (10B rows)"]; label(-r["d_bpb"], r["d_core"], "sign memory", dx=6)
r = by["n-gram table rows 64 -> 256 values"]; label(-r["d_bpb"], r["d_core"], "n-gram rows 64" + r"$\to$" + "256",
                                                    dy=8)
r = by["bracket documents (0.5%)"]; label(-r["d_bpb"], r["d_core"], "bracket documents", dx=6)
r = by["all three, rebuilt data pipeline"]; label(-r["d_bpb"], r["d_core"], "all three format changes", dx=6)
r = by["question layouts (2% of characters)"]; label(-r["d_bpb"], r["d_core"], "question layouts", dx=6)
r = by["document masking"]; label(-r["d_bpb"], r["d_core"], "document masking", dx=6)
r = by["24 -> 22 layers at width 1536 (+21% tokens)"]; label(-r["d_bpb"], r["d_core"], "22 layers", dx=6, dy=-5)
r = by["n-gram rows 256 -> 512 values + canonical keys"]; label(-r["d_bpb"], r["d_core"], "512-value rows", dx=-6,
                                                                 ha="right", dy=5)
for r in ind:
    x, y = -float(r["d_bpb"]), float(r["d_core"])
    name = {"The two tables": "their tables", "Re-laid text and data selection": "their reformatted text",
            "Throughput: kernels, fp8, overlapping compute with communication": "their throughput",
            "Recipe and shape: value embeddings, 18x1536, schedule, weight decay": "their recipe and shape",
            "Mixture of experts": "their MoE"}[r["component"]]
    if name == "their MoE":
        label(x, y, name, dx=-6, ha="right")
    else:
        label(x, y, name, dx=6)

ax.set_xlabel(r"reduction in bpb ($-\Delta$bpb)")
ax.set_ylabel(r"change in CORE ($\Delta$CORE)")
ax.set_xlim(-0.014, 0.066)
ax.set_ylim(-0.026, 0.084)
ax.grid(color=GRID, linewidth=0.5, zorder=0)
handles = [Patch(color=c, label=DISPLAY[f]) for f, c in FAMILY.items()]
handles += [Patch(facecolor="#f1f0ec", edgecolor="none", label="noise of a pair (" + r"$\pm$" + "2 sd)")]
handles += [Line2D([], [], marker="o", linestyle="", color=INK2, markersize=5, label="ours, harness pair"),
            Line2D([], [], marker="D", linestyle="", color=INK2, markersize=4.5, label="ours, own-instance pair"),
            Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=5,
                   label="ours, also changes a second component"),
            Line2D([], [], marker="s", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=5,
                   label="independent entry (self-reported)")]
ax.legend(handles=handles, frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig("assets/fig1_loss_vs_answers.png", dpi=200)

# ---------------------------------------------------------------- Figure 2: the format gain by task
tasks = [t for t in fp if t not in ("CORE", "val_bpb")]
tasks.sort(key=lambda t: float(fp[t]["delta_pair1"]) + float(fp[t]["delta_pair2"]))
nice = lambda t: t.replace("bigbench_", "").replace("agi_eval_", "").replace("_", " ")
fig, ax = plt.subplots(figsize=(3.35, 4.3))
ys = range(len(tasks))
for i, t in enumerate(tasks):
    a, b = float(fp[t]["delta_pair1"]), float(fp[t]["delta_pair2"])
    ax.plot([min(a, b), max(a, b)], [i, i], color=GRID, linewidth=2.2, zorder=1, solid_capstyle="round")
ax.scatter([float(fp[t]["delta_pair1"]) for t in tasks], ys, s=26, color=FAMILY["host memory"], marker="o",
           edgecolors="white", linewidths=1.0, zorder=3, label="pair 1")
ax.scatter([float(fp[t]["delta_pair2"]) for t in tasks], ys, s=30, color=FAMILY["format text"], marker="^",
           edgecolors="white", linewidths=1.0, zorder=3, label="pair 2")
ax.axvline(0, color=MUTED, linewidth=0.6)
ax.set_yticks(list(ys))
ax.set_yticklabels([nice(t) for t in tasks], fontsize=6.8)
ax.set_xlabel("change in centered accuracy")
ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
ax.set_xlim(-0.12, 0.82)
ax.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.2)
fig.tight_layout()
fig.savefig("assets/fig2_format_tasks.png", dpi=200)

# ---------------------------------------------------------------- Figure 3: the final model by task
t = [r for r in csv.DictReader(open(R + "core_tasks_final.tsv"), delimiter="\t") if r["accuracy"]]
t.sort(key=lambda r: float(r["centered"]))
fig, ax = plt.subplots(figsize=(3.35, 3.9))
ax.barh([nice(r["task"]) for r in t], [float(r["centered"]) for r in t], color=FAMILY["host memory"], height=0.62)
ax.axvline(0, color=MUTED, linewidth=0.6)
ax.set_xlabel("centered accuracy (0 = chance)")
ax.tick_params(axis="y", labelsize=6.8)
ax.grid(axis="x", color=GRID, linewidth=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("assets/fig3_core_tasks_final.png", dpi=200)
# ---------------------------------------------------------------- Figure 0: the final Round 2 leaderboard
board = list(csv.DictReader(open(R + "final_board.tsv"), delimiter="\t"))
OURS = "shiv"
fig, ax = plt.subplots(figsize=(6.4, 3.7))
front = sorted((r for r in board if int(r["rank"]) <= 3), key=lambda r: float(r["bpb"]))
ax.plot([float(r["bpb"]) for r in front], [float(r["core"]) for r in front], color=MUTED, linewidth=0.9,
        linestyle=(0, (3, 3)), zorder=1)
ax.annotate("Pareto front", (0.6738, 0.3757), fontsize=7, color=INK2, ha="left", va="center")
# (dx, dy, ha) label offsets in points, chosen so no two labels collide
OFF = {"Bagers": (-7, 0, "right"), "shiv": (-7, 0, "right"), "Them Bones": (-7, 0, "right"),
       "The Optimal Batch @ Loka": (-7, 0, "right"), "Eldrun": (-7, 0, "right"), "Next Token": (7, 0, "left"),
       "Team Quanta": (-7, 3, "right"), "Team Awesome": (-7, -2, "right"), "Trainium of Thought": (7, -2, "left"),
       "msamuel": (7, 0, "left")}
for r in board:
    x, y, ours = float(r["bpb"]), float(r["core"]), r["team"] == OURS
    ax.scatter(x, y, s=58 if ours else 30, color=FAMILY["host memory"] if ours else "#b9b8b3",
               edgecolors="white", linewidths=1.4, zorder=3 if ours else 2)
    dx, dy, ha = OFF[r["team"]]
    text = f'{r["rank"]}  {r["team"]}' + ("  (this repository)" if ours else "")
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK, ha=ha,
                va="center", fontweight="bold" if ours else "normal", zorder=4)
ax.set_xlim(0.772, 0.658)  # reversed: lower bpb (better) to the right
ax.set_ylim(0.235, 0.395)
ax.set_xlabel("validation bpb (lower is better; axis reversed)")
ax.set_ylabel("CORE (higher is better)")
ax.grid(color=GRID, linewidth=0.5, zorder=0)
fig.tight_layout()
fig.savefig("assets/fig0_final_board.png", dpi=200)
print("wrote round2/results/ablations.tsv and four figures in assets/")
