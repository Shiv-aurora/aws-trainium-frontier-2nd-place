"""Write docs/CODE-MAP.md (Round 2) and round1/KERNELS.md from the scored training scripts.

Line numbers come from the files themselves (Python's ast module), so the map cannot drift from the code.
Run from the repository root:  python3 scripts/code_map.py
"""
import ast

R2 = "round2/submission/train.py"
R1 = "round1/submission/train.py"


def symbols(tree):
    """{'name' or 'Class.method': (first line, last line)} for module-level functions and classes and their methods,
    including those defined under a module-level if/try."""
    out = {}

    def visit(body, prefix=""):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = min([n.lineno] + [d.lineno for d in n.decorator_list])
                out.setdefault(prefix + n.name, (start, n.end_lineno))
                if isinstance(n, ast.ClassDef) and not prefix:
                    visit(n.body, n.name + ".")
            elif isinstance(n, (ast.If, ast.Try)) and not prefix:
                visit(n.body)
                visit(getattr(n, "orelse", []))
                for h in getattr(n, "handlers", []):
                    visit(h.body)
    visit(tree.body)
    return out


# (what it is, symbol or "text:<a piece of a line>"; text points at the first line that holds it)
SECTIONS = [
    ("The network", [
        ("model shape and switches", "GPTConfig"),
        ("model: build, forward, output head", "GPT.__init__"),
        ("", "GPT.forward"),
        ("", "GPT._head"),
        ("weight initialization", "GPT.init_weights"),
        ("one transformer block", "Block.forward"),
        ("attention (Q/K/V, value embeddings, rotary, QK-norm)", "CausalSelfAttention.forward"),
        ("value embedding added to the values", "text:if ve is not None:  # R2-007"),
        ("which layers share a value-embedding table", "ve_slot"),
        ("rotary embedding as x*C + swap(x)*S", "apply_rotary_flip"),
        ("rotary + QK-norm in one autograd function", "_RotHeadNorm"),
        ("ReLU^2 MLP", "_ReLU2MLP"),
        ("", "relu_squared"),
        ("logit soft-cap 15 and cross-entropy", "_SoftcapCE"),
        ("", "_FusedHeadLoss"),
    ]),
    ("Attention: XSA and document masking", [
        ("XSA: remove each head's output component along its own value", "text:if self.xsa and not self.xsa_form:"),
        ("", "_xsa_coef"),
        ("", "xsa_head"),
        ("document start of every position (host)", "doc_starts"),
        ("attention inside each document, through the SDK flash kernel's packing bounds", "_DocBoundsAttn"),
        ("", "doc_attn_start"),
        ("attention forward with document masking", "CausalSelfAttention._doc_forward"),
        ("block forward with document masking", "Block._doc_forward"),
    ]),
    ("Optimizer and the schedule in seconds", [
        ("nanochat's learning-rate and weight-decay rules", "nanochat_rule_values"),
        ("Muon update (compiled once per group)", "_muon_fused"),
        ("AdamW update (compiled)", "_adamw_fused"),
        ("flat, sharded Muon + AdamW over the 64 ranks", "FlatMuonAdamW"),
        ("", "FlatMuonAdamW._muon_update"),
        ("", "FlatMuonAdamW.step"),
        ("which rank owns which Muon matrix", "flat_muon_plan"),
        ("Muon momentum 0.85 -> 0.97 -> 0.90", "muon_momentum"),
        ("learning-rate warm-down driven by elapsed time", "lr_multiplier_progress"),
        ("progress = share of the charged budget used", "text:progress = 0.0  # fraction of the charged budget used"),
        ("the training loop", "text:while step < target_steps:"),
    ]),
    ("Host n-gram table", [
        ("row ids from salted hashes of the last 2 and 3 tokens (host)", "ngram_row_ids"),
        ("", "ngram_offsets"),
        ("hash keys read case-folded tokens", "ngram_canon_ids"),
        ("the four table layers", "ngram_default_layers"),
        ("plan a step's rows (host)", "GPT.ngram_plan"),
        ("read the next micro-batch's rows while the device works", "GPT.ngram_prefetch"),
        ("gate and project the rows on the device", "GPT._ngram_eng"),
        ("add the table read to the attention values", "text:if eng is not None:  # R2-K56"),
        ("collect the rows' gradients after the backward", "GPT.ngram_read"),
        ("row-wise RMSprop update with decay", "ngram_update"),
        ("stochastic rounding to bf16", "ngram_draws4"),
        ("", "ngram_update_into"),
        ("apply the update in pieces between forward launches", "GPT.ngram_apply"),
        ("", "GPT.ngram_slot"),
        ("", "GPT._ngram_piece"),
        ("size the table to the machine's free memory", "ngram_fit"),
        ("map the shared table in every rank", "ngram_open"),
        ("pack to 4 bits for the checkpoint", "ngram_pack_table"),
        ("", "ngram_pack_ranks"),
    ]),
    ("One-touch sign memory", [
        ("the memory (host side)", "Memo"),
        ("plan a step: row ids, candidates, memory dropout", "Memo.ngram_plan"),
        ("key: hash of the token and its 7 predecessors", "memo_row_ids"),
        ("4-way candidates and the choice among them", "memo_way_ids"),
        ("", "memo_way_choose"),
        ("hit-density classes (hits among the last 32 positions)", "memo_dense_classes"),
        ("", "memo_dense_onehot"),
        ("rows to the device", "Memo._ngram_eng"),
        ("the read in the last block: agreement gate, scale per class", "text:elif eng is not None and self.eng_agree:  # R2-K109"),
        ("which positions write: the half with the largest gradients", "memo_write_keep"),
        ("unit gradient per position", "memo_unit_rows"),
        ("write the signs", "memo_replace_bits"),
        ("", "Memo._ngram_piece"),
        ("memory dropout share and window", "text:MEMO_DROP = 0.0"),
        ("size the memory to the machine", "memo_fit"),
    ]),
    ("Passage store", [
        ("scan state and the shared count table", "_pstore_setup"),
        ("count 256-byte windows", "_pstore_count"),
        ("admit passages seen a sixth or seventh time", "_pstore_admit_fast"),
        ("", "_pstore_stage"),
        ("the store: index, token-by-token match, read", "PStore"),
        ("", "PStore.read"),
        ("copy mixture p' = (1-w) p + w 1[y = tau]", "pstore_mix"),
        ("", "_SoftcapCEStore"),
        ("pack the store into the checkpoint (1 GiB cap)", "pstore_pack"),
    ]),
    ("Format-aligned text", [
        ("collect a document's question-answer pairs", "_qa_mix_collect"),
        ("build one few-shot document", "_qa_mix_document"),
        ("lettered multiple choice: corpus options or other pairs' answers", "_qa_mix_mc_item"),
        ("re-lay a document with question and answer on separate lines", "_qa_mix_jitter"),
        ("mix the documents into the stream (2% of characters)", "_qa_mix_add"),
        ("bracket runs cut from training documents", "_brackets_runs"),
        ("", "_brackets_document"),
        ("", "_brackets_add"),
        ("answer tokens weighted 12x in the loss", "_answer_flags"),
        ("the data loader", "make_stream_dataloader"),
    ]),
    ("Throughput", [
        ("one compiled program per block", "text:block.compile(backend=compile_backend, dynamic=False)"),
        ("compiled optimizer programs", "text:MUON_FUSED = torch.compile(_muon_fused"),
        ("embedding gradient by index_add_", "_IndexedEmbedding"),
        ("gradients packed straight into the flat buffer", "FlatMuonAdamW.pack_first"),
        ("rehearse every collective before training", "collective_rehearsal"),
        ("ranks of a power-limited chip drop a micro-batch", "PaceSkip"),
        ("the save: measured at start-up", "ngram_test_write"),
        ("the save: every rank writes its slice", "save_write_ranks"),
        ("", "save_write_rank0"),
    ]),
    ("Running and scoring", [
        ("the preset (87 switches)", "text:SUBMISSION_PRESETS = "),
        ("entry point", "main"),
        ("checkpoint", "save_checkpoint"),
        ("load for scoring", "load_for_eval"),
    ]),
]


def code_map():
    src = open(R2).read()
    lines = src.split("\n")
    syms = symbols(ast.parse(src))
    out = ["# Code map", "",
           f"`round2/submission/train.py` is one file of {len(lines) - 1:,} lines: the size limit for the scored code "
           "was 1 MiB, so everything lives in one script with many switches. This map points each part of the recipe "
           "at its code. [TECHNIQUES.md](TECHNIQUES.md) explains the methods.", "",
           "Generated by `scripts/code_map.py` from the file itself. The last column gives the line numbers for "
           "reading the file in an editor.", ""]
    for title, items in SECTIONS:
        out += [f"## {title}", "", "| What | Code | Lines |", "|---|---|---|"]
        for what, ref in items:
            if ref.startswith("text:"):
                needle = ref[5:]
                hits = [i + 1 for i, l in enumerate(lines) if needle in l]
                assert hits, needle  # the first line that holds the text
                a = b = hits[0]
                name = lines[a - 1].strip()
                name = (name[:60] + "...") if len(name) > 60 else name
                label = f"`{name}`"
            else:
                a, b = syms[ref]
                label = f"`{ref}`"
            span = f"L{a}" if a == b else f"L{a}-L{b}"
            out.append(f"| {what} | [{label}](../{R2}#{span}) | {a:,}" + ("" if a == b else f"-{b:,}") + " |")
        out.append("")
    out += ["## Scoring", "", "`round2/submission/inference.py` loads the checkpoint for the competition's scorer.", ""]
    open("docs/CODE-MAP.md", "w").write("\n".join(out))
    return sum(len(items) for _, items in SECTIONS)


def kernels():
    src = open(R1).read()
    tree = ast.parse(src)
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    ks = sorted((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                 and any("nki.jit" in ast.unparse(d) for d in n.decorator_list)), key=lambda n: n.lineno)
    names = {k.name for k in ks}
    used = {k: set() for k in names}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in names:
            p, owner = n, None
            while p in parents:
                p = parents[p]
                if isinstance(p, (ast.FunctionDef, ast.ClassDef)):
                    owner = p.name
                    break
            if owner and owner != n.id:
                used[n.id].add(owner)
    families = [("attention, forward", lambda s: "attn" in s and "fwd" in s),
                ("attention, backward", lambda s: "attn" in s and "bwd" in s),
                ("Q/K/V projections, backward", lambda s: "qkv" in s),
                ("MLP", lambda s: "mlp" in s or "relu_sq" in s),
                ("elementwise glue fused into one program", lambda s: "glue" in s),
                ("embedding, output head and loss", lambda s: "embed" in s or "_ce_" in s or s == "_hf_fwd"),
                ("optimizer and gradient packing", lambda s: any(w in s for w in ("muon", "pack", "hub", "cast"))),
                ("not called in this file", lambda s: True)]
    out = ["# Round 1 NKI kernels", "",
           f"`round1/submission/train.py` holds {len(ks)} NKI kernels (functions decorated with `@nki.jit`). Most "
           "came out of a one-change-at-a-time search for step time on one Trainium2 chip; several are successive "
           "versions of the same piece, and a switch picks which one runs (the `--f278` preset's switches are in "
           "[PRESET.txt](PRESET.txt)). Kernel names are as written in the file. `FP8` in a name means FP8 "
           "weight-gradient matmuls.", "",
           "Generated by `scripts/code_map.py`. The links go to the lines in the scored file.", ""]
    seen = set()
    for fam, test in families:
        rows = [k for k in ks if k.name not in seen and test(k.name)]
        if not rows:
            continue
        out += [f"## {fam[0].upper() + fam[1:]}", "", "| Kernel | Lines | Called from | Docstring |", "|---|---|---|---|"]
        for k in rows:
            seen.add(k.name)
            a = min([k.lineno] + [d.lineno for d in k.decorator_list])
            doc = (ast.get_docstring(k) or "").strip().split("\n")[0].replace("|", "\\|")
            doc = (doc[:110] + "...") if len(doc) > 110 else doc
            callers = ", ".join(f"`{c}`" for c in sorted(used[k.name])) or "(not called)"
            out.append(f"| [`{k.name}`](submission/train.py#L{a}-L{k.end_lineno}) | {a:,}-{k.end_lineno:,} | "
                       f"{callers} | {doc} |")
        out.append("")
    open("round1/KERNELS.md", "w").write("\n".join(out))
    return len(ks)


if __name__ == "__main__":
    n = code_map()
    k = kernels()
    print(f"wrote docs/CODE-MAP.md ({n} entries) and round1/KERNELS.md ({k} kernels)")
