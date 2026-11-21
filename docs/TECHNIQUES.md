# Techniques

How each part of the Round 2 recipe works. [RESULTS.md](RESULTS.md) has the measured effect of each part, and
[CODE-MAP.md](CODE-MAP.md) gives the line numbers of every function named here.

- [The setting](#the-setting)
- [Network and optimizer](#network-and-optimizer)
- [A schedule in seconds](#a-schedule-in-seconds)
- [Attention: XSA and document masking](#attention-xsa-and-document-masking)
- [Parameters in host memory](#parameters-in-host-memory)
  - [The n-gram embedding table](#the-n-gram-embedding-table)
  - [The one-touch sign memory](#the-one-touch-sign-memory)
  - [The passage store](#the-passage-store)
- [Format-aligned text](#format-aligned-text)

## The setting

| | |
|---|---|
| Hardware | one trn2.48xlarge: 16 Trainium2 chips (8 NeuronCores and 96 GiB HBM each; 10.7 PFLOP/s dense bf16 in total), 192 vCPUs, 2 TiB DRAM |
| Budget | four hours of wall-clock for training and writing the checkpoint; start-up is allowed separately |
| Data | ClimbMix; 32,768-token BPE; 2,048-token sequences |
| Text | only the provided corpus; rearranging and labeling it is allowed, generating new text by program is not |
| Checkpoint | trained parameters of any size; at most 1 GiB of anything else; nothing derived from evaluation data |
| Metrics | bpb on held-out ClimbMix (54M tokens); CORE, the mean centered accuracy on 22 few-shot tasks (chance = 0, perfect = 1) |

The competition's harness re-ran training from the submitted code on its own copy of the machine, then scored the
checkpoint. The rules allowed any size of trained parameters, and the host had 2 TiB of DRAM. That pair of facts
shaped most of this recipe.

## Network and optimizer

A dense decoder-only transformer in the style of nanochat and modded-nanogpt:

- 24 layers of width 1536, 12 heads of 128;
- a ReLU² MLP of width 4d;
- rotary position embeddings, and QK-norm followed by a fixed scale of 1.2;
- one value-embedding table shared by the first and last layers, added to the attention values through a small
  learned gate;
- untied input and output embeddings, and a logit soft-cap of 15.

That is 832M parameters, 731M outside the embedding lookups.

Muon updates the hidden matrices and AdamW the embeddings, the output head and the scalars. Learning rates and weight
decay follow nanochat's rules, set from the batch (1,048,576 tokens) and the expected token count (11.9B). Muon's
momentum rises from 0.85 to 0.97 over the first 400 steps and falls to 0.90 during the warm-down. The learning rate
decays linearly to zero. Rows are cut from the document stream without padding.

Code: `GPT`, `Block`, `CausalSelfAttention`, `_ReLU2MLP`, `_SoftcapCE`, `nanochat_rule_values`, `FlatMuonAdamW`.

## A schedule in seconds

Under a wall-clock budget the number of steps is not known in advance, so every schedule in the recipe is a function
of elapsed time. Progress is

$$p = t_\text{charged} / t_\text{budget},$$

where the budget leaves out a reserve for writing the checkpoint, measured at start-up. The warm-down, the memory's
dropout window and the bracket window (below) all key on $p$. So the warm-down ends when the time runs out, however
fast the machine is that day. The final run trained 11,330 steps (11.88B tokens) in 14,135 s.

Code: `lr_multiplier_progress`, `muon_momentum`, and the `progress` variable in `main`.

## Attention: XSA and document masking

**Exclusive self-attention (XSA)** removes from each head's output its component along the token's own value vector:

$$y \leftarrow y - (y^\top \hat v)\,\hat v, \qquad \hat v = v / \lVert v \rVert.$$

It is applied in all 24 layers. In the one-chip setting of Round 1, removing it cost 0.006 bpb, even though the step
got 2.5% faster.

**Document masking** keeps each query on keys from its own document within the packed row. It also stops the hash
keys of the host tables at the document start. On Trainium2 it runs inside the SDK's flash-attention kernel, through
its sequence-packing bounds, so no T x T mask is built or kept for the backward pass.

Code: `xsa_head`, `_xsa_coef`, `_DocBoundsAttn`, `doc_attn_start`, `doc_starts`.

## Parameters in host memory

The rules put no limit on trained parameters, and the host had 2 TiB of DRAM. So I treated host memory as model
capacity: large tables indexed by the local context, read by the host and trained by the loss gradient like any other
weight. Sparse lookup adds capacity without adding device FLOPs.

| Component | Rows x bits | Host RAM | In the checkpoint |
|---|---|---|---|
| n-gram table | 2.8 x 10^8 x (256 x 16) | 143 GB | 36 GB (4 bits per value) |
| sign memory | 10^10 x 64 | 80 GB | 80 GB |
| passage store | - | 1.07 GB | 1.07 GB |

The checkpoint is 121 GB in all. Both tables size themselves to the machine's free memory at start-up (`ngram_fit`,
`memo_fit`), so a smaller host gets smaller tables instead of a failed run.

### The n-gram embedding table

The table follows nanochat pull request #854, which is itself in the style of DeepSeek's Engram.

- **Keys.** For each token, two salted hashes of its last two tokens and two of its last three select four rows of a
  table of about 2.8 x 10^8 rows. The hashes read each token's case-folded form (its text NFKC-normalized,
  lower-cased, and stripped of surrounding spaces and punctuation); the network itself sees the real tokens.
- **Read.** A row holds 256 values: a 64-value slice for each of four table layers (layers 4, 8, 12 and 16 of 24). At
  table layer $\ell$ the four slices form $e_t \in \mathbb{R}^{256}$, which is added to the layer's attention values
  the way value embeddings are:

$$v_t \leftarrow v_t + W_\ell\big(\sigma(w_\ell^\top h_{t,1:12}/12)\, e_t\big),$$

  where $h_{t,1:12}$ is the first 12 channels of the residual stream and $W_\ell$ is a learned 1536 x 256 matrix.
- **Update.** The rows get the exact gradient of the loss. Each rank sums the gradients of the rows its micro-batches
  touched and applies a row-wise adaptive update on the host:
  - a second moment per row and table layer, $s \leftarrow \beta s + (1-\beta)\,\overline{g^2}$ with $\beta = 0.99$;
  - a step $-\eta\, g/(\sqrt{s}+\epsilon)$ with $\eta = 0.2$ times the run's schedule;
  - a decay of $10^{-3}$ per touch;
  - stochastic rounding back to bf16. Without it, most updates would fall below bf16's resolution and vanish.
- **Sharing.** The 64 ranks share one table in host memory and write their rows without locks.
- **Overlap.** The rows for the next micro-batch are read while the device runs the current one. Each step's update
  is applied in pieces between the next step's forward launches, so a row can miss at most one step's update.

Code: `ngram_row_ids`, `ngram_canon_ids`, `GPT.ngram_plan`, `GPT.ngram_prefetch`, `GPT._ngram_eng`, `GPT.ngram_read`, `ngram_update`,
`ngram_draws4`, `GPT.ngram_apply`, `ngram_pack_table`.

### The one-touch sign memory

The n-gram table spends many values on each row, because frequent contexts are read many times. Rare, longer contexts
call for the opposite trade: far more rows, few bits each.

- **Keys and rows.** The memory keys a 10^10-row table on a hash of the token and its seven predecessors. Each row
  holds 64 signs (8 bytes) as two halves $a, b \in \{\pm 1\}^{32}$, and a key may sit in any of four rows.
- **Hit test without tags.** A written row has $a = b$. A row never written holds random signs, whose halves agree on
  about half their entries. So the fixed gate $g = \sigma(20(\cos(a,b) - 0.75))$ is near 1 on a hit and near 0
  otherwise, and the memory stores no tags.
- **Read.** In the last layer, the residual stream gets
  $(s_0 + s_c)\,W\big(g \cdot \tfrac{a+b}{2}\big)$, where $s_c$ is a learned scale for the position's hit-density
  class $c$ (the number of hits among the last 32 positions, bucketed).
- **Gradient.** The gradient that reaches a row is taken without the gate. So a row that missed still learns the
  direction in which a read would have moved the logits.
- **Write.** Once per step, the half of positions with the largest gradients write. Each key's row gets the sign of
  minus the sum of its positions' unit gradients, written to both halves: to the row the key was found in, else to a
  never-written candidate, else to any candidate. A row is therefore a fast-written summary of what the last step's
  gradient wanted at that context.
- **Memory dropout.** For the first 65% of the run, 87.5% of sequences read without the memory (they still write).
  The network keeps learning what the memory would otherwise supply. After that every sequence reads, and scoring
  always reads.

One step, in short:

```
for each position t with a full 8-token context:            # host
    k_t = hash(x[t-7..t]); fetch its 4 candidate rows
    (a_t, b_t) = the candidate with the largest cos(a, b)
    c_t = hits among the last 32 positions, bucketed
device, last layer:   h_t += (s_0 + s[c_t]) * W(sigmoid(20 (cos(a_t, b_t) - 0.75)) * (a_t + b_t) / 2)
device:               gamma_t = W^T dL/dh_t                  # no gate, no scale
S = the half of positions with the largest |gamma_t|
for each key k of a position in S:                           # host
    r = sign(-sum over t in S with k_t = k of gamma_t / |gamma_t|)
    write (r, r) to the row k was found in, else a never-written candidate, else any candidate
```

Code: `Memo`, `memo_row_ids`, `memo_way_choose`, `memo_dense_onehot`, `memo_write_keep`, `memo_unit_rows`,
`memo_replace_bits`, and the read in `Block.forward`.

### The passage store

Data other than parameters may use up to 1 GiB, which I spend on passages that the training text itself repeats.

- **Scan.** During the run, each rank scans its share of the training shards once, at host idle points. It counts
  256-byte windows in a count table shared by the host's ranks. A passage whose window is seen a sixth or seventh
  time is tokenized and stored.
- **Read.** At each position whose recent tokens match a stored passage (checked token by token, not by fingerprint),
  the store proposes the passage's next token $\tau$.
- **Loss.** The loss uses the mixture

$$p' = (1-w)\,p + w\,\mathbb{1}[y = \tau], \qquad w = \sigma(\alpha_c + \beta_c \log p(\tau)),$$

  with $\alpha_c, \beta_c$ learned per match class $c$. The network's own gradient is unchanged.

This is a cache-style copy mixture restricted to recurring training text. I never isolated its effect in a matched
run.

Code: `_pstore_setup`, `_pstore_count`, `_pstore_admit_fast`, `PStore`, `pstore_mix`, `_SoftcapCEStore`,
`pstore_pack`.

## Format-aligned text

CORE's tasks share a few answer formats:

- a letter for multiple choice;
- yes or no;
- a short span copied from a passage;
- the closing of a bracket sequence;
- a sentence ending.

A model that has rarely seen these layouts may hold the right answer and still fail to produce it in the expected
form. The corpus already contains such text, scattered: many ClimbMix documents have "Question:" and "Answer:" lines.
Three changes to the data loader collect it and make it regular.

- **Question layouts.** As documents stream past, the loader collects their question-answer pairs, with the
  documents' own answers, any options they list, and the passage around them. It turns 2% of the training characters
  into few-shot documents of 6 to 12 examples of one kind, in one layout, separated by blank lines. The kinds are:
  - short question-answer pairs;
  - yes/no questions after their passage;
  - questions whose short answer appears verbatim in their passage;
  - lettered multiple-choice questions, either found in the corpus with their options, or built from short pairs
    with other pairs' answers as distractors.

  Half of the original documents that contain question lines are also re-laid with question and answer on separate
  lines.
- **Bracket documents.** During the last quarter of training, 2% of characters (0.5% of the run) are short documents
  cut from the training documents' own bracket runs. Each starts where a run nested at least two deep opens, ends
  where it closes, and is split before its last closing brackets, with a generic label before each part (or none).
- **Answer weighting.** In the few-shot documents, answer tokens (those after "Answer:" on their line) count 12 times
  in the mean training loss.

No evaluation data are used and no text is generated: every question, answer, passage and bracket comes from the
training corpus. Together these documents displace about 2.5% of the run's characters.

Code: `_qa_mix_collect`, `_qa_mix_document`, `_qa_mix_mc_item`, `_qa_mix_jitter`, `_qa_mix_add`, `_brackets_runs`,
`_brackets_document`, `_brackets_add`, `_answer_flags`.
