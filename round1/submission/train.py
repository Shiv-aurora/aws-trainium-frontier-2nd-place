"""
P4CS-S1: W1-ALPHA6B with its learning-rate, weight-decay and warmup constants
exposed as command-line flags for the Phase 4 operating-point campaign.
With no new flags given, behaviour is identical to W1-ALPHA6B
(parent SHA256 e77e2c3e23b9ed438854f5d080ac785dc76ac1c545fbd7eea31b8a2d4ec9d3cb).

Parent description follows.

W1-ALPHA6B: Alpha5 + four-step Polar Express + split optimizer cooldowns.

Measured fixed-time parent:
  P3W2-GAMMA2-V2 native-public FULL_1800 = 1.0674184686195969 BPB
  exact parent SHA256 = 6668355b7d9cb3f8ff043e84584e69a7956ceea9efdc845605643ee3b08487cc

Alpha4-R1 feedback:
  valid FULL_1800 = 1.0752159860448993 BPB, 2,415 updates,
  87,993.22 post-start tok/s, startup 356.158s. Its residual factorized-memory
  branch cost about 7.5% throughput versus Gamma2-V2 and did not repay that cost
  in the historical full comparison.

Alpha5 therefore returns to Gamma2-V2's exact model/data/forward graph and tests
one previously-open optimizer mechanism: per-output-row update flooring.
After the existing Muon polar + variance-scaling path, rows below the matrix's
current global update/weight ratio are lifted, then the whole matrix update is
renormalized to its pre-floor Frobenius norm. The intervention changes update
shape only: model parameters, model FLOPs, global matrix-update magnitude, data,
schedule, evaluator and protected files are unchanged.

This is an unmeasured experimental candidate. No native or official score is claimed.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# F278 package: expand a CLI-only preset to the exact measured flags.
import sys as _f278_sys
if "--f278" in _f278_sys.argv:
    _f278_index = _f278_sys.argv.index("--f278")
    _f278_sys.argv[_f278_index:_f278_index + 1] = ['--compile-optimizer', '--graph-split', '1', '--device-batch-size', '24', '--total-batch-size', '196608', '--local-window', '0', '--embed-grad', 'scatter', '--fused-qkv', '--memgate-early', '--ngram-buckets', '131072', '--mlp-ratio', '10', '--momentum-warmup-steps', '180', '--ffn-type', 'relu2', '--rotary-impl', 'flip', '--lean-optim', '--lean-sync', '--weight-decay', '0.05', '--attn-scale', '0.12', '--rope-base', '1024', '--rope-frac', '0.5', '--fixed-ce', '--ngram-wd', '0.01', '--mask-bos-targets', '--muon-norm-mm', '--muon-lite', '--xsa-lite', '--lerp-lite', '--relu2-lite', '--h2d-async', '--progress-fold', '--mlp-save-r', '--norm-save-bf16', '--seed-cache', '--div-cache', '--embed-dma', '--head-ce-nki', '--flat-optim', '--cooldown-fraction', '0.45', '--nki-block-bwd3', '--nki-bbw-sums', 'nki', '--nki-bbw-dedup', '--nki-bbw-fp8b', '--nki-bbw-train-mix0', '--seed', '54', '--flat-chunks', '16777216', '--coef-early', '--head-fused-nki', '--nki-attn-fwd', '--nki-attn-fix', '--nki-bbw-b3b7', '--nki-bbw-f8e', '--nki-dma-coalesce', '--nki-dma-coal-attn', 'w', '--nki-dma-coal-b3a', 'c', '--nki-dma-coal-b2', 'c', '--embed-dma6', '--flat-ag-views', 'bf16', '--nki-bbw-save-raw', '--flat-pack-nki', '--grad-hub', '--doc-mask', '--nki-bbw-f8x', '--ema-halflives', '200', '--ema-final', '200', '--nki-glue', '--nki-glue-exact']

_PROCESS_STARTED = time.monotonic()

# BEGIN K43 PROFILE HOOK
import sys as _sys
if "--profile-dir" in _sys.argv:
    _i = _sys.argv.index("--profile-dir")
    _profile_dir = _sys.argv[_i + 1]
    del _sys.argv[_i:_i + 2]
    if os.environ.get("RANK", "0") == "0":
        os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
        os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "session"
        os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = os.path.abspath(_profile_dir)
# END K43 PROFILE HOOK

# BEGIN K153 SYSPROF HOOK
if "--sysprof-dir" in _sys.argv:
    _i = _sys.argv.index("--sysprof-dir")
    _sysprof_dir = _sys.argv[_i + 1]
    del _sys.argv[_i:_i + 2]
    if os.environ.get("RANK", "0") == "0":
        os.environ["NEURON_RT_INSPECT_ENABLE"] = "1"
        os.environ["NEURON_RT_INSPECT_SYSTEM_PROFILE"] = "1"
        os.environ["NEURON_RT_INSPECT_DEVICE_PROFILE"] = "0"
        os.environ["NEURON_RT_INSPECT_OUTPUT_DIR"] = os.path.abspath(_sysprof_dir)
# END K153 SYSPROF HOOK

import sys as _sys
if "--cc-opt" in _sys.argv:
    _level = _sys.argv[_sys.argv.index("--cc-opt") + 1]
    if _level not in ("O1", "O2", "O3"):
        raise SystemExit("--cc-opt must be O1, O2 or O3")
    if _level != "O1":
        os.environ["NEURON_CC_FLAGS"] = (os.environ.get("NEURON_CC_FLAGS", "") + f" -{_level}").strip()
        if os.environ.get("NEURON_COMPILE_CACHE_URL"):
            os.environ["NEURON_COMPILE_CACHE_URL"] = os.path.join(os.environ["NEURON_COMPILE_CACHE_URL"], f"cc-{_level}")
_CC_EXTRA = {"dge": "--enable-dge", "llm": "--distribution-strategy=llm-training"}
if "--cc-extra" in _sys.argv:
    _tokens = [t for t in _sys.argv[_sys.argv.index("--cc-extra") + 1].split(",") if t]
    if not _tokens or any(t not in _CC_EXTRA for t in _tokens):
        raise SystemExit("--cc-extra takes a comma list of: " + ",".join(_CC_EXTRA))
    os.environ["NEURON_CC_FLAGS"] = (os.environ.get("NEURON_CC_FLAGS", "") + " " + " ".join(_CC_EXTRA[t] for t in _tokens)).strip()
    if os.environ.get("NEURON_COMPILE_CACHE_URL"):
        os.environ["NEURON_COMPILE_CACHE_URL"] = os.path.join(os.environ["NEURON_COMPILE_CACHE_URL"], "cc-" + "-".join(sorted(_tokens)))
# BEGIN K23 CC LEVEL IMPORT
if "--cc-level" in _sys.argv:
    _k23_level = _sys.argv[_sys.argv.index("--cc-level") + 1]
    if _k23_level not in ("O1", "O2", "O3"):
        raise SystemExit("--cc-level must be O1, O2 or O3")
    if _k23_level != "O1":
        os.environ["NEURON_COMPILER_OPT_LEVEL"] = f"-{_k23_level}"
        if os.environ.get("NEURON_COMPILE_CACHE_URL"):
            os.environ["NEURON_COMPILE_CACHE_URL"] = os.path.join(os.environ["NEURON_COMPILE_CACHE_URL"], f"lvl-{_k23_level}")
# END K23 CC LEVEL IMPORT
_RT_ENV = {"concat": ("TORCH_NEURONX_ENABLE_CONCATENATION", "1"),
           "runahead-off": ("TORCH_NEURONX_ENABLE_BOUNDED_RUNAHEAD", "0"),
           "skipprecond": ("TORCH_NEURONX_SKIP_OP_PRECONDITIONS", "1")}
if "--rt-env" in _sys.argv:
    _tokens = [t for t in _sys.argv[_sys.argv.index("--rt-env") + 1].split(",") if t]
    if not _tokens or any(t not in _RT_ENV for t in _tokens):
        raise SystemExit("--rt-env takes a comma list of: " + ",".join(_RT_ENV))
    for _t in _tokens:
        os.environ[_RT_ENV[_t][0]] = _RT_ENV[_t][1]

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import prepare as _protected_prepare

from prepare import (
    EVAL_TIMEOUT_SECONDS,
    TOKENIZER_VOCAB_SIZE,
    TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
    TRAIN_STARTUP_STEPS_EXCLUDED,
    TRAIN_TIME_BUDGET_SECONDS,
    Tokenizer,
    causality_check,
    ensure_tokenizer,
    evaluate_bpb,
    get_dist_info,
    make_dataloader,
    print0,
    record_step_boundary,
)



SEQ_LEN = 1024
DEPTH = 10
ASPECT_RATIO = 64
HEAD_DIM = 128

DEVICE_BATCH_SIZE = 1
TOTAL_BATCH_SIZE = 65536
NUM_STEPS = 1000000000
MAX_TRAIN_SECONDS = TRAIN_TIME_BUDGET_SECONDS
CHECKPOINT_RESERVE_SECONDS = 5.0
STARTUP_LAUNCH_MARGIN_SECONDS = 30.0

LOGIT_SOFTCAP = 15.0

EMBEDDING_LR = 0.30
UNEMBEDDING_LR = 0.006
MATRIX_LR = 0.035
SCALAR_LR = 0.20
WEIGHT_DECAY = 0.10
WARMUP_STEPS = 20
MOMENTUM_WARMUP_STEPS = 300
GRAD_CLIP = 0.0

ROW_FLOOR_RHO = 1.0

MUON_COOLDOWN_FRACTION = 0.80
MUON_MOMENTUM_COOLDOWN_FRACTION = 0.07
MUON_FINAL_MOMENTUM = 0.85
COOLDOWN_SHAPE = "cos"
MUON_MOMENTUM_PEAK = 0.95
ADAM_BETA2_EMBED = 0.995
ADAM_BETA2_HEAD = 0.96



def neuron_available() -> bool:
    try:
        torch.device("neuron")
        return True
    except Exception:
        return False


def detect_device_type(requested: str = "") -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if neuron_available():
        return "neuron"
    return "cpu"


def init_runtime(device_type: str, seed: int = 42):
    assert device_type in {"cpu", "cuda", "neuron"}
    torch.manual_seed(seed)
    ddp, rank, local_rank, world_size = get_dist_info()
    if ddp and device_type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    elif ddp and device_type == "neuron":
        dist.init_process_group("neuron")
        device = torch.device("neuron")
    elif ddp:
        dist.init_process_group("gloo")
        device = torch.device("cpu")
    else:
        device = torch.device(device_type)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return ddp, rank, local_rank, world_size, device


def cleanup_runtime() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "neuron" and hasattr(torch, "neuron"):
        torch.neuron.synchronize()


def compute_dtype_for(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "neuron":
        return torch.bfloat16
    return torch.float32



@dataclass
class GPTConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_embd: int
    mlp_ratio: int = 4
    ffn_type: str = "relu2"
    swiglu_lr_match: bool = False
    value_embedding: bool = False
    attention_gate: bool = False
    exclusive_attention: bool = False
    local_kv_heads: int = 0
    bf16_residual: bool = False
    ngram_buckets: int = 0
    ngram_dim: int = 128
    ngram_lr: float = 0.10
    local_window: int = 0
    local_block: int = 128
    norm_eps: float | None = None
    byte_head_rank: int = 0
    unet_skips: bool = False
    smear: bool = False
    backout_layer: int = 0
    memgate_early: bool = False
    parallel_block: bool = False
    norm_mode: str = "fp32"
    qk_norm: str = "rms"
    rotary: bool = True
    rotary_impl: str = "cat"
    attn_epilogue: str = "bhtd"
    ngram_orders: str = "2,2,3,3"
    attn_scale: float = 0.0
    logit_softcap: float = 15.0
    rope_base: float = 100000.0
    rope_frac: float = 1.0
    doc_bos: int = -1

    def __post_init__(self):
        if min(self.sequence_len, self.vocab_size, self.n_layer, self.n_head, self.n_embd, self.mlp_ratio) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.ffn_type not in {"relu2", "swiglu"}:
            raise ValueError("ffn_type must be relu2 or swiglu")
        if self.ffn_type == "swiglu" and (2 * self.mlp_ratio * self.n_embd) % 3:
            raise ValueError("equal-parameter SwiGLU hidden width must be integral")
        if self.n_embd % self.n_head or (self.n_embd // self.n_head) % 2:
            raise ValueError("width must divide heads with an even rotary head dimension")
        if self.local_kv_heads < 0 or (self.local_kv_heads and self.n_head % self.local_kv_heads):
            raise ValueError("local_kv_heads must be zero or a positive divisor of n_head")
        if self.ngram_buckets and not 2 <= self.ngram_buckets <= 262144:
            raise ValueError("ngram_buckets must be zero or in [2, 262144]")
        if self.ngram_dim <= 0 or not math.isfinite(self.ngram_lr) or self.ngram_lr <= 0:
            raise ValueError("ngram_dim and ngram_lr must be positive")
        if self.local_window < 0 or self.local_block <= 0:
            raise ValueError("invalid local attention window/block")
        if self.norm_eps is not None and (not math.isfinite(self.norm_eps) or self.norm_eps <= 0):
            raise ValueError("norm_eps must be finite and positive")
        if self.qk_norm not in {"rms", "none"}:
            raise ValueError("qk_norm must be rms or none")
        if self.norm_mode not in {"fp32", "stat32", "native"}:
            raise ValueError("norm_mode must be fp32, stat32 or native")
        if self.rotary_impl not in {"cat", "fold", "flip"}:
            raise ValueError("rotary_impl must be cat, fold or flip")
        if self.attn_epilogue not in {"bhtd", "bthd"}:
            raise ValueError("attn_epilogue must be bhtd or bthd")
        if not (math.isfinite(self.attn_scale) and self.attn_scale >= 0
                and math.isfinite(self.logit_softcap) and self.logit_softcap > 0):
            raise ValueError("attn_scale must be >= 0 and logit_softcap > 0")
        if not (math.isfinite(self.rope_base) and self.rope_base > 1 and 0 < self.rope_frac <= 1):
            raise ValueError("rope_base must be > 1 and rope_frac in (0, 1]")
        orders = [int(o) for o in str(self.ngram_orders).split(",")]
        if not orders or min(orders) < 2 or max(orders) > 6:
            raise ValueError("ngram_orders must be integers in [2, 6]")
        if self.rotary_impl != "cat" and (self.parallel_block or (self.local_window and self.local_kv_heads)):
            raise ValueError("rotary_impl fold/flip needs the serial block and n_kv_head == n_head")
        if self.byte_head_rank < 0 or self.byte_head_rank > 256:
            raise ValueError("byte_head_rank must be in [0, 256]")
        if self.ngram_buckets and (self.ngram_buckets - 1) * 8191 + self.vocab_size - 1 > 2**31 - 1:
            raise ValueError("ngram shape would overflow int32 hashing")
        if self.doc_bos < -1 or self.doc_bos >= self.vocab_size or (self.doc_bos >= 0 and (self.local_window or self.parallel_block)):
            raise ValueError("doc_bos must be -1 or a token id, and document masking needs global attention and the serial block")


COMPUTE_DTYPE: torch.dtype = torch.bfloat16


NORM_MODE = "fp32"


def norm(x: torch.Tensor, eps: float | None = None) -> torch.Tensor:
    if eps is None:
        return F.rms_norm(x, (x.size(-1),))
    if NORM_MODE == "stat32":
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
        return x * rstd.to(x.dtype)
    if NORM_MODE == "native":
        return F.rms_norm(x, (x.size(-1),), eps=eps)
    return F.rms_norm(x.float(), (x.size(-1),), eps=eps).to(x.dtype)



_NKI_PARTITION = 128

try:
    import nki
    import nki.language as nl
    import nki.isa as nisa

    @nki.jit
    def _relu_sq_fwd(x):
        """Fused y = relu(x)**2 for a 2-D [M, N] tensor, tiled over rows."""
        M, N = x.shape
        out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        for t in nl.affine_range((M + _NKI_PARTITION - 1) // _NKI_PARTITION):
            rows = nl.ds(t * _NKI_PARTITION, _NKI_PARTITION)
            xb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xb, src=x[rows])
            rb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rb, data=xb, op0=nl.maximum, operand0=0.0)
            yb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=yb, data1=rb, data2=rb, op=nl.multiply)
            nisa.dma_copy(dst=out[rows], src=yb)
        return out

    @nki.jit
    def _relu_sq_bwd(x, grad_out):
        """Backward of relu(x)**2: grad_in = grad_out * 2 * relu(x)."""
        M, N = x.shape
        out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
        for t in nl.affine_range((M + _NKI_PARTITION - 1) // _NKI_PARTITION):
            rows = nl.ds(t * _NKI_PARTITION, _NKI_PARTITION)
            xb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xb, src=x[rows])
            gb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=gb, src=grad_out[rows])
            rb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rb, data=xb, op0=nl.maximum, operand0=0.0)
            two_r = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=two_r, data=rb, op0=nl.multiply, operand0=2.0)
            yb = nl.ndarray((_NKI_PARTITION, N), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=yb, data1=two_r, data2=gb, op=nl.multiply)
            nisa.dma_copy(dst=out[rows], src=yb)
        return out

    class _ReluSquaredNKI(torch.autograd.Function):
        """Makes the NKI relu**2 kernel differentiable so it can train."""

        @staticmethod
        def forward(ctx, x):
            y = _relu_sq_fwd(x.reshape(-1, x.shape[-1])).reshape(x.shape)
            ctx.save_for_backward(x)
            return y

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            flat_x = x.reshape(-1, x.shape[-1])
            flat_g = grad_out.reshape(-1, x.shape[-1]).contiguous()
            return _relu_sq_bwd(flat_x, flat_g).reshape(x.shape)

    _HAS_NKI = True
except Exception:
    _HAS_NKI = False

USE_NKI_RELU2 = False


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """relu(x)**2, via the example NKI kernel when enabled, else eager."""
    if USE_NKI_RELU2 and _HAS_NKI and x.device.type == "neuron" and (x.numel() // x.shape[-1]) % _NKI_PARTITION == 0:
        return _ReluSquaredNKI.apply(x)
    return F.relu(x).square()


class Linear(nn.Linear):
    """Linear without bias that casts weight to input dtype (allows bf16 input with f32 weight)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype), None)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat((y1, y2), dim=-1)


def swap_halves(x: torch.Tensor, head_dim: int, dim: int = -1) -> torch.Tensor:
    """P4CS-S17: per head, [x1, x2] -> [x2, x1] along `dim` (a flat heads*head_dim axis)."""
    shape = x.shape
    dim = dim % x.dim()
    heads = shape[dim] // head_dim
    y = x.reshape(*shape[:dim], heads, 2, head_dim // 2, *shape[dim + 1:]).flip(dim + 1)
    return y.reshape(shape)


def rotary_flat(x: torch.Tensor, swapped: torch.Tensor, cf: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """P4CS-S17: x*[cos,cos] + swap(x)*[sin,-sin] per head == apply_rotary_emb (same products,
    same addition pairs). x, swapped: [b, t, H*d]; cf, sf: [1, t, H*d]."""
    return x * cf + swapped * sf


def local_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                           window: int, block: int) -> torch.Tensor:
    """Exact sliding-window SDPA; no dense T*T mask, cache, or cross-row state.

    Q chunks have `block` queries and `window + block` keys, including a left
    halo. This preserves the sliding window across chunk boundaries, unlike
    block-diagonal attention. Padding is masked, never included in the softmax.
    Inputs/outputs are [batch, heads, time, head_dim].
    """
    b, h, t, d = q.shape
    if window <= 0 or block <= 0 or t <= 0:
        raise ValueError("positive window, block and sequence length required")
    chunks = (t + block - 1) // block
    right = chunks * block - t
    qc = F.pad(q, (0, 0, 0, right)).reshape(b, h, chunks, block, d)
    qc = qc.permute(0, 2, 1, 3, 4).reshape(b * chunks, h, block, d)
    def pack(x):
        xp = F.pad(x, (0, 0, window, right))
        return (xp.unfold(2, window + block, block)
                .permute(0, 2, 1, 4, 3).reshape(b * chunks, h, window + block, d))
    kc, vc = pack(k), pack(v)
    qi = torch.arange(block, device=q.device, dtype=torch.int32)
    kj = torch.arange(window + block, device=q.device, dtype=torch.int32)
    band = (kj[None, :] > qi[:, None]) & (kj[None, :] <= window + qi[:, None])
    absolute_keys = (torch.arange(chunks, device=q.device, dtype=torch.int32)[:, None] * block
                     + kj[None, :] - window)
    valid = (absolute_keys >= 0) & (absolute_keys < t)
    mask = (band[None, :, :] & valid[:, None, :])
    real_query = torch.arange(chunks, device=q.device, dtype=torch.int32)[:, None] * block + qi[None, :] < t
    mask = torch.where(real_query[:, :, None], mask, (kj == window)[None, None, :])
    mask = mask[None, :, None, :, :].expand(b, -1, -1, -1, -1)
    mask = mask.reshape(b * chunks, 1, block, window + block)
    y = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask)
    return y.reshape(b, chunks, h, block, d).permute(0, 2, 1, 3, 4).reshape(b, h, chunks * block, d)[:, :, :t]


def local_query_folded_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 window: int, block: int) -> torch.Tensor:
    """Exact local GQA using one equal-head rank-4 SDPA call.

    Inputs: Q [B,Hq,T,D], K/V [B,Hkv,T,D], with Hq divisible by Hkv.
    Consecutive groups of query heads share K/V. Within each halo chunk, fold
    the query-group index into rows: [B*chunks,Hkv,group*block,D]. Repeat the
    local *mask* for those rows, never K/V heads. Softmax remains over keys.
    This preserves each query's window; query folding does not mix tokens.
    Native packing/fusion/cost are unknown until measured on the frozen stack.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("query-folded attention requires rank-4 Q/K/V")
    b, hq, t, d = q.shape
    hkv = k.shape[1]
    if hkv <= 0 or hq % hkv or k.shape != v.shape or k.shape != (b, hkv, t, d):
        raise ValueError("invalid grouped-query head or K/V shape")
    if window <= 0 or block <= 0 or t <= 0:
        raise ValueError("positive window, block and sequence length required")
    group = hq // hkv
    chunks = (t + block - 1) // block
    right = chunks * block - t
    qc = F.pad(q, (0, 0, 0, right)).reshape(b, hkv, group, chunks, block, d)
    qc = qc.permute(0, 3, 1, 2, 4, 5).reshape(b * chunks, hkv, group * block, d)

    def pack(x):
        xp = F.pad(x, (0, 0, window, right))
        return (xp.unfold(2, window + block, block)
                .permute(0, 2, 1, 4, 3).reshape(b * chunks, hkv, window + block, d))

    kc, vc = pack(k), pack(v)
    qi = torch.arange(block, device=q.device, dtype=torch.int32)
    kj = torch.arange(window + block, device=q.device, dtype=torch.int32)
    band = (kj[None, :] > qi[:, None]) & (kj[None, :] <= window + qi[:, None])
    absolute_keys = (torch.arange(chunks, device=q.device, dtype=torch.int32)[:, None] * block
                     + kj[None, :] - window)
    valid = (absolute_keys >= 0) & (absolute_keys < t)
    mask = band[None, :, :] & valid[:, None, :]
    real_query = torch.arange(chunks, device=q.device, dtype=torch.int32)[:, None] * block + qi[None, :] < t
    mask = torch.where(real_query[:, :, None], mask, (kj == window)[None, None, :])
    mask = mask[:, None, :, :].expand(chunks, group, block, window + block)
    mask = mask.reshape(chunks, group * block, window + block)
    mask = mask[None, :, None, :, :].expand(b, -1, -1, -1, -1)
    mask = mask.reshape(b * chunks, 1, group * block, window + block)
    y = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=mask)
    return (y.reshape(b, chunks, hkv, group, block, d)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(b, hq, chunks * block, d)[:, :, :t])


FUSED_PAD = 0
PARALLEL_REFERENCE = False
FUSED_QKV = False
FUSED_PACK = False
EMBED_GRAD = "dense"
LEAN_OPTIM = False
LEAN_SYNC = False
_CHUNK_SIZE = 4096

def _ce_chunked_fwd_inner(
    input,
    target,
    weight,
    *,
    n_classes,
    reduction,
    ignore_index,
    label_smoothing,
    no_batch,
    orig_shape,
):
    """Forward for index targets using online chunked logsumexp.

    Iterates over the vocabulary in chunks of ``_CHUNK_SIZE`` columns,
    maintaining running max/sum accumulators for a numerically stable
    logsumexp.  Peak memory is O(N · chunk_size) instead of O(N · V).

    Args:
        input:  (N, V) logits after spatial flatten.
        target: (N,)   integer class indices.
        weight: (V,)   per-class weight, or None.
    """
    num_samples = input.shape[0]
    chunk_size = min(_CHUNK_SIZE, n_classes)

    valid_mask = (target != ignore_index).to(input.dtype)
    safe_target = target.clamp(min=0, max=n_classes - 1)

    running_max = torch.full(
        (num_samples, 1),
        float("-inf"),
        dtype=input.dtype,
        device=input.device,
    )
    running_sum = torch.zeros(
        (num_samples, 1),
        dtype=input.dtype,
        device=input.device,
    )
    target_logit = torch.zeros(
        num_samples,
        dtype=input.dtype,
        device=input.device,
    )

    need_smooth = label_smoothing > 0.0
    input_sum = (
        torch.zeros(num_samples, dtype=input.dtype, device=input.device) if need_smooth else None
    )
    weighted_input_sum = (
        torch.zeros(num_samples, dtype=input.dtype, device=input.device)
        if need_smooth and weight is not None
        else None
    )

    for start in range(0, n_classes, chunk_size):
        end = min(start + chunk_size, n_classes)
        chunk = input[:, start:end]

        chunk_max = chunk.max(dim=-1, keepdim=True).values
        new_max = torch.maximum(running_max, chunk_max)
        running_sum = running_sum * (running_max - new_max).exp() + (chunk - new_max).exp().sum(
            dim=-1, keepdim=True
        )
        running_max = new_max

        local_idx = (safe_target - start).clamp(0, end - start - 1)
        gathered = chunk.gather(dim=-1, index=local_idx.unsqueeze(-1)).squeeze(-1)
        in_chunk = ((safe_target >= start) & (safe_target < end)).to(input.dtype)
        target_logit = target_logit + gathered * in_chunk

        if need_smooth:
            input_sum = input_sum + chunk.sum(dim=-1)
            if weight is not None:
                weighted_input_sum = weighted_input_sum + (
                    chunk * weight[start:end].unsqueeze(0)
                ).sum(dim=-1)

    lse = running_max.squeeze(-1) + running_sum.log().squeeze(-1)
    base_nll = -target_logit + lse

    if need_smooth:
        if weight is not None:
            nll_w = weight.gather(dim=0, index=safe_target) * base_nll
            smooth = -(weighted_input_sum - weight.sum() * lse) / n_classes
        else:
            nll_w = base_nll
            smooth = -(input_sum - n_classes * lse) / n_classes
        loss = ((1.0 - label_smoothing) * nll_w + label_smoothing * smooth) * valid_mask
    else:
        if weight is not None:
            loss = weight.gather(dim=0, index=safe_target) * base_nll * valid_mask
        else:
            loss = base_nll * valid_mask

    if weight is not None:
        total_weight = (weight.gather(dim=0, index=safe_target) * valid_mask).sum()
    else:
        total_weight = valid_mask.sum()

    if reduction == 0:
        spatial_shape = orig_shape[:1] + orig_shape[2:]
        loss = loss.view(spatial_shape)
        if no_batch:
            loss = loss.squeeze(0)
        return loss
    elif reduction == 2:
        return loss.sum()
    return loss.sum() / total_weight

def _ce_chunked_bwd_inner(
    input,
    grad_output,
    target,
    weight,
    *,
    n_classes,
    reduction,
    ignore_index,
    label_smoothing,
):
    """Backward for index targets using chunked softmax (flattened).

    Returns (N, V) gradient before spatial unflatten.
    """
    num_samples = input.shape[0]
    chunk_size = min(_CHUNK_SIZE, n_classes)

    valid_mask = (target != ignore_index).to(input.dtype)
    safe_target = target.clamp(min=0, max=n_classes - 1)

    running_max = torch.full(
        (num_samples, 1),
        float("-inf"),
        dtype=input.dtype,
        device=input.device,
    )
    running_sum = torch.zeros(
        (num_samples, 1),
        dtype=input.dtype,
        device=input.device,
    )

    for start in range(0, n_classes, chunk_size):
        end = min(start + chunk_size, n_classes)
        chunk = input[:, start:end]
        chunk_max = chunk.max(dim=-1, keepdim=True).values
        new_max = torch.maximum(running_max, chunk_max)
        running_sum = running_sum * (running_max - new_max).exp() + (chunk - new_max).exp().sum(
            dim=-1, keepdim=True
        )
        running_max = new_max

    lse = running_max + running_sum.log()

    if weight is not None:
        total_weight = (weight.gather(dim=0, index=safe_target) * valid_mask).sum()
        sample_w = weight.gather(dim=0, index=safe_target).unsqueeze(-1)
    else:
        total_weight = valid_mask.sum()

    if reduction == 1:
        grad_scale = torch.where(
            total_weight == 0,
            torch.zeros_like(total_weight),
            torch.ones_like(total_weight) / total_weight,
        )
    else:
        grad_scale = torch.ones(
            1,
            dtype=input.dtype,
            device=input.device,
        )

    valid_col = valid_mask.unsqueeze(-1)

    grad_input = torch.empty_like(input)
    for start in range(0, n_classes, chunk_size):
        end = min(start + chunk_size, n_classes)
        chunk = input[:, start:end]

        sm = (chunk - lse).exp()

        local_idx = (safe_target - start).clamp(0, end - start - 1)
        oh = torch.zeros_like(sm)
        oh.scatter_(1, local_idx.unsqueeze(-1), 1.0)
        in_chunk = ((safe_target >= start) & (safe_target < end)).to(input.dtype).unsqueeze(-1)
        oh = oh * in_chunk * valid_col

        if label_smoothing > 0.0 and weight is not None:
            nll_g = sample_w * (sm - oh)
            w_chunk = weight[start:end].unsqueeze(0)
            sm_g = (sm * weight.sum() - w_chunk) / n_classes
            cg = ((1.0 - label_smoothing) * nll_g + label_smoothing * sm_g) * valid_col
        elif label_smoothing > 0.0:
            st = (1.0 - label_smoothing) * oh + (label_smoothing / n_classes) * valid_col
            cg = (sm - st) * valid_col
        else:
            cg = (sm - oh) * valid_col
            if weight is not None:
                cg = cg * sample_w

        grad_input[:, start:end] = cg * grad_scale

    return grad_input


def validate_cpu_targets(target, classes, ignore_index=-1):
    if target.device.type != 'cpu':
        raise ValueError('Target bounds must be checked on CPU before transfer')
    if target.dtype not in (torch.int32, torch.int64):
        raise TypeError('Index targets must be int32/int64')
    invalid = (target != ignore_index) & ((target < 0) | (target >= classes))
    if bool(invalid.any()):
        raise IndexError('Target is out of bounds')


class FixedCE(torch.autograd.Function):
    """Index-only CE; caller validates CPU targets before transfer.

    Arithmetic copied from installed backend, including post-gradient scaling.
    No head, softcap, or evaluator changes.
    """
    @staticmethod
    def forward(ctx, logits, targets, reduction=1, ignore_index=-1):
        assert logits.ndim == 2 and targets.ndim == 1 and logits.shape[0] == targets.shape[0]
        assert logits.dtype == torch.float32 and reduction in (0,1,2)
        ctx.save_for_backward(logits, targets)
        ctx.reduction,ctx.ignore_index=reduction,ignore_index
        return _ce_chunked_fwd_inner(logits,targets,None,n_classes=logits.shape[1],
            reduction=reduction,ignore_index=ignore_index,label_smoothing=0.0,
            no_batch=False,orig_shape=logits.shape)
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        logits,targets=ctx.saved_tensors
        grad=_ce_chunked_bwd_inner(logits,grad_output,targets,None,n_classes=logits.shape[1],
            reduction=ctx.reduction,ignore_index=ctx.ignore_index,label_smoothing=0.0)
        if grad_output.ndim>0:grad_output=grad_output.unsqueeze(-1)
        return grad*grad_output,None,None,None

FIXED_CE = False
MASK_BOS = False

def training_ce(logits, targets, *, training, reduction):
    if FIXED_CE and training and logits.device.type != "cpu":
        return FixedCE.apply(logits, targets, {"none": 0, "mean": 1, "sum": 2}[reduction], -1)
    return F.cross_entropy(logits, targets, ignore_index=-1, reduction=reduction)


FUSED_CE = 0


class _IndexedEmbedding(torch.autograd.Function):
    """P4CS-S8: embedding lookup whose weight gradient is an indexed accumulation.

    The Neuron dynamo backend decomposes aten.embedding_dense_backward into
    one_hot(indices, num_weights) @ grad (profile P70: 247 GMAC and ~82 ms per
    microbatch for the six tables). index_add_ lowers to an accumulating scatter
    instead. Forward is F.embedding exactly; the gradient is the same sum with a
    different accumulation order. No padding_idx / scale_grad_by_freq (unused here).
    """

    @staticmethod
    def forward(ctx, weight, indices):
        ctx.save_for_backward(indices)
        ctx.num_weights = weight.shape[0]
        return F.embedding(indices, weight)

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        dim = grad_output.shape[-1]
        grad_weight = torch.zeros((ctx.num_weights, dim), dtype=grad_output.dtype, device=grad_output.device)
        grad_weight.index_add_(0, indices.reshape(-1), grad_output.reshape(-1, dim))
        return grad_weight, None


class _FusedSoftcapCE(torch.autograd.Function):
    """P4CS-S22 --fused-ce ROWS: the training head (lm_head matmul, softcap, mean cross-entropy with
    ignore_index=-1) with its gradients computed chunk by chunk in the forward, so the [tokens, vocab]
    fp32 logits, softcap and softmax tensors are never materialized for the whole batch.

    Per chunk it follows autograd's own formulas: log_softmax = z - max - log(sum(exp(z - max))),
    its backward d - exp(logp) * sum(d) with d = -onehot / n_valid, tanh's backward (1 - u*u), the
    multiply/divide by the cap, the cast back to the logits' dtype, then the two Linear matmuls.
    Only dW's summation order differs (per-chunk products, summed in fp32). The backward returns the
    saved gradients scaled by the incoming gradient (the 1/accum factor, exact)."""

    @staticmethod
    def forward(ctx, x, weight, targets, cap: float, vocab: int, rows: int):
        flat = x.reshape(-1, x.shape[-1])
        w = weight.to(dtype=x.dtype)
        t = targets.reshape(-1).to(torch.int32)
        valid_all = t >= 0
        n = valid_all.sum().to(torch.float32).clamp_min(1.0)
        neg_inv_n = -1.0 / n
        cols = torch.arange(vocab, dtype=torch.int32, device=x.device)
        loss_sum = torch.zeros((), dtype=torch.float32, device=x.device)
        dx_parts = []
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=x.device)
        for start in range(0, flat.shape[0], rows):
            xc = flat[start:start + rows]
            tc = t[start:start + rows]
            valid = (tc >= 0).unsqueeze(-1)
            logits = F.linear(xc, w)
            l = logits[..., :vocab].float()
            u = torch.tanh(l / cap)
            z = cap * u
            zmax = z.amax(dim=-1, keepdim=True)
            logp = z - zmax - torch.log(torch.exp(z - zmax).sum(dim=-1, keepdim=True))
            onehot = cols.unsqueeze(0) == tc.unsqueeze(-1)
            loss_sum = loss_sum - (logp * onehot).sum()
            d = onehot.to(torch.float32) * neg_inv_n
            g = (d - torch.exp(logp) * (neg_inv_n * valid))
            g = (g * cap) * (1 - u * u) / cap
            gl = g.to(x.dtype)
            if gl.shape[-1] < w.shape[0]:
                gl = F.pad(gl, (0, w.shape[0] - gl.shape[-1]))
            dx_parts.append(gl @ w)
            dw = dw + (gl.t() @ xc).float()
        ctx.save_for_backward(torch.cat(dx_parts).view_as(x), dw)
        return loss_sum / n

    @staticmethod
    def backward(ctx, grad):
        dx, dw = ctx.saved_tensors
        return dx * grad.to(dx.dtype), dw * grad, None, None, None, None


def embed(module: nn.Embedding, indices: torch.Tensor) -> torch.Tensor:
    """nn.Embedding call that honours --embed-grad (identical forward either way)."""
    if EMBED_GRAD == "scatter" and torch.is_grad_enabled() and module.weight.requires_grad:
        assert module.padding_idx is None and not module.scale_grad_by_freq and not module.sparse
        return _IndexedEmbedding.apply(module.weight, indices)
    return module(indices)


class NGramMemory(nn.Module):
    """Four learned tables: two independent hashes each for bigrams/trigrams.

    Fixed tokenizer IDs remain unchanged. Tables start random and receive only
    ordinary training gradients; there is no corpus index or evaluation update.
    Low-dimensional rows are projected ONCE and reused by contextual layer gates.
    """
    HASH_BASES = (2053, 4099, 6151, 8191)
    ORDERS = (2, 2, 3, 3)

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.buckets = config.ngram_buckets
        self.norm_eps = config.norm_eps
        self.orders = tuple(int(o) for o in str(getattr(config, "ngram_orders", "2,2,3,3")).split(","))
        self.bases = tuple(self.HASH_BASES[i % len(self.HASH_BASES)] for i in range(len(self.orders)))
        self.tables = nn.ModuleList([nn.Embedding(self.buckets, config.ngram_dim)
                                     for _ in self.orders])
        self.proj = Linear(len(self.orders) * config.ngram_dim, config.n_embd, bias=False)

    def indices(self, idx: torch.Tensor) -> tuple[torch.Tensor, ...]:
        tokens = idx.to(torch.int32)
        t = tokens.size(1)
        previous = {j: F.pad(tokens[:, :-j], (j, 0))[:, :t] for j in range(1, max(self.orders))}
        out = []
        for base, order in zip(self.bases, self.orders):
            h = previous[order - 1].remainder(self.buckets)
            for j in range(order - 2, 0, -1):
                h = (h * base + previous[j]).remainder(self.buckets)
            h = (h * base + tokens).remainder(self.buckets)
            out.append(h)
        return tuple(out)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        ids = self.indices(idx)
        pos = torch.arange(idx.size(1), device=idx.device, dtype=torch.int32)
        parts = []
        for table, code, order in zip(self.tables, ids, self.orders):
            valid = (pos >= order - 1).to(COMPUTE_DTYPE)[None, :, None]
            parts.append(embed(table, code).to(COMPUTE_DTYPE) * valid)
        memory = torch.cat(parts, dim=-1)
        return self.proj(norm(memory, self.norm_eps))


class ByteCompositionalHead(nn.Module):
    """Low-rank output residual shared by tokens with related byte structure.

    The trusted vocabulary is unchanged. Five tiny trainable descriptor tables
    (first, second, penultimate, last byte, and byte length) generate one rank-r
    vector for every existing BPE token. A rank-r projection of the final hidden
    state scores those descriptors and is added to the ordinary untied LM head.
    Descriptor IDs are fixed tokenizer metadata stored in the checkpoint.
    """
    def __init__(self, config: GPTConfig):
        super().__init__()
        r = config.byte_head_rank
        self.rank = r
        self.vocab_size = config.vocab_size
        self.hidden_proj = Linear(config.n_embd, r, bias=False)
        self.first = nn.Embedding(256, r)
        self.second = nn.Embedding(256, r)
        self.penult = nn.Embedding(256, r)
        self.last = nn.Embedding(256, r)
        self.length = nn.Embedding(32, r)
        self.scale = nn.Parameter(torch.tensor([0.10]))
        z = torch.zeros(config.vocab_size, dtype=torch.long)
        self.register_buffer("token_first", z.clone())
        self.register_buffer("token_second", z.clone())
        self.register_buffer("token_penult", z.clone())
        self.register_buffer("token_last", z.clone())
        self.register_buffer("token_length", z.clone())

    @torch.no_grad()
    def set_descriptors(self, tokenizer: Tokenizer) -> None:
        specials = set(tokenizer.enc._special_tokens.values())
        desc = [[], [], [], [], []]
        for token_id in range(self.vocab_size):
            if token_id in specials:
                raw = b""
            else:
                raw = tokenizer.enc.decode_single_token_bytes(token_id)
            desc[0].append(raw[0] if raw else 0)
            desc[1].append(raw[1] if len(raw) > 1 else 0)
            desc[2].append(raw[-2] if len(raw) > 1 else 0)
            desc[3].append(raw[-1] if raw else 0)
            desc[4].append(min(31, len(raw)))
        for dst, values in zip(
            (self.token_first, self.token_second, self.token_penult,
             self.token_last, self.token_length), desc
        ):
            dst.copy_(torch.tensor(values, dtype=torch.long, device=dst.device))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        features = (
            self.first(self.token_first)
            + self.second(self.token_second)
            + self.penult(self.token_penult)
            + self.last(self.token_last)
            + self.length(self.token_length)
        ) * (1.0 / math.sqrt(5.0))
        projected = self.hidden_proj(hidden)
        residual = F.linear(projected, features.to(projected.dtype))
        return self.scale.to(residual.dtype) * residual


# BEGIN K145 DOC MASK MODEL
def doc_bounds(idx: torch.Tensor, bos: int) -> torch.Tensor:
    """K145: (position, document start, document end) per token as fp32 [B, T, 3], from the input tokens only.
    start = the latest BOS at or before the position (0 if none); end = the first BOS after it (T if none). Query i
    may attend key j iff start(i) <= j <= i (for j <= i: iff i < end(j)). Prefix max / suffix min by doubling."""
    b, t = idx.shape
    pos = torch.arange(t, device=idx.device, dtype=torch.float32).expand(b, t)
    isb = idx == bos
    start = torch.where(isb, pos, torch.zeros_like(pos))
    end = torch.where(isb, pos, torch.full_like(pos, float(t)))
    end = torch.cat((end[:, 1:], torch.full_like(end[:, :1], float(t))), dim=1)
    d = 1
    while d < t:
        start = torch.maximum(start, torch.cat((torch.zeros_like(start[:, :d]), start[:, :-d]), dim=1))
        end = torch.minimum(end, torch.cat((end[:, d:], torch.full_like(end[:, :d], float(t))), dim=1))
        d *= 2
    return torch.stack((pos, start, end), dim=-1)


def doc_sdpa(q, k, v, scale, doc):
    """K145: causal attention within documents. q, k, v [b, h, t, d]; doc = doc_bounds(idx, bos) [b, t, 3] (or, K148,
    the NKI programs' layout of it, [b * t, 3])."""
    t = q.shape[-2]
    if doc.dim() == 2:
        doc = _k145_unlayout(doc, q.shape[0], t)
    kp = torch.arange(t, device=q.device, dtype=doc.dtype)
    allowed = (kp[None, None, :] <= doc[:, :, 0:1]) & (kp[None, None, :] >= doc[:, :, 1:2])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed.unsqueeze(1), scale=scale)
# END K145 DOC MASK MODEL


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int = 0):
        super().__init__()
        self.norm_eps = config.norm_eps
        self.local_window = config.local_window if layer_idx % 2 == 0 and layer_idx < config.n_layer - 1 else 0
        self.local_block = config.local_block
        self.n_head = config.n_head
        self.n_kv_head = (config.local_kv_heads if self.local_window and config.local_kv_heads
                          else config.n_head)
        self.q_per_kv = self.n_head // self.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        assert self.head_dim * self.n_head == self.n_embd
        self.c_q = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_k = Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        self.value_mix = nn.Parameter(torch.tensor([1.0, 0.1])) if config.value_embedding else None
        self.attn_gate = Linear(config.n_embd, config.n_head, bias=False) if config.attention_gate else None
        self.exclusive_attention = config.exclusive_attention
        self.qk_norm = getattr(config, "qk_norm", "rms")
        self.rotary = bool(getattr(config, "rotary", True))
        self.rotary_impl = getattr(config, "rotary_impl", "cat") if self.rotary else "cat"
        self.attn_epilogue = getattr(config, "attn_epilogue", "bhtd")
        self.attn_scale = float(getattr(config, "attn_scale", 0.0)) or None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                value_embedding: torch.Tensor | None = None,
                extra_weight: torch.Tensor | None = None, doc: torch.Tensor | None = None):
        """P4CS-S12: with extra_weight [m, C], also returns x @ extra_weight.T (fused when FUSED_QKV)."""
        b, t, c = x.shape
        gate_logits = None
        extra_logits = None
        if FUSED_QKV:
            weights = [self.c_q.weight, self.c_k.weight, self.c_v.weight]
            kv = self.n_kv_head * self.head_dim
            sizes = [self.n_embd, kv, kv]
            if self.rotary_impl == "fold":
                qk_w = torch.cat((self.c_q.weight, self.c_k.weight), dim=0)
                weights = [qk_w, swap_halves(qk_w, self.head_dim, dim=0), self.c_v.weight]
                sizes = [self.n_embd + kv, self.n_embd + kv, kv]
            if self.attn_gate is not None:
                weights.append(self.attn_gate.weight)
            if extra_weight is not None:
                weights.append(extra_weight)
            sizes += [self.n_head] if self.attn_gate is not None else []
            sizes += [extra_weight.shape[0]] if extra_weight is not None else []
            cast = [w.to(dtype=x.dtype) for w in weights]
            rows = sum(sizes)
            if FUSED_PAD and rows % FUSED_PAD:
                pad = FUSED_PAD - rows % FUSED_PAD
                cast.append(torch.zeros(pad, x.shape[-1], dtype=x.dtype, device=x.device))
                sizes = sizes + [pad]
            fused = F.linear(x, torch.cat(cast, dim=0))
            parts = fused.split(sizes, dim=-1)
            if self.rotary_impl == "cat":
                q = parts[0].reshape(b, t, self.n_head, self.head_dim)
                k = parts[1].reshape(b, t, self.n_kv_head, self.head_dim)
                v = parts[2].reshape(b, t, self.n_kv_head, self.head_dim)
                rest = 3
            else:
                if self.rotary_impl == "fold":
                    qk, swapped, v, rest = parts[0], parts[1], parts[2], 3
                else:
                    qk = fused[..., :self.n_embd + kv]
                    swapped, v, rest = swap_halves(qk, self.head_dim), parts[2], 3
                qk = rotary_flat(qk, swapped, cos, sin)
                q = qk[..., :self.n_embd].reshape(b, t, self.n_head, self.head_dim)
                k = qk[..., self.n_embd:].reshape(b, t, self.n_kv_head, self.head_dim)
                v = v.reshape(b, t, self.n_kv_head, self.head_dim)
                cos = sin = None
            if self.attn_gate is not None:
                gate_logits = parts[rest]
            if extra_weight is not None:
                extra_logits = parts[rest + 1 if self.attn_gate is not None else rest]
        else:
            if extra_weight is not None:
                extra_logits = F.linear(x, extra_weight.to(dtype=x.dtype))
            q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
            k = self.c_k(x).view(b, t, self.n_kv_head, self.head_dim)
            v = self.c_v(x).view(b, t, self.n_kv_head, self.head_dim)
            if self.rotary_impl != "cat":
                qk = torch.cat((q.flatten(2), k.flatten(2)), dim=-1)
                qk = rotary_flat(qk, swap_halves(qk, self.head_dim), cos, sin)
                q = qk[..., :self.n_embd].reshape(b, t, self.n_head, self.head_dim)
                k = qk[..., self.n_embd:].reshape(b, t, self.n_kv_head, self.head_dim)
                cos = sin = None
        y = (self._attend(x, q, k, v, gate_logits, value_embedding, cos, sin) if doc is None
             else self._attend(x, q, k, v, gate_logits, value_embedding, cos, sin, doc=doc))
        if extra_weight is not None:
            return self.c_proj(y), extra_logits
        return self.c_proj(y)

    def _attend(self, x, q, k, v, gate_logits, value_embedding, cos, sin, doc=None):
        """P4CS-S13: everything between the input projections and c_proj (unchanged ops/order).
        q: [b,t,h,d]; k, v: [b,t,kvh,d]; returns y: [b,t,c] before the output projection."""
        b, t, c = x.shape
        if self.value_mix is not None:
            ve = value_embedding.view(b, t, self.n_head, self.head_dim)
            if self.q_per_kv > 1:
                ve = ve.reshape(b, t, self.n_kv_head, self.q_per_kv, self.head_dim).mean(dim=3)
            mix = self.value_mix.to(v.dtype)
            v = mix[0] * v + mix[1] * ve
        rotary = self.rotary and cos is not None
        if rotary and self.qk_norm == "rms":
            q = norm(apply_rotary_emb(q, cos, sin), self.norm_eps)
            k = norm(apply_rotary_emb(k, cos, sin), self.norm_eps)
        else:
            if rotary:
                q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
            if self.qk_norm == "rms":
                q, k = norm(q, self.norm_eps), norm(k, self.norm_eps)
        v_tok = v
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if doc is not None:
            y = doc_sdpa(q, k, v, self.attn_scale, doc)
        elif self.local_window and self.q_per_kv > 1:
            y = local_query_folded_attention(q, k, v, self.local_window, self.local_block)
        else:
            y = (local_causal_attention(q, k, v, self.local_window, self.local_block)
                 if self.local_window else (F.scaled_dot_product_attention(q, k, v, is_causal=True) if self.attn_scale is None
                                            else F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)))
        if self.attn_epilogue == "bthd" and self.q_per_kv == 1:
            y = y.transpose(1, 2)
            if self.exclusive_attention:
                vn = F.normalize(v_tok, dim=-1)
                y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
            if self.attn_gate is not None:
                gate = 2.0 * torch.sigmoid(gate_logits if gate_logits is not None else self.attn_gate(x))
                y = y * gate.unsqueeze(-1)
            return y.contiguous().view(b, t, c)
        if self.exclusive_attention:
            vn = F.normalize(v, dim=-1)
            if self.q_per_kv > 1:
                yg = y.reshape(b, self.n_kv_head, self.q_per_kv, t, self.head_dim)
                vn = vn.unsqueeze(2)
                y = (yg - (yg * vn).sum(dim=-1, keepdim=True) * vn).reshape(b, self.n_head, t, self.head_dim)
            else:
                y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
        if self.attn_gate is not None:
            gate = 2.0 * torch.sigmoid(gate_logits if gate_logits is not None else self.attn_gate(x))
            y = y * gate.transpose(1, 2).unsqueeze(-1)
        return y.transpose(1, 2).contiguous().view(b, t, c)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ffn_type = config.ffn_type
        if self.ffn_type == "swiglu":
            hidden = (2 * config.mlp_ratio * config.n_embd) // 3
            self.c_fc = Linear(config.n_embd, 2 * hidden, bias=False)
            self.c_proj = Linear(hidden, config.n_embd, bias=False)
        else:
            hidden = config.mlp_ratio * config.n_embd
            self.c_fc = Linear(config.n_embd, hidden, bias=False)
            self.c_proj = Linear(hidden, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = self.c_fc(x)
        if self.ffn_type == "swiglu":
            gate, up = fused.chunk(2, dim=-1)
            return self.c_proj(F.silu(gate) * up)
        return self.c_proj(relu_squared(fused))


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int = 0):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.norm_eps = config.norm_eps
        self.memory_gate = Linear(config.n_embd, 1, bias=False) if config.ngram_buckets else None
        self.memory_lambda = nn.Parameter(torch.full((1,), 0.05)) if config.ngram_buckets else None
        self.mlp = MLP(config)
        self.resid_lambda = nn.Parameter(torch.ones(1))
        self.x0_lambda = nn.Parameter(torch.zeros(1))
        self.bf16_residual = config.bf16_residual
        self.memgate_early = bool(getattr(config, "memgate_early", False)) and self.memory_gate is not None
        self.parallel_block = bool(getattr(config, "parallel_block", False))

    def forward(self, x: torch.Tensor, x0: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                value_embedding: torch.Tensor | None = None,
                memory: torch.Tensor | None = None, doc: torch.Tensor | None = None) -> torch.Tensor:
        resid = self.resid_lambda.to(x.dtype) if self.bf16_residual else self.resid_lambda
        skip = self.x0_lambda.to(x.dtype) if self.bf16_residual else self.x0_lambda
        x = resid * x + skip * x0
        if self.parallel_block:
            return self._parallel(x, x0, cos, sin, value_embedding, memory)
        if self.memgate_early:
            attn_out, gate_logit = self.attn(norm(x, self.norm_eps), cos, sin, value_embedding,
                                             extra_weight=self.memory_gate.weight, doc=doc)
            x = x + attn_out
            gate = 2.0 * torch.sigmoid(gate_logit)
            x = x + self.memory_lambda.to(x.dtype) * gate * memory
            x = x + self.mlp(norm(x, self.norm_eps))
            return x
        x = x + self.attn(norm(x, self.norm_eps), cos, sin, value_embedding, doc=doc)
        if self.memory_gate is not None:
            gate = 2.0 * torch.sigmoid(self.memory_gate(norm(x, self.norm_eps)))
            x = x + self.memory_lambda.to(x.dtype) * gate * memory
        x = x + self.mlp(norm(x, self.norm_eps))
        return x


def _block_parallel(self, x, x0, cos, sin, value_embedding, memory):
    """P4CS-S13 parallel block: x + c_proj([attend(h), mlp_act(h)]) + gated memory, with h = norm(x).

    One TensorE matmul produces q, k, v, the attention gate, the memory gate and the MLP gate/up
    (weights concatenated; parameters stay separate for the optimizer). One matmul applies both
    output projections: [y, m] @ [W_attn_proj | W_mlp_proj]^T == y @ W_a^T + m @ W_m^T.
    """
    a, mlp = self.attn, self.mlp
    b, t, c = x.shape
    h = norm(x, self.norm_eps)
    kv = a.n_kv_head * a.head_dim
    w_parts = [a.c_q.weight, a.c_k.weight, a.c_v.weight]
    sizes = [a.n_embd, kv, kv]
    if a.attn_gate is not None:
        w_parts.append(a.attn_gate.weight); sizes.append(a.n_head)
    if self.memory_gate is not None:
        w_parts.append(self.memory_gate.weight); sizes.append(1)
    w_parts.append(mlp.c_fc.weight); sizes.append(mlp.c_fc.weight.shape[0])
    if PARALLEL_REFERENCE:
        parts = [F.linear(h, w.to(dtype=h.dtype)) for w in w_parts]
    else:
        parts = F.linear(h, torch.cat([w.to(dtype=h.dtype) for w in w_parts], dim=0)).split(sizes, dim=-1)
    q = parts[0].reshape(b, t, a.n_head, a.head_dim)
    k = parts[1].reshape(b, t, a.n_kv_head, a.head_dim)
    v = parts[2].reshape(b, t, a.n_kv_head, a.head_dim)
    idx = 3
    gate_logits = None
    if a.attn_gate is not None:
        gate_logits = parts[idx]; idx += 1
    mem_logit = None
    if self.memory_gate is not None:
        mem_logit = parts[idx]; idx += 1
    fc = parts[idx]
    y = a._attend(h, q, k, v, gate_logits, value_embedding, cos, sin)
    if mlp.ffn_type == "swiglu":
        g, u = fc.chunk(2, dim=-1)
        m = F.silu(g) * u
    else:
        m = relu_squared(fc)
    if PARALLEL_REFERENCE:
        out = F.linear(y, a.c_proj.weight.to(dtype=h.dtype)) + F.linear(m, mlp.c_proj.weight.to(dtype=h.dtype))
    else:
        out = F.linear(torch.cat([y, m], dim=-1),
                       torch.cat([a.c_proj.weight.to(dtype=h.dtype), mlp.c_proj.weight.to(dtype=h.dtype)], dim=1))
    x = x + out
    if self.memory_gate is not None:
        x = x + self.memory_lambda.to(x.dtype) * (2.0 * torch.sigmoid(mem_logit)) * memory
    return x


Block._parallel = _block_parallel


def unet_decoder_source(n_layer: int, i: int):
    """P4CS-S11: for decoder layer i, (weight index, encoder layer whose output it adds); else None."""
    half = n_layer // 2
    if i >= n_layer - half:
        return i - (n_layer - half), n_layer - 1 - i
    return None


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        global NORM_MODE
        NORM_MODE = getattr(config, "norm_mode", "fp32")
        padded_vocab_size = ((config.vocab_size + 63) // 64) * 64
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        if config.byte_head_rank:
            with torch.random.fork_rng(devices=[]):
                self.byte_head = ByteCompositionalHead(config)
        if config.value_embedding:
            self.transformer["wve"] = nn.Embedding(padded_vocab_size, config.n_embd)
        if config.ngram_buckets:
            self.transformer["ngram"] = NGramMemory(config)
        if config.unet_skips:
            self.skip_weights = nn.Parameter(torch.zeros(config.n_layer // 2))
        if getattr(config, "smear", False):
            self.smear_gate = nn.Parameter(torch.zeros(1, SMEAR_GATE_DIM))
            self.smear_lambda = nn.Parameter(torch.zeros(1))
        if getattr(config, "backout_layer", 0):
            self.backout_lambda = nn.Parameter(torch.zeros(1))
        cos, sin = self._precompute_rotary_embeddings(config.sequence_len, config.n_embd // config.n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.rotary_flat = getattr(config, "rotary", True) and getattr(config, "rotary_impl", "cat") != "cat"
        if self.rotary_flat:
            cf, sf = self._flat_tables(cos, sin)
            self.register_buffer("rope_cf", cf, persistent=False)
            self.register_buffer("rope_sf", sf, persistent=False)

    @torch.no_grad()
    def init_weights(self) -> None:
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        if self.config.byte_head_rank:
            torch.nn.init.zeros_(self.byte_head.hidden_proj.weight)
            self.byte_head.scale.fill_(0.10)
        s = math.sqrt(3.0) * self.config.n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            block.resid_lambda.fill_(1.0)
            block.x0_lambda.fill_(0.05)
            if block.attn.value_mix is not None:
                block.attn.value_mix.copy_(torch.tensor([1.0, 0.1], device=block.attn.value_mix.device))
            if block.attn.attn_gate is not None:
                torch.nn.init.zeros_(block.attn.attn_gate.weight)
            if block.memory_gate is not None:
                torch.nn.init.zeros_(block.memory_gate.weight)
                block.memory_lambda.fill_(0.05)
        if self.config.ngram_buckets:
            for table in self.transformer.ngram.tables:
                torch.nn.init.normal_(table.weight, mean=0.0, std=0.8)
            bound = math.sqrt(3.0 / (len(self.transformer.ngram.orders) * self.config.ngram_dim))
            torch.nn.init.uniform_(self.transformer.ngram.proj.weight, -bound, bound)
        if self.config.value_embedding:
            torch.nn.init.normal_(self.transformer.wve.weight, mean=0.0, std=0.8)
        if self.config.unet_skips:
            self.skip_weights.zero_()
        if getattr(self.config, "smear", False):
            self.smear_gate.zero_()
            self.smear_lambda.zero_()
        if getattr(self.config, "backout_layer", 0):
            self.backout_lambda.zero_()
        cos, sin = self._precompute_rotary_embeddings(self.config.sequence_len, self.config.n_embd // self.config.n_head)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        if self.rotary_flat:
            cf, sf = self._flat_tables(cos, sin)
            self.rope_cf.copy_(cf)
            self.rope_sf.copy_(sf)

    def _flat_tables(self, cos, sin):
        """P4CS-S17: [1,T,1,d/2] cos/sin -> [1,T,(h+kvh)*d] tables [cos,cos], [sin,-sin] per head."""
        heads = 2 * self.config.n_head
        cf = torch.cat((cos, cos), dim=-1).expand(-1, -1, heads, -1).flatten(2)
        sf = torch.cat((sin, -sin), dim=-1).expand(-1, -1, heads, -1).flatten(2)
        return cf.contiguous(), sf.contiguous()

    def rope(self, t: int):
        """Rotary tables handed to every block: parent's cos/sin, or S17's flat tables."""
        if self.rotary_flat:
            return self.rope_cf[:, :t], self.rope_sf[:, :t]
        return self.cos[:, :t], self.sin[:, :t]

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int = 100000):
        device = self.transformer.wte.weight.device
        base = getattr(self.config, "rope_base", base)
        frac = getattr(self.config, "rope_frac", 1.0)
        freqs = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        if frac >= 1.0:
            inv_freq = 1.0 / (base ** (freqs / head_dim))
        else:
            n_rot = max(1, round(frac * (head_dim // 2)))
            inv_freq = torch.cat(((1.0 / base) ** torch.linspace(0, 1, n_rot, dtype=torch.float32, device=device),
                                  torch.zeros(head_dim // 2 - n_rot, dtype=torch.float32, device=device)))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        table = torch.outer(t, inv_freq)
        cos = table.cos().to(COMPUTE_DTYPE)[None, :, None, :]
        sin = table.sin().to(COMPUTE_DTYPE)[None, :, None, :]
        return cos, sin

    def get_device(self) -> torch.device:
        return self.transformer.wte.weight.device

    @torch.no_grad()
    def set_token_byte_descriptors(self, tokenizer: Tokenizer) -> None:
        if self.config.byte_head_rank:
            self.byte_head.set_descriptors(tokenizer)

    def estimate_flops(self) -> int:
        """Estimate FLOPs per token (forward + backward). Attention QK^T and AV are O(T) per token."""
        nparams = sum(p.numel() for p in self.parameters())
        non_matmul = self.transformer.wte.weight.numel() + 2 * self.config.n_layer
        if self.config.value_embedding:
            non_matmul += self.transformer.wve.weight.numel() + 2 * self.config.n_layer
        byte_head_extra = 0
        if self.config.unet_skips:
            non_matmul += self.skip_weights.numel()
        if getattr(self.config, "smear", False):
            non_matmul += self.smear_gate.numel() + 1
        if getattr(self.config, "backout_layer", 0):
            non_matmul += 1
        if self.config.ngram_buckets:
            non_matmul += sum(p.numel() for p in self.transformer.ngram.tables.parameters())
            non_matmul += self.config.n_layer
        if self.config.byte_head_rank:
            non_matmul += sum(p.numel() for emb in (self.byte_head.first, self.byte_head.second,
                                                     self.byte_head.penult, self.byte_head.last,
                                                     self.byte_head.length) for p in emb.parameters())
            non_matmul += self.byte_head.scale.numel()
            byte_head_extra = 6 * self.config.byte_head_rank * self.config.vocab_size
        h = self.config.n_head
        d = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        spans = 0.0
        for block in self.transformer.h:
            if block.attn.local_window:
                qblock = block.attn.local_block
                padded_t = ((t + qblock - 1) // qblock) * qblock
                spans += (padded_t / t) * (block.attn.local_window + qblock)
            else:
                spans += t
        attn_flops = int(12 * h * d * spans)
        return 6 * (nparams - non_matmul) + attn_flops + byte_head_extra

    def setup_optimizer(self, distributed_optimizer: str = "replicated"):
        scalar_params = []
        matrix_params = []
        gate_params = []
        for block in self.transformer.h:
            scalar_params.extend([block.resid_lambda, block.x0_lambda])
            for projection in (block.attn.c_q, block.attn.c_k, block.attn.c_v, block.attn.c_proj):
                matrix_params.extend(projection.parameters())
            matrix_params.extend(block.mlp.parameters())
            if block.attn.value_mix is not None:
                scalar_params.append(block.attn.value_mix)
            if block.attn.attn_gate is not None:
                gate_params.extend(block.attn.attn_gate.parameters())
            if block.memory_gate is not None:
                gate_params.extend(block.memory_gate.parameters())
                scalar_params.append(block.memory_lambda)
        if self.config.ngram_buckets:
            gate_params.extend(self.transformer.ngram.proj.parameters())
        if self.config.byte_head_rank:
            gate_params.extend(self.byte_head.parameters())
        if self.config.unet_skips:
            scalar_params.append(self.skip_weights)
        if getattr(self.config, "smear", False):
            scalar_params.append(self.smear_lambda)
            gate_params.append(self.smear_gate)
        if getattr(self.config, "backout_layer", 0):
            scalar_params.append(self.backout_lambda)
        embedding_params = list(self.transformer.wte.parameters())
        if self.config.value_embedding:
            embedding_params.extend(self.transformer.wve.parameters())
        lm_head_params = list(self.lm_head.parameters())
        dmodel_lr_scale = (self.config.n_embd / 768) ** -0.5
        param_groups = [
            dict(kind="adamw", params=embedding_params, lr=EMBEDDING_LR * dmodel_lr_scale, betas=(0.8, ADAM_BETA2_EMBED), eps=1e-10, weight_decay=0.001),
            dict(kind="adamw", params=lm_head_params, lr=UNEMBEDDING_LR * dmodel_lr_scale, betas=(0.8, ADAM_BETA2_HEAD), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=scalar_params, lr=SCALAR_LR, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        if self.config.ngram_buckets:
            param_groups.append(dict(kind="adamw", params=list(self.transformer.ngram.tables.parameters()),
                                     lr=self.config.ngram_lr * dmodel_lr_scale,
                                     betas=(0.8, ADAM_BETA2_EMBED), eps=1e-10, weight_decay=NGRAM_WD))
        if gate_params:
            param_groups.append(dict(kind="adamw", params=gate_params,
                                     lr=UNEMBEDDING_LR * dmodel_lr_scale,
                                     betas=(0.8, ADAM_BETA2_HEAD), eps=1e-10, weight_decay=0.01))
        matched_fc_ids = ({id(block.mlp.c_fc.weight) for block in self.transformer.h}
                          if self.config.ffn_type == "swiglu" and self.config.swiglu_lr_match else set())
        for shape in sorted({p.shape for p in matrix_params}):
            for match_fc in (False, True):
                params = [p for p in matrix_params if p.shape == shape
                          and (id(p) in matched_fc_ids) == match_fc]
                if not params:
                    continue
                lr = MATRIX_LR
                if match_fc:
                    h2_aspect = max(1.0, self.config.mlp_ratio)
                    fused_aspect = max(1.0, shape[-2] / shape[-1])
                    lr *= math.sqrt(h2_aspect / fused_aspect)
                param_groups.append(dict(kind="muon", params=params, lr=lr, momentum=0.95, beta2=0.90, ns_steps=4, weight_decay=WEIGHT_DECAY))
        opt = (MuonAdamW(param_groups) if distributed_optimizer == "replicated"
               else DistributedMuonAdamW(param_groups, mode=distributed_optimizer))
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
        return opt

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, loss_reduction: str = "mean"):
        _b, t = idx.shape
        assert t <= self.config.sequence_len
        cos, sin = self.rope(t)
        x = embed(self.transformer.wte, idx).to(COMPUTE_DTYPE)
        if getattr(self.config, "smear", False):
            x = smear_tokens(x, self.smear_gate, self.smear_lambda)
        x = norm(x, self.config.norm_eps)
        x0 = x
        ve = norm(embed(self.transformer.wve, idx).to(COMPUTE_DTYPE), self.config.norm_eps) if self.config.value_embedding else None
        memory = self.transformer.ngram(idx) if self.config.ngram_buckets else None
        doc = doc_bounds(idx, self.config.doc_bos) if getattr(self.config, "doc_bos", -1) >= 0 else None
        n_layer, enc_outs = self.config.n_layer, []
        for i, block in enumerate(self.transformer.h):
            if self.config.unet_skips:
                src = unet_decoder_source(n_layer, i)
                if src is not None:
                    x = x + self.skip_weights[src[0]].to(x.dtype) * enc_outs[src[1]]
            x = block(x, x0, cos, sin, ve, memory) if doc is None else block(x, x0, cos, sin, ve, memory, doc=doc)
            if self.config.unet_skips and i < n_layer // 2:
                enc_outs.append(x)
            if i + 1 == getattr(self.config, "backout_layer", 0):
                x_back = x
        if getattr(self.config, "backout_layer", 0):
            x = x - self.backout_lambda.to(x.dtype) * x_back
        x = norm(x, self.config.norm_eps)
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        if self.config.byte_head_rank:
            logits = logits + self.byte_head(x).float()
        cap = getattr(self.config, "logit_softcap", LOGIT_SOFTCAP)
        logits = cap * torch.tanh(logits / cap)
        if targets is None:
            return logits
        loss = training_ce(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
            training=self.training, reduction=loss_reduction,
        )
        if loss_reduction == "none":
            return loss.view_as(targets)
        return loss


def build_config(depth: int = DEPTH, width: int = 0, mlp_ratio: int = 4,
                 head_dim: int = HEAD_DIM, value_embedding: bool = False,
                 attention_gate: bool = False, exclusive_attention: bool = False,
                 bf16_residual: bool = False,
                 ngram_buckets: int = 0, ngram_dim: int = 128, ngram_lr: float = 0.10,
                 local_window: int = 0, local_block: int = 128,
                 norm_eps: float | None = None, local_kv_heads: int = 0,
                 byte_head_rank: int = 0) -> GPTConfig:
    if depth <= 0 or width < 0 or head_dim <= 0 or head_dim % 2:
        raise ValueError("invalid depth, width, or rotary head dimension")
    base_dim = width or depth * ASPECT_RATIO
    n_embd = ((base_dim + head_dim - 1) // head_dim) * head_dim
    if width and width != n_embd:
        raise ValueError("explicit width must be a multiple of head_dim")
    return GPTConfig(sequence_len=SEQ_LEN, vocab_size=TOKENIZER_VOCAB_SIZE,
                     n_layer=depth, n_head=n_embd // head_dim, n_embd=n_embd,
                     mlp_ratio=mlp_ratio, value_embedding=value_embedding,
                     attention_gate=attention_gate, exclusive_attention=exclusive_attention,
                     local_kv_heads=local_kv_heads,
                     bf16_residual=bf16_residual,
                     ngram_buckets=ngram_buckets, ngram_dim=ngram_dim, ngram_lr=ngram_lr,
                     local_window=local_window, local_block=local_block, norm_eps=norm_eps,
                     byte_head_rank=byte_head_rank)



POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]



def row_update_floor_lr_preserve(
    update: torch.Tensor,
    weight: torch.Tensor,
    rho: float = ROW_FLOOR_RHO,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Boost under-updated output rows while preserving matrix update magnitude.

    update/weight may have leading stack dimensions followed by [out, in].
    The floor target is each matrix's current global ||u||_F / ||w||_F ratio,
    applied per output row. After rowwise lifting, a per-matrix Frobenius
    renormalization restores the exact pre-floor update norm in FP32.
    """
    if rho <= 0:
        return update
    u = update.float()
    w = weight.float()
    base_norm = u.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    weight_norm = w.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    global_uw = base_norm / weight_norm

    row_w = w.norm(dim=-1, keepdim=True)
    row_u = u.norm(dim=-1, keepdim=True).clamp_min(eps)
    target = global_uw * row_w
    row_scale = torch.clamp(target / row_u, min=1.0).pow(rho)
    balanced = u * row_scale

    balanced_norm = balanced.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    balanced = balanced * (base_norm / balanced_norm)
    return balanced.to(update.dtype)


def _muon_math(g, w, momentum_buffer, second, one_minus_momentum, momentum,
               matrix_lr, matrix_lr_wd, beta2: float, ns_steps: int):
    shape = w.shape[-2:]
    momentum_buffer.lerp_(g, one_minus_momentum)
    g = g.lerp_(momentum_buffer, momentum)
    x = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g
    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if x.shape[-2] > x.shape[-1]:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xtx = x.mT @ x
            x = a * x + x @ (b * xtx + c * (xtx @ xtx))
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xxt = x @ x.mT
            x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    g = x

    red_dim = -1 if shape[-2] >= shape[-1] else -2
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second.lerp_(v_mean, 1 - beta2)
    step_size = second.clamp_min(1e-10).rsqrt()
    scaled = (v_mean * red_dim_size) * step_size.square()
    v_norm_new = scaled.sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(g.dtype)

    g = row_update_floor_lr_preserve(g, w)

    lr = matrix_lr
    lr_wd = matrix_lr_wd
    mask = (g * w) >= 0
    scaled_update = (lr * g.float()).to(g.dtype)
    w.sub_(scaled_update + lr_wd * w * mask)


def _adam_math(weight, grad, first, second, decay, negative_lr, bias1, bias2,
               beta1: float, beta2: float, eps: float):
    weight.mul_(decay)
    first.lerp_(grad, 1 - beta1)
    second.lerp_(grad.square(), 1 - beta2)
    update = first / bias1 / ((second / bias2).sqrt() + eps)
    weight.addcmul_(update, negative_lr)


def _lean_pack(stashed, current, stack: bool, padded: int):
    """P4CS-S19: one graph per optimizer group. Sums each parameter's microbatch gradients in
    autograd's order ((g1 + g2) + ...) and packs them exactly as the parent's `full` buffer:
    stacked rows (Muon) or a flat vector (AdamW/bucketed), zero padding to `padded`."""
    grads = []
    for i, g in enumerate(current):
        acc = None
        for mb in stashed:
            acc = mb[i] if acc is None else acc + mb[i]
        grads.append(g if acc is None else acc + g)
    if stack:
        out = torch.stack(grads)
        if padded > len(grads):
            out = torch.cat((out, out.new_zeros((padded - len(grads), *out.shape[1:]))))
        return out
    out = torch.cat([g.reshape(-1) for g in grads])
    if padded > out.numel():
        out = torch.cat((out, out.new_zeros(padded - out.numel())))
    return out


def _lean_small_adam(params, grad, first, second, decay, negative_lr, bias1, bias2,
                     beta1: float, beta2: float, eps: float):
    """P4CS-S19: the parent's packed small-group AdamW (same _adam_math ops and order), with
    the weight gather inside the graph and the already-packed reduced gradient as input."""
    weight = torch.cat([p.reshape(-1) for p in params])
    _adam_math(weight, grad, first, second, decay, negative_lr, bias1, bias2, beta1, beta2, eps)
    return weight


_MUON_MATH = _muon_math

# BEGIN K7 W2
XSA_FAST = False
MUON_NORM_MM = False


def _k7_rownorm(t):
    """||t||_2 over the last dim, keepdim, as a matmul of the squares with a ones column."""
    ones = torch.ones((t.shape[-1], 1), dtype=t.dtype, device=t.device)
    return torch.sqrt((t * t) @ ones)


def _k7_frob(t):
    """Frobenius norm over the last two dims, keepdim, as two ones-matmuls on the squares."""
    ones_c = torch.ones((t.shape[-1], 1), dtype=t.dtype, device=t.device)
    ones_r = torch.ones((1, t.shape[-2]), dtype=t.dtype, device=t.device)
    return torch.sqrt(ones_r @ ((t * t) @ ones_c))


def _k7_row_floor_mm(
    update: torch.Tensor,
    weight: torch.Tensor,
    rho: float = ROW_FLOOR_RHO,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Boost under-updated output rows while preserving matrix update magnitude.

    update/weight may have leading stack dimensions followed by [out, in].
    The floor target is each matrix's current global ||u||_F / ||w||_F ratio,
    applied per output row. After rowwise lifting, a per-matrix Frobenius
    renormalization restores the exact pre-floor update norm in FP32.
    """
    if rho <= 0:
        return update
    u = update.float()
    w = weight.float()
    base_norm = _k7_frob(u).clamp_min(eps)
    weight_norm = _k7_frob(w).clamp_min(eps)
    global_uw = base_norm / weight_norm

    row_w = _k7_rownorm(w)
    row_u = _k7_rownorm(u).clamp_min(eps)
    target = global_uw * row_w
    row_scale = torch.clamp(target / row_u, min=1.0).pow(rho)
    balanced = u * row_scale

    balanced_norm = _k7_frob(balanced).clamp_min(eps)
    balanced = balanced * (base_norm / balanced_norm)
    return balanced.to(update.dtype)

def _k7_attend_xsa_fast(self, x, q, k, v, gate_logits, value_embedding, cos, sin, doc=None):
    """P4CS-S13: everything between the input projections and c_proj (unchanged ops/order).
    q: [b,t,h,d]; k, v: [b,t,kvh,d]; returns y: [b,t,c] before the output projection."""
    b, t, c = x.shape
    if self.value_mix is not None:
        ve = value_embedding.view(b, t, self.n_head, self.head_dim)
        if self.q_per_kv > 1:
            ve = ve.reshape(b, t, self.n_kv_head, self.q_per_kv, self.head_dim).mean(dim=3)
        mix = self.value_mix.to(v.dtype)
        v = mix[0] * v + mix[1] * ve
    rotary = self.rotary and cos is not None
    if rotary and self.qk_norm == "rms":
        q = norm(apply_rotary_emb(q, cos, sin), self.norm_eps)
        k = norm(apply_rotary_emb(k, cos, sin), self.norm_eps)
    else:
        if rotary:
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.qk_norm == "rms":
            q, k = norm(q, self.norm_eps), norm(k, self.norm_eps)
    v_tok = v
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if doc is not None:
        y = doc_sdpa(q, k, v, self.attn_scale, doc)
    elif self.local_window and self.q_per_kv > 1:
        y = local_query_folded_attention(q, k, v, self.local_window, self.local_block)
    else:
        y = (local_causal_attention(q, k, v, self.local_window, self.local_block)
             if self.local_window else (F.scaled_dot_product_attention(q, k, v, is_causal=True) if self.attn_scale is None
                                        else F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)))
    if self.attn_epilogue == "bthd" and self.q_per_kv == 1:
        y = y.transpose(1, 2)
        if self.exclusive_attention:
            vv = (v_tok * v_tok).sum(dim=-1, keepdim=True).clamp_min(1e-24)
            y = y - ((y * v_tok).sum(dim=-1, keepdim=True) / vv) * v_tok
        if self.attn_gate is not None:
            gate = 2.0 * torch.sigmoid(gate_logits if gate_logits is not None else self.attn_gate(x))
            y = y * gate.unsqueeze(-1)
        return y.contiguous().view(b, t, c)
    if self.exclusive_attention:
        vv = (v * v).sum(dim=-1, keepdim=True).clamp_min(1e-24)
        if self.q_per_kv > 1:
            yg = y.reshape(b, self.n_kv_head, self.q_per_kv, t, self.head_dim)
            vg, vvg = v.unsqueeze(2), vv.unsqueeze(2)
            y = (yg - ((yg * vg).sum(dim=-1, keepdim=True) / vvg) * vg).reshape(b, self.n_head, t, self.head_dim)
        else:
            y = y - ((y * v).sum(dim=-1, keepdim=True) / vv) * v
    if self.attn_gate is not None:
        gate = 2.0 * torch.sigmoid(gate_logits if gate_logits is not None else self.attn_gate(x))
        y = y * gate.transpose(1, 2).unsqueeze(-1)
    return y.transpose(1, 2).contiguous().view(b, t, c)



def k7_install(xsa_fast: bool, muon_norm_mm: bool) -> None:
    global XSA_FAST, MUON_NORM_MM, row_update_floor_lr_preserve
    XSA_FAST, MUON_NORM_MM = bool(xsa_fast), bool(muon_norm_mm)
    if XSA_FAST:
        CausalSelfAttention._attend = _k7_attend_xsa_fast
    if MUON_NORM_MM:
        row_update_floor_lr_preserve = _k7_row_floor_mm
# END K7 W2

# BEGIN K8 LITE NORMS
XSA_LITE = False
MUON_LITE = False


def _k8_normalize(x):
    """F.normalize(x, dim=-1) (eps 1e-12) without .norm(): x / max(sqrt(sum(x*x)), 1e-12)."""
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True)).clamp_min(1e-12)


def _k8_muon_math_lite(g, w, momentum_buffer, second, one_minus_momentum, momentum,
               matrix_lr, matrix_lr_wd, beta2: float, ns_steps: int):
    shape = w.shape[-2:]
    momentum_buffer.lerp_(g, one_minus_momentum)
    g = g.lerp_(momentum_buffer, momentum)
    x = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g
    x = x / (torch.sqrt((x * x).sum(dim=(-2, -1), keepdim=True)) * 1.01 + 1e-6)
    if x.shape[-2] > x.shape[-1]:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xtx = x.mT @ x
            x = a * x + x @ (b * xtx + c * (xtx @ xtx))
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xxt = x @ x.mT
            x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    g = x

    red_dim = -1 if shape[-2] >= shape[-1] else -2
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second.lerp_(v_mean, 1 - beta2)
    step_size = second.clamp_min(1e-10).rsqrt()
    scaled = (v_mean * red_dim_size) * step_size.square()
    v_norm_new = scaled.sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(g.dtype)

    g = row_update_floor_lr_preserve(g, w)

    lr = matrix_lr
    lr_wd = matrix_lr_wd
    mask = (g * w) >= 0
    scaled_update = (lr * g.float()).to(g.dtype)
    w.sub_(scaled_update + lr_wd * w * mask)


def _k8_attend_xsa_lite(self, x, q, k, v, gate_logits, value_embedding, cos, sin, doc=None):
    """P4CS-S13: everything between the input projections and c_proj (unchanged ops/order).
    q: [b,t,h,d]; k, v: [b,t,kvh,d]; returns y: [b,t,c] before the output projection."""
    b, t, c = x.shape
    if self.value_mix is not None:
        ve = value_embedding.view(b, t, self.n_head, self.head_dim)
        if self.q_per_kv > 1:
            ve = ve.reshape(b, t, self.n_kv_head, self.q_per_kv, self.head_dim).mean(dim=3)
        mix = self.value_mix.to(v.dtype)
        v = mix[0] * v + mix[1] * ve
    rotary = self.rotary and cos is not None
    if rotary and self.qk_norm == "rms":
        q = norm(apply_rotary_emb(q, cos, sin), self.norm_eps)
        k = norm(apply_rotary_emb(k, cos, sin), self.norm_eps)
    else:
        if rotary:
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.qk_norm == "rms":
            q, k = norm(q, self.norm_eps), norm(k, self.norm_eps)
    v_tok = v
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if doc is not None:
        y = doc_sdpa(q, k, v, self.attn_scale, doc)
    elif self.local_window and self.q_per_kv > 1:
        y = local_query_folded_attention(q, k, v, self.local_window, self.local_block)
    else:
        y = (local_causal_attention(q, k, v, self.local_window, self.local_block)
             if self.local_window else (F.scaled_dot_product_attention(q, k, v, is_causal=True) if self.attn_scale is None
                                        else F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)))
    if self.attn_epilogue == "bthd" and self.q_per_kv == 1:
        y = y.transpose(1, 2)
        if self.exclusive_attention:
            vn = _k8_normalize(v_tok)
            y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
        if self.attn_gate is not None:
            gate = 2.0 * torch.sigmoid(gate_logits if gate_logits is not None else self.attn_gate(x))
            y = y * gate.unsqueeze(-1)
        return y.contiguous().view(b, t, c)
    if self.exclusive_attention:
        vn = _k8_normalize(v)
        if self.q_per_kv > 1:
            yg = y.reshape(b, self.n_kv_head, self.q_per_kv, t, self.head_dim)
            vn = vn.unsqueeze(2)
            y = (yg - (yg * vn).sum(dim=-1, keepdim=True) * vn).reshape(b, self.n_head, t, self.head_dim)
        else:
            y = y - (y * vn).sum(dim=-1, keepdim=True) * vn
    if self.attn_gate is not None:
        gate = 2.0 * torch.sigmoid(gate_logits if gate_logits is not None else self.attn_gate(x))
        y = y * gate.transpose(1, 2).unsqueeze(-1)
    return y.transpose(1, 2).contiguous().view(b, t, c)



def k8_install(xsa_lite: bool, muon_lite: bool, compile_backend=None) -> None:
    """compile_backend: the backend --compile-optimizer used (it wrapped the parent _muon_math before flags are
    installed), or None when the optimizer runs eagerly."""
    global XSA_LITE, MUON_LITE, _muon_math, _MUON_MATH
    XSA_LITE, MUON_LITE = bool(xsa_lite), bool(muon_lite)
    if XSA_LITE:
        CausalSelfAttention._attend = _k8_attend_xsa_lite
    if MUON_LITE:
        _muon_math = _k8_muon_math_lite
        _MUON_MATH = (torch.compile(_k8_muon_math_lite, backend=compile_backend, dynamic=False, fullgraph=True)
                      if compile_backend is not None else _k8_muon_math_lite)
# END K8 LITE NORMS

# BEGIN K5 AUDIT FLAGS
LERP_LITE = False
RELU2_LITE = False
SOFTCAP_MUL = False


def _k5_lerp_(a, b, w: float):
    """a.lerp_(b, w) for a Python-float weight, written as the branch lerp's decomposition takes (no select)."""
    if abs(w) < 0.5:
        return a.add_(w * (b - a))
    return a.copy_((w - 1) * (b - a) + b)


class _K5ReLU2(torch.autograd.Function):
    """relu(x)^2; backward g * (2 * r) with r = relu(x): the relu mask is redundant (r == 0 where x <= 0)."""

    @staticmethod
    def forward(ctx, x):
        r = F.relu(x)
        ctx.save_for_backward(r)
        return r.square()

    @staticmethod
    def backward(ctx, g):
        (r,) = ctx.saved_tensors
        return g * (2 * r)


def _k5_relu2(x):
    return _K5ReLU2.apply(x)


def _k5_muon_math(g, w, momentum_buffer, second, one_minus_momentum, momentum,
               matrix_lr, matrix_lr_wd, beta2: float, ns_steps: int):
    shape = w.shape[-2:]
    momentum_buffer.add_(one_minus_momentum * (g - momentum_buffer))
    g = g.copy_((momentum - 1) * (momentum_buffer - g) + momentum_buffer)
    x = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g
    x = x / (torch.sqrt((x * x).sum(dim=(-2, -1), keepdim=True)) * 1.01 + 1e-6)
    if x.shape[-2] > x.shape[-1]:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xtx = x.mT @ x
            x = a * x + x @ (b * xtx + c * (xtx @ xtx))
    else:
        for a, b, c in POLAR_EXPRESS_COEFFS[:ns_steps]:
            xxt = x @ x.mT
            x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    g = x

    red_dim = -1 if shape[-2] >= shape[-1] else -2
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second.lerp_(v_mean, 1 - beta2)
    step_size = second.clamp_min(1e-10).rsqrt()
    scaled = (v_mean * red_dim_size) * step_size.square()
    v_norm_new = scaled.sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10))).to(g.dtype)

    g = row_update_floor_lr_preserve(g, w)

    lr = matrix_lr
    lr_wd = matrix_lr_wd
    mask = (g * w) >= 0
    scaled_update = (lr * g.float()).to(g.dtype)
    w.sub_(scaled_update + lr_wd * w * mask)


def _k5_adam_math(weight, grad, first, second, decay, negative_lr, bias1, bias2,
               beta1: float, beta2: float, eps: float):
    weight.mul_(decay)
    _k5_lerp_(first, grad, 1 - beta1)
    _k5_lerp_(second, grad.square(), 1 - beta2)
    update = first / bias1 / ((second / bias2).sqrt() + eps)
    weight.addcmul_(update, negative_lr)


def _k5_head(self, x, targets, loss_reduction: str, x_back=None):
    m = self.gpt
    if x_back is not None:
        x = x - m.backout_lambda.to(x.dtype) * x_back
    x = norm(x, m.config.norm_eps)
    cap = getattr(m.config, "logit_softcap", LOGIT_SOFTCAP)
    if FUSED_CE and loss_reduction == "mean" and not m.config.byte_head_rank:
        return _FusedSoftcapCE.apply(x, m.lm_head.weight, targets, float(cap), m.config.vocab_size, FUSED_CE)
    logits = m.lm_head(x)[..., :m.config.vocab_size].float()
    if m.config.byte_head_rank:
        logits = logits + m.byte_head(x).float()
    logits = cap * torch.tanh(logits * (1.0 / cap))
    loss = training_ce(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
        training=m.training, reduction=loss_reduction,
    )
    if loss_reduction == "none":
        return loss.view_as(targets)
    return loss



def k5_install(lerp_lite: bool, relu2_lite: bool, softcap_mul: bool, compile_backend=None) -> None:
    global LERP_LITE, RELU2_LITE, SOFTCAP_MUL, _muon_math, _MUON_MATH, _adam_math, _ADAM_MATH, relu_squared
    LERP_LITE, RELU2_LITE, SOFTCAP_MUL = bool(lerp_lite), bool(relu2_lite), bool(softcap_mul)
    wrap = (lambda f: torch.compile(f, backend=compile_backend, dynamic=False, fullgraph=True)) if compile_backend else (lambda f: f)
    if LERP_LITE:
        _muon_math = _k5_muon_math
        _MUON_MATH = wrap(_k5_muon_math)
        _adam_math = _k5_adam_math
        _ADAM_MATH = wrap(_k5_adam_math)
    if RELU2_LITE:
        relu_squared = _k5_relu2
    if SOFTCAP_MUL:
        SplitCompiledGPT._head = _k5_head
# END K5 AUDIT FLAGS

# BEGIN K9 SAVE-LITE FLAGS
MLP_SAVE_R = False
NORM_SAVE_BF16 = False


class _K9ReLU2Proj(torch.autograd.Function):
    """c_proj(relu(h)^2) saving only r = relu(h) (and the bf16 weight); s = r*r is recomputed in the backward.
    Same ops as --relu2-lite followed by Linear's autograd (grad_s = g @ W, grad_W = g^T @ s, grad_h = grad_s * 2r);
    the forward no longer writes s ([tokens, hidden]) to HBM for the backward."""

    @staticmethod
    def forward(ctx, h, w):
        r = F.relu(h)
        ctx.save_for_backward(r, w)
        return F.linear(r.square(), w)

    @staticmethod
    def backward(ctx, g):
        r, w = ctx.saved_tensors
        s = r.square()
        grad_w = g.reshape(-1, g.shape[-1]).t().matmul(s.reshape(-1, s.shape[-1]))
        return g.matmul(w) * (2 * r), grad_w


def _k9_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    fused = self.c_fc(x)
    if self.ffn_type == "swiglu":
        gate, up = fused.chunk(2, dim=-1)
        return self.c_proj(F.silu(gate) * up)
    return _K9ReLU2Proj.apply(fused, self.c_proj.weight.to(dtype=fused.dtype))


class _K9NormF32(torch.autograd.Function):
    """norm()'s fp32 mode, F.rms_norm(x.float(), eps).to(x.dtype), with the composite's own forward and backward
    ops in the same order (as AOTAutograd traces them), but saving x in its own dtype instead of the fp32 copy:
    the backward re-makes x.float(), which is exact."""

    @staticmethod
    def forward(ctx, x, eps: float):
        xf = x.float()
        r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(x, r)
        return (xf * r).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, r = ctx.saved_tensors
        xf = x.float()
        gf = g.float()
        s = (gf * xf).sum(-1, keepdim=True)
        e = (s * -0.5 * r.pow(3)).expand(xf.shape) / xf.shape[-1]
        return (gf * r + e * (xf.pow(1.0) * 2.0)).to(x.dtype), None


_k9_norm_orig = None


def _k9_norm(x: torch.Tensor, eps: float | None = None) -> torch.Tensor:
    if eps is None or NORM_MODE != "fp32":
        return _k9_norm_orig(x, eps)
    return _K9NormF32.apply(x, eps)


def k9_install(mlp_save_r: bool, norm_save_bf16: bool) -> None:
    global MLP_SAVE_R, NORM_SAVE_BF16, norm, _k9_norm_orig
    MLP_SAVE_R, NORM_SAVE_BF16 = bool(mlp_save_r), bool(norm_save_bf16)
    if MLP_SAVE_R:
        MLP.forward = _k9_mlp_forward
    if NORM_SAVE_BF16 and _k9_norm_orig is None:
        _k9_norm_orig = norm
        norm = _k9_norm
# END K9 SAVE-LITE FLAGS

# BEGIN Q2 EMBED DMA FLAG
EMBED_DMA = False
Q2_MM_SPLIT = False
_Q2_P = 128
_Q2_ZF = 2048

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _q2_embed_grad(idx, g, n_rows):
        K, D = g.shape
        NT = K // _Q2_P
        CH = max(1, min(NT, 12288 // D))
        out = nl.ndarray((n_rows + _Q2_P, D), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((_Q2_P, _Q2_ZF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        for z in nl.affine_range((n_rows * D) // (_Q2_P * _Q2_ZF)):
            nisa.dma_copy(dst=out.ap(pattern=[[_Q2_ZF, _Q2_P], [1, _Q2_ZF]], offset=z * _Q2_P * _Q2_ZF), src=zero)
        ones = nl.ndarray((_Q2_P, _Q2_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        lower = nl.ndarray((_Q2_P, _Q2_P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.affine_select(dst=lower, pattern=[[-1, _Q2_P]], channel_multiplier=1, on_true_tile=ones,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=-1)
        dummy = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=dummy, pattern=[[0, 1]], offset=n_rows, channel_multiplier=1)
        for ci in nl.static_range((NT + CH - 1) // CH):
            c0 = ci * CH
            nch = min(CH, NT - c0)
            s_all = nl.ndarray((_Q2_P, CH, D), dtype=nl.float32, buffer=nl.sbuf)
            ie_all = nl.ndarray((_Q2_P, CH), dtype=nl.int32, buffer=nl.sbuf)
            for j in nl.affine_range(nch):
                ic = nl.ndarray((_Q2_P, 1), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ic, src=idx.ap(pattern=[[1, _Q2_P], [1, 1]], offset=(c0 + j) * _Q2_P))
                ir = nl.ndarray((_Q2_P, _Q2_P), dtype=nl.int32, buffer=nl.sbuf)
                nisa.dma_copy(dst=ir, src=idx.ap(pattern=[[0, _Q2_P], [1, _Q2_P]], offset=(c0 + j) * _Q2_P))
                icf = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=icf, src=ic)
                irf = nl.ndarray((_Q2_P, _Q2_P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=irf, src=ir)
                eq = nl.ndarray((_Q2_P, _Q2_P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=eq, data=irf, op0=nl.equal, operand0=icf)
                eql = nl.ndarray((_Q2_P, _Q2_P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=eql, data1=eq, data2=lower, op=nl.multiply)
                before = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=before, op=nl.add, data=eql, axis=1, keepdims=True)
                rep = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rep, data=before, op0=nl.minimum, operand0=1.0)
                delta = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=delta, data1=dummy, data2=icf, op=nl.subtract)
                shift = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=shift, data1=rep, data2=delta, op=nl.multiply)
                ief = nl.ndarray((_Q2_P, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ief, data1=icf, data2=shift, op=nl.add)
                nisa.tensor_copy(dst=ie_all[:, j:j + 1], src=ief)
                gt = nl.ndarray((_Q2_P, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt, src=g.ap(pattern=[[D, _Q2_P], [1, D]], offset=(c0 + j) * _Q2_P * D))
                for c in nl.static_range((D + 511) // 512):
                    w = min(512, D - c * 512)
                    acc = nl.ndarray((_Q2_P, w), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=acc, stationary=eq, moving=gt[:, c * 512:c * 512 + w])
                    nisa.tensor_copy(dst=s_all[:, j, c * 512:c * 512 + w], src=acc)
            for j in nl.sequential_range(nch):
                nisa.dma_compute(
                    dst=out.ap(pattern=[[D, _Q2_P], [1, D]], offset=0, vector_offset=ie_all[:, j:j + 1], indirect_dim=0),
                    srcs=[out.ap(pattern=[[D, _Q2_P], [1, D]], offset=0, vector_offset=ie_all[:, j:j + 1], indirect_dim=0),
                          s_all[:, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
        return out

    _Q2_HAS_NKI = True
except Exception:
    _Q2_HAS_NKI = False


def _q2_usable(indices: torch.Tensor, grad_output: torch.Tensor, num_weights: int) -> bool:
    d = grad_output.shape[-1]
    return (EMBED_DMA and _Q2_HAS_NKI and grad_output.device.type == "neuron"
            and indices.numel() % _Q2_P == 0 and (num_weights * d) % (_Q2_P * _Q2_ZF) == 0
            and num_weights + _Q2_P < 2 ** 24)


def _q2_indexed_backward(ctx, grad_output):
    (indices,) = ctx.saved_tensors
    dim = grad_output.shape[-1]
    if _q2_usable(indices, grad_output, ctx.num_weights):
        flat_idx = indices.reshape(-1).to(torch.int32).contiguous()
        flat_g = grad_output.reshape(-1, dim).to(torch.float32).contiguous()
        n = int(ctx.num_weights)
        return _q2_embed_grad(flat_idx, flat_g, n)[:n].to(grad_output.dtype), None
    grad_weight = torch.zeros((ctx.num_weights, dim), dtype=grad_output.dtype, device=grad_output.device)
    grad_weight.index_add_(0, indices.reshape(-1), grad_output.reshape(-1, dim))
    return grad_weight, None


Q2_DIAG = False


def q2_diag(device, rank) -> None:
    """--diag-embed-dma (never trains): on the device, compare _q2_embed_grad with zeros.index_add_ at the production
    shapes (K = 12,288 rows; the n-gram and vocab tables) against a float64 CPU reference, and time both (median of 5,
    eager, synchronized). Prints Q2DIAG lines on rank 0."""
    if getattr(device, "type", None) != "neuron" or not _Q2_HAS_NKI:
        if rank == 0:
            print("Q2DIAG skipped: needs a neuron device and nki", flush=True)
        return
    import torch_neuronx
    gen = torch.Generator().manual_seed(4321)
    for n, d, skew in ((131072, 128, 2.0), (8192, 768, 4.0)):
        k = 12288
        idx_cpu = (torch.rand(k, generator=gen) ** skew * n).to(torch.int32).clamp_(0, n - 1)
        g_cpu = (torch.randn(k, d, generator=gen) * 0.01).to(torch.bfloat16).to(torch.float32)
        ref64 = torch.zeros(n, d, dtype=torch.float64).index_add_(0, idx_cpu.long(), g_cpu.double())
        idx, g = idx_cpu.to(device), g_cpu.to(device)

        def dma():
            return _q2_embed_grad(idx, g, n)[:n]

        def base():
            w = torch.zeros((n, d), dtype=torch.float32, device=device)
            w.index_add_(0, idx, g)
            return w
        outs, times = {}, {}
        for name, fn in (("dma", dma), ("index_add", base)):
            o = fn()
            torch_neuronx.synchronize(device)
            ts = []
            for _ in range(5):
                torch_neuronx.synchronize(device)
                t0 = time.perf_counter()
                o = fn()
                torch_neuronx.synchronize(device)
                ts.append(time.perf_counter() - t0)
            outs[name] = o.cpu().double()
            times[name] = sorted(ts)[2]
        scale = float(ref64.abs().max())
        e_dma = float((outs["dma"] - ref64).abs().max())
        e_base = float((outs["index_add"] - ref64).abs().max())
        if rank == 0:
            print(f"Q2DIAG n={n} d={d} k={k} repeats={k - int(torch.unique(idx_cpu).numel())} "
                  f"dma_ms={1000 * times['dma']:.3f} index_add_ms={1000 * times['index_add']:.3f} "
                  f"maxerr_dma={e_dma:.3e} maxerr_index_add={e_base:.3e} scale={scale:.3e}", flush=True)


def q2_install(embed_dma: bool, mm_split: bool = False, diag: bool = False) -> None:
    global EMBED_DMA, Q2_MM_SPLIT, Q2_DIAG
    EMBED_DMA = bool(embed_dma)
    Q2_MM_SPLIT = bool(mm_split)
    Q2_DIAG = bool(diag)
    if EMBED_DMA:
        _IndexedEmbedding.backward = staticmethod(_q2_indexed_backward)
# END Q2 EMBED DMA FLAG

# BEGIN QH HEAD CE KERNEL
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _qh_ce_bwd(raw, tgt, nlse, rs, nrs, cap):
        N, V = raw.shape
        out = nl.ndarray((N, V), dtype=raw.dtype, buffer=nl.shared_hbm)
        col = nl.ndarray((128, 1024), dtype=nl.float32, buffer=nl.sbuf)
        nisa.iota(dst=col, pattern=[[1, 1024]], offset=0, channel_multiplier=0)
        tg = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        sc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nsc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        tl = nl.ndarray((128, 2), dtype=nl.float32, buffer=nl.sbuf)
        x = nl.ndarray((128, 2, 1024), dtype=raw.dtype, buffer=nl.sbuf)
        u = nl.ndarray((128, 2, 1024), dtype=nl.float32, buffer=nl.sbuf)
        e = nl.ndarray((128, 2, 1024), dtype=nl.float32, buffer=nl.sbuf)
        g = nl.ndarray((128, 2, 1024), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((128, 2, 1024), dtype=nl.float32, buffer=nl.sbuf)
        o = nl.ndarray((128, 2, 1024), dtype=raw.dtype, buffer=nl.sbuf)
        for t in nl.affine_range(N // 128):
            nisa.dma_copy(dst=tg, src=tgt[nl.ds(t * 128, 128), :])
            nisa.dma_copy(dst=nb, src=nlse[nl.ds(t * 128, 128), :])
            nisa.dma_copy(dst=sc, src=rs[nl.ds(t * 128, 128), :])
            nisa.dma_copy(dst=nsc, src=nrs[nl.ds(t * 128, 128), :])
            for c in nl.static_range(V // 1024):
                k = c % 2
                nisa.dma_copy(dst=x[:, k, :], src=raw[nl.ds(t * 128, 128), nl.ds(c * 1024, 1024)])
                nisa.activation(dst=u[:, k, :], op=nl.tanh, data=x[:, k, :], scale=1.0 / cap)
                nisa.activation(dst=e[:, k, :], op=nl.exp, data=u[:, k, :], scale=cap, bias=nb)
                nisa.tensor_scalar(dst=tl[:, k:k + 1], data=tg, op0=nl.subtract, operand0=float(1024 * c))
                nisa.scalar_tensor_tensor(dst=g[:, k, :], data=col, op0=nl.equal, operand0=tl[:, k:k + 1],
                                          op1=nl.subtract, operand1=e[:, k, :], reverse1=True)
                nisa.scalar_tensor_tensor(dst=t1[:, k, :], data=u[:, k, :], op0=nl.multiply, operand0=nsc,
                                          op1=nl.multiply, operand1=u[:, k, :])
                nisa.scalar_tensor_tensor(dst=o[:, k, :], data=t1[:, k, :], op0=nl.add, operand0=sc,
                                          op1=nl.multiply, operand1=g[:, k, :])
                nisa.dma_copy(dst=out[nl.ds(t * 128, 128), nl.ds(c * 1024, 1024)], src=o[:, k, :])
        return out

    _QH_HAS_NKI = True
except Exception:
    _QH_HAS_NKI = False
# END QH HEAD CE KERNEL

# BEGIN QH HEAD CE FLAG
HEAD_CE_NKI = False
QH_DIAG = False


def _qh_lse(z: torch.Tensor) -> torch.Tensor:
    """The parent backward's pass 1 exactly (_ce_chunked_bwd_inner): online log-sum-exp over _CHUNK_SIZE columns."""
    n, v = z.shape
    cs = min(_CHUNK_SIZE, v)
    rmax = torch.full((n, 1), float("-inf"), dtype=z.dtype, device=z.device)
    rsum = torch.zeros((n, 1), dtype=z.dtype, device=z.device)
    for start in range(0, v, cs):
        chunk = z[:, start:min(start + cs, v)]
        cmax = chunk.max(dim=-1, keepdim=True).values
        nmax = torch.maximum(rmax, cmax)
        rsum = rsum * (rmax - nmax).exp() + (chunk - nmax).exp().sum(dim=-1, keepdim=True)
        rmax = nmax
    return rmax + rsum.log()


class _QHSoftcapCE(torch.autograd.Function):
    """--head-ce-nki: softcap + mean CE (ignore -1) on raw [N, V] logits. Forward = the parent's ops (z = cap*tanh(raw/cap),
    FixedCE's chunked forward), so the loss is bit-identical. Backward = one NKI pass (_qh_ce_bwd) from the saved raw
    logits and lse, instead of the parent's FixedCE backward + softcap backward + cast chain."""

    @staticmethod
    def forward(ctx, raw, targets, cap):
        z = cap * torch.tanh(raw.float() / cap)
        loss = _ce_chunked_fwd_inner(z, targets, None, n_classes=z.shape[1], reduction=1, ignore_index=-1,
                                     label_smoothing=0.0, no_batch=False, orig_shape=z.shape)
        lse = _qh_lse(z)
        ctx.save_for_backward(raw, targets, lse)
        ctx.cap = float(cap)
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        raw, targets, lse = ctx.saved_tensors
        valid = (targets != -1).to(torch.float32)
        total = valid.sum()
        gscale = torch.where(total == 0, torch.zeros_like(total), torch.ones_like(total) / total)
        s = (valid * (gscale * grad.to(torch.float32))).unsqueeze(-1).contiguous()
        tf = targets.to(torch.float32).unsqueeze(-1).contiguous()
        draw = _qh_ce_bwd(raw, tf, (-lse).contiguous(), s, (-s).contiguous(), ctx.cap)
        return draw, None, None


def _qh_usable(m, logits_shape, loss_reduction, device) -> bool:
    n = 1
    for d in logits_shape[:-1]:
        n *= d
    return (HEAD_CE_NKI and _QH_HAS_NKI and FIXED_CE and m.training and loss_reduction == "mean"
            and not m.config.byte_head_rank and device.type == "neuron" and n % 128 == 0 and logits_shape[-1] % 1024 == 0)


def _qh_head(self, x, targets, loss_reduction: str, x_back=None):
    m = self.gpt
    if x_back is not None:
        x = x - m.backout_lambda.to(x.dtype) * x_back
    x = norm(x, m.config.norm_eps)
    cap = getattr(m.config, "logit_softcap", LOGIT_SOFTCAP)
    if FUSED_CE and loss_reduction == "mean" and not m.config.byte_head_rank:
        return _FusedSoftcapCE.apply(x, m.lm_head.weight, targets, float(cap), m.config.vocab_size, FUSED_CE)
    raw = m.lm_head(x)[..., :m.config.vocab_size]
    if _qh_usable(m, raw.shape, loss_reduction, raw.device):
        return _QHSoftcapCE.apply(raw.reshape(-1, raw.size(-1)).contiguous(), targets.reshape(-1), float(cap))
    logits = raw.float()
    if m.config.byte_head_rank:
        logits = logits + m.byte_head(x).float()
    logits = cap * torch.tanh(logits / cap)
    loss = training_ce(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
        training=m.training, reduction=loss_reduction,
    )
    if loss_reduction == "none":
        return loss.view_as(targets)
    return loss


def qh_diag(device, rank) -> None:
    """--diag-head-ce (never trains): at F159 shapes (N = 12,288, V = 8,192), compare the head gradient through
    _QHSoftcapCE with the parent's (FixedCE on cap*tanh(raw.float()/cap)) on the device, plus a float64 CPU reference
    for the kernel, and time both backwards (eager, median of 5). Prints QHDIAG lines on rank 0."""
    if getattr(device, "type", None) != "neuron" or not _QH_HAS_NKI:
        if rank == 0:
            print("QHDIAG skipped: needs a neuron device and nki", flush=True)
        return
    import torch_neuronx
    gen = torch.Generator().manual_seed(77)
    n, v, cap = 12288, 8192, float(LOGIT_SOFTCAP)
    raw_cpu = (torch.randn(n, v, generator=gen) * 4).to(torch.bfloat16)
    tgt_cpu = torch.randint(0, v, (n,), generator=gen)
    tgt_cpu[torch.rand(n, generator=gen) < 0.1] = -1
    raw, tgt = raw_cpu.to(device), tgt_cpu.to(device)

    def parent():
        r = raw.clone().requires_grad_(True)
        z = cap * torch.tanh(r.float() / cap)
        loss = FixedCE.apply(z, tgt, 1, -1)
        loss.backward()
        return loss.detach(), r.grad

    def qh():
        r = raw.clone().requires_grad_(True)
        loss = _QHSoftcapCE.apply(r, tgt, cap)
        loss.backward()
        return loss.detach(), r.grad
    res, times = {}, {}
    for name, fn in (("parent", parent), ("qh", qh)):
        out = fn(); torch_neuronx.synchronize(device)
        ts = []
        for _ in range(5):
            torch_neuronx.synchronize(device); t0 = time.perf_counter()
            out = fn(); torch_neuronx.synchronize(device); ts.append(time.perf_counter() - t0)
        res[name] = (out[0].cpu().double(), out[1].cpu().double())
        times[name] = sorted(ts)[2]
    r64 = raw_cpu.double(); u = torch.tanh(r64 / cap); z = cap * u
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    valid = (tgt_cpu != -1).double(); s = (valid / valid.sum()).unsqueeze(-1)
    oh = torch.zeros_like(z); oh[valid.bool(), tgt_cpu[valid.bool()]] = 1.0
    ref = (s * ((z - lse).exp() - oh) * (1 - u * u)).to(torch.bfloat16).double()
    def cmp(a, b):
        return (float((a - b).norm() / b.norm().clamp_min(1e-30)), float((a == b).double().mean()), float((a - b).abs().max()))
    if rank == 0:
        lp, gp = res["parent"]; lq, gq = res["qh"]
        print(f"QHDIAG loss parent {float(lp):.7f} qh {float(lq):.7f} equal {bool(lp == lq)}", flush=True)
        print("QHDIAG grad qh vs parent rel_l2 %.2e equal %.4f maxabs %.2e" % cmp(gq, gp), flush=True)
        print("QHDIAG grad qh vs f64 rel_l2 %.2e equal %.4f maxabs %.2e | parent vs f64 rel_l2 %.2e equal %.4f maxabs %.2e"
              % (cmp(gq, ref) + cmp(gp, ref)), flush=True)
        print(f"QHDIAG time fwd+bwd eager parent {1000 * times['parent']:.2f} ms qh {1000 * times['qh']:.2f} ms", flush=True)


def qh_install(head_ce_nki: bool, diag: bool = False) -> None:
    global HEAD_CE_NKI, QH_DIAG
    HEAD_CE_NKI = bool(head_ce_nki)
    QH_DIAG = bool(diag)
    if HEAD_CE_NKI:
        SplitCompiledGPT._head = _qh_head
# END QH HEAD CE FLAG

# BEGIN K10 HOST SYNC FLAGS
H2D_ASYNC = False
PROGRESS_FOLD = False
_K10_FOLDED = None
_k10_synchronize_progress_orig = None


def _k10_h2d_async(dev) -> bool:
    return H2D_ASYNC and getattr(dev, "type", None) == "neuron"


def _k10_make_tailcarry4_dataloader(
    tokenizer: Tokenizer,
    batch_size: int,
    seq_len: int,
    split: str,
    device: torch.device | str,
    tokenizer_threads: int = 4,
    tokenizer_batch_size: int = 128,
    shard_ids=None,
):
    """Lossless B1x4096 source packing with one-token tail continuation.

    This is the FUN5 data mechanism transplanted without its model lineage. A
    document suffix that would otherwise be discarded is carried to the start
    of the next source row with one-token overlap. The overlap is input-only on
    the next row, so every next-token transition is supervised exactly once.
    BOS targets are preserved; the ordinary next-token loss is unchanged.
    """
    if split != "train":
        yield from make_dataloader(
            tokenizer, batch_size, seq_len, split, device,
            tokenizer_threads=tokenizer_threads, tokenizer_batch_size=tokenizer_batch_size,
            shard_ids=shard_ids,
        )
        return
    if batch_size <= 0 or seq_len != SEQ_LEN:
        raise ValueError("tailcarry training requires a positive batch and T1024")

    if batch_size != 4:
        source = make_tailcarry4_dataloader(
            tokenizer, 4, seq_len, split, "cpu", tokenizer_threads,
            tokenizer_batch_size, shard_ids,
        )
        dev = torch.device(device)
        pin_memory = dev.type == "cuda"
        cpu_inputs = torch.empty((batch_size, seq_len), dtype=torch.int32,
                                 pin_memory=pin_memory)
        cpu_targets = torch.empty((batch_size, seq_len), dtype=torch.long,
                                  pin_memory=pin_memory)
        inputs = torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev)
        targets = torch.empty((batch_size, seq_len), dtype=torch.long, device=dev)
        pending: list[tuple[torch.Tensor, torch.Tensor]] = []
        state = {"epoch": 0, "tail_splits": 0, "tail_tokens_saved": 0}
        while True:
            while len(pending) < batch_size:
                x, y, state = next(source)
                pending.extend((x[i].clone(), y[i].clone()) for i in range(4))
            rows, pending = pending[:batch_size], pending[batch_size:]
            torch.stack([row[0] for row in rows], out=cpu_inputs)
            torch.stack([row[1] for row in rows], out=cpu_targets)
            if MASK_BOS:
                cpu_targets.masked_fill_(cpu_targets == tokenizer.get_bos_token_id(), -1)
            if FIXED_CE:
                validate_cpu_targets(cpu_targets, TOKENIZER_VOCAB_SIZE)
            inputs.copy_(cpu_inputs, non_blocking=pin_memory or _k10_h2d_async(dev))
            targets.copy_(cpu_targets, non_blocking=pin_memory or _k10_h2d_async(dev))
            yield inputs, targets, state

    _ddp, rank, _local_rank, world_size = get_dist_info()
    source_seq_len = seq_len * 4
    row_capacity = source_seq_len + 1
    if DATA_ORDER == "freshlast":
        batches = _freshlast_document_batches(
            split, rank, world_size, tokenizer_batch_size, shard_ids=shard_ids, frac=FRESHLAST_FRAC
        )
    else:
        batches = _protected_prepare._document_batches(
            split, rank, world_size, tokenizer_batch_size, shard_ids=shard_ids
        )
    bos = tokenizer.get_bos_token_id()
    doc_buffer: list[list[int]] = []
    buffer_min = 512
    epoch = 0
    carry: list[int] | None = None
    tail_splits = 0
    tail_tokens_saved = 0

    dev = torch.device(device)
    pin_memory = dev.type == "cuda"
    row_buffer = torch.empty((1, row_capacity), dtype=torch.long)
    cpu_inputs = torch.empty((1, source_seq_len), dtype=torch.int32, pin_memory=pin_memory)
    cpu_targets = torch.empty((1, source_seq_len), dtype=torch.long, pin_memory=pin_memory)
    inputs = torch.empty((1, source_seq_len), dtype=torch.int32, device=dev)
    targets = torch.empty((1, source_seq_len), dtype=torch.long, device=dev)

    def refill() -> None:
        nonlocal epoch
        docs, epoch = next(batches)
        token_lists = tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads)
        doc_buffer.extend(token_lists)

    while True:
        pos = 0
        if carry is not None:
            n = min(len(carry), row_capacity)
            row_buffer[0, :n] = torch.tensor(carry[:n], dtype=torch.long)
            pos = n
            if n < len(carry):
                carry = carry[n - 1:]
            else:
                carry = None

        while pos < row_capacity:
            while len(doc_buffer) < buffer_min:
                refill()
            remaining = row_capacity - pos
            best_idx = -1
            best_len = 0
            for i, doc in enumerate(doc_buffer):
                n = len(doc)
                if n <= remaining and n > best_len:
                    best_idx, best_len = i, n
            if best_idx >= 0:
                doc = doc_buffer.pop(best_idx)
                n = len(doc)
                row_buffer[0, pos:pos + n] = torch.tensor(doc, dtype=torch.long)
                pos += n
                continue

            shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
            doc = doc_buffer.pop(shortest_idx)
            row_buffer[0, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
            carry = doc[remaining - 1:]
            tail_splits += 1
            tail_tokens_saved += len(doc) - remaining
            pos += remaining

        cpu_inputs.copy_(row_buffer[:, :-1].to(dtype=torch.int32))
        cpu_targets.copy_(row_buffer[:, 1:])
        if MASK_BOS:
            cpu_targets.masked_fill_(cpu_targets == bos, -1)
        if FIXED_CE:
            validate_cpu_targets(cpu_targets, TOKENIZER_VOCAB_SIZE)
        inputs.copy_(cpu_inputs, non_blocking=pin_memory or _k10_h2d_async(dev))
        targets.copy_(cpu_targets, non_blocking=pin_memory or _k10_h2d_async(dev))
        yield (
            inputs.reshape(batch_size, seq_len),
            targets.reshape(batch_size, seq_len),
            {
                "epoch": epoch,
                "tail_splits": tail_splits,
                "tail_tokens_saved": tail_tokens_saved,
            },
        )


@torch.no_grad()
def _k10_refresh_coefficients(self):
    values = []
    for slot in self._coefficient_slots:
        group = slot[0]
        if len(slot) == 3:
            _, parameter, which = slot
            step = int(self.state[parameter].get("step", 0)) + 1
            beta = group["betas"][which - 1]
            values.append(1 - beta ** step)
            continue
        key = slot[1]
        if key == "decay":
            value = 1 - group["lr"] * group["weight_decay"]
        elif key == "negative_lr":
            value = -group["lr"]
        elif key == "momentum":
            value = group["momentum"]
        elif key == "one_minus_momentum":
            value = 1 - group["momentum"]
        else:
            shape = group["params"][0].shape
            value = group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
            if key == "matrix_lr_wd":
                value *= group["weight_decay"]
        if not math.isfinite(value):
            raise ValueError("nonfinite optimizer coefficient")
        values.append(value)
    host = torch.tensor(values, device="cpu", dtype=torch.float32)
    self._coefficient_values.copy_(host, non_blocking=_k10_h2d_async(self._coefficient_values.device))



def _k10_synchronize_progress(progress: float, device: torch.device) -> float:
    """--progress-fold: this update's progress was MAX-reduced at the end of the previous update (inside the control
    all-reduce), so no collective or host sync here. Update 0 (nothing folded yet) takes the parent's path."""
    global _K10_FOLDED
    if _K10_FOLDED is None:
        return _k10_synchronize_progress_orig(progress, device)
    value, _K10_FOLDED = _K10_FOLDED, None
    return value


def k10_fold_progress(value: float) -> None:
    global _K10_FOLDED
    _K10_FOLDED = value


def k10_install(h2d_async: bool, progress_fold: bool) -> None:
    global H2D_ASYNC, PROGRESS_FOLD, make_tailcarry4_dataloader, synchronize_progress, _k10_synchronize_progress_orig
    H2D_ASYNC, PROGRESS_FOLD = bool(h2d_async), bool(progress_fold)
    if H2D_ASYNC:
        make_tailcarry4_dataloader = _k10_make_tailcarry4_dataloader
        MuonAdamW._refresh_coefficients = _k10_refresh_coefficients
    if PROGRESS_FOLD and _k10_synchronize_progress_orig is None:
        _k10_synchronize_progress_orig = synchronize_progress
        synchronize_progress = _k10_synchronize_progress
# END K10 HOST SYNC FLAGS

# BEGIN K17 DRAIN FLAGS
SEED_CACHE = False
DIV_CACHE = False
BATCH_UPFRONT = False
_K17_SEEDS = {}


def _k17_seed(loss, accum):
    """ones_like(loss) / accum, made once per (accum, shape, dtype, device) with the eager ops the parent's autograd runs
    for `(loss / accum).backward()` every micro-batch (ones_like seed, then DivBackward's div.Tensor by the wrapped int)."""
    key = (accum, tuple(loss.shape), loss.dtype, str(loss.device))
    seed = _K17_SEEDS.get(key)
    if seed is None:
        with torch.no_grad():
            seed = torch.ones_like(loss, memory_format=torch.preserve_format) / accum
        _K17_SEEDS[key] = seed
    return seed


class _K17SeededLoss:
    """--seed-cache: stands in for `loss` on the parent's line `(loss / accum).backward()`. The division only records
    accum; backward() runs loss.backward(cached seed): the same head-backward input, without the forward div (its value
    is never used), the autograd seed launch, DivBackward's launch and the two scalar uploads."""
    __slots__ = ("_loss", "_accum")

    def __init__(self, loss, accum=None):
        self._loss, self._accum = loss, accum

    def __truediv__(self, accum):
        if isinstance(accum, bool) or not isinstance(accum, int) or accum <= 0:
            raise TypeError("--seed-cache expects a positive int micro-batch count")
        return _K17SeededLoss(self._loss, accum)

    def backward(self):
        if self._accum is None:
            raise RuntimeError("--seed-cache: backward() without the / accum division")
        self._loss.backward(_k17_seed(self._loss, self._accum))


def _k17_world_size(opt, like):
    """world_size as a 0-dim device tensor, made once by the conversion torch_neuronx applies to the wrapped int in
    `.div_(self.world_size)` (PreprocessArgs: CPU int64 0-dim -> .to(device))."""
    ws = opt.__dict__.get("_k17_ws")
    if ws is None or ws.device != like.device:
        ws = torch.tensor(opt.world_size).to(like.device)
        opt._k17_ws = ws
    return ws


@torch.no_grad()
def _k17_sync_group_lean(self, group, plan, stashed):
    """P4CS-S19: pack (with the microbatch sum) in one compiled graph, then the parent's collectives."""
    params = group["params"]
    current = [p.grad for p in params]
    full = plan["full"]
    if plan["sharded"]:
        if plan.get("adam_sharded", False):
            packed = _LEAN_PACK(stashed, current, False, full.numel())
        else:
            packed = _LEAN_PACK(stashed, current, True, full.shape[0])
        for p in params:
            p.grad = None
        dist.reduce_scatter_tensor(plan["local_g"].view(-1), packed.view(-1), op=dist.ReduceOp.SUM)
        plan["local_g"].div_(_k17_world_size(self, plan["local_g"]))
        return
    packed = _LEAN_PACK(stashed, current, False, full.numel())
    if self.world_size > 1:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        packed.div_(_k17_world_size(self, packed))
    plan["lean_flat"] = packed
    offset = 0
    for p in params:
        p.grad = packed[offset:offset + p.numel()].view_as(p)
        offset += p.numel()


@torch.no_grad()
def _k17_sync_group_parent(self, group, plan):
    if True:
        params, full = group["params"], plan["full"]
        if FUSED_PACK and all(p.grad is not None for p in params):
            if full.dim() > 1:
                torch.stack([p.grad for p in params], out=full[:len(params)])
            else:
                torch.cat([p.grad.reshape(-1) for p in params], out=full[:sum(p.numel() for p in params)])
        else:
            for p, view in zip(params, plan["views"]):
                if p.grad is None:
                    view.zero_()
                else:
                    view.copy_(p.grad)
        if plan["sharded"]:
            if plan.get("adam_sharded", False):
                full[plan["real_elements"]:].zero_()
            elif full.shape[0] > len(params):
                full[len(params):].zero_()
            dist.reduce_scatter_tensor(plan["local_g"].view(-1), full.view(-1), op=dist.ReduceOp.SUM)
            plan["local_g"].div_(_k17_world_size(self, plan["local_g"]))
        else:
            if self.world_size > 1:
                dist.all_reduce(full, op=dist.ReduceOp.SUM)
                full.div_(_k17_world_size(self, full))
            for p in params:
                if p.grad is None:
                    p.grad = torch.empty_like(p)
            if FUSED_PACK:
                torch._foreach_copy_([p.grad for p in params], plan["views"])
            else:
                for p, view in zip(params, plan["views"]):
                    p.grad.copy_(view)



class _K17UpfrontLoader:
    """--batch-upfront: wraps a loader that yields CPU batches. The training loop's next() calls return the same
    (x, y, state) sequence as the plain loader; begin_update() (top of each update, stream drained) pulls the update's
    remaining micro-batches early (same order) and copies all of them into per-slot device buffers."""

    def __init__(self, cpu_loader, device):
        self._src = cpu_loader
        self._device = torch.device(device)
        self._slots = []
        self._ready = []

    def _pull(self):
        x, y, state = next(self._src)
        return x.clone(), y.clone(), state

    def __iter__(self):
        return self

    def __next__(self):
        if self._ready:
            return self._ready.pop(0)
        return self._pull()

    def begin_update(self, x, y, loader_state, accum):
        if self._ready:
            raise RuntimeError("--batch-upfront: previous update left unused batches")
        batches = [(x, y, loader_state)] + [self._pull() for _ in range(accum - 1)]
        while len(self._slots) < accum:
            self._slots.append((torch.empty(x.shape, dtype=x.dtype, device=self._device),
                                torch.empty(y.shape, dtype=y.dtype, device=self._device)))
        out = []
        for (cx, cy, state), (dx, dy) in zip(batches, self._slots):
            dx.copy_(cx, non_blocking=True)
            dy.copy_(cy, non_blocking=True)
            out.append((dx, dy, state))
        self._ready = out[1:]
        return out[0][0], out[0][1]


def k17_install(seed_cache: bool, div_cache: bool, batch_upfront: bool) -> None:
    global SEED_CACHE, DIV_CACHE, BATCH_UPFRONT
    SEED_CACHE, DIV_CACHE, BATCH_UPFRONT = bool(seed_cache), bool(div_cache), bool(batch_upfront)
    if DIV_CACHE:
        DistributedMuonAdamW._sync_group_lean = _k17_sync_group_lean
        DistributedMuonAdamW._sync_group_parent = _k17_sync_group_parent
# END K17 DRAIN FLAGS

# BEGIN K27 NKI MLP KERS
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _k27_mlp_fwd(x, wfcT, wprojT):
        """y = relu(x @ wfcT)^2 @ wprojT and r = relu(x @ wfcT) (token-major). x [N, D] bf16, wfcT [D, H],
        wprojT [H, D]. Hidden computed feature-major (hT tiles): s = r*r feeds the second matmul with no transpose;
        r is transposed on the PE into a row-group staging tile and written token-major."""
        P = 128
        TB = 512
        RG = 12
        N, D = x.shape
        H = wfcT.shape[1]
        KD = D // P
        KH = H // P
        NB = N // TB
        SUB = TB // P
        DA = min(D, 512)
        DB = D - DA
        y = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        r = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.shared_hbm)
        wfc_sb = nl.ndarray((P, KD, H), dtype=wfcT.dtype, buffer=nl.sbuf)
        for kt in nl.static_range(KD):
            nisa.dma_copy(dst=wfc_sb[:, kt, :], src=wfcT[nl.ds(kt * P, P), :])
        for b in nl.affine_range(NB):
            x_sb = nl.ndarray((P, SUB, D), dtype=x.dtype, buffer=nl.sbuf)
            for s in nl.static_range(SUB):
                nisa.dma_copy(dst=x_sb[:, s, :], src=x[nl.ds(b * TB + s * P, P), :])
            xT = nl.ndarray((P, KD, TB), dtype=x.dtype, buffer=nl.sbuf)
            for s in nl.static_range(SUB):
                for kt in nl.static_range(KD):
                    tp = nl.ndarray((P, P), dtype=x.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=x_sb[:, s, nl.ds(kt * P, P)])
                    nisa.tensor_copy(dst=xT[:, kt, nl.ds(s * P, P)], src=tp)
            ya_ps = nl.ndarray((P, SUB, DA), dtype=nl.float32, buffer=nl.psum)
            yb_ps = nl.ndarray((P, SUB, 256), dtype=nl.float32, buffer=nl.psum)
            r_tm = nl.ndarray((P, SUB, RG * P), dtype=x.dtype, buffer=nl.sbuf)
            for j in nl.static_range(KH):
                h_ps = nl.ndarray((P, TB), dtype=nl.float32, buffer=nl.psum)
                for kt in nl.static_range(KD):
                    nisa.nc_matmul(dst=h_ps, stationary=wfc_sb[:, kt, nl.ds(j * P, P)], moving=xT[:, kt, :],
                                   accumulate=(kt > 0))
                r_sb = nl.ndarray((P, TB), dtype=x.dtype, buffer=nl.sbuf)
                nisa.activation(dst=r_sb, op=nl.relu, data=h_ps)
                for s in nl.static_range(SUB):
                    tq = nl.ndarray((P, P), dtype=x.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tq, data=r_sb[:, nl.ds(s * P, P)])
                    nisa.tensor_copy(dst=r_tm[:, s, nl.ds((j % RG) * P, P)], src=tq)
                if j % RG == RG - 1 or j == KH - 1:
                    for s in nl.static_range(SUB):
                        nisa.dma_copy(dst=r[nl.ds(b * TB + s * P, P), nl.ds((j - j % RG) * P, (j % RG + 1) * P)],
                                      src=r_tm[:, s, nl.ds(0, (j % RG + 1) * P)])
                s_sb = nl.ndarray((P, TB), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=s_sb, data1=r_sb, data2=r_sb, op=nl.multiply)
                wp_sb = nl.ndarray((P, D), dtype=wprojT.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wp_sb, src=wprojT[nl.ds(j * P, P), :])
                for s in nl.static_range(SUB):
                    nisa.nc_matmul(dst=ya_ps[:, s, :], stationary=s_sb[:, nl.ds(s * P, P)], moving=wp_sb[:, nl.ds(0, DA)],
                                   accumulate=(j > 0))
                    if DB > 0:
                        nisa.nc_matmul(dst=yb_ps[:, s, nl.ds(0, DB)], stationary=s_sb[:, nl.ds(s * P, P)],
                                       moving=wp_sb[:, nl.ds(DA, DB)], accumulate=(j > 0))
            for s in nl.static_range(SUB):
                y_sb = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=y_sb[:, nl.ds(0, DA)], src=ya_ps[:, s, :])
                if DB > 0:
                    nisa.tensor_copy(dst=y_sb[:, nl.ds(DA, DB)], src=yb_ps[:, s, nl.ds(0, DB)])
                nisa.dma_copy(dst=y[nl.ds(b * TB + s * P, P), :], src=y_sb)
        return y, r

    @nki.jit
    def _k27_mlp_bwd(x, r, g, wfc, wproj):
        """dx, dwfc, dwproj of y = relu(x wfc^T)^2 wproj^T from the saved r (token-major), with the parent's rounding
        points (ds -> bf16, dh = bf16(ds * 2r), s = bf16(r*r)). x, r, g token-major; wfc [H, D]; wproj [D, H].
        1. per 512-token block: gT (PE); per 512-wide hidden chunk ds = g wproj (wproj resident), dh -> HBM scratch,
           dh tiles transposed on the PE into dx += dh wfc (wfc streamed per chunk);
        2. dwfc = dh^T x, 4 hidden tiles per sweep over all 128-token tiles;
        3. dwproj = g^T s, one 512-wide hidden chunk per sweep, s recomputed from r."""
        P = 128
        TB = 512
        HC = 512
        G = 4
        N, D = x.shape
        H = r.shape[1]
        KD = D // P
        KH = H // P
        NB = N // TB
        SUB = TB // P
        NT = N // P
        NC = H // HC
        DA = min(D, 512)
        DB = D - DA
        dx = nl.ndarray((N, D), dtype=x.dtype, buffer=nl.shared_hbm)
        dwfc = nl.ndarray((H, D), dtype=x.dtype, buffer=nl.shared_hbm)
        dwproj = nl.ndarray((D, H), dtype=x.dtype, buffer=nl.shared_hbm)
        dh_hbm = nl.ndarray((N, H), dtype=x.dtype, buffer=nl.private_hbm)
        wp_sb = nl.ndarray((P, KD, H), dtype=wproj.dtype, buffer=nl.sbuf)
        for dt in nl.static_range(KD):
            nisa.dma_copy(dst=wp_sb[:, dt, :], src=wproj[nl.ds(dt * P, P), :])
        for b in nl.affine_range(NB):
            g_sb = nl.ndarray((P, SUB, D), dtype=g.dtype, buffer=nl.sbuf)
            for s in nl.static_range(SUB):
                nisa.dma_copy(dst=g_sb[:, s, :], src=g[nl.ds(b * TB + s * P, P), :])
            gT = nl.ndarray((P, KD, TB), dtype=g.dtype, buffer=nl.sbuf)
            for s in nl.static_range(SUB):
                for dt in nl.static_range(KD):
                    tp = nl.ndarray((P, P), dtype=g.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=g_sb[:, s, nl.ds(dt * P, P)])
                    nisa.tensor_copy(dst=gT[:, dt, nl.ds(s * P, P)], src=tp)
            dxa_ps = nl.ndarray((P, SUB, DA), dtype=nl.float32, buffer=nl.psum)
            dxb_ps = nl.ndarray((P, SUB, 256), dtype=nl.float32, buffer=nl.psum)
            for c in nl.static_range(NC):
                wf_sb = nl.ndarray((P, HC // P, D), dtype=wfc.dtype, buffer=nl.sbuf)
                for k in nl.static_range(HC // P):
                    nisa.dma_copy(dst=wf_sb[:, k, :], src=wfc[nl.ds(c * HC + k * P, P), :])
                for s in nl.static_range(SUB):
                    ds_ps = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
                    for dt in nl.static_range(KD):
                        nisa.nc_matmul(dst=ds_ps, stationary=gT[:, dt, nl.ds(s * P, P)],
                                       moving=wp_sb[:, dt, nl.ds(c * HC, HC)], accumulate=(dt > 0))
                    r_sb = nl.ndarray((P, HC), dtype=r.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=r_sb, src=r[nl.ds(b * TB + s * P, P), nl.ds(c * HC, HC)])
                    ds2 = nl.ndarray((P, HC), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.activation(dst=ds2, op=nl.copy, data=ds_ps, scale=2.0)
                    dh2 = nl.ndarray((P, HC), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=dh2, data1=ds2, data2=r_sb, op=nl.multiply)
                    nisa.dma_copy(dst=dh_hbm[nl.ds(b * TB + s * P, P), nl.ds(c * HC, HC)], src=dh2)
                    for k in nl.static_range(HC // P):
                        tq = nl.ndarray((P, P), dtype=x.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=tq, data=dh2[:, nl.ds(k * P, P)])
                        dhT = nl.ndarray((P, P), dtype=x.dtype, buffer=nl.sbuf)
                        nisa.tensor_copy(dst=dhT, src=tq)
                        nisa.nc_matmul(dst=dxa_ps[:, s, :], stationary=dhT, moving=wf_sb[:, k, nl.ds(0, DA)],
                                       accumulate=(c + k > 0))
                        if DB > 0:
                            nisa.nc_matmul(dst=dxb_ps[:, s, nl.ds(0, DB)], stationary=dhT,
                                           moving=wf_sb[:, k, nl.ds(DA, DB)], accumulate=(c + k > 0))
            for s in nl.static_range(SUB):
                dx_sb = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=dx_sb[:, nl.ds(0, DA)], src=dxa_ps[:, s, :])
                if DB > 0:
                    nisa.tensor_copy(dst=dx_sb[:, nl.ds(DA, DB)], src=dxb_ps[:, s, nl.ds(0, DB)])
                nisa.dma_copy(dst=dx[nl.ds(b * TB + s * P, P), :], src=dx_sb)
        for hg in nl.affine_range(KH // G):
            acca = nl.ndarray((P, G, DA), dtype=nl.float32, buffer=nl.psum)
            accb = nl.ndarray((P, G, 256), dtype=nl.float32, buffer=nl.psum)
            for t in nl.static_range(NT):
                dh_t = nl.ndarray((P, G * P), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=dh_t, src=dh_hbm[nl.ds(t * P, P), nl.ds(hg * G * P, G * P)])
                x_t = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=x_t, src=x[nl.ds(t * P, P), :])
                for k in nl.static_range(G):
                    nisa.nc_matmul(dst=acca[:, k, :], stationary=dh_t[:, nl.ds(k * P, P)], moving=x_t[:, nl.ds(0, DA)],
                                   accumulate=(t > 0))
                    if DB > 0:
                        nisa.nc_matmul(dst=accb[:, k, nl.ds(0, DB)], stationary=dh_t[:, nl.ds(k * P, P)],
                                       moving=x_t[:, nl.ds(DA, DB)], accumulate=(t > 0))
            for k in nl.static_range(G):
                o = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o[:, nl.ds(0, DA)], src=acca[:, k, :])
                if DB > 0:
                    nisa.tensor_copy(dst=o[:, nl.ds(DA, DB)], src=accb[:, k, nl.ds(0, DB)])
                nisa.dma_copy(dst=dwfc[nl.ds((hg * G + k) * P, P), :], src=o)
        for c in nl.affine_range(NC):
            acc3 = nl.ndarray((P, KD, HC), dtype=nl.float32, buffer=nl.psum)
            for t in nl.static_range(NT):
                g_t = nl.ndarray((P, D), dtype=g.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=g_t, src=g[nl.ds(t * P, P), :])
                r_t = nl.ndarray((P, HC), dtype=r.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=r_t, src=r[nl.ds(t * P, P), nl.ds(c * HC, HC)])
                s_t = nl.ndarray((P, HC), dtype=r.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=s_t, data1=r_t, data2=r_t, op=nl.multiply)
                for dt in nl.static_range(KD):
                    nisa.nc_matmul(dst=acc3[:, dt, :], stationary=g_t[:, nl.ds(dt * P, P)], moving=s_t,
                                   accumulate=(t > 0))
            for dt in nl.static_range(KD):
                o3 = nl.ndarray((P, HC), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o3, src=acc3[:, dt, :])
                nisa.dma_copy(dst=dwproj[nl.ds(dt * P, P), nl.ds(c * HC, HC)], src=o3)
        return dx, dwfc, dwproj

    _K27_HAS_NKI = True
except Exception:
    _K27_HAS_NKI = False
# END K27 NKI MLP KERS

# BEGIN K27 NKI MLP FLAGS
NKI_MLP = False
NKI_MLP_BWD = False
_K27_ORIG = {}
_K27_CALL = {}


def _k27_shapes_ok(x2, h):
    n, d = x2.shape
    return x2.device.type == "neuron" and x2.dtype == torch.bfloat16 and n % 512 == 0 and d % 128 == 0 \
        and d <= 768 and h % 512 == 0


def _k27_fwd(x2, wfc, wproj):
    """(y [N, D], r [N, H]): the NKI ker on the device, else the same ops in PyTorch."""
    if "fwd" in _K27_CALL and _k27_shapes_ok(x2, wfc.shape[0]):
        return _K27_CALL["fwd"][_K27_CALL["grid"]](x2, wfc.t().contiguous(), wproj.t().contiguous())
    r = F.relu(F.linear(x2, wfc))
    return F.linear(r.square(), wproj), r


class _K27NkiMLP(torch.autograd.Function):
    """--nki-mlp: forward in one NKI ker (saves r, as --mlp-save-r does). Backward: one NKI ker with --nki-mlp-bwd,
    else _K9ReLU2Proj's ops + Linear's autograd."""

    @staticmethod
    def forward(ctx, x, wfc, wproj):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        y, r = _k27_fwd(x2, wfc, wproj)
        ctx.save_for_backward(x2, r, wfc, wproj)
        ctx.shp = shp
        return y.view(shp)

    @staticmethod
    def backward(ctx, g):
        x2, r, wfc, wproj = ctx.saved_tensors
        g2 = g.reshape(-1, g.shape[-1])
        if NKI_MLP_BWD and "bwd" in _K27_CALL and _k27_shapes_ok(x2, r.shape[1]):
            dx, dwfc, dwproj = _K27_CALL["bwd"][_K27_CALL["grid"]](x2, r, g2.contiguous(), wfc, wproj)
            return dx.view(ctx.shp), dwfc, dwproj
        s = r.square()
        grad_wproj = g2.t().matmul(s)
        grad_h = g2.matmul(wproj) * (2 * r)
        grad_x = grad_h.matmul(wfc)
        grad_wfc = grad_h.t().matmul(x2)
        return grad_x.view(ctx.shp), grad_wfc, grad_wproj


def _k27_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not NKI_MLP or self.ffn_type != "relu2" or not self.training:
        return _K27_ORIG["mlp_forward"](self, x)
    return _K27NkiMLP.apply(x, self.c_fc.weight.to(dtype=x.dtype), self.c_proj.weight.to(dtype=x.dtype))


def k27_install(nki_mlp: bool, nki_mlp_bwd: bool) -> None:
    global NKI_MLP, NKI_MLP_BWD
    NKI_MLP, NKI_MLP_BWD = bool(nki_mlp), bool(nki_mlp) and bool(nki_mlp_bwd)
    if not NKI_MLP:
        return
    os.environ.setdefault("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", "1")
    if MLP.forward is not _k27_mlp_forward:
        _K27_ORIG["mlp_forward"] = MLP.forward
        MLP.forward = _k27_mlp_forward
    if _K27_HAS_NKI and "fwd" not in _K27_CALL:
        try:
            from torch_neuronx.nki_hop import wrap_nki
            from torch_neuronx.utils import get_logical_neuron_cores
        except ImportError:
            return
        _K27_CALL["grid"] = (int(get_logical_neuron_cores()),)
        _K27_CALL["fwd"] = wrap_nki(_k27_mlp_fwd)
        _K27_CALL["bwd"] = wrap_nki(_k27_mlp_bwd)
# END K27 NKI MLP FLAGS
_ADAM_MATH = _adam_math
_LEAN_PACK = _lean_pack
_LEAN_SMALL_ADAM = _lean_small_adam


DATA_ORDER = "replay"
FRESHLAST_FRAC = 0.57
NGRAM_WD = 0.001
_S30_DEFAULT_MUON_COOLDOWN_FRACTION = MUON_COOLDOWN_FRACTION
_S30_DEFAULT_FRESHLAST_FRAC = FRESHLAST_FRAC


def _freshlast_document_batches(split: str, start: int, step: int, tokenizer_batch_size: int,
                                shard_ids=None, frac: float = FRESHLAST_FRAC):
    """P4CS-S30: this rank's row groups in the order A, A, B, then all groups again.

    A = the first round(frac * n) groups. The replayed share is read mid-run and B, never seen,
    is read last. Same rank split and per-group reading as prepare's _document_batches; the
    yielded "epoch" is the phase counter (1 = A, 2 = A again, 3 = B, 4+ = later full cycles).
    """
    groups = _protected_prepare._row_groups_for_split(split, start, step, shard_ids=shard_ids)
    k = max(1, min(len(groups), round(len(groups) * frac)))
    phases = [groups[:k], groups[:k], groups[k:]]
    epoch = 0
    while True:
        for phase in phases:
            epoch += 1
            for path, rg_idx in phase:
                rg = _protected_prepare.pq.ParquetFile(path).read_row_group(rg_idx)
                rows = rg.column("text").to_pylist()
                for i in range(0, len(rows), tokenizer_batch_size):
                    yield rows[i:i + tokenizer_batch_size], epoch
        phases = [groups]


SMEAR_GATE_DIM = 12


def smear_tokens(x: torch.Tensor, gate: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """P4CS-S29: x_t += lam * sigmoid(gate . x_t[:12]) * x_{t-1}. Position 0 is unchanged (causal)."""
    g = lam.to(x.dtype) * torch.sigmoid(F.linear(x[..., :gate.size(-1)], gate.to(x.dtype)))
    prev = F.pad(x[:, :-1], (0, 0, 1, 0))
    return x + g * prev


class _BlockChunk(nn.Module):
    """P4CS-S5: a contiguous run of the model's own blocks (shared, not copied).

    P4CS-S11: with U-Net skips, the chunk also receives the encoder outputs produced so far and
    the skip weights, applies its decoder skips inside the compiled graph, and returns its own new
    encoder outputs. Without skips it behaves exactly as S5's chunk.
    """
    def __init__(self, blocks, start: int = 0, n_layer: int = 0, unet: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.start, self.n_layer, self.unet = start, n_layer, unet

    def forward(self, x, x0, cos, sin, ve, memory, skip_weights=None, enc_outs=(), doc=None):
        if not self.unet:
            for block in self.blocks:
                x = block(x, x0, cos, sin, ve, memory) if doc is None else block(x, x0, cos, sin, ve, memory, doc=doc)
            return x
        available, new_outs = list(enc_outs), []
        for off, block in enumerate(self.blocks):
            i = self.start + off
            src = unet_decoder_source(self.n_layer, i)
            if src is not None:
                x = x + skip_weights[src[0]].to(x.dtype) * available[src[1]]
            x = block(x, x0, cos, sin, ve, memory) if doc is None else block(x, x0, cos, sin, ve, memory, doc=doc)
            if i < self.n_layer // 2:
                available.append(x)
                new_outs.append(x)
        return x, tuple(new_outs)


class SplitCompiledGPT:
    """P4CS-S5 --graph-split K: train-time forward as several compiled graphs.

    The Neuron compiler rejects a graph above ~5M instructions (NCC_EBVF030); the whole
    model at B8 is ~9.9M. This runs GPT.forward's exact operations, in the same order,
    as separately compiled pieces: embeddings, each chunk of K blocks, and the head plus
    loss. Parameters are the model's own. Checkpointing, evaluation and causality checks
    keep using the plain model.
    """
    def __init__(self, gpt, k, backend):
        import torch._dynamo
        for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit",
                     "accumulated_cache_size_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), 256))
        self.gpt = gpt
        blocks = list(gpt.transformer.h)
        compile_ = (lambda f: torch.compile(f, backend=backend, dynamic=False)) if backend else (lambda f: f)
        unet = bool(getattr(gpt.config, "unet_skips", False))
        self.unet = unet
        self.chunks = [compile_(_BlockChunk(blocks[i:i + k], i, len(blocks), unet)) for i in range(0, len(blocks), k)]
        self.chunk_ends = [min(i + k, len(blocks)) for i in range(0, len(blocks), k)]
        self.backout_layer = int(getattr(gpt.config, "backout_layer", 0))
        if self.backout_layer and (unet or self.backout_layer not in self.chunk_ends):
            raise ValueError("backout_layer must end a graph-split chunk and cannot combine with U-Net skips")
        self.embed = compile_(self._embed)
        self.head = compile_(self._head)

    def parameters(self):
        return self.gpt.parameters()

    def zero_grad(self, set_to_none: bool = True):
        self.gpt.zero_grad(set_to_none=set_to_none)

    def _embed(self, idx):
        m = self.gpt
        x = embed(m.transformer.wte, idx).to(COMPUTE_DTYPE)
        if getattr(m.config, "smear", False):
            x = smear_tokens(x, m.smear_gate, m.smear_lambda)
        x = norm(x, m.config.norm_eps)
        x0 = x
        ve = norm(embed(m.transformer.wve, idx).to(COMPUTE_DTYPE), m.config.norm_eps) if m.config.value_embedding else None
        memory = m.transformer.ngram(idx) if m.config.ngram_buckets else None
        return x, x0, ve, memory

    def _head(self, x, targets, loss_reduction: str, x_back=None):
        m = self.gpt
        if x_back is not None:
            x = x - m.backout_lambda.to(x.dtype) * x_back
        x = norm(x, m.config.norm_eps)
        cap = getattr(m.config, "logit_softcap", LOGIT_SOFTCAP)
        if FUSED_CE and loss_reduction == "mean" and not m.config.byte_head_rank:
            return _FusedSoftcapCE.apply(x, m.lm_head.weight, targets, float(cap), m.config.vocab_size, FUSED_CE)
        logits = m.lm_head(x)[..., :m.config.vocab_size].float()
        if m.config.byte_head_rank:
            logits = logits + m.byte_head(x).float()
        logits = cap * torch.tanh(logits / cap)
        loss = training_ce(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
            training=m.training, reduction=loss_reduction,
        )
        if loss_reduction == "none":
            return loss.view_as(targets)
        return loss

    def __call__(self, idx, targets, loss_reduction: str = "mean"):
        _b, t = idx.shape
        assert t <= self.gpt.config.sequence_len
        cos, sin = self.gpt.rope(t)
        x, x0, ve, memory = self.embed(idx)
        doc = _k145_doc(self, idx)
        kw = {} if doc is None else {"doc": doc}
        if not self.unet:
            if self.backout_layer:
                x_back = None
                for chunk, end in zip(self.chunks, self.chunk_ends):
                    x = chunk(x, x0, cos, sin, ve, memory, **kw)
                    if end == self.backout_layer:
                        x_back = x
                return self.head(x, targets, loss_reduction, x_back)
            for chunk in self.chunks:
                x = chunk(x, x0, cos, sin, ve, memory, **kw)
            return self.head(x, targets, loss_reduction)
        enc_outs = ()
        for chunk in self.chunks:
            x, new = chunk(x, x0, cos, sin, ve, memory, self.gpt.skip_weights, enc_outs, **kw)
            enc_outs = enc_outs + new
        return self.head(x, targets, loss_reduction)


def enable_compiled_optimizer(backend: str) -> None:
    """Compile the per-group optimizer math (static shapes, one graph per group shape)."""
    global _MUON_MATH, _ADAM_MATH, _LEAN_PACK, _LEAN_SMALL_ADAM
    import torch._dynamo
    for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit",
                 "accumulated_cache_size_limit"):
        if hasattr(torch._dynamo.config, name):
            setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), 256))
    _MUON_MATH = torch.compile(_muon_math, backend=backend, dynamic=False, fullgraph=True)
    _ADAM_MATH = torch.compile(_adam_math, backend=backend, dynamic=False, fullgraph=True)
    _LEAN_PACK = torch.compile(_lean_pack, backend=backend, dynamic=False, fullgraph=True)
    _LEAN_SMALL_ADAM = torch.compile(_lean_small_adam, backend=backend, dynamic=False, fullgraph=True)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._coefficient_slots = []
        self._adam_bias_slots = {}
        for group in self.param_groups:
            keys = (("decay", "negative_lr") if group["kind"] == "adamw" else
                    ("momentum", "one_minus_momentum", "matrix_lr", "matrix_lr_wd"))
            slots = {}
            for key in keys:
                slots[key] = len(self._coefficient_slots)
                self._coefficient_slots.append((group, key))
            group["_coefficient_indices"] = slots
            if group["kind"] == "adamw":
                for parameter in group["params"]:
                    pair = (len(self._coefficient_slots), len(self._coefficient_slots) + 1)
                    self._adam_bias_slots[parameter] = pair
                    self._coefficient_slots.extend(((group, parameter, 1), (group, parameter, 2)))
        parameters = [p for group in self.param_groups for p in group["params"]]
        if not parameters or any(p.device != parameters[0].device for p in parameters):
            raise ValueError("runtime coefficients require nonempty single-device parameters")
        if any(p.dtype != torch.float32 for p in parameters):
            raise ValueError("runtime coefficients currently require FP32 master parameters")
        self._coefficient_values = torch.zeros(len(self._coefficient_slots),
                                               device=parameters[0].device, dtype=torch.float32)
        for group in self.param_groups:
            group["_coefficients"] = {key: self._coefficient_values[index]
                                      for key, index in group["_coefficient_indices"].items()}
        self._adam_bias_values = {p: (self._coefficient_values[a], self._coefficient_values[b])
                                  for p, (a, b) in self._adam_bias_slots.items()}
        self._small_adam_packs = {}

    def load_state_dict(self, state_dict):
        raise RuntimeError("SUB1-H2 requires from-scratch optimizer construction; optimizer-state resume is unsupported")

    @torch.no_grad()
    def _refresh_coefficients(self):
        values = []
        for slot in self._coefficient_slots:
            group = slot[0]
            if len(slot) == 3:
                _, parameter, which = slot
                step = int(self.state[parameter].get("step", 0)) + 1
                beta = group["betas"][which - 1]
                values.append(1 - beta ** step)
                continue
            key = slot[1]
            if key == "decay":
                value = 1 - group["lr"] * group["weight_decay"]
            elif key == "negative_lr":
                value = -group["lr"]
            elif key == "momentum":
                value = group["momentum"]
            elif key == "one_minus_momentum":
                value = 1 - group["momentum"]
            else:
                shape = group["params"][0].shape
                value = group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
                if key == "matrix_lr_wd":
                    value *= group["weight_decay"]
            if not math.isfinite(value):
                raise ValueError("nonfinite optimizer coefficient")
            values.append(value)
        host = torch.tensor(values, device="cpu", dtype=torch.float32)
        self._coefficient_values.copy_(host)

    @torch.no_grad()
    def _adamw_step(self, group):
        params = group["params"]
        if (len(params) < 2 or sum(p.numel() for p in params) > 1048576
                or any(p.numel() == 0 or p.grad is None for p in params)):
            self._adamw_step_unpacked(group)
            return
        if any(p.grad.is_sparse or p.grad.dtype != p.dtype or p.grad.device != p.device
               for p in params):
            raise RuntimeError("packed AdamW requires dense matching gradients")
        steps = [int(self.state[p].get("step", 0)) for p in params]
        if any(step != steps[0] for step in steps[1:]):
            self._adamw_step_unpacked(group)
            return

        pack = self._small_adam_pack(group)
        for p, wv, gv, mv, vv in zip(params, pack["weight_views"], pack["grad_views"],
                                      pack["first_views"], pack["second_views"]):
            state = self.state[p]
            if state["exp_avg"] is not mv or state["exp_avg_sq"] is not vv:
                raise RuntimeError("packed AdamW state views were replaced; reconstruct the optimizer")
            wv.copy_(p)
            gv.copy_(p.grad)
            state["step"] += 1

        beta1, beta2 = group["betas"]
        weight, grad = pack["weight"], pack["grad"]
        first, second = pack["first"], pack["second"]
        bias1, bias2 = self._adam_bias_values[params[0]]
        _ADAM_MATH(weight, grad, first, second, group["_coefficients"]["decay"],
                   group["_coefficients"]["negative_lr"], bias1, bias2, beta1, beta2, group["eps"])
        for p, view in zip(params, pack["weight_views"]):
            p.copy_(view)

    @torch.no_grad()
    def _small_adam_pack(self, group):
        """The parent's lazily built small-group AdamW pack (moved into a helper by P4CS-S19)."""
        params = group["params"]
        key = id(group)
        pack = self._small_adam_packs.get(key)
        if pack is None:
            total = sum(p.numel() for p in params)
            p0 = params[0]
            weight = torch.empty(total, dtype=p0.dtype, device=p0.device)
            grad = torch.empty_like(weight)
            first = torch.zeros_like(weight)
            second = torch.zeros_like(weight)
            weight_views, grad_views, first_views, second_views = [], [], [], []
            offset = 0
            for p in params:
                n = p.numel()
                wv = weight[offset:offset+n].view_as(p)
                gv = grad[offset:offset+n].view_as(p)
                mv = first[offset:offset+n].view_as(p)
                vv = second[offset:offset+n].view_as(p)
                state = self.state[p]
                if state:
                    mv.copy_(state["exp_avg"])
                    vv.copy_(state["exp_avg_sq"])
                else:
                    state["step"] = 0
                state["exp_avg"], state["exp_avg_sq"] = mv, vv
                weight_views.append(wv); grad_views.append(gv)
                first_views.append(mv); second_views.append(vv)
                offset += n
            pack = dict(params=tuple(params), weight=weight, grad=grad,
                        first=first, second=second, weight_views=weight_views,
                        grad_views=grad_views, first_views=first_views,
                        second_views=second_views)
            self._small_adam_packs[key] = pack
        if len(params) != len(pack["params"]) or any(a is not b for a, b in zip(params, pack["params"])):
            raise RuntimeError("packed optimizer parameter groups cannot change after construction")
        return pack

    @torch.no_grad()
    def _adamw_step_lean(self, group, plan):
        """P4CS-S19: the parent's packed small-group AdamW without per-parameter copies in: the
        reduced gradient is already packed in the same layout; the weight gather runs in-graph."""
        params = group["params"]
        packed = plan.pop("lean_flat")
        steps = [int(self.state[p].get("step", 0)) for p in params]
        if (len(params) < 2 or sum(p.numel() for p in params) > 1048576
                or any(p.numel() == 0 for p in params) or any(st != steps[0] for st in steps[1:])):
            self._adamw_step(group)
            return
        pack = self._small_adam_pack(group)
        for p, mv, vv in zip(params, pack["first_views"], pack["second_views"]):
            state = self.state[p]
            if state["exp_avg"] is not mv or state["exp_avg_sq"] is not vv:
                raise RuntimeError("packed AdamW state views were replaced; reconstruct the optimizer")
            state["step"] += 1
        beta1, beta2 = group["betas"]
        bias1, bias2 = self._adam_bias_values[params[0]]
        weight = _LEAN_SMALL_ADAM(list(params), packed, pack["first"], pack["second"],
                                  group["_coefficients"]["decay"], group["_coefficients"]["negative_lr"],
                                  bias1, bias2, beta1, beta2, group["eps"])
        views, offset = [], 0
        for p in params:
            views.append(weight[offset:offset + p.numel()].view_as(p))
            offset += p.numel()
        torch._foreach_copy_(list(params), views)

    @torch.no_grad()
    def _adamw_step_unpacked(self, group):
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            p.mul_(group["_coefficients"]["decay"])
            exp_avg.lerp_(grad, 1 - beta1)
            exp_avg_sq.lerp_(grad.square(), 1 - beta2)
            bias1, bias2 = self._adam_bias_values[p]
            update = exp_avg / bias1 / ((exp_avg_sq / bias2).sqrt() + group["eps"])
            p.addcmul_(update, group["_coefficients"]["negative_lr"])

    @torch.no_grad()
    def _muon_step(self, group):
        params = group["params"]
        if not params:
            return
        p0 = params[0]
        state = self.state[p0]
        shape = p0.shape
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(len(params), *shape, dtype=p0.dtype, device=p0.device)
        if "second_momentum_buffer" not in state:
            state_shape = (len(params), shape[-2], 1) if shape[-2] >= shape[-1] else (len(params), 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=torch.float32, device=p0.device)
        if "stacked_grads" not in state:
            state["stacked_grads"] = torch.empty(len(params), *shape, dtype=p0.dtype, device=p0.device)
        if "stacked_params" not in state:
            state["stacked_params"] = torch.empty(len(params), *shape, dtype=p0.dtype, device=p0.device)

        g = state["stacked_grads"]
        w = state["stacked_params"]
        for i, p in enumerate(params):
            if p.grad is None:
                g[i].zero_()
            else:
                g[i].copy_(p.grad)
            w[i].copy_(p)
        momentum_buffer = state["momentum_buffer"]
        second = state["second_momentum_buffer"]

        self._update_stacked(group, g, w, momentum_buffer, second)
        torch._foreach_copy_(params, list(w.unbind(0)))

    @torch.no_grad()
    def _update_stacked(self, group, g, w, momentum_buffer, second):
        c = group["_coefficients"]
        _MUON_MATH(g, w, momentum_buffer, second, c["one_minus_momentum"], c["momentum"],
                   c["matrix_lr"], c["matrix_lr_wd"], group["beta2"], group["ns_steps"])

    @torch.no_grad()
    def step(self):
        self._refresh_coefficients()
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._adamw_step(group)
            elif group["kind"] == "muon":
                self._muon_step(group)
            else:
                raise ValueError(f"unknown optimizer kind: {group['kind']}")


class DistributedMuonAdamW(MuonAdamW):
    """Dense GPT optimizer: bucketed averaging, optionally matrix-sharded Muon.

    All model parameters remain replicated after every step. Muon and, in hybrid mode, large AdamW
    optimizer work/state are sharded; forward, checkpoint, and eval are unchanged.
    Optimizer state_dicts are rank-local and must NOT be resumed from rank 0 alone.
    The competition checkpoint contains model weights only, as in the baseline.
    """

    def __init__(self, param_groups, mode: str):
        if mode not in {"bucketed", "sharded", "hybrid"}:
            raise ValueError(f"unknown distributed optimizer mode: {mode}")
        super().__init__(param_groups)
        self.mode = mode
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self._gradients_ready = False
        self._plans = []
        self._stash = []
        self._validated = False
        seen = set()
        for group in self.param_groups:
            params = group["params"]
            if not params:
                raise ValueError("empty optimizer groups are not supported")
            p0 = params[0]
            for p in params:
                if id(p) in seen or p.device != p0.device or p.dtype != p0.dtype:
                    raise ValueError("groups require unique parameters on one device/dtype")
                seen.add(id(p))
            sharded = mode in {"sharded", "hybrid"} and group["kind"] == "muon" and self.world_size > 1
            adam_sharded = (mode == "hybrid" and group["kind"] == "adamw"
                            and self.world_size > 1
                            and sum(p.numel() for p in params) >= 1048576)
            if group["kind"] == "muon" and any(p.ndim != 2 or p.shape != p0.shape for p in params):
                raise ValueError("each Muon group must have one two-dimensional shape")
            if group["kind"] not in {"muon", "adamw"}:
                raise ValueError(f"unknown optimizer kind: {group['kind']}")
            if adam_sharded:
                total = sum(p.numel() for p in params)
                count = (total + self.world_size - 1) // self.world_size
                padded = count * self.world_size
                full = torch.zeros(padded, device=p0.device, dtype=p0.dtype)
                views, owned_parts = [], []
                start, end = self.rank * count, (self.rank + 1) * count
                offset = 0
                for p in params:
                    n = p.numel()
                    views.append(full[offset:offset+n].view_as(p))
                    lo, hi = max(offset, start), min(offset+n, end)
                    if hi > lo:
                        owned_parts.append((lo-start, hi-start, p, lo-offset, hi-offset))
                    offset += n
                local_g = torch.zeros(count, device=p0.device, dtype=p0.dtype)
                local_w = torch.zeros_like(local_g)
                state = self.state[p0]
                state["adam_shard_first"] = torch.zeros_like(local_g)
                state["adam_shard_second"] = torch.zeros_like(local_g)
                state["shard_rank"] = self.rank
                state["shard_world_size"] = self.world_size
                plan = dict(full=full, views=views, local_g=local_g, local_w=local_w,
                            owned_parts=owned_parts, real_elements=total,
                            sharded=True, adam_sharded=True)
            elif sharded:
                count = (len(params) + self.world_size - 1) // self.world_size
                padded = count * self.world_size
                full = torch.zeros((padded, *p0.shape), device=p0.device, dtype=p0.dtype)
                views = list(full[:len(params)].unbind(0))
                local_g = torch.empty((count, *p0.shape), device=p0.device, dtype=p0.dtype)
                local_w = torch.zeros_like(local_g)
                state = self.state[p0]
                state["momentum_buffer"] = torch.zeros_like(local_g)
                second_shape = (count, p0.shape[0], 1) if p0.shape[0] >= p0.shape[1] else (count, 1, p0.shape[1])
                state["second_momentum_buffer"] = torch.zeros(second_shape, device=p0.device, dtype=torch.float32)
                state["shard_rank"] = self.rank
                state["shard_world_size"] = self.world_size
                begin = self.rank * count
                owned = params[begin:begin + count]
                plan = dict(full=full, views=views, local_g=local_g, local_w=local_w,
                            owned=owned, sharded=True)
            else:
                full = torch.empty(sum(p.numel() for p in params), device=p0.device, dtype=p0.dtype)
                views = []
                offset = 0
                for p in params:
                    views.append(full[offset:offset + p.numel()].view_as(p))
                    offset += p.numel()
                plan = dict(full=full, views=views, sharded=False)
            self._plans.append(plan)

    @torch.no_grad()
    def stash_microbatch_grads(self):
        """P4CS-S19 --lean-optim: move this microbatch's gradients aside (host-only, no device op).
        The next backward then stores fresh gradients instead of one eager add per parameter;
        synchronize_gradients sums them in autograd's order inside one compiled graph per group."""
        grads = []
        for group in self.param_groups:
            for p in group["params"]:
                grads.append(p.grad)
                p.grad = None
        self._stash.append(grads)

    @torch.no_grad()
    def synchronize_gradients(self):
        if self._gradients_ready:
            raise RuntimeError("gradients already synchronized for this optimizer step")
        stash, self._stash = self._stash, []
        if not (LEAN_SYNC and self._validated):
            invalid = False
            for group in self.param_groups:
                for p in group["params"]:
                    g = p.grad
                    invalid |= (g is None and group["kind"] == "adamw")
                    invalid |= (g is not None and (g.is_sparse or g.dtype != p.dtype or g.device != p.device))
            for grads in stash:
                flat_params = [p for group in self.param_groups for p in group["params"]]
                for p, g in zip(flat_params, grads):
                    invalid |= (g is not None and (g.is_sparse or g.dtype != p.dtype or g.device != p.device))
            device = self.param_groups[0]["params"][0].device
            flag = torch.tensor([int(invalid)], device=device, dtype=torch.int32)
            if self.world_size > 1:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if int(flag.item()):
                raise RuntimeError("distributed optimizer requires dense matching gradients for Adam; sparse gradients unsupported")
            self._validated = True

        offset = 0
        for group, plan in zip(self.param_groups, self._plans):
            params = group["params"]
            stashed = [grads[offset:offset + len(params)] for grads in stash]
            offset += len(params)
            if (LEAN_OPTIM and all(p.grad is not None for p in params)
                    and all(g is not None for mb in stashed for g in mb)):
                self._sync_group_lean(group, plan, stashed)
                continue
            for i, p in enumerate(params):
                acc = None
                for mb in stashed:
                    if mb[i] is not None:
                        acc = mb[i] if acc is None else acc + mb[i]
                if acc is not None:
                    p.grad = acc if p.grad is None else acc + p.grad
            self._sync_group_parent(group, plan)
        self._gradients_ready = True

    @torch.no_grad()
    def _sync_group_lean(self, group, plan, stashed):
        """P4CS-S19: pack (with the microbatch sum) in one compiled graph, then the parent's collectives."""
        params = group["params"]
        current = [p.grad for p in params]
        full = plan["full"]
        if plan["sharded"]:
            if plan.get("adam_sharded", False):
                packed = _LEAN_PACK(stashed, current, False, full.numel())
            else:
                packed = _LEAN_PACK(stashed, current, True, full.shape[0])
            for p in params:
                p.grad = None
            dist.reduce_scatter_tensor(plan["local_g"].view(-1), packed.view(-1), op=dist.ReduceOp.SUM)
            plan["local_g"].div_(self.world_size)
            return
        packed = _LEAN_PACK(stashed, current, False, full.numel())
        if self.world_size > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            packed.div_(self.world_size)
        plan["lean_flat"] = packed
        offset = 0
        for p in params:
            p.grad = packed[offset:offset + p.numel()].view_as(p)
            offset += p.numel()

    @torch.no_grad()
    def _sync_group_parent(self, group, plan):
        if True:
            params, full = group["params"], plan["full"]
            if FUSED_PACK and all(p.grad is not None for p in params):
                if full.dim() > 1:
                    torch.stack([p.grad for p in params], out=full[:len(params)])
                else:
                    torch.cat([p.grad.reshape(-1) for p in params], out=full[:sum(p.numel() for p in params)])
            else:
                for p, view in zip(params, plan["views"]):
                    if p.grad is None:
                        view.zero_()
                    else:
                        view.copy_(p.grad)
            if plan["sharded"]:
                if plan.get("adam_sharded", False):
                    full[plan["real_elements"]:].zero_()
                elif full.shape[0] > len(params):
                    full[len(params):].zero_()
                dist.reduce_scatter_tensor(plan["local_g"].view(-1), full.view(-1), op=dist.ReduceOp.SUM)
                plan["local_g"].div_(self.world_size)
            else:
                if self.world_size > 1:
                    dist.all_reduce(full, op=dist.ReduceOp.SUM)
                    full.div_(self.world_size)
                for p in params:
                    if p.grad is None:
                        p.grad = torch.empty_like(p)
                if FUSED_PACK:
                    torch._foreach_copy_([p.grad for p in params], plan["views"])
                else:
                    for p, view in zip(params, plan["views"]):
                        p.grad.copy_(view)

    @torch.no_grad()
    def step(self):
        if not self._gradients_ready:
            raise RuntimeError("call sync_gradients(model, optimizer) exactly once before step")
        self._gradients_ready = False
        self._refresh_coefficients()
        for group, plan in zip(self.param_groups, self._plans):
            if not plan["sharded"]:
                if group["kind"] == "adamw" and LEAN_OPTIM and "lean_flat" in plan:
                    self._adamw_step_lean(group, plan)
                elif group["kind"] == "adamw":
                    self._adamw_step(group)
                else:
                    plan.pop("lean_flat", None)
                    self._muon_step(group)
                continue
            if plan.get("adam_sharded", False):
                self._adamw_sharded_step(group, plan)
                continue
            state = self.state[group["params"][0]]
            if state["shard_rank"] != self.rank or state["shard_world_size"] != self.world_size:
                raise RuntimeError("cannot resume sharded Muon from another rank/topology")
            w = plan["local_w"]
            if (FUSED_PACK or LEAN_OPTIM) and plan["owned"]:
                torch.stack(plan["owned"], out=w[:len(plan["owned"])])
            else:
                for i, p in enumerate(plan["owned"]):
                    w[i].copy_(p)
            if w.shape[0] > len(plan["owned"]):
                w[len(plan["owned"]):].zero_()
            self._update_stacked(group, plan["local_g"], w,
                                 state["momentum_buffer"], state["second_momentum_buffer"])
            dist.all_gather_into_tensor(plan["full"].view(-1), w.view(-1))
            torch._foreach_copy_(group["params"], plan["views"])


    @torch.no_grad()
    def _adamw_sharded_step(self, group, plan):
        """Exact dense AdamW equations, element-sharded across data ranks.

        This is a ZeRO-inspired implementation using existing torch collectives,
        not a dependency on DeepSpeed. Model weights remain fully replicated.
        Missing Adam gradients are a collective error in synchronize_gradients.
        """
        params = group["params"]
        state = self.state[params[0]]
        if state["shard_rank"] != self.rank or state["shard_world_size"] != self.world_size:
            raise RuntimeError("sharded AdamW topology changed")
        if any(int(self.state[p].get("step", 0)) != int(state.get("step", 0)) for p in params):
            raise RuntimeError("sharded AdamW requires equally aged dense parameters")
        w, g = plan["local_w"], plan["local_g"]
        parts = plan["owned_parts"]
        contiguous = bool(parts) and parts[0][0] == 0 and all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
        if (FUSED_PACK or LEAN_OPTIM) and contiguous:
            end = parts[-1][1]
            torch.cat([p.reshape(-1)[plo:phi] for _lo, _hi, p, plo, phi in parts], out=w[:end])
            w[end:].zero_()
        else:
            w.zero_()
            for lo, hi, p, plo, phi in parts:
                w[lo:hi].copy_(p.reshape(-1)[plo:phi])
        first, second = state["adam_shard_first"], state["adam_shard_second"]
        beta1, beta2 = group["betas"]
        bias1, bias2 = self._adam_bias_values[params[0]]
        _ADAM_MATH(w, g, first, second, group["_coefficients"]["decay"],
                   group["_coefficients"]["negative_lr"], bias1, bias2, beta1, beta2, group["eps"])
        for p in params:
            self.state[p]["step"] = int(self.state[p].get("step", 0)) + 1
        dist.all_gather_into_tensor(plan["full"], w)
        torch._foreach_copy_(params, plan["views"])


# BEGIN K39 FLAT OPTIM
FLAT_OPTIM = False
_K39_ORIG = {}
_K39_BACKEND = None


def _k39_compile(fn):
    return torch.compile(fn, backend=_K39_BACKEND, dynamic=False, fullgraph=True) if _K39_BACKEND else fn


def _k39_make_pack(pieces):
    """pieces: ('g', i, lo, hi) = elements [lo, hi) of flat parameter i's micro-batch sum; ('z', n) = n zeros."""
    def pack(stashed, current):
        sums = {}
        out = []
        for piece in pieces:
            if piece[0] == "z":
                out.append(current[0].new_zeros(piece[1]))
                continue
            _, i, lo, hi = piece
            s = sums.get(i)
            if s is None:
                acc = None
                for mb in stashed:
                    acc = mb[i] if acc is None else acc + mb[i]
                s = (current[i] if acc is None else acc + current[i]).reshape(-1)
                sums[i] = s
            out.append(s[lo:hi])
        return torch.cat(out)
    return pack


def _k39_make_math(specs, world_size):
    """specs: per group (kind, off, ln, count, shape, coefficient indices, constants); states: two tensors per group."""
    def math(local_g, local_w, states, coefs):
        g_all = local_g / world_size
        for j, (kind, off, ln, count, shape, ci, const) in enumerate(specs):
            g = g_all[off:off + ln]
            w = local_w[off:off + ln]
            if kind == "muon":
                _muon_math(g.view(count, shape[0], shape[1]), w.view(count, shape[0], shape[1]),
                           states[2 * j], states[2 * j + 1], coefs[ci[0]], coefs[ci[1]], coefs[ci[2]], coefs[ci[3]],
                           const[0], const[1])
            else:
                _adam_math(w, g, states[2 * j], states[2 * j + 1], coefs[ci[0]], coefs[ci[1]], coefs[ci[2]],
                           coefs[ci[3]], const[0][0], const[0][1], const[1])
    return math


def _k39_make_unpack(spec):
    """spec: per flat parameter, its (offset, length) pieces of the gathered buffer, in the parameter's element order."""
    def unpack(flat, params):
        for p, pieces in zip(params, spec):
            if len(pieces) == 1:
                p.copy_(flat[pieces[0][0]:pieces[0][0] + pieces[0][1]].view_as(p))
            else:
                p.copy_(torch.cat([flat[o:o + n] for o, n in pieces]).view_as(p))
    return unpack


def _k39_consts(group):
    return (group["beta2"], group["ns_steps"]) if group["kind"] == "muon" else (tuple(group["betas"]), group["eps"])


_K39_ALIGN = 512


def _k39_build(self):
    ws, rank = self.world_size, self.rank
    params, groups, adam_params = [], [], []
    seg = 0
    for gi, (group, plan) in enumerate(zip(self.param_groups, self._plans)):
        ps = list(group["params"])
        base = len(params)
        params.extend(ps)
        p0 = ps[0]
        idx = group["_coefficient_indices"]
        if group["kind"] == "muon":
            if not plan["sharded"] or plan.get("adam_sharded", False):
                raise RuntimeError("--flat-optim expects every Muon group matrix-sharded")
            count = plan["local_g"].shape[0]
            ln = count * p0.shape[0] * p0.shape[1]
            st = self.state[p0]
            states = (st["momentum_buffer"], st["second_momentum_buffer"])
            ci = (idx["one_minus_momentum"], idx["momentum"], idx["matrix_lr"], idx["matrix_lr_wd"])
        else:
            total = sum(p.numel() for p in ps)
            if plan.get("adam_sharded", False):
                kind, count = "adam", (total + ws - 1) // ws
                st = self.state[p0]
                states = (st["adam_shard_first"], st["adam_shard_second"])
            else:
                if plan["sharded"] or len(ps) < 2 or total > 1048576:
                    raise RuntimeError("--flat-optim: an AdamW group outside the parent's lean small-group path")
                kind, count = "rep", total
                states = (torch.zeros(total, device=p0.device, dtype=p0.dtype),
                          torch.zeros(total, device=p0.device, dtype=p0.dtype))
            ln = count
            for p in ps:
                self.state[p].setdefault("step", 0)
            adam_params.extend(ps)
            a, b = self._adam_bias_slots[p0]
            ci = (idx["decay"], idx["negative_lr"], a, b)
        if group["kind"] == "muon":
            kind = "muon"
        span = (ln + _K39_ALIGN - 1) // _K39_ALIGN * _K39_ALIGN
        groups.append(dict(kind=kind, base=base, n=len(ps), off=seg, ln=ln, span=span, count=count,
                           shape=tuple(p0.shape), sizes=[p.numel() for p in ps], states=states, ci=ci,
                           const=_k39_consts(group)))
        seg += span
        for key in ("full", "views", "local_g", "local_w"):
            plan.pop(key, None)
    S = seg

    def rank_pieces(r):
        out = []
        for g in groups:
            if g["kind"] == "muon":
                numel = g["shape"][0] * g["shape"][1]
                for kk in range(g["count"]):
                    i = r * g["count"] + kk
                    out.append(("g", g["base"] + i, 0, numel) if i < g["n"] else ("z", numel))
            elif g["kind"] == "rep":
                for pi, n in enumerate(g["sizes"]):
                    out.append(("g", g["base"] + pi, 0, n))
            else:
                lo_r, hi_r = r * g["count"], (r + 1) * g["count"]
                off = 0
                for pi, n in enumerate(g["sizes"]):
                    a, b = max(off, lo_r), min(off + n, hi_r)
                    if b > a:
                        out.append(("g", g["base"] + pi, a - off, b - off))
                    off += n
                pad = hi_r - max(lo_r, off)
                if pad > 0:
                    out.append(("z", pad))
            if g["span"] > g["ln"]:
                out.append(("z", g["span"] - g["ln"]))
        return out

    pieces = [pc for r in range(ws) for pc in rank_pieces(r)]
    unpack_spec = []
    for g in groups:
        if g["kind"] == "muon":
            numel = g["shape"][0] * g["shape"][1]
            for k in range(g["n"]):
                r, kk = divmod(k, g["count"])
                unpack_spec.append(((r * S + g["off"] + kk * numel, numel),))
        elif g["kind"] == "rep":
            off = 0
            for n in g["sizes"]:
                unpack_spec.append(((g["off"] + off, n),))
                off += n
        else:
            off = 0
            for n in g["sizes"]:
                pcs = []
                for r in range(ws):
                    a, b = max(off, r * g["count"]), min(off + n, (r + 1) * g["count"])
                    if b > a:
                        pcs.append((r * S + g["off"] + a - r * g["count"], b - a))
                unpack_spec.append(tuple(pcs))
                off += n
    specs = tuple((g["kind"], g["off"], g["ln"], g["count"], g["shape"], g["ci"], g["const"]) for g in groups)
    p0 = params[0]
    self._k39 = dict(
        params=params, adam_params=adam_params, segment=S, pieces=pieces,
        states=[s for g in groups for s in g["states"]], consts=[g["const"] for g in groups],
        local_g=torch.zeros(S, device=p0.device, dtype=p0.dtype), local_w=torch.zeros(S, device=p0.device, dtype=p0.dtype),
        pack=_k39_compile(_k39_make_pack(pieces)), master=_k39_make_pack(rank_pieces(rank)),
        math=_k39_compile(_k39_make_math(specs, ws)), unpack=_k39_compile(_k39_make_unpack(unpack_spec)),
        master_ready=False, flat=None)
    if rank == 0:
        print(f"flat_optim: {len(groups)} groups, segment {S:,} x {ws} ranks, {len(pieces)} pack pieces, "
              f"{sum(len(u) for u in unpack_spec)} unpack pieces, backend {_K39_BACKEND}", flush=True)


def _k39_init(self, param_groups, mode):
    _K39_ORIG["init"](self, param_groups, mode)
    if not FLAT_OPTIM:
        return
    if mode != "hybrid" or self.world_size <= 1:
        raise RuntimeError("--flat-optim needs the hybrid distributed optimizer on more than one rank")
    _k39_build(self)


@torch.no_grad()
def _k39_synchronize_gradients(self):
    k = self.__dict__.get("_k39")
    if k is None:
        return _K39_ORIG["sync"](self)
    if self._gradients_ready:
        raise RuntimeError("gradients already synchronized for this optimizer step")
    stash, self._stash = self._stash, []
    if not (LEAN_SYNC and self._validated):
        invalid = False
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                invalid |= (g is None and group["kind"] == "adamw")
                invalid |= (g is not None and (g.is_sparse or g.dtype != p.dtype or g.device != p.device))
        for grads in stash:
            for p, g in zip(k["params"], grads):
                invalid |= (g is not None and (g.is_sparse or g.dtype != p.dtype or g.device != p.device))
        flag = torch.tensor([int(invalid)], device=k["local_g"].device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if int(flag.item()):
            raise RuntimeError("distributed optimizer requires dense matching gradients for Adam; sparse gradients unsupported")
        self._validated = True
    current = [p.grad for p in k["params"]]
    if any(g is None for g in current) or any(g is None for mb in stash for g in mb):
        raise RuntimeError("--flat-optim needs every parameter's gradient in every micro-batch")
    flat = k["pack"](stash, current)
    for p in k["params"]:
        p.grad = None
    dist.reduce_scatter_tensor(k["local_g"], flat, op=dist.ReduceOp.SUM)
    k["flat"] = flat
    self._gradients_ready = True


@torch.no_grad()
def _k39_step(self):
    k = self.__dict__.get("_k39")
    if k is None:
        return _K39_ORIG["step"](self)
    if not self._gradients_ready:
        raise RuntimeError("call sync_gradients(model, optimizer) exactly once before step")
    self._gradients_ready = False
    if [_k39_consts(group) for group in self.param_groups] != k["consts"]:
        raise RuntimeError("--flat-optim: an optimizer group's betas/eps/ns_steps changed after construction")
    self._refresh_coefficients()
    if not k["master_ready"]:
        k["local_w"].copy_(k["master"]([], k["params"]))
        k["master_ready"] = True
    k["math"](k["local_g"], k["local_w"], k["states"], self._coefficient_values)
    for p in k["adam_params"]:
        self.state[p]["step"] = int(self.state[p].get("step", 0)) + 1
    flat, k["flat"] = k["flat"], None
    dist.all_gather_into_tensor(flat, k["local_w"])
    k["unpack"](flat, k["params"])


def k39_install(flat_optim: bool, compile_backend=None) -> None:
    global FLAT_OPTIM, _K39_BACKEND
    FLAT_OPTIM, _K39_BACKEND = bool(flat_optim), compile_backend
    if FLAT_OPTIM and not _K39_ORIG:
        _K39_ORIG.update(init=DistributedMuonAdamW.__init__, sync=DistributedMuonAdamW.synchronize_gradients,
                         step=DistributedMuonAdamW.step)
        DistributedMuonAdamW.__init__ = _k39_init
        DistributedMuonAdamW.synchronize_gradients = _k39_synchronize_gradients
        DistributedMuonAdamW.step = _k39_step
# END K39 FLAT OPTIM


# BEGIN BB GLUE AND ATTN BWD
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_out_bwd2(dx2, memory, ya, vm, gl, ml, wo, lam):
        P = 128
        N, C = dx2.shape
        NH = gl.shape[1]
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        KC = C // P
        CH = C // 2
        dmem = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dya = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dvx = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dgl = nl.ndarray((N, NH), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dml = nl.ndarray((N, 1), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dwo = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        dlam = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.sbuf)
        lam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dlam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wo_sb = nl.ndarray((P, KC, C), dtype=wo.dtype, buffer=nl.sbuf)
        dx_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dxT = nl.ndarray((P, KC, T), dtype=dx2.dtype, buffer=nl.sbuf)
        mem_sb = nl.ndarray((P, C), dtype=dx2.dtype, buffer=nl.sbuf)
        ya_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        vm_sb = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        gl_sb = nl.ndarray((P, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        ml_sb = nl.ndarray((P, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        gate = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        vn = nl.ndarray((P, TT, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        inv = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        yx = nl.ndarray((P, TT, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        yt = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3a = nl.ndarray((P, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        f3b = nl.ndarray((P, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        f3c = nl.ndarray((P, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        prodc = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        sq = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s2 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        mg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        gm = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dml_sb = nl.ndarray((P, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dmem_sb = nl.ndarray((P, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dyt = nl.ndarray((P, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        dyx = nl.ndarray((P, NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        dgl_sb = nl.ndarray((P, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dya_sb = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dvx_sb = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        fl = nl.ndarray((P, 2, CH), dtype=nl.float32, buffer=nl.sbuf)
        tps = nl.ndarray((P, 8, P), dtype=dx2.dtype, buffer=nl.psum)
        dy0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        dy1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        HB = NH // 2
        nisa.memset(dst=zero, value=0.0)
        nisa.memset(dst=dlam_sb, value=0.0)
        nisa.dma_copy(dst=lam_sb, src=lam.ap(pattern=[[0, P], [1, 1]], offset=0))
        for i in nl.static_range(KC):
            nisa.dma_copy(dst=wo_sb[:, i, :], src=wo[nl.ds(i * P, P), :])
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(0, CH)], src=zero)
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(CH, CH)], src=zero)
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                nisa.dma_copy(dst=dx_sb[:, t, :], src=dx2[nl.ds(row, P), :])
                nisa.dma_copy(dst=mem_sb, src=memory[nl.ds(row, P), :])
                nisa.dma_copy(dst=ya_sb[:, t, :, :], src=ya[nl.ds(row, P), :].reshape((P, NH, HD)))
                nisa.dma_copy(dst=vm_sb, src=vm[nl.ds(row, P), :].reshape((P, NH, HD)))
                nisa.dma_copy(dst=gl_sb, src=gl[nl.ds(row, P), :].reshape((P, NH, 1)))
                nisa.dma_copy(dst=ml_sb, src=ml[nl.ds(row, P), :])
                nisa.activation(dst=mg, op=nl.sigmoid, data=ml_sb, scale=1.0)
                nisa.tensor_scalar(dst=mg, data=mg, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=t1, data1=lam_sb, data2=mg, op=nl.multiply)
                nisa.tensor_scalar(dst=dmem_sb, data=dx_sb[:, t, :], op0=nl.multiply, operand0=t1)
                nisa.dma_copy(dst=dmem[nl.ds(row, P), :], src=dmem_sb)
                nisa.tensor_tensor(dst=prodc, data1=dx_sb[:, t, :], data2=mem_sb, op=nl.multiply)
                nisa.tensor_reduce(dst=gm, op=nl.add, data=prodc, axis=1, keepdims=True)
                nisa.scalar_tensor_tensor(dst=dlam_sb, data=gm, op0=nl.multiply, operand0=mg, op1=nl.add, operand1=dlam_sb)
                nisa.tensor_tensor(dst=tmp1, data1=gm, data2=t1, op=nl.multiply)
                nisa.tensor_scalar(dst=tmp2, data=mg, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=dml_sb, data1=tmp1, data2=tmp2, op=nl.multiply)
                nisa.dma_copy(dst=dml[nl.ds(row, P), :], src=dml_sb)
                nisa.activation(dst=gate[:, t, :, :], op=nl.sigmoid, data=gl_sb, scale=1.0)
                nisa.tensor_scalar(dst=gate[:, t, :, :], data=gate[:, t, :, :], op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=f3a, data1=vm_sb, data2=vm_sb, op=nl.multiply)
                nisa.tensor_reduce(dst=sq, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.activation(dst=sq, op=nl.sqrt, data=sq, scale=1.0)
                nisa.tensor_scalar(dst=sq, data=sq, op0=nl.maximum, operand0=1e-12)
                nisa.reciprocal(dst=inv[:, t, :, :], data=sq)
                nisa.tensor_tensor(dst=vn[:, t, :, :], data1=vm_sb, data2=inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3a, data1=ya_sb[:, t, :, :], data2=vn[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=cc[:, t, :, :], op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=f3b, data1=vn[:, t, :, :], data2=cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=yx[:, t, :, :], data1=ya_sb[:, t, :, :], data2=f3b, op=nl.subtract)
                nisa.tensor_tensor(dst=yt[:, t, :, :], data1=yx[:, t, :, :], data2=gate[:, t, :, :].broadcast(2, HD),
                                   op=nl.multiply)
                for k in nl.static_range(KC):
                    q = (t * KC + k) % 8
                    nisa.nc_transpose(dst=tps[:, q, :], data=dx_sb[:, t, nl.ds(k * P, P)])
                    nisa.activation(dst=dxT[:, k, nl.ds(t * P, P)], op=nl.copy, data=tps[:, q, :])
            for i in nl.static_range(KC):
                for t in nl.static_range(TT):
                    nisa.nc_matmul(dst=wo0, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(0, HB), :], accumulate=(t > 0))
                    nisa.nc_matmul(dst=wo1, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(HB, HB), :], accumulate=(t > 0))
                nisa.activation(dst=fl[:, 0, :], op=nl.copy, data=wo0)
                nisa.activation(dst=fl[:, 1, :], op=nl.copy, data=wo1)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C), fl[:, 0, :]], reduce_op=nl.add)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH), fl[:, 1, :]], reduce_op=nl.add)
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                for k in nl.static_range(KC):
                    nisa.nc_matmul(dst=dy0, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(0, CH)],
                                   accumulate=(k > 0))
                    nisa.nc_matmul(dst=dy1, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(CH, CH)],
                                   accumulate=(k > 0))
                nisa.activation(dst=dyt[:, nl.ds(0, HB), :], op=nl.copy, data=dy0.reshape((P, HB, HD)))
                nisa.activation(dst=dyt[:, nl.ds(HB, HB), :], op=nl.copy, data=dy1.reshape((P, HB, HD)))
                g4 = gate[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyt, data2=yx[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s2, data=g4, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=s2, data1=s2, data2=g4, op=nl.multiply)
                nisa.tensor_tensor(dst=dgl_sb, data1=s1, data2=s2, op=nl.multiply)
                nisa.dma_copy(dst=dgl[nl.ds(row, P), :].reshape((P, NH, 1)), src=dgl_sb)
                nisa.tensor_tensor(dst=dyx, data1=dyt, data2=g4.broadcast(2, HD), op=nl.multiply)
                vn4 = vn[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyx, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s1, data=s1, op0=nl.multiply, operand0=-1.0)
                nisa.tensor_tensor(dst=f3b, data1=vn4, data2=s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=dya_sb, data1=dyx, data2=f3b, op=nl.add)
                nisa.dma_copy(dst=dya[nl.ds(row, P), :].reshape((P, NH, HD)), src=dya_sb)
                nisa.tensor_tensor(dst=f3b, data1=ya_sb[:, t, :, :], data2=s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3c, data1=dyx, data2=cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=f3a, data1=f3b, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s3, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=f3c, data1=vn4, data2=s3.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=dvx_sb, data1=f3b, data2=inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=dvx[nl.ds(row, P), :].reshape((P, NH, HD)), src=dvx_sb)
        nisa.dma_copy(dst=dlam, src=dlam_sb)
        return dmem, dya, dvx, dgl, dml, dwo, dlam


    @nki.jit
    def _bb_attn_out_bwd3(dx2, memory, ya, vm, gl, ml, wo, lam):
        P = 128
        N, C = dx2.shape
        NH = gl.shape[1]
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        KC = C // P
        CH = C // 2
        dmem = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dya = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dvx = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dgl = nl.ndarray((N, NH), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dml = nl.ndarray((N, 1), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dwo = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        dlam = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.sbuf)
        lam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dlam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wo_sb = nl.ndarray((P, KC, C), dtype=wo.dtype, buffer=nl.sbuf)
        dx_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dxT = nl.ndarray((P, KC, T), dtype=dx2.dtype, buffer=nl.sbuf)
        mem_sb = nl.ndarray((P, C), dtype=dx2.dtype, buffer=nl.sbuf)
        ya_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        vm_sb = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        gl_sb = nl.ndarray((P, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        ml_sb = nl.ndarray((P, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        gate = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        vn = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        inv = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        yx = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        yt = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3a = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3b = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3c = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        prodc = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        sq = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s2 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        mg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        gm = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dml_sb = nl.ndarray((P, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dmem_sb = nl.ndarray((P, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dyt = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dyx = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dgl_sb = nl.ndarray((P, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dya_sb = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dvx_sb = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        fl = nl.ndarray((P, 2, CH), dtype=nl.float32, buffer=nl.sbuf)
        tps = nl.ndarray((P, 8, P), dtype=dx2.dtype, buffer=nl.psum)
        dy0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        dy1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        HB = NH // 2
        nisa.memset(dst=zero, value=0.0)
        nisa.memset(dst=dlam_sb, value=0.0)
        nisa.dma_copy(dst=lam_sb, src=lam.ap(pattern=[[0, P], [1, 1]], offset=0))
        for i in nl.static_range(KC):
            nisa.dma_copy(dst=wo_sb[:, i, :], src=wo[nl.ds(i * P, P), :])
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(0, CH)], src=zero)
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(CH, CH)], src=zero)
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                nisa.dma_copy(dst=dx_sb[:, t, :], src=dx2[nl.ds(row, P), :])
                nisa.dma_copy(dst=mem_sb, src=memory[nl.ds(row, P), :])
                nisa.dma_copy(dst=ya_sb[:, t, :, :], src=ya[nl.ds(row, P), :].reshape((P, NH, HD)))
                nisa.dma_copy(dst=vm_sb, src=vm[nl.ds(row, P), :].reshape((P, NH, HD)))
                nisa.dma_copy(dst=gl_sb, src=gl[nl.ds(row, P), :].reshape((P, NH, 1)))
                nisa.dma_copy(dst=ml_sb, src=ml[nl.ds(row, P), :])
                nisa.activation(dst=mg, op=nl.sigmoid, data=ml_sb, scale=1.0)
                nisa.tensor_scalar(dst=mg, data=mg, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=t1, data1=lam_sb, data2=mg, op=nl.multiply)
                nisa.tensor_scalar(dst=dmem_sb, data=dx_sb[:, t, :], op0=nl.multiply, operand0=t1)
                nisa.dma_copy(dst=dmem[nl.ds(row, P), :], src=dmem_sb)
                nisa.tensor_tensor(dst=prodc, data1=dx_sb[:, t, :], data2=mem_sb, op=nl.multiply)
                nisa.tensor_reduce(dst=gm, op=nl.add, data=prodc, axis=1, keepdims=True)
                nisa.scalar_tensor_tensor(dst=dlam_sb, data=gm, op0=nl.multiply, operand0=mg, op1=nl.add, operand1=dlam_sb)
                nisa.tensor_tensor(dst=tmp1, data1=gm, data2=t1, op=nl.multiply)
                nisa.tensor_scalar(dst=tmp2, data=mg, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=dml_sb, data1=tmp1, data2=tmp2, op=nl.multiply)
                nisa.dma_copy(dst=dml[nl.ds(row, P), :], src=dml_sb)
                nisa.activation(dst=gate[:, t, :, :], op=nl.sigmoid, data=gl_sb, scale=1.0)
                nisa.tensor_scalar(dst=gate[:, t, :, :], data=gate[:, t, :, :], op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=f3a, data1=vm_sb, data2=vm_sb, op=nl.multiply)
                nisa.tensor_reduce(dst=sq, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.activation(dst=sq, op=nl.sqrt, data=sq, scale=1.0)
                nisa.tensor_scalar(dst=sq, data=sq, op0=nl.maximum, operand0=1e-12)
                nisa.reciprocal(dst=inv[:, t, :, :], data=sq)
                nisa.tensor_tensor(dst=vn[:, t, :, :], data1=vm_sb, data2=inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3a, data1=ya_sb[:, t, :, :], data2=vn[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=cc[:, t, :, :], op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=f3b, data1=vn[:, t, :, :], data2=cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=yx[:, t, :, :], data1=ya_sb[:, t, :, :], data2=f3b, op=nl.subtract)
                nisa.tensor_tensor(dst=yt[:, t, :, :], data1=yx[:, t, :, :], data2=gate[:, t, :, :].broadcast(2, HD),
                                   op=nl.multiply)
                for k in nl.static_range(KC):
                    q = (t * KC + k) % 8
                    nisa.nc_transpose(dst=tps[:, q, :], data=dx_sb[:, t, nl.ds(k * P, P)])
                    nisa.activation(dst=dxT[:, k, nl.ds(t * P, P)], op=nl.copy, data=tps[:, q, :])
            for i in nl.static_range(KC):
                for t in nl.static_range(TT):
                    nisa.nc_matmul(dst=wo0, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(0, HB), :], accumulate=(t > 0))
                    nisa.nc_matmul(dst=wo1, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(HB, HB), :], accumulate=(t > 0))
                nisa.activation(dst=fl[:, 0, :], op=nl.copy, data=wo0)
                nisa.activation(dst=fl[:, 1, :], op=nl.copy, data=wo1)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C), fl[:, 0, :]], reduce_op=nl.add)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH), fl[:, 1, :]], reduce_op=nl.add)
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                for k in nl.static_range(KC):
                    nisa.nc_matmul(dst=dy0, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(0, CH)],
                                   accumulate=(k > 0))
                    nisa.nc_matmul(dst=dy1, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(CH, CH)],
                                   accumulate=(k > 0))
                nisa.activation(dst=dyt[:, nl.ds(0, HB), :], op=nl.copy, data=dy0.reshape((P, HB, HD)))
                nisa.activation(dst=dyt[:, nl.ds(HB, HB), :], op=nl.copy, data=dy1.reshape((P, HB, HD)))
                g4 = gate[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyt, data2=yx[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s2, data=g4, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=s2, data1=s2, data2=g4, op=nl.multiply)
                nisa.tensor_tensor(dst=dgl_sb, data1=s1, data2=s2, op=nl.multiply)
                nisa.dma_copy(dst=dgl[nl.ds(row, P), :].reshape((P, NH, 1)), src=dgl_sb)
                nisa.tensor_tensor(dst=dyx, data1=dyt, data2=g4.broadcast(2, HD), op=nl.multiply)
                vn4 = vn[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyx, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s1, data=s1, op0=nl.multiply, operand0=-1.0)
                nisa.tensor_tensor(dst=f3b, data1=vn4, data2=s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=dya_sb, data1=dyx, data2=f3b, op=nl.add)
                nisa.dma_copy(dst=dya[nl.ds(row, P), :].reshape((P, NH, HD)), src=dya_sb)
                nisa.tensor_tensor(dst=f3b, data1=ya_sb[:, t, :, :], data2=s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3c, data1=dyx, data2=cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=f3a, data1=f3b, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s3, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=f3c, data1=vn4, data2=s3.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=dvx_sb, data1=f3b, data2=inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=dvx[nl.ds(row, P), :].reshape((P, NH, HD)), src=dvx_sb)
        nisa.dma_copy(dst=dlam, src=dlam_sb)
        return dmem, dya, dvx, dgl, dml, dwo, dlam


    @nki.jit
    def _bb_attn_bwd(q, k, v, o, do, lse, scale):
        P = 128
        N, C = q.shape
        NH = lse.shape[1]
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        dq = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        dk = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        dv = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        k_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        do_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        qT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        vT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        doT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        nlse = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        dd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)
        mask = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        p_sb = nl.ndarray((P, TT, P), dtype=q.dtype, buffer=nl.sbuf)
        ds_sb = nl.ndarray((P, TT, P), dtype=q.dtype, buffer=nl.sbuf)
        pf = nl.ndarray((P, 4 * P), dtype=nl.float32, buffer=nl.sbuf)
        dsT = nl.ndarray((P, TT, P), dtype=q.dtype, buffer=nl.sbuf)
        out_sb = nl.ndarray((P, HD), dtype=q.dtype, buffer=nl.sbuf)
        dkacc = nl.ndarray((P, TT, HD), dtype=nl.float32, buffer=nl.sbuf)
        dvacc = nl.ndarray((P, TT, HD), dtype=nl.float32, buffer=nl.sbuf)
        tps = nl.ndarray((P, 8, P), dtype=q.dtype, buffer=nl.psum)
        s_ps = nl.ndarray((P, 4 * P), dtype=nl.float32, buffer=nl.psum)
        dp_ps = nl.ndarray((P, 4 * P), dtype=nl.float32, buffer=nl.psum)
        dq_ps = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.psum)
        dk_ps = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.psum)
        dv_ps = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=ones, value=1.0)
        nisa.affine_select(dst=mask, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                hs = nl.ds(h * HD, HD)
                for t in nl.static_range(TT):
                    row = sq * T + t * P
                    nisa.dma_copy(dst=q_sb[:, t, :], src=q[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=k_sb[:, t, :], src=k[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=v_sb[:, t, :], src=v[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=o_sb[:, t, :], src=o[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=do_sb[:, t, :], src=do[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=nlse[:, t, :], src=lse[nl.ds(row, P), h:h + 1])
                    nisa.tensor_scalar(dst=nlse[:, t, :], data=nlse[:, t, :], op0=nl.multiply, operand0=-1.0)
                    nisa.tensor_tensor(dst=prod, data1=do_sb[:, t, :], data2=o_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=dd[:, t, :], op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.nc_transpose(dst=tps[:, 0, :], data=q_sb[:, t, :])
                    nisa.activation(dst=qT[:, nl.ds(t * P, P)], op=nl.copy, data=tps[:, 0, :])
                    nisa.nc_transpose(dst=tps[:, 1, :], data=k_sb[:, t, :])
                    nisa.activation(dst=kT[:, nl.ds(t * P, P)], op=nl.copy, data=tps[:, 1, :])
                    nisa.nc_transpose(dst=tps[:, 2, :], data=v_sb[:, t, :])
                    nisa.activation(dst=vT[:, nl.ds(t * P, P)], op=nl.copy, data=tps[:, 2, :])
                    nisa.nc_transpose(dst=tps[:, 3, :], data=do_sb[:, t, :])
                    nisa.activation(dst=doT[:, nl.ds(t * P, P)], op=nl.copy, data=tps[:, 3, :])
                    nisa.memset(dst=dkacc[:, t, :], value=0.0)
                    nisa.memset(dst=dvacc[:, t, :], value=0.0)
                for i in nl.static_range(TT):
                    row = sq * T + i * P
                    nk = i + 1
                    for g4 in nl.static_range((nk + 3) // 4):
                        j0 = g4 * 4
                        w = min(4, nk - j0)
                        nisa.nc_matmul(dst=s_ps[:, nl.ds(0, w * P)], stationary=qT[:, nl.ds(i * P, P)],
                                       moving=kT[:, nl.ds(j0 * P, w * P)], accumulate=False)
                        nisa.nc_matmul(dst=dp_ps[:, nl.ds(0, w * P)], stationary=doT[:, nl.ds(i * P, P)],
                                       moving=vT[:, nl.ds(j0 * P, w * P)], accumulate=False)
                        nisa.activation(dst=pf[:, nl.ds(0, w * P)], op=nl.exp, data=s_ps[:, nl.ds(0, w * P)],
                                        scale=scale, bias=nlse[:, i, :])
                        for jj in nl.static_range(w):
                            j = j0 + jj
                            if j == i:
                                nisa.tensor_tensor(dst=pf[:, nl.ds(jj * P, P)], data1=pf[:, nl.ds(jj * P, P)], data2=mask,
                                                   op=nl.multiply)
                            nisa.tensor_copy(dst=p_sb[:, j, :], src=pf[:, nl.ds(jj * P, P)])
                            nisa.scalar_tensor_tensor(dst=ds_sb[:, j, :], data=dp_ps[:, nl.ds(jj * P, P)], op0=nl.subtract,
                                                      operand0=dd[:, i, :], op1=nl.multiply, operand1=pf[:, nl.ds(jj * P, P)])
                    for j in nl.static_range(nk):
                        qq = j % 8
                        nisa.nc_transpose(dst=tps[:, qq, :], data=ds_sb[:, j, :])
                        nisa.activation(dst=dsT[:, j, :], op=nl.copy, data=tps[:, qq, :])
                    for j in nl.static_range(nk):
                        nisa.nc_matmul(dst=dq_ps, stationary=dsT[:, j, :], moving=k_sb[:, j, :], accumulate=(j > 0))
                    nisa.activation(dst=out_sb, op=nl.copy, data=dq_ps, scale=scale)
                    nisa.dma_copy(dst=dq[nl.ds(row, P), hs], src=out_sb)
                    for j in nl.static_range(nk):
                        nisa.nc_matmul(dst=dk_ps, stationary=ds_sb[:, j, :], moving=q_sb[:, i, :], accumulate=False)
                        nisa.nc_matmul(dst=dv_ps, stationary=p_sb[:, j, :], moving=do_sb[:, i, :], accumulate=False)
                        nisa.scalar_tensor_tensor(dst=dkacc[:, j, :], data=dk_ps, op0=nl.multiply, operand0=scale,
                                                  op1=nl.add, operand1=dkacc[:, j, :])
                        nisa.tensor_tensor(dst=dvacc[:, j, :], data1=dvacc[:, j, :], data2=dv_ps, op=nl.add)
                for t in nl.static_range(TT):
                    row = sq * T + t * P
                    nisa.tensor_copy(dst=out_sb, src=dkacc[:, t, :])
                    nisa.dma_copy(dst=dk[nl.ds(row, P), hs], src=out_sb)
                    nisa.tensor_copy(dst=out_sb, src=dvacc[:, t, :])
                    nisa.dma_copy(dst=dv[nl.ds(row, P), hs], src=out_sb)
        return dq, dk, dv


    _BBG_HAS_NKI = True
except Exception:
    _BBG_HAS_NKI = False
# END BB GLUE AND ATTN BWD

# BEGIN BB MLP BWD V4 AND B12
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_mlp_bwd4(g, x2, r2, r, wfc, wproj):
        P = 128
        HC = 512
        N, D = g.shape
        H = r.shape[1]
        TH = min(512, N)
        NHS = N // TH
        TT = TH // P
        NT = N // P
        KD = D // P
        NC = H // HC
        HTOT = H // P
        dx2 = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        dwproj = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dwfcT = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dh_hbm = nl.ndarray((N, H), dtype=g.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        wfc_sb = nl.ndarray((P, 2, D), dtype=wfc.dtype, buffer=nl.sbuf)
        g_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        x_sb = nl.ndarray((P, TT, D), dtype=x2.dtype, buffer=nl.sbuf)
        r2_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gT = nl.ndarray((P, KD, TH), dtype=g.dtype, buffer=nl.sbuf)
        wp_sb = nl.ndarray((P, 2, KD, HC), dtype=wproj.dtype, buffer=nl.sbuf)
        r_sb = nl.ndarray((P, TT, HC), dtype=r.dtype, buffer=nl.sbuf)
        ds2 = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dh_sb = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dhT = nl.ndarray((P, 2, TH), dtype=g.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        out_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        rb = nl.ndarray((P, 2, HC), dtype=r.dtype, buffer=nl.sbuf)
        sbuf_s = nl.ndarray((P, 2, HC), dtype=g.dtype, buffer=nl.sbuf)
        gb = nl.ndarray((P, 2, D), dtype=g.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KD, HC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        ds0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        for hs in nl.sequential_range(NHS):
            base = hs * TH
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.dma_copy(dst=g_sb[:, t, :], src=g[nl.ds(row, P), :])
                nisa.dma_copy(dst=x_sb[:, t, :], src=x2[nl.ds(row, P), :])
                nisa.dma_copy(dst=r2_sb[:, t, :], src=r2[nl.ds(row, P), :])
                nisa.tensor_scalar(dst=xn_sb[:, t, :], data=x_sb[:, t, :], op0=nl.multiply, operand0=r2_sb[:, t, :])
                nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb[:, t, :])
            for kd in nl.static_range(KD):
                nisa.dma_transpose(dst=gT[:, kd, :], src=g[nl.ds(base, TH), nl.ds(kd * P, P)])
            for c in nl.static_range(NC):
                wb = c % 2
                for kd in nl.static_range(KD):
                    nisa.dma_copy(dst=wp_sb[:, wb, kd, :], src=wproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.dma_copy(dst=r_sb[:, t, :], src=r[nl.ds(row, P), nl.ds(c * HC, HC)])
                    for kd in nl.static_range(KD):
                        nisa.nc_matmul(dst=ds0, stationary=gT[:, kd, nl.ds(t * P, P)], moving=wp_sb[:, wb, kd, :],
                                       accumulate=(kd > 0))
                    nisa.activation(dst=ds2[:, t, :], op=nl.copy, data=ds0, scale=2.0)
                    nisa.tensor_tensor(dst=dh_sb[:, t, :], data1=ds2[:, t, :], data2=r_sb[:, t, :], op=nl.multiply)
                    nisa.dma_copy(dst=dh_hbm[nl.ds(row, P), nl.ds(c * HC, HC)], src=dh_sb[:, t, :])
            for h in nl.static_range(HTOT):
                hb = h % 2
                nisa.dma_transpose(dst=dhT[:, hb, :], src=dh_hbm[nl.ds(base, TH), nl.ds(h * P, P)])
                nisa.dma_copy(dst=wfc_sb[:, hb, :], src=wfc[nl.ds(h * P, P), :])
                nisa.nc_matmul(dst=a0, stationary=wfc_sb[:, hb, nl.ds(0 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a1, stationary=wfc_sb[:, hb, nl.ds(1 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a2, stationary=wfc_sb[:, hb, nl.ds(2 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a3, stationary=wfc_sb[:, hb, nl.ds(3 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a4, stationary=wfc_sb[:, hb, nl.ds(4 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a5, stationary=wfc_sb[:, hb, nl.ds(5 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
            nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
            nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
            nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
            nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
            nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
            nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
            for t in nl.static_range(TT):
                for kd in nl.static_range(KD):
                    q = (t * KD + kd) % 4
                    nisa.nc_transpose(dst=tpf[:, q, :], data=accf[:, kd, nl.ds(t * P, P)])
                    nisa.activation(dst=dxn[:, t, nl.ds(kd * P, P)], op=nl.copy, data=tpf[:, q, :])
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=x_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=ssum[:, t, :], op=nl.add, data=gx, axis=1, keepdims=True)
                nisa.tensor_tensor(dst=rsq[:, t, :], data1=r2_sb[:, t, :], data2=r2_sb[:, t, :], op=nl.multiply)
                nisa.scalar_tensor_tensor(dst=cc[:, t, :], data=ssum[:, t, :], op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rsq[:, t, :])
                nisa.scalar_tensor_tensor(dst=tt, data=x_sb[:, t, :], op0=nl.multiply, operand0=cc[:, t, :],
                                          op1=nl.add, operand1=dxn[:, t, :])
                nisa.activation(dst=nb[:, t, :], op=nl.copy, data=tt, scale=r2_sb[:, t, :])
                nisa.tensor_tensor(dst=out_sb[:, t, :], data1=g_sb[:, t, :], data2=nb[:, t, :], op=nl.add)
                nisa.dma_copy(dst=dx2[nl.ds(row, P), :], src=out_sb[:, t, :])
        for w in nl.static_range(2):
            for c in nl.static_range(NC):
                for i in nl.static_range(NT):
                    b = i % 2
                    if w == 0:
                        nisa.dma_copy(dst=rb[:, b, :], src=r[nl.ds(i * P, P), nl.ds(c * HC, HC)])
                        nisa.dma_copy(dst=gb[:, b, :], src=g[nl.ds(i * P, P), :])
                        nisa.activation(dst=sbuf_s[:, b, :], op=nl.square, data=rb[:, b, :])
                    else:
                        nisa.dma_copy(dst=sbuf_s[:, b, :], src=dh_hbm[nl.ds(i * P, P), nl.ds(c * HC, HC)])
                        nisa.dma_copy(dst=gb[:, b, :], src=xn_hbm[nl.ds(i * P, P), :])
                    nisa.nc_matmul(dst=a0, stationary=gb[:, b, nl.ds(0 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a1, stationary=gb[:, b, nl.ds(1 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a2, stationary=gb[:, b, nl.ds(2 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a3, stationary=gb[:, b, nl.ds(3 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a4, stationary=gb[:, b, nl.ds(4 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a5, stationary=gb[:, b, nl.ds(5 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                nisa.activation(dst=ob[:, 0, :], op=nl.copy, data=a0)
                nisa.activation(dst=ob[:, 1, :], op=nl.copy, data=a1)
                nisa.activation(dst=ob[:, 2, :], op=nl.copy, data=a2)
                nisa.activation(dst=ob[:, 3, :], op=nl.copy, data=a3)
                nisa.activation(dst=ob[:, 4, :], op=nl.copy, data=a4)
                nisa.activation(dst=ob[:, 5, :], op=nl.copy, data=a5)
                for kd in nl.static_range(KD):
                    if w == 0:
                        nisa.dma_copy(dst=dwproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
                    else:
                        nisa.dma_copy(dst=dwfcT[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
        return dx2, dwproj, dwfcT, dh_hbm, xn_hbm


    @nki.jit
    def _bb_b12(g, x2, r2, r, wfc, wproj, e_dx2, e_mem, e_ya, e_vm, e_gl, e_ml, e_wo, e_lam):
        P = 128
        HC = 512
        N, D = g.shape
        H = r.shape[1]
        TH = min(512, N)
        NHS = N // TH
        TT = TH // P
        NT = N // P
        KD = D // P
        NC = H // HC
        HTOT = H // P
        dx2 = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        dwproj = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dwfcT = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dh_hbm = nl.ndarray((N, H), dtype=g.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        wfc_sb = nl.ndarray((P, 2, D), dtype=wfc.dtype, buffer=nl.sbuf)
        g_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        x_sb = nl.ndarray((P, TT, D), dtype=x2.dtype, buffer=nl.sbuf)
        r2_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gT = nl.ndarray((P, KD, TH), dtype=g.dtype, buffer=nl.sbuf)
        wp_sb = nl.ndarray((P, 2, KD, HC), dtype=wproj.dtype, buffer=nl.sbuf)
        r_sb = nl.ndarray((P, TT, HC), dtype=r.dtype, buffer=nl.sbuf)
        ds2 = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dh_sb = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dhT = nl.ndarray((P, 2, TH), dtype=g.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        out_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        rb = nl.ndarray((P, 2, HC), dtype=r.dtype, buffer=nl.sbuf)
        sbuf_s = nl.ndarray((P, 2, HC), dtype=g.dtype, buffer=nl.sbuf)
        gb = nl.ndarray((P, 2, D), dtype=g.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KD, HC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        ds0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        NH = e_gl.shape[1]
        HD = D // NH
        CH = D // 2
        HB = NH // 2
        e_dmem = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        e_dya = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        e_dvx = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        e_dgl = nl.ndarray((N, NH), dtype=g.dtype, buffer=nl.shared_hbm)
        e_dml = nl.ndarray((N, 1), dtype=g.dtype, buffer=nl.shared_hbm)
        e_dwo = nl.ndarray((D, D), dtype=nl.float32, buffer=nl.shared_hbm)
        e_dlam = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        e_zero = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.sbuf)
        e_lam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_dlam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_wo_sb = nl.ndarray((P, KD, D), dtype=e_wo.dtype, buffer=nl.sbuf)
        e_dx_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        e_dxT = nl.ndarray((P, KD, TH), dtype=g.dtype, buffer=nl.sbuf)
        e_mem_sb = nl.ndarray((P, D), dtype=g.dtype, buffer=nl.sbuf)
        e_ya_sb = nl.ndarray((P, TT, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_vm_sb = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_gl_sb = nl.ndarray((P, NH, 1), dtype=g.dtype, buffer=nl.sbuf)
        e_ml_sb = nl.ndarray((P, 1), dtype=g.dtype, buffer=nl.sbuf)
        e_gate = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_vn = nl.ndarray((P, TT, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_inv = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_cc = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_yx = nl.ndarray((P, TT, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_yt = nl.ndarray((P, TT, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_dyt = nl.ndarray((P, TT, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_f3a = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_f3b = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_f3c = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_prodc = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        e_sq = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_s1 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_s2 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_s3 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_mg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_t1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_gm = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_tmp1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_tmp2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        e_dml_sb = nl.ndarray((P, 1), dtype=g.dtype, buffer=nl.sbuf)
        e_dmem_sb = nl.ndarray((P, D), dtype=g.dtype, buffer=nl.sbuf)
        e_dyx = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_dgl_sb = nl.ndarray((P, NH, 1), dtype=g.dtype, buffer=nl.sbuf)
        e_dya_sb = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_dvx_sb = nl.ndarray((P, NH, HD), dtype=g.dtype, buffer=nl.sbuf)
        e_fl = nl.ndarray((P, 2, CH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=e_zero, value=0.0)
        nisa.memset(dst=e_dlam_sb, value=0.0)
        nisa.dma_copy(dst=e_lam_sb, src=e_lam.ap(pattern=[[0, P], [1, 1]], offset=0))
        for i in nl.static_range(KD):
            nisa.dma_copy(dst=e_wo_sb[:, i, :], src=e_wo[nl.ds(i * P, P), :])
            nisa.dma_copy(dst=e_dwo[nl.ds(i * P, P), nl.ds(0, CH)], src=e_zero)
            nisa.dma_copy(dst=e_dwo[nl.ds(i * P, P), nl.ds(CH, CH)], src=e_zero)
        for hs in nl.sequential_range(NHS):
            base = hs * TH
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.dma_copy(dst=g_sb[:, t, :], src=g[nl.ds(row, P), :])
                nisa.dma_copy(dst=x_sb[:, t, :], src=x2[nl.ds(row, P), :])
                nisa.dma_copy(dst=r2_sb[:, t, :], src=r2[nl.ds(row, P), :])
                nisa.tensor_scalar(dst=xn_sb[:, t, :], data=x_sb[:, t, :], op0=nl.multiply, operand0=r2_sb[:, t, :])
                nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb[:, t, :])
            for kd in nl.static_range(KD):
                nisa.dma_transpose(dst=gT[:, kd, :], src=g[nl.ds(base, TH), nl.ds(kd * P, P)])
            for c in nl.static_range(NC):
                wb = c % 2
                for kd in nl.static_range(KD):
                    nisa.dma_copy(dst=wp_sb[:, wb, kd, :], src=wproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.dma_copy(dst=r_sb[:, t, :], src=r[nl.ds(row, P), nl.ds(c * HC, HC)])
                    for kd in nl.static_range(KD):
                        nisa.nc_matmul(dst=ds0, stationary=gT[:, kd, nl.ds(t * P, P)], moving=wp_sb[:, wb, kd, :],
                                       accumulate=(kd > 0))
                    nisa.activation(dst=ds2[:, t, :], op=nl.copy, data=ds0, scale=2.0)
                    nisa.tensor_tensor(dst=dh_sb[:, t, :], data1=ds2[:, t, :], data2=r_sb[:, t, :], op=nl.multiply)
                    nisa.dma_copy(dst=dh_hbm[nl.ds(row, P), nl.ds(c * HC, HC)], src=dh_sb[:, t, :])
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.dma_copy(dst=e_dx_sb[:, t, :], src=e_dx2[nl.ds(row, P), :])
                nisa.dma_copy(dst=e_mem_sb, src=e_mem[nl.ds(row, P), :])
                nisa.dma_copy(dst=e_ya_sb[:, t, :, :], src=e_ya[nl.ds(row, P), :].reshape((P, NH, HD)))
                nisa.dma_copy(dst=e_vm_sb, src=e_vm[nl.ds(row, P), :].reshape((P, NH, HD)))
                nisa.dma_copy(dst=e_gl_sb, src=e_gl[nl.ds(row, P), :].reshape((P, NH, 1)))
                nisa.dma_copy(dst=e_ml_sb, src=e_ml[nl.ds(row, P), :])
                nisa.activation(dst=e_mg, op=nl.sigmoid, data=e_ml_sb, scale=1.0)
                nisa.tensor_scalar(dst=e_mg, data=e_mg, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=e_t1, data1=e_lam_sb, data2=e_mg, op=nl.multiply)
                nisa.tensor_scalar(dst=e_dmem_sb, data=e_dx_sb[:, t, :], op0=nl.multiply, operand0=e_t1)
                nisa.dma_copy(dst=e_dmem[nl.ds(row, P), :], src=e_dmem_sb)
                nisa.tensor_tensor(dst=e_prodc, data1=e_dx_sb[:, t, :], data2=e_mem_sb, op=nl.multiply)
                nisa.tensor_reduce(dst=e_gm, op=nl.add, data=e_prodc, axis=1, keepdims=True)
                nisa.scalar_tensor_tensor(dst=e_dlam_sb, data=e_gm, op0=nl.multiply, operand0=e_mg, op1=nl.add, operand1=e_dlam_sb)
                nisa.tensor_tensor(dst=e_tmp1, data1=e_gm, data2=e_t1, op=nl.multiply)
                nisa.tensor_scalar(dst=e_tmp2, data=e_mg, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=e_dml_sb, data1=e_tmp1, data2=e_tmp2, op=nl.multiply)
                nisa.dma_copy(dst=e_dml[nl.ds(row, P), :], src=e_dml_sb)
                nisa.activation(dst=e_gate[:, t, :, :], op=nl.sigmoid, data=e_gl_sb, scale=1.0)
                nisa.tensor_scalar(dst=e_gate[:, t, :, :], data=e_gate[:, t, :, :], op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=e_f3a, data1=e_vm_sb, data2=e_vm_sb, op=nl.multiply)
                nisa.tensor_reduce(dst=e_sq, op=nl.add, data=e_f3a, axis=2, keepdims=True)
                nisa.activation(dst=e_sq, op=nl.sqrt, data=e_sq, scale=1.0)
                nisa.tensor_scalar(dst=e_sq, data=e_sq, op0=nl.maximum, operand0=1e-12)
                nisa.reciprocal(dst=e_inv[:, t, :, :], data=e_sq)
                nisa.tensor_tensor(dst=e_vn[:, t, :, :], data1=e_vm_sb, data2=e_inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=e_f3a, data1=e_ya_sb[:, t, :, :], data2=e_vn[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=e_cc[:, t, :, :], op=nl.add, data=e_f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=e_f3b, data1=e_vn[:, t, :, :], data2=e_cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=e_yx[:, t, :, :], data1=e_ya_sb[:, t, :, :], data2=e_f3b, op=nl.subtract)
                nisa.tensor_tensor(dst=e_yt[:, t, :, :], data1=e_yx[:, t, :, :], data2=e_gate[:, t, :, :].broadcast(2, HD),
                                   op=nl.multiply)
            for k in nl.static_range(KD):
                nisa.dma_transpose(dst=e_dxT[:, k, :], src=e_dx2[nl.ds(base, TH), nl.ds(k * P, P)])
            for i in nl.static_range(KD):
                for t in nl.static_range(TT):
                    nisa.nc_matmul(dst=a2[:, nl.ds(0, CH)], stationary=e_dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=e_yt[:, t, nl.ds(0, HB), :], accumulate=(t > 0))
                    nisa.nc_matmul(dst=a3[:, nl.ds(0, CH)], stationary=e_dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=e_yt[:, t, nl.ds(HB, HB), :], accumulate=(t > 0))
                nisa.activation(dst=e_fl[:, 0, :], op=nl.copy, data=a2[:, nl.ds(0, CH)])
                nisa.activation(dst=e_fl[:, 1, :], op=nl.copy, data=a3[:, nl.ds(0, CH)])
                nisa.dma_compute(dst=e_dwo.ap(pattern=[[D, P], [1, CH]], offset=i * P * D),
                                 srcs=[e_dwo.ap(pattern=[[D, P], [1, CH]], offset=i * P * D), e_fl[:, 0, :]], reduce_op=nl.add)
                nisa.dma_compute(dst=e_dwo.ap(pattern=[[D, P], [1, CH]], offset=i * P * D + CH),
                                 srcs=[e_dwo.ap(pattern=[[D, P], [1, CH]], offset=i * P * D + CH), e_fl[:, 1, :]], reduce_op=nl.add)
            for t in nl.static_range(TT):
                for k in nl.static_range(KD):
                    nisa.nc_matmul(dst=a0[:, nl.ds(0, CH)], stationary=e_dxT[:, k, nl.ds(t * P, P)], moving=e_wo_sb[:, k, nl.ds(0, CH)],
                                   accumulate=(k > 0))
                    nisa.nc_matmul(dst=a1[:, nl.ds(0, CH)], stationary=e_dxT[:, k, nl.ds(t * P, P)], moving=e_wo_sb[:, k, nl.ds(CH, CH)],
                                   accumulate=(k > 0))
                nisa.activation(dst=e_dyt[:, t, nl.ds(0, HB), :], op=nl.copy, data=a0[:, nl.ds(0, CH)].reshape((P, HB, HD)))
                nisa.activation(dst=e_dyt[:, t, nl.ds(HB, HB), :], op=nl.copy, data=a1[:, nl.ds(0, CH)].reshape((P, HB, HD)))
            for h in nl.static_range(HTOT):
                hb = h % 2
                nisa.dma_transpose(dst=dhT[:, hb, :], src=dh_hbm[nl.ds(base, TH), nl.ds(h * P, P)])
                nisa.dma_copy(dst=wfc_sb[:, hb, :], src=wfc[nl.ds(h * P, P), :])
                nisa.nc_matmul(dst=a0, stationary=wfc_sb[:, hb, nl.ds(0 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a1, stationary=wfc_sb[:, hb, nl.ds(1 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a2, stationary=wfc_sb[:, hb, nl.ds(2 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a3, stationary=wfc_sb[:, hb, nl.ds(3 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a4, stationary=wfc_sb[:, hb, nl.ds(4 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a5, stationary=wfc_sb[:, hb, nl.ds(5 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
            for t in nl.static_range(TT):
                row = base + t * P
                g4 = e_gate[:, t, :, :]
                nisa.tensor_tensor(dst=e_f3a, data1=e_dyt[:, t, :, :], data2=e_yx[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=e_s1, op=nl.add, data=e_f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=e_s2, data=g4, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=e_s2, data1=e_s2, data2=g4, op=nl.multiply)
                nisa.tensor_tensor(dst=e_dgl_sb, data1=e_s1, data2=e_s2, op=nl.multiply)
                nisa.dma_copy(dst=e_dgl[nl.ds(row, P), :].reshape((P, NH, 1)), src=e_dgl_sb)
                nisa.tensor_tensor(dst=e_dyx, data1=e_dyt[:, t, :, :], data2=g4.broadcast(2, HD), op=nl.multiply)
                vn4 = e_vn[:, t, :, :]
                nisa.tensor_tensor(dst=e_f3a, data1=e_dyx, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=e_s1, op=nl.add, data=e_f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=e_s1, data=e_s1, op0=nl.multiply, operand0=-1.0)
                nisa.tensor_tensor(dst=e_f3b, data1=vn4, data2=e_s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=e_dya_sb, data1=e_dyx, data2=e_f3b, op=nl.add)
                nisa.dma_copy(dst=e_dya[nl.ds(row, P), :].reshape((P, NH, HD)), src=e_dya_sb)
                nisa.tensor_tensor(dst=e_f3b, data1=e_ya_sb[:, t, :, :], data2=e_s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=e_f3c, data1=e_dyx, data2=e_cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=e_f3b, data1=e_f3b, data2=e_f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=e_f3a, data1=e_f3b, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=e_s3, op=nl.add, data=e_f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=e_f3c, data1=vn4, data2=e_s3.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=e_f3b, data1=e_f3b, data2=e_f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=e_dvx_sb, data1=e_f3b, data2=e_inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=e_dvx[nl.ds(row, P), :].reshape((P, NH, HD)), src=e_dvx_sb)
            nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
            nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
            nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
            nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
            nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
            nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
            for t in nl.static_range(TT):
                for kd in nl.static_range(KD):
                    q = (t * KD + kd) % 4
                    nisa.nc_transpose(dst=tpf[:, q, :], data=accf[:, kd, nl.ds(t * P, P)])
                    nisa.activation(dst=dxn[:, t, nl.ds(kd * P, P)], op=nl.copy, data=tpf[:, q, :])
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=x_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=ssum[:, t, :], op=nl.add, data=gx, axis=1, keepdims=True)
                nisa.tensor_tensor(dst=rsq[:, t, :], data1=r2_sb[:, t, :], data2=r2_sb[:, t, :], op=nl.multiply)
                nisa.scalar_tensor_tensor(dst=cc[:, t, :], data=ssum[:, t, :], op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rsq[:, t, :])
                nisa.scalar_tensor_tensor(dst=tt, data=x_sb[:, t, :], op0=nl.multiply, operand0=cc[:, t, :],
                                          op1=nl.add, operand1=dxn[:, t, :])
                nisa.activation(dst=nb[:, t, :], op=nl.copy, data=tt, scale=r2_sb[:, t, :])
                nisa.tensor_tensor(dst=out_sb[:, t, :], data1=g_sb[:, t, :], data2=nb[:, t, :], op=nl.add)
                nisa.dma_copy(dst=dx2[nl.ds(row, P), :], src=out_sb[:, t, :])
        for w in nl.static_range(2):
            for c in nl.static_range(NC):
                for i in nl.static_range(NT):
                    b = i % 2
                    if w == 0:
                        nisa.dma_copy(dst=rb[:, b, :], src=r[nl.ds(i * P, P), nl.ds(c * HC, HC)])
                        nisa.dma_copy(dst=gb[:, b, :], src=g[nl.ds(i * P, P), :])
                        nisa.activation(dst=sbuf_s[:, b, :], op=nl.square, data=rb[:, b, :])
                    else:
                        nisa.dma_copy(dst=sbuf_s[:, b, :], src=dh_hbm[nl.ds(i * P, P), nl.ds(c * HC, HC)])
                        nisa.dma_copy(dst=gb[:, b, :], src=xn_hbm[nl.ds(i * P, P), :])
                    nisa.nc_matmul(dst=a0, stationary=gb[:, b, nl.ds(0 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a1, stationary=gb[:, b, nl.ds(1 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a2, stationary=gb[:, b, nl.ds(2 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a3, stationary=gb[:, b, nl.ds(3 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a4, stationary=gb[:, b, nl.ds(4 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                    nisa.nc_matmul(dst=a5, stationary=gb[:, b, nl.ds(5 * P, P)], moving=sbuf_s[:, b, :], accumulate=(i > 0))
                nisa.activation(dst=ob[:, 0, :], op=nl.copy, data=a0)
                nisa.activation(dst=ob[:, 1, :], op=nl.copy, data=a1)
                nisa.activation(dst=ob[:, 2, :], op=nl.copy, data=a2)
                nisa.activation(dst=ob[:, 3, :], op=nl.copy, data=a3)
                nisa.activation(dst=ob[:, 4, :], op=nl.copy, data=a4)
                nisa.activation(dst=ob[:, 5, :], op=nl.copy, data=a5)
                for kd in nl.static_range(KD):
                    if w == 0:
                        nisa.dma_copy(dst=dwproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
                    else:
                        nisa.dma_copy(dst=dwfcT[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
        nisa.dma_copy(dst=e_dlam, src=e_dlam_sb)
        return dx2, dwproj, dwfcT, dh_hbm, xn_hbm, e_dmem, e_dya, e_dvx, e_dgl, e_dml, e_dwo, e_dlam


    _BB45_HAS_NKI = True
except Exception:
    _BB45_HAS_NKI = False
# END BB MLP BWD V4 AND B12

# BEGIN BB ATTN BWD V3
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_bwd3(q, k, v, o, do, scale):
        P = 128
        KC = 512
        N, C = q.shape
        NH = C // 128
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        dqT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dkT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dvT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        k_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        do_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        qT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        vT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        doT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        nlse = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        dd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)
        mask = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        p_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ds_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        dsT = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC), dtype=q.dtype, buffer=nl.sbuf)
        ex = nl.ndarray((P, 2, KC), dtype=nl.float32, buffer=nl.sbuf)
        rsum = nl.ndarray((P, TT, 2), dtype=nl.float32, buffer=nl.sbuf)
        tsum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        s_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dp_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=ones, value=1.0)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.affine_select(dst=mask, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                for t in nl.static_range(TT):
                    row = sq * T + t * P
                    nisa.dma_copy(dst=q_sb[:, t, :], src=q[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=k_sb[:, t, :], src=k[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=o_sb[:, t, :], src=o[nl.ds(row, P), hs])
                    nisa.dma_copy(dst=do_sb[:, t, :], src=do[nl.ds(row, P), hs])
                    nisa.tensor_tensor(dst=prod, data1=do_sb[:, t, :], data2=o_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=dd[:, t, :], op=nl.add, data=prod, axis=1, keepdims=True)
                nisa.dma_transpose(dst=qT, src=q[rows, hs])
                nisa.dma_transpose(dst=kT, src=k[rows, hs])
                nisa.dma_transpose(dst=vT, src=v[rows, hs])
                nisa.dma_transpose(dst=doT, src=do[rows, hs])
                for i in nl.static_range(TT):
                    ncs = i // TPC + 1
                    for c in nl.static_range(ncs):
                        u = (i + c) % 2
                        if u == 0:
                            nisa.nc_matmul(dst=s_ps, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                           accumulate=False)
                            nisa.activation(dst=ex[:, u, :], op=nl.exp, data=s_ps, scale=scale, bias=nb16)
                        else:
                            nisa.nc_matmul(dst=dp_ps, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                           accumulate=False)
                            nisa.activation(dst=ex[:, u, :], op=nl.exp, data=dp_ps, scale=scale, bias=nb16)
                        for jj in nl.static_range(TPC):
                            j = c * TPC + jj
                            if j == i:
                                nisa.tensor_tensor(dst=ex[:, u, nl.ds(jj * P, P)], data1=ex[:, u, nl.ds(jj * P, P)],
                                                   data2=mask, op=nl.multiply)
                            if j > i:
                                nisa.memset(dst=ex[:, u, nl.ds(jj * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                        nisa.tensor_reduce(dst=rsum[:, i, c:c + 1], op=nl.add, data=ex[:, u, :], axis=1, keepdims=True)
                    if ncs == 1:
                        nisa.activation(dst=tsum[:, i, :], op=nl.log, data=rsum[:, i, 0:1], scale=1.0)
                    else:
                        nisa.tensor_tensor(dst=tsum[:, i, :], data1=rsum[:, i, 0:1], data2=rsum[:, i, 1:2], op=nl.add)
                        nisa.activation(dst=tsum[:, i, :], op=nl.log, data=tsum[:, i, :], scale=1.0)
                    nisa.tensor_scalar(dst=nlse[:, i, :], data=tsum[:, i, :], op0=nl.add, operand0=16.0, op1=nl.multiply,
                                       operand1=-1.0)
                for i in nl.static_range(TT):
                    for c in nl.static_range(i // TPC + 1):
                        nisa.nc_matmul(dst=s_ps, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.nc_matmul(dst=dp_ps, stationary=doT[:, nl.ds(i * P, P)], moving=vT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.activation(dst=p_all[:, i, nl.ds(c * KC, KC)], op=nl.exp, data=s_ps, scale=scale,
                                        bias=nlse[:, i, :])
                        for jj in nl.static_range(TPC):
                            j = c * TPC + jj
                            if j == i:
                                nisa.tensor_tensor(dst=p_all[:, i, nl.ds(j * P, P)], data1=p_all[:, i, nl.ds(j * P, P)],
                                                   data2=mask, op=nl.multiply)
                            if j > i:
                                nisa.memset(dst=p_all[:, i, nl.ds(j * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                        nisa.scalar_tensor_tensor(dst=ds_all[:, i, nl.ds(c * KC, KC)], data=dp_ps, op0=nl.subtract,
                                                  operand0=dd[:, i, :], op1=nl.multiply, operand1=p_all[:, i, nl.ds(c * KC, KC)])
                for c in nl.static_range(NCH):
                    i0 = c * TPC
                    for i in nl.static_range(i0, TT):
                        if c == 0:
                            nisa.nc_matmul(dst=dv0, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk0, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                        else:
                            nisa.nc_matmul(dst=dv1, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk1, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                    if c == 0:
                        nisa.activation(dst=ob, op=nl.copy, data=dv0)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                        nisa.activation(dst=ob, op=nl.copy, data=dk0, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=dv1)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                        nisa.activation(dst=ob, op=nl.copy, data=dk1, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                for j in nl.static_range(TT):
                    for i in nl.static_range((j // TPC) * TPC, j):
                        nisa.memset(dst=dsT[:, j, nl.ds(i * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                    for i in nl.static_range(j, TT):
                        nisa.dma_transpose(dst=dsT[:, j, nl.ds(i * P, P)], src=ds_all[:, i, nl.ds(j * P, P)])
                for c in nl.static_range(NCH):
                    jmax = (c + 1) * TPC
                    for j in nl.static_range(jmax):
                        if c == 0:
                            nisa.nc_matmul(dst=dq0, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                           accumulate=(j > 0))
                        else:
                            nisa.nc_matmul(dst=dq1, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                           accumulate=(j > 0))
                    if c == 0:
                        nisa.activation(dst=ob, op=nl.copy, data=dq0, scale=scale)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=dq1, scale=scale)
                    nisa.dma_copy(dst=dqT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
        return dqT, dkT, dvT

    _BBA3_HAS_NKI = True
except Exception:
    _BBA3_HAS_NKI = False
# END BB ATTN BWD V3


# BEGIN BB QKV BWD V4
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_qkv_bwd4(dqn, dkn, dva, dvx, dgl, dml, dx1, q, k, rq, rk, vr, ve, cf, sf, xm, r1, x, x0, wf, coefs):
        P = 128
        N, C = dx1.shape
        NH = rq.shape[1]
        HD = C // NH
        HH = HD // 2
        F = wf.shape[0]
        T = cf.shape[0]
        TH = min(512, T)
        NSQ = N // T
        NHALF = T // TH
        TT = TH // P
        NT = N // P
        KC = C // P
        NF = (F + P - 1) // P
        FL = F - (NF - 1) * P
        FC = 512
        NFC = (F + FC - 1) // FC
        dx = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dx0 = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dve = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dwfT = nl.ndarray((C, F), dtype=nl.float32, buffer=nl.shared_hbm)
        sums = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.shared_hbm)
        df_hbm = nl.ndarray((N, F), dtype=dx1.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        co = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
        acc4 = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        qs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        dqs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        f3 = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        c3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        dqk = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        cfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        t2 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        va = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vx = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vrs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        ves = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dvm = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        dve_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        df_sb = nl.ndarray((P, F), dtype=dx1.dtype, buffer=nl.sbuf)
        dfT = nl.ndarray((P, 2, TH), dtype=dx1.dtype, buffer=nl.sbuf)
        wf_sb = nl.ndarray((P, 2, C), dtype=wf.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KC, TH), dtype=nl.float32, buffer=nl.sbuf)
        xm_sb = nl.ndarray((P, TT, C), dtype=xm.dtype, buffer=nl.sbuf)
        r1_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dx1_sb = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        x0s = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxm = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o1 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o2 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xb = nl.ndarray((P, 2, C), dtype=dx1.dtype, buffer=nl.sbuf)
        fb = nl.ndarray((P, 2, FC), dtype=dx1.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC, FC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        nisa.dma_copy(dst=co, src=coefs.ap(pattern=[[0, P], [1, 4]], offset=0))
        nisa.memset(dst=acc4, value=0.0)
        for sq in nl.sequential_range(NSQ):
            for half in nl.static_range(NHALF):
                base = sq * T + half * TH
                for t in nl.static_range(TT):
                    row = base + t * P
                    pos = half * TH + t * P
                    nisa.dma_copy(dst=qs[:, nl.ds(0, NH), :], src=q[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_copy(dst=qs[:, nl.ds(NH, NH), :], src=k[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(0, C)], src=dqn[:, nl.ds(row, P)])
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(C, C)], src=dkn[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=rs[:, nl.ds(0, NH), :], src=rq[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=rs[:, nl.ds(NH, NH), :], src=rk[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=cfs, src=cf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.dma_copy(dst=sfs, src=sf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.tensor_tensor(dst=f3, data1=dqs, data2=qs, op=nl.multiply)
                    nisa.tensor_reduce(dst=s3, op=nl.add, data=f3, axis=2, keepdims=True)
                    nisa.tensor_tensor(dst=c3, data1=rs, data2=rs, op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=c3, data=s3, op0=nl.multiply, operand0=-1.0 / HD, op1=nl.multiply, operand1=c3)
                    nisa.tensor_tensor(dst=f3, data1=qs, data2=c3.broadcast(2, HD), op=nl.multiply)
                    nisa.tensor_tensor(dst=f3, data1=f3, data2=dqs, op=nl.add)
                    nisa.tensor_tensor(dst=dqk, data1=f3, data2=rs.broadcast(2, HD), op=nl.multiply)
                    nisa.tensor_tensor(dst=t1.reshape((P, 2 * NH, HD)), data1=dqk, data2=cfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=t2.reshape((P, 2 * NH, HD)), data1=dqk, data2=sfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 0, :],
                                         data1=t1[:, :, 0, :], data2=t2[:, :, 1, :], op=nl.add)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 1, :],
                                         data1=t1[:, :, 1, :], data2=t2[:, :, 0, :], op=nl.add)
                    nisa.dma_transpose(dst=va, src=dva[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=vx, src=dvx[nl.ds(row, P), :])
                    nisa.dma_copy(dst=vrs, src=vr[nl.ds(row, P), :])
                    nisa.dma_copy(dst=ves, src=ve[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=dvm, data1=va, data2=vx, op=nl.add)
                    nisa.activation(dst=df_sb[:, nl.ds(2 * C, C)], op=nl.copy, data=dvm, scale=co[:, 0:1])
                    nisa.activation(dst=dve_sb, op=nl.copy, data=dvm, scale=co[:, 1:2])
                    nisa.dma_copy(dst=dve[nl.ds(row, P), :], src=dve_sb)
                    nisa.tensor_tensor(dst=prod, data1=vrs, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=acc4[:, 0:1], data1=acc4[:, 0:1], data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=ves, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=acc4[:, 1:2], data1=acc4[:, 1:2], data2=part, op=nl.add)
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C, NH)], src=dgl[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C + NH, 1)], src=dml[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_hbm[nl.ds(row, P), :], src=df_sb)
                    nisa.dma_copy(dst=xm_sb[:, t, :], src=xm[nl.ds(row, P), :])
                    nisa.dma_copy(dst=r1_sb[:, t, :], src=r1[nl.ds(row, P), :])
                    nisa.dma_copy(dst=dx1_sb[:, t, :], src=dx1[nl.ds(row, P), :])
                    nisa.activation(dst=xn_sb, op=nl.copy, data=xm_sb[:, t, :], scale=r1_sb[:, t, :])
                    nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb)
                for f in nl.static_range(NF):
                    b = f % 2
                    rows_f = P if f < NF - 1 else FL
                    nisa.dma_transpose(dst=dfT[nl.ds(0, rows_f), b, :], src=df_hbm[nl.ds(base, TH), nl.ds(f * P, rows_f)])
                    nisa.dma_copy(dst=wf_sb[nl.ds(0, rows_f), b, :], src=wf[nl.ds(f * P, rows_f), :])
                    nisa.nc_matmul(dst=a0, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(0 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a1, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(1 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a2, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(2 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a3, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(3 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a4, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(4 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a5, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(5 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
                nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
                nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
                nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
                nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
                nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
                for t in nl.static_range(TT):
                    for kc in nl.static_range(KC):
                        qq = (t * KC + kc) % 4
                        nisa.nc_transpose(dst=tpf[:, qq, :], data=accf[:, kc, nl.ds(t * P, P)])
                        nisa.activation(dst=dxn[:, t, nl.ds(kc * P, P)], op=nl.copy, data=tpf[:, qq, :])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=xm_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=ssum, op=nl.add, data=gx, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rsq, data1=r1_sb[:, t, :], data2=r1_sb[:, t, :], op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=cc, data=ssum, op0=nl.multiply, operand0=-1.0 / C, op1=nl.multiply, operand1=rsq)
                    nisa.scalar_tensor_tensor(dst=tt, data=xm_sb[:, t, :], op0=nl.multiply, operand0=cc,
                                                op1=nl.add, operand1=dxn[:, t, :])
                    nisa.activation(dst=nb, op=nl.copy, data=tt, scale=r1_sb[:, t, :])
                    nisa.tensor_tensor(dst=dxm, data1=dx1_sb[:, t, :], data2=nb, op=nl.add)
                    nisa.activation(dst=o1, op=nl.copy, data=dxm, scale=co[:, 2:3])
                    nisa.dma_copy(dst=dx[nl.ds(row, P), :], src=o1)
                    nisa.activation(dst=o2, op=nl.copy, data=dxm, scale=co[:, 3:4])
                    nisa.dma_copy(dst=dx0[nl.ds(row, P), :], src=o2)
                    nisa.dma_copy(dst=xs, src=x[nl.ds(row, P), :])
                    nisa.dma_copy(dst=x0s, src=x0[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=prod, data1=xs, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=acc4[:, 2:3], data1=acc4[:, 2:3], data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=x0s, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=acc4[:, 3:4], data1=acc4[:, 3:4], data2=part, op=nl.add)
        for fc in nl.static_range(NFC):
            wd = FC if fc < NFC - 1 else F - (NFC - 1) * FC
            for i in nl.static_range(NT):
                b = i % 2
                nisa.dma_copy(dst=fb[:, b, nl.ds(0, wd)], src=df_hbm[nl.ds(i * P, P), nl.ds(fc * FC, wd)])
                nisa.dma_copy(dst=xb[:, b, :], src=xn_hbm[nl.ds(i * P, P), :])
                nisa.nc_matmul(dst=a0[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(0 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a1[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(1 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a2[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(2 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a3[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(3 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a4[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(4 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a5[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(5 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
            nisa.activation(dst=ob[:, 0, nl.ds(0, wd)], op=nl.copy, data=a0[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 1, nl.ds(0, wd)], op=nl.copy, data=a1[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 2, nl.ds(0, wd)], op=nl.copy, data=a2[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 3, nl.ds(0, wd)], op=nl.copy, data=a3[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 4, nl.ds(0, wd)], op=nl.copy, data=a4[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 5, nl.ds(0, wd)], op=nl.copy, data=a5[:, nl.ds(0, wd)])
            for kc in nl.static_range(KC):
                nisa.dma_copy(dst=dwfT[nl.ds(kc * P, P), nl.ds(fc * FC, wd)], src=ob[:, kc, nl.ds(0, wd)])
        nisa.dma_copy(dst=sums, src=acc4)
        return dx, dx0, dve, dwfT, sums, df_hbm, xn_hbm

    _BBQ4_HAS_NKI = True
except Exception:
    _BBQ4_HAS_NKI = False
# END BB QKV BWD V4


# BEGIN K46 NKI BLOCK BWD
NKI_BLOCK_BWD = False
DIAG_BBW = False
_K46_ORIG = {}
_K46_CALL = {}
_K46_SAVED = ("x", "x0", "ve", "memory", "cf", "sf", "xm", "r1", "q", "k", "rq", "rk", "vr", "qn", "kn", "vm", "ya",
              "gl", "ml", "x2", "r2", "r", "wf", "wo", "wfc", "wproj", "lam", "coefs")


def _k46_norm(x, eps):
    """_K9NormF32's forward ops: (x.float() * rsqrt(mean(x.float()^2) + eps)).to(x.dtype), and the FP32 stat."""
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * r).to(x.dtype), r


def _k46_norm_bwd(x, r, g):
    """_K9NormF32's backward ops."""
    xf, gf = x.float(), g.float()
    s = (gf * xf).sum(-1, keepdim=True)
    e = (s * -0.5 * r.pow(3)).expand(xf.shape) / xf.shape[-1]
    return (gf * r + e * (xf.pow(1.0) * 2.0)).to(x.dtype)


def _k46_b1_t(g, x2, r2, r, wfc, wproj):
    """Stage B1 (_bb_mlp_bwd4's contract): (dx2 [N, C], dWproj [C, Hd] FP32, dWfc^T [C, Hd] FP32, dh, xn2)."""
    dwproj = g.t().matmul(r.square()).float()
    dh = g.matmul(wproj) * (2 * r)
    xn = (x2.float() * r2).to(x2.dtype)
    dwfcT = xn.t().matmul(dh).float()
    dx2 = g + _k46_norm_bwd(x2, r2, dh.matmul(wfc))
    return dx2, dwproj, dwfcT, dh, xn


def _k46_b2_t(dx2, memory, ya, vm, gl, ml, wo, lam):
    """Stage B2 (_bb_attn_out_bwd3's contract): (dmem, dya, dvx [N, C], dgl [N, NH], dml [N, 1], dWo [C, C] FP32,
    dlam partials FP32; the caller adds them)."""
    N, C = dx2.shape
    NH = gl.shape[1]
    D = C // NH
    lamb = lam.reshape(1).to(dx2.dtype)
    mg = 2.0 * torch.sigmoid(ml)
    dmem = lamb * mg * dx2
    dlam = (mg.float() * memory.float() * dx2.float()).sum().reshape(1, 1)
    dmg = (lamb * memory * dx2).sum(-1, keepdim=True)
    sig = mg / 2
    dml = dmg * 2.0 * sig * (1 - sig)
    v3, y3 = vm.view(N, NH, D), ya.view(N, NH, D)
    vnorm = torch.sqrt((v3 * v3).sum(-1, keepdim=True)).clamp_min(1e-12)
    vn = v3 / vnorm
    c = (y3 * vn).sum(-1, keepdim=True)
    yx = y3 - c * vn
    gate = 2.0 * torch.sigmoid(gl)
    yt = (yx * gate.unsqueeze(-1)).reshape(N, C)
    dwo = dx2.t().matmul(yt).float()
    dyg = dx2.matmul(wo).view(N, NH, D)
    gs = gate / 2
    dgl = (dyg * yx).sum(-1) * 2.0 * gs * (1 - gs)
    dyx = dyg * gate.unsqueeze(-1)
    dc = -(dyx * vn).sum(-1, keepdim=True)
    dya = (dyx + dc * vn).reshape(N, C)
    dvn = -c * dyx + dc * y3
    dvx = ((dvn - (dvn * vn).sum(-1, keepdim=True) * vn) / vnorm).reshape(N, C)
    return dmem, dya, dvx, dgl, dml, dwo, dlam


def _k46_b3a_t(q, k, v, o, do, scale, T=1024):
    """Stage B3a (_bb_attn_bwd3's contract): causal attention backward per T-token sequence (the NKI program's
    T = 1,024) and 128-wide head, token-major [N, C] in, feature-major dq^T, dk^T, dv^T [C, N] out (FP32 math, bf16
    out)."""
    N, C = q.shape
    T, D = min(T, N), 128
    b, NH = N // T, C // D
    heads = lambda z: z.reshape(b, T, NH, D).transpose(1, 2).float()
    qh, kh, vh, oh, doh = map(heads, (q, k, v, o, do))
    s = (qh @ kh.transpose(-1, -2)) * scale
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
    dv = p.transpose(-1, -2) @ doh
    ds = p * (doh @ vh.transpose(-1, -2) - (doh * oh).sum(-1, keepdim=True))
    dq, dk = scale * (ds @ kh), scale * (ds.transpose(-1, -2) @ qh)
    back = lambda z: z.transpose(1, 2).reshape(N, C).t().contiguous().to(q.dtype)
    return back(dq), back(dk), back(dv)


def _k46_b3b_t(dqT, dkT, dvT, dvx, dgl, dml, dx1, q, k, rq, rk, vr, ve, cf, sf, xm, r1, x, x0, wf, coefs):
    """Stage B3b (_bb_qkv_bwd4's contract): (dx, dx0, dve [N, C], dWf^T [C, F] FP32, sums [*, 4] FP32 partials of
    (dmix0, dmix1, dresid, dskip), df [N, F], xn [N, C])."""
    N, C = dx1.shape
    NH = dgl.shape[1]
    D = C // NH
    T = cf.shape[0]
    dt = dx1.dtype
    mix0, mix1, resid, skip = (coefs[0, i].to(dt) for i in range(4))
    dvm = dvT.t() + dvx
    dq_ = _k46_norm_bwd(q.view(N, NH, D), rq.view(N, NH, 1), dqT.t().reshape(N, NH, D)).reshape(N, C)
    dk_ = _k46_norm_bwd(k.view(N, NH, D), rk.view(N, NH, 1), dkT.t().reshape(N, NH, D)).reshape(N, C)
    dvr, dve = mix0 * dvm, mix1 * dvm
    d = torch.cat((dq_, dk_), -1).view(N // T, T, 2 * C)
    dqk = (d * cf + swap_halves(d * sf, D)).view(N, 2 * C)
    df = torch.cat((dqk, dvr, dgl, dml), -1)
    xn = (xm.float() * r1).to(dt)
    dwfT = xn.t().matmul(df).float()
    dxm = dx1 + _k46_norm_bwd(xm, r1, df.matmul(wf))
    sums = torch.stack(((vr.float() * dvm.float()).sum(), (ve.float() * dvm.float()).sum(),
                        (x.float() * dxm.float()).sum(), (x0.float() * dxm.float()).sum())).reshape(1, 4)
    return resid * dxm, skip * dxm, dve, dwfT, sums, df, xn


_K46_TORCH = dict(b1=_k46_b1_t, b2=_k46_b2_t, b3a=_k46_b3a_t, b3b=_k46_b3b_t)


def _k46_forward(x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w, wfc_w, wproj_w,
                 NH, eps, scale):
    """Block.forward at F170's layout (memgate_early; CausalSelfAttention.forward's FUSED_QKV flip branch;
    _k8_attend_xsa_lite's bhtd epilogue; _k9_mlp_forward), same ops in the same order. Returns (out, saved)."""
    dt = x.dtype
    b, t, C = x.shape
    D = C // NH
    N = b * t
    xm = resid_w.to(dt) * x + skip_w.to(dt) * x0
    xn, r1 = _k46_norm(xm, eps)
    wf = torch.cat([w.to(dtype=dt) for w in (wq, wk, wv, wg, wm)], dim=0)
    fused = F.linear(xn, wf)
    parts = fused.split([C, C, C, NH, 1], dim=-1)
    qk = fused[..., :2 * C]
    qk = rotary_flat(qk, swap_halves(qk, D), cf, sf)
    q = qk[..., :C].reshape(b, t, NH, D)
    k = qk[..., C:].reshape(b, t, NH, D)
    vr = parts[2].reshape(b, t, NH, D)
    gl, ml = parts[3], parts[4]
    mix = mix_w.to(dt)
    vm = mix[0] * vr + mix[1] * ve.view(b, t, NH, D)
    qn, rq = _k46_norm(q, eps)
    kn, rk = _k46_norm(k, eps)
    ya = F.scaled_dot_product_attention(qn.transpose(1, 2), kn.transpose(1, 2), vm.transpose(1, 2), is_causal=True,
                                        scale=scale)
    vn = _k8_normalize(vm.transpose(1, 2))
    y = ya - (ya * vn).sum(dim=-1, keepdim=True) * vn
    y = y * (2.0 * torch.sigmoid(gl)).transpose(1, 2).unsqueeze(-1)
    wo = wo_w.to(dtype=dt)
    x1 = xm + F.linear(y.transpose(1, 2).contiguous().view(b, t, C), wo)
    x2 = x1 + lam_w.to(dt) * (2.0 * torch.sigmoid(ml)) * memory
    xn2, r2 = _k46_norm(x2, eps)
    wfc, wproj = wfc_w.to(dtype=dt), wproj_w.to(dtype=dt)
    r = F.relu(F.linear(xn2, wfc))
    out = x2 + F.linear(r.square(), wproj)
    tm = lambda z: z.reshape(N, -1).contiguous()
    saved = dict(x=tm(x), x0=tm(x0), ve=tm(ve), memory=tm(memory), cf=cf.reshape(t, 2 * C).contiguous(),
                 sf=sf.reshape(t, 2 * C).contiguous(), xm=tm(xm), r1=tm(r1), q=tm(q), k=tm(k), rq=tm(rq), rk=tm(rk),
                 vr=tm(vr), qn=tm(qn), kn=tm(kn), vm=tm(vm), ya=tm(ya.transpose(1, 2)), gl=tm(gl), ml=tm(ml),
                 x2=tm(x2), r2=tm(r2), r=tm(r), wf=wf, wo=wo, wfc=wfc, wproj=wproj,
                 lam=lam_w.to(dt).float().reshape(1, 1),
                 coefs=torch.cat((mix_w.reshape(2), resid_w.reshape(1), skip_w.reshape(1))).to(dt).float().reshape(1, 4))
    return out, saved


def _k46_backward(sv, g, calls, NH, scale):
    """The four stages in order; returns the gradients keyed by block input and parameter name."""
    C = g.shape[-1]
    dx2, dwproj, dwfcT, _, _ = calls["b1"](g, sv["x2"], sv["r2"], sv["r"], sv["wfc"], sv["wproj"])
    dmem, dya, dvx, dgl, dml, dwo, dlam = calls["b2"](dx2, sv["memory"], sv["ya"], sv["vm"], sv["gl"], sv["ml"],
                                                      sv["wo"], sv["lam"])
    dqT, dkT, dvT = calls["b3a"](sv["qn"], sv["kn"], sv["vm"], sv["ya"], dya, scale)
    dx, dx0, dve, dwfT, sums, _, _ = calls["b3b"](dqT, dkT, dvT, dvx, dgl, dml, dx2, sv["q"], sv["k"], sv["rq"],
                                                  sv["rk"], sv["vr"], sv["ve"], sv["cf"], sv["sf"], sv["xm"], sv["r1"],
                                                  sv["x"], sv["x0"], sv["wf"], sv["coefs"])
    sm = sums.sum(0)
    dwf = dwfT.t().contiguous()
    return dict(x=dx, x0=dx0, ve=dve, memory=dmem, resid=sm[2:3], skip=sm[3:4], wq=dwf[:C], wk=dwf[C:2 * C],
                wv=dwf[2 * C:3 * C], wg=dwf[3 * C:3 * C + NH], wm=dwf[3 * C + NH:], mix=sm[0:2], wo=dwo,
                lam=dlam.sum().reshape(1), wfc=dwfcT.t().contiguous(), wproj=dwproj)


def _k46_nki_ok(g, sv):
    N, C = g.shape
    return ("b1" in _K46_CALL and g.device.type == "neuron" and g.dtype == torch.bfloat16 and C == 768
            and sv["cf"].shape[0] == 1024 and N % 1024 == 0 and sv["r"].shape[1] % 512 == 0
            and sv["gl"].shape[1] == C // 128)


class _K46BlockFn(torch.autograd.Function):
    """--nki-block-bwd: one block, forward = _k46_forward, backward = _k46_backward (NKI stages on the device)."""

    @staticmethod
    def forward(ctx, x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w, wfc_w, wproj_w,
                NH, eps, scale, doc=None):
        out, sv = _k46_forward(x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w,
                               wfc_w, wproj_w, NH, eps, scale, **({} if doc is None else {"doc": doc}))
        ctx.k145 = "db" in sv
        ctx.save_for_backward(*(sv[n] for n in _K46_SAVED), *((sv['db'],) if ctx.k145 else ()))
        ctx.NH, ctx.scale, ctx.shape = NH, scale, x.shape
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        sv = dict(zip(_K46_SAVED, ctx.saved_tensors))
        g = grad.reshape(-1, grad.shape[-1]).contiguous()
        if _k46_nki_ok(g, sv):
            calls = {key: _K46_CALL[key][_K46_CALL["grid"]] for key in ("b1", "b2", "b3a", "b3b")}
        else:
            calls = dict(_K46_TORCH, b3a=lambda *a: _k46_b3a_t(*a, T=sv["cf"].shape[0]))
        if NKI_B3A_G and not ctx.k145:
            calls["b3a"] = _k149_b3a_call(sv["cf"].shape[0], "b3a" in _K149_CALL and _k46_nki_ok(g, sv))
        if ctx.k145:
            sv["db"] = ctx.saved_tensors[-1]
            calls["b3a"] = _k145_b3a_call(sv["db"], sv["cf"].shape[0], "b3a" in _K145_CALL and _k46_nki_ok(g, sv))
        G = _k46_backward(sv, g, calls, ctx.NH, ctx.scale)
        shp = ctx.shape
        return (G["x"].view(shp), G["x0"].view(shp), None, None, G["ve"].view(shp), G["memory"].view(shp),
                G["resid"], G["skip"], G["wq"], G["wk"], G["wv"], G["wg"], G["wm"], G["mix"], G["wo"], G["lam"],
                G["wfc"], G["wproj"], None, None, None) + ((None,) if ctx.k145 else ())


def _k46_usable(blk, x, cos, ve, memory) -> bool:
    a = blk.attn
    return (NKI_BLOCK_BWD and blk.training and torch.is_grad_enabled() and x.dtype == torch.bfloat16
            and blk.norm_eps is not None and blk.bf16_residual and blk.memgate_early and not blk.parallel_block and FUSED_QKV and not FUSED_PAD
            and a.rotary and a.rotary_impl == "flip" and cos is not None and a.qk_norm == "rms" and a.q_per_kv == 1
            and not a.local_window and a.value_mix is not None and ve is not None and a.attn_gate is not None
            and a.exclusive_attention and a.attn_epilogue == "bhtd" and a.attn_scale is not None and XSA_LITE
            and NORM_MODE == "fp32" and blk.mlp.ffn_type == "relu2" and memory is not None and not NKI_MLP)


def _k46_apply(blk, x, x0, cos, sin, ve, memory, doc=None):
    a = blk.attn
    return _K46BlockFn.apply(x, x0, cos, sin, ve, memory, blk.resid_lambda, blk.x0_lambda, a.c_q.weight,
                             a.c_k.weight, a.c_v.weight, a.attn_gate.weight, blk.memory_gate.weight, a.value_mix,
                             a.c_proj.weight, blk.memory_lambda, blk.mlp.c_fc.weight, blk.mlp.c_proj.weight,
                             a.n_head, float(blk.norm_eps), float(a.attn_scale), *(() if doc is None else (doc,)))


def _k46_block_forward(self, x, x0, cos, sin, value_embedding=None, memory=None, doc=None):
    if doc is not None:
        if _k46_usable(self, x, cos, value_embedding, memory) and NKI_ATTN_FWD:
            return _k46_apply(self, x, x0, cos, sin, value_embedding, memory, doc)
        return _K46_ORIG["forward"](self, x, x0, cos, sin, value_embedding, memory, doc=doc)
    if _k46_usable(self, x, cos, value_embedding, memory):
        return _k46_apply(self, x, x0, cos, sin, value_embedding, memory)
    return _K46_ORIG["forward"](self, x, x0, cos, sin, value_embedding, memory)


def k46_diag_bbw(device, rank, config):
    """--diag-bbw (never trains): one block at one micro-batch's shape (12 x 1,024 tokens, F170's layout, random
    weights) on every rank's core, compiled as training compiles a chunk: the model's Block.forward (the compiler's
    backward) against _K46BlockFn (the NKI stage chain). Prints BBWDIAG lines on rank 0: the output difference, every
    gradient's rel_l2 between the two, and the median forward and forward+backward times."""
    if getattr(device, "type", None) != "neuron" or "b1" not in _K46_CALL:
        if rank == 0:
            print("BBWDIAG skipped: needs a neuron device and nki", flush=True)
        return None
    import torch_neuronx
    bf = torch.bfloat16
    gen = torch.Generator().manual_seed(4646 + rank)
    blk = Block(config, layer_idx=1)
    s = math.sqrt(3.0) * config.n_embd ** -0.5
    with torch.no_grad():
        for p in blk.parameters():
            p.copy_((torch.rand(p.shape, generator=gen) * 2 - 1) * s)
        blk.resid_lambda.fill_(0.9)
        blk.x0_lambda.fill_(0.2)
        blk.attn.value_mix.copy_(torch.tensor([0.8, 0.3]))
        blk.memory_lambda.fill_(0.3)
        blk.mlp.c_fc.weight.mul_(0.4)
    blk = blk.to(device).train()
    b, t, C, NH = 12, 1024, config.n_embd, config.n_head
    D = C // NH
    n_rot = max(1, round(getattr(config, "rope_frac", 1.0) * (D // 2)))
    base = getattr(config, "rope_base", 100000)
    inv = torch.cat(((1.0 / base) ** torch.linspace(0, 1, n_rot), torch.zeros(D // 2 - n_rot)))
    ang = torch.outer(torch.arange(t, dtype=torch.float32), inv)
    cos, sin = ang.cos().to(bf), ang.sin().to(bf)
    cf = torch.cat((cos, cos), -1).repeat(1, 2 * NH)[None].to(device)
    sf = torch.cat((sin, -sin), -1).repeat(1, 2 * NH)[None].to(device)
    rnd_cpu = lambda sc=1.0: (torch.randn(b, t, C, generator=gen) * sc).to(bf)
    rnd = lambda sc=1.0: rnd_cpu(sc).to(device)
    x, x0, mem = rnd(), rnd(), rnd()
    ve = _k46_norm(rnd_cpu(), config.norm_eps)[0].to(device)
    g = rnd(0.01)
    ins = [x, x0, ve, mem]
    for z in ins:
        z.requires_grad_(True)
    fns = dict(compiler=torch.compile(lambda *a: _K46_ORIG["forward"](blk, a[0], a[1], cf, sf, a[2], a[3]),
                                      backend="neuron", dynamic=False),
               nki=torch.compile(lambda *a: _k46_apply(blk, a[0], a[1], cf, sf, a[2], a[3]),
                                 backend="neuron", dynamic=False))
    names = ["x", "x0", "ve", "memory"] + [n for n, _ in blk.named_parameters()]

    def step(f, bwd=True):
        for z in ins + list(blk.parameters()):
            z.grad = None
        out = f(*ins)
        if bwd:
            out.backward(g)
        return out

    res = {}
    for key, f in fns.items():
        try:
            out = step(f); torch_neuronx.synchronize(device)
            grads = [(z.grad if z.grad is not None else torch.zeros_like(z)).detach().float().cpu()
                     for z in ins + list(blk.parameters())]
            times = {}
            for mode in ("fwd", "fwdbwd"):
                ts = []
                for _ in range(10):
                    torch_neuronx.synchronize(device)
                    t0 = time.perf_counter()
                    step(f, mode == "fwdbwd")
                    torch_neuronx.synchronize(device)
                    ts.append(time.perf_counter() - t0)
                times[mode] = sorted(ts)[5]
            res[key] = (out.detach().float().cpu(), grads, times)
        except Exception as e:
            res[key] = None
            if rank == 0:
                print(f"BBWDIAG {key} failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
    if rank == 0:
        for key, v in res.items():
            if v is not None:
                print(f"BBWDIAG time {key}: fwd {1000 * v[2]['fwd']:.2f} ms, fwd+bwd {1000 * v[2]['fwdbwd']:.2f} ms, "
                      f"bwd {1000 * (v[2]['fwdbwd'] - v[2]['fwd']):.2f} ms", flush=True)
        if res.get("compiler") is not None and res.get("nki") is not None:
            (oc, gc, _), (on, gn, _) = res["compiler"], res["nki"]
            print(f"BBWDIAG out equal {bool(torch.equal(oc, on))} maxabs {float((oc - on).abs().max()):.3e}", flush=True)
            rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))
            print("BBWDIAG grad rel_l2 nki vs compiler: " + " ".join(f"{n} {rel(a, c):.2e}" for n, a, c in zip(names, gn, gc)),
                  flush=True)
    return res


def k46_install(nki_block_bwd: bool, diag_bbw: bool = False) -> None:
    global NKI_BLOCK_BWD, DIAG_BBW
    NKI_BLOCK_BWD, DIAG_BBW = bool(nki_block_bwd), bool(diag_bbw)
    if not (NKI_BLOCK_BWD or DIAG_BBW):
        return
    if Block.forward is not _k46_block_forward:
        _K46_ORIG["forward"] = Block.forward
        Block.forward = _k46_block_forward
    if _BB45_HAS_NKI and _BBG_HAS_NKI and _BBA3_HAS_NKI and _BBQ4_HAS_NKI and "b1" not in _K46_CALL:
        try:
            from torch_neuronx.nki_hop import wrap_nki
            from torch_neuronx.utils import get_logical_neuron_cores
        except ImportError:
            return
        _K46_CALL["grid"] = (int(get_logical_neuron_cores()),)
        for key, ker in (("b1", _bb_mlp_bwd4), ("b2", _bb_attn_out_bwd3), ("b3a", _bb_attn_bwd3), ("b3b", _bb_qkv_bwd4)):
            _K46_CALL[key] = wrap_nki(ker)
# END K46 NKI BLOCK BWD


# BEGIN K51 NKI BLOCK BWD2
NKI_BLOCK_BWD2 = False
DIAG_BBW2 = False
_K51_ORIG = {}


def _k51_backward(sv, g, calls, NH, scale):
    """_k46_backward with the four scalar sums formed in the graph (see the block comment)."""
    C = g.shape[-1]
    dx2, dwproj, dwfcT, _, _ = calls["b1"](g, sv["x2"], sv["r2"], sv["r"], sv["wfc"], sv["wproj"])
    dmem, dya, dvx, dgl, dml, dwo, dlam = calls["b2"](dx2, sv["memory"], sv["ya"], sv["vm"], sv["gl"], sv["ml"],
                                                      sv["wo"], sv["lam"])
    dqT, dkT, dvT = calls["b3a"](sv["qn"], sv["kn"], sv["vm"], sv["ya"], dya, scale)
    co = sv["coefs"]
    co1 = torch.cat((co[:, :2], torch.ones_like(co[:, 2:])), dim=1)
    dxm, _, dve, dwfT, _, _, _ = calls["b3b"](dqT, dkT, dvT, dvx, dgl, dml, dx2, sv["q"], sv["k"], sv["rq"], sv["rk"],
                                              sv["vr"], sv["ve"], sv["cf"], sv["sf"], sv["xm"], sv["r1"], sv["x"],
                                              sv["x0"], sv["wf"], co1)
    dt = dxm.dtype
    dxmf = dxm.float()
    dvm = dvT.t().float() + dvx.float()
    dwf = dwfT.t().contiguous()
    return dict(x=co[0, 2].to(dt) * dxm, x0=co[0, 3].to(dt) * dxm, ve=dve, memory=dmem,
                resid=(sv["x"].float() * dxmf).sum().reshape(1), skip=(sv["x0"].float() * dxmf).sum().reshape(1),
                wq=dwf[:C], wk=dwf[C:2 * C], wv=dwf[2 * C:3 * C], wg=dwf[3 * C:3 * C + NH], wm=dwf[3 * C + NH:],
                mix=torch.stack(((sv["vr"].float() * dvm).sum(), (sv["ve"].float() * dvm).sum())), wo=dwo,
                lam=dlam.sum().reshape(1), wfc=dwfcT.t().contiguous(), wproj=dwproj)


def k51_diag_bbw2(device, rank, config):
    """--diag-bbw2: K46's --diag-bbw with this backward, then the scalar gradients' values from both paths."""
    res = k46_diag_bbw(device, rank, config)
    if rank == 0 and res and res.get("compiler") is not None and res.get("nki") is not None:
        names = ["x", "x0", "ve", "memory"] + [n for n, _ in Block(config, layer_idx=1).named_parameters()]
        gc, gn = res["compiler"][1], res["nki"][1]
        for n in ("memory_lambda", "resid_lambda", "x0_lambda", "attn.value_mix"):
            i = names.index(n)
            print(f"BBWDIAG2 {n}: compiler {gc[i].tolist()} nki {gn[i].tolist()}", flush=True)
    return res


def k51_install(nki_block_bwd2: bool, diag_bbw2: bool = False) -> None:
    global NKI_BLOCK_BWD2, DIAG_BBW2, DIAG_BBW, _k46_backward
    NKI_BLOCK_BWD2, DIAG_BBW2 = bool(nki_block_bwd2), bool(diag_bbw2)
    if not (NKI_BLOCK_BWD2 or DIAG_BBW2):
        return
    keep_diag = DIAG_BBW
    k46_install(NKI_BLOCK_BWD2 or NKI_BLOCK_BWD, True)
    DIAG_BBW = keep_diag
    if _k46_backward is not _k51_backward:
        _K51_ORIG["backward"] = _k46_backward
        _k46_backward = _k51_backward
# END K51 NKI BLOCK BWD2


# BEGIN BB QKV BWD V5
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_qkv_bwd5(dqn, dkn, dva, dvx, dgl, dml, dx1, q, k, rq, rk, vr, ve, cf, sf, xm, r1, x, x0, wf, coefs):
        P = 128
        N, C = dx1.shape
        NH = rq.shape[1]
        HD = C // NH
        HH = HD // 2
        F = wf.shape[0]
        T = cf.shape[0]
        TH = min(512, T)
        NSQ = N // T
        NHALF = T // TH
        TT = TH // P
        NT = N // P
        KC = C // P
        NF = (F + P - 1) // P
        FL = F - (NF - 1) * P
        FC = 512
        NFC = (F + FC - 1) // FC
        dx = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dx0 = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dve = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dwfT = nl.ndarray((C, F), dtype=nl.float32, buffer=nl.shared_hbm)
        s_m0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_m1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_sk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        dxm_o = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dvm_o = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        df_hbm = nl.ndarray((N, F), dtype=dx1.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        co = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
        am0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        am1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        ars = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        ask = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dvm_b = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        qs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        dqs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        f3 = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        c3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        dqk = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        cfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        t2 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        va = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vx = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vrs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        ves = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dvm = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        dve_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        df_sb = nl.ndarray((P, F), dtype=dx1.dtype, buffer=nl.sbuf)
        dfT = nl.ndarray((P, 2, TH), dtype=dx1.dtype, buffer=nl.sbuf)
        wf_sb = nl.ndarray((P, 2, C), dtype=wf.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KC, TH), dtype=nl.float32, buffer=nl.sbuf)
        xm_sb = nl.ndarray((P, TT, C), dtype=xm.dtype, buffer=nl.sbuf)
        r1_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dx1_sb = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        x0s = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxm = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o1 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o2 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xb = nl.ndarray((P, 2, C), dtype=dx1.dtype, buffer=nl.sbuf)
        fb = nl.ndarray((P, 2, FC), dtype=dx1.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC, FC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        nisa.dma_copy(dst=co, src=coefs.ap(pattern=[[0, P], [1, 4]], offset=0))
        nisa.memset(dst=am0, value=0.0)
        nisa.memset(dst=am1, value=0.0)
        nisa.memset(dst=ars, value=0.0)
        nisa.memset(dst=ask, value=0.0)
        for sq in nl.sequential_range(NSQ):
            for half in nl.static_range(NHALF):
                base = sq * T + half * TH
                for t in nl.static_range(TT):
                    row = base + t * P
                    pos = half * TH + t * P
                    nisa.dma_copy(dst=qs[:, nl.ds(0, NH), :], src=q[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_copy(dst=qs[:, nl.ds(NH, NH), :], src=k[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(0, C)], src=dqn[:, nl.ds(row, P)])
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(C, C)], src=dkn[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=rs[:, nl.ds(0, NH), :], src=rq[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=rs[:, nl.ds(NH, NH), :], src=rk[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=cfs, src=cf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.dma_copy(dst=sfs, src=sf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.tensor_tensor(dst=f3, data1=dqs, data2=qs, op=nl.multiply)
                    nisa.tensor_reduce(dst=s3, op=nl.add, data=f3, axis=2, keepdims=True)
                    nisa.tensor_tensor(dst=c3, data1=rs, data2=rs, op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=c3, data=s3, op0=nl.multiply, operand0=-1.0 / HD, op1=nl.multiply, operand1=c3)
                    nisa.tensor_tensor(dst=f3, data1=qs, data2=c3.broadcast(2, HD), op=nl.multiply)
                    nisa.tensor_tensor(dst=f3, data1=f3, data2=dqs, op=nl.add)
                    nisa.tensor_tensor(dst=dqk, data1=f3, data2=rs.broadcast(2, HD), op=nl.multiply)
                    nisa.tensor_tensor(dst=t1.reshape((P, 2 * NH, HD)), data1=dqk, data2=cfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=t2.reshape((P, 2 * NH, HD)), data1=dqk, data2=sfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 0, :],
                                         data1=t1[:, :, 0, :], data2=t2[:, :, 1, :], op=nl.add)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 1, :],
                                         data1=t1[:, :, 1, :], data2=t2[:, :, 0, :], op=nl.add)
                    nisa.dma_transpose(dst=va, src=dva[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=vx, src=dvx[nl.ds(row, P), :])
                    nisa.dma_copy(dst=vrs, src=vr[nl.ds(row, P), :])
                    nisa.dma_copy(dst=ves, src=ve[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=dvm, data1=va, data2=vx, op=nl.add)
                    nisa.activation(dst=dvm_b, op=nl.copy, data=dvm)
                    nisa.dma_copy(dst=dvm_o[nl.ds(row, P), :], src=dvm_b)
                    nisa.activation(dst=df_sb[:, nl.ds(2 * C, C)], op=nl.copy, data=dvm, scale=co[:, 0:1])
                    nisa.activation(dst=dve_sb, op=nl.copy, data=dvm, scale=co[:, 1:2])
                    nisa.dma_copy(dst=dve[nl.ds(row, P), :], src=dve_sb)
                    nisa.tensor_tensor(dst=prod, data1=vrs, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=am0, data1=am0, data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=ves, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=am1, data1=am1, data2=part, op=nl.add)
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C, NH)], src=dgl[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C + NH, 1)], src=dml[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_hbm[nl.ds(row, P), :], src=df_sb)
                    nisa.dma_copy(dst=xm_sb[:, t, :], src=xm[nl.ds(row, P), :])
                    nisa.dma_copy(dst=r1_sb[:, t, :], src=r1[nl.ds(row, P), :])
                    nisa.dma_copy(dst=dx1_sb[:, t, :], src=dx1[nl.ds(row, P), :])
                    nisa.activation(dst=xn_sb, op=nl.copy, data=xm_sb[:, t, :], scale=r1_sb[:, t, :])
                    nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb)
                for f in nl.static_range(NF):
                    b = f % 2
                    rows_f = P if f < NF - 1 else FL
                    nisa.dma_transpose(dst=dfT[nl.ds(0, rows_f), b, :], src=df_hbm[nl.ds(base, TH), nl.ds(f * P, rows_f)])
                    nisa.dma_copy(dst=wf_sb[nl.ds(0, rows_f), b, :], src=wf[nl.ds(f * P, rows_f), :])
                    nisa.nc_matmul(dst=a0, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(0 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a1, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(1 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a2, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(2 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a3, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(3 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a4, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(4 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a5, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(5 * P, P)], moving=dfT[nl.ds(0, rows_f), b, :], accumulate=(f > 0))
                nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
                nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
                nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
                nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
                nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
                nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
                for t in nl.static_range(TT):
                    for kc in nl.static_range(KC):
                        qq = (t * KC + kc) % 4
                        nisa.nc_transpose(dst=tpf[:, qq, :], data=accf[:, kc, nl.ds(t * P, P)])
                        nisa.activation(dst=dxn[:, t, nl.ds(kc * P, P)], op=nl.copy, data=tpf[:, qq, :])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=xm_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=ssum, op=nl.add, data=gx, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rsq, data1=r1_sb[:, t, :], data2=r1_sb[:, t, :], op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=cc, data=ssum, op0=nl.multiply, operand0=-1.0 / C, op1=nl.multiply, operand1=rsq)
                    nisa.scalar_tensor_tensor(dst=tt, data=xm_sb[:, t, :], op0=nl.multiply, operand0=cc,
                                                op1=nl.add, operand1=dxn[:, t, :])
                    nisa.activation(dst=nb, op=nl.copy, data=tt, scale=r1_sb[:, t, :])
                    nisa.tensor_tensor(dst=dxm, data1=dx1_sb[:, t, :], data2=nb, op=nl.add)
                    nisa.dma_copy(dst=dxm_o[nl.ds(row, P), :], src=dxm)
                    nisa.activation(dst=o1, op=nl.copy, data=dxm, scale=co[:, 2:3])
                    nisa.dma_copy(dst=dx[nl.ds(row, P), :], src=o1)
                    nisa.activation(dst=o2, op=nl.copy, data=dxm, scale=co[:, 3:4])
                    nisa.dma_copy(dst=dx0[nl.ds(row, P), :], src=o2)
                    nisa.dma_copy(dst=xs, src=x[nl.ds(row, P), :])
                    nisa.dma_copy(dst=x0s, src=x0[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=prod, data1=xs, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ars, data1=ars, data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=x0s, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ask, data1=ask, data2=part, op=nl.add)
        for fc in nl.static_range(NFC):
            wd = FC if fc < NFC - 1 else F - (NFC - 1) * FC
            for i in nl.static_range(NT):
                b = i % 2
                nisa.dma_copy(dst=fb[:, b, nl.ds(0, wd)], src=df_hbm[nl.ds(i * P, P), nl.ds(fc * FC, wd)])
                nisa.dma_copy(dst=xb[:, b, :], src=xn_hbm[nl.ds(i * P, P), :])
                nisa.nc_matmul(dst=a0[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(0 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a1[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(1 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a2[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(2 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a3[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(3 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a4[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(4 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a5[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(5 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
            nisa.activation(dst=ob[:, 0, nl.ds(0, wd)], op=nl.copy, data=a0[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 1, nl.ds(0, wd)], op=nl.copy, data=a1[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 2, nl.ds(0, wd)], op=nl.copy, data=a2[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 3, nl.ds(0, wd)], op=nl.copy, data=a3[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 4, nl.ds(0, wd)], op=nl.copy, data=a4[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 5, nl.ds(0, wd)], op=nl.copy, data=a5[:, nl.ds(0, wd)])
            for kc in nl.static_range(KC):
                nisa.dma_copy(dst=dwfT[nl.ds(kc * P, P), nl.ds(fc * FC, wd)], src=ob[:, kc, nl.ds(0, wd)])
        nisa.dma_copy(dst=s_m0, src=am0)
        nisa.dma_copy(dst=s_m1, src=am1)
        nisa.dma_copy(dst=s_rs, src=ars)
        nisa.dma_copy(dst=s_sk, src=ask)
        return dx, dx0, dve, dwfT, s_m0, s_m1, s_rs, s_sk, df_hbm, xn_hbm, dxm_o, dvm_o

    _BBQ5_HAS_NKI = True
except Exception:
    _BBQ5_HAS_NKI = False
# END BB QKV BWD V5


# BEGIN K54 NKI BLOCK BWD3
NKI_BLOCK_BWD3 = False
BBW_SUMS = "graph"
BBW_TRAIN_MIX0 = False
_K54_ORIG = {}


def _k54_b3b5_t(dqT, dkT, dvT, dvx, dgl, dml, dx1, q, k, rq, rk, vr, ve, cf, sf, xm, r1, x, x0, wf, coefs):
    """B3b v5's contract in PyTorch: v4's outputs with the four sums as separate [1, 1] tensors, plus dxm and dvm."""
    N, C = dx1.shape
    NH = dgl.shape[1]
    D = C // NH
    T = cf.shape[0]
    dt = dx1.dtype
    mix0, mix1, resid, skip = (coefs[0, i].to(dt) for i in range(4))
    dvm = dvT.t() + dvx
    dq_ = _k46_norm_bwd(q.view(N, NH, D), rq.view(N, NH, 1), dqT.t().reshape(N, NH, D)).reshape(N, C)
    dk_ = _k46_norm_bwd(k.view(N, NH, D), rk.view(N, NH, 1), dkT.t().reshape(N, NH, D)).reshape(N, C)
    dvr, dve = mix0 * dvm, mix1 * dvm
    d = torch.cat((dq_, dk_), -1).view(N // T, T, 2 * C)
    dqk = (d * cf + swap_halves(d * sf, D)).view(N, 2 * C)
    df = torch.cat((dqk, dvr, dgl, dml), -1)
    xn = (xm.float() * r1).to(dt)
    dwfT = xn.t().matmul(df).float()
    dxm = dx1 + _k46_norm_bwd(xm, r1, df.matmul(wf))
    s = lambda a, b: (a.float() * b.float()).sum().reshape(1, 1)
    return (resid * dxm, skip * dxm, dve, dwfT, s(vr, dvm), s(ve, dvm), s(x, dxm), s(x0, dxm), df, xn, dxm, dvm)


def _k54_backward(sv, g, calls, NH, scale):
    """_k46_backward with the q/k/v stage at v5 and the scalar gradients per --nki-bbw-sums / --nki-bbw-train-mix0."""
    C = g.shape[-1]
    dx2, dwproj, dwfcT, _, _ = calls["b1"](g, sv["x2"], sv["r2"], sv["r"], sv["wfc"], sv["wproj"])
    dmem, dya, dvx, dgl, dml, dwo, dlam = calls["b2"](dx2, sv["memory"], sv["ya"], sv["vm"], sv["gl"], sv["ml"],
                                                      sv["wo"], sv["lam"])
    dqT, dkT, dvT = calls["b3a"](sv["qn"], sv["kn"], sv["vm"], sv["ya"], dya, scale)
    b3b5 = _K46_CALL["b3b5"][_K46_CALL["grid"]] if _k46_nki_ok(g, sv) and "b3b5" in _K46_CALL else _k54_b3b5_t
    dx, dx0, dve, dwfT, sm0, sm1, srs, ssk, _, _, dxm, dvm = b3b5(dqT, dkT, dvT, dvx, dgl, dml, dx2, sv["q"], sv["k"],
                                                                   sv["rq"], sv["rk"], sv["vr"], sv["ve"], sv["cf"],
                                                                   sv["sf"], sv["xm"], sv["r1"], sv["x"], sv["x0"],
                                                                   sv["wf"], sv["coefs"])
    if BBW_SUMS == "nki":
        m0, m1, rs_, sk_ = sm0.sum(), sm1.sum(), srs.sum(), ssk.sum()
    else:
        dxmf, dvmf = dxm.float(), dvm.float()
        m0, m1 = (sv["vr"].float() * dvmf).sum(), (sv["ve"].float() * dvmf).sum()
        rs_, sk_ = (sv["x"].float() * dxmf).sum(), (sv["x0"].float() * dxmf).sum()
    if not BBW_TRAIN_MIX0:
        m0 = torch.zeros_like(m0)
    dwf = dwfT.t().contiguous()
    return dict(x=dx, x0=dx0, ve=dve, memory=dmem, resid=rs_.reshape(1), skip=sk_.reshape(1), wq=dwf[:C],
                wk=dwf[C:2 * C], wv=dwf[2 * C:3 * C], wg=dwf[3 * C:3 * C + NH], wm=dwf[3 * C + NH:],
                mix=torch.stack((m0, m1)), wo=dwo, lam=dlam.sum().reshape(1), wfc=dwfcT.t().contiguous(), wproj=dwproj)


def k54_install(nki_block_bwd3: bool, sums: str = "graph", train_mix0: bool = False) -> None:
    global NKI_BLOCK_BWD3, BBW_SUMS, BBW_TRAIN_MIX0, _k46_backward
    NKI_BLOCK_BWD3, BBW_SUMS, BBW_TRAIN_MIX0 = bool(nki_block_bwd3), str(sums), bool(train_mix0)
    if not NKI_BLOCK_BWD3:
        return
    assert BBW_SUMS in ("graph", "nki"), BBW_SUMS
    k51_install(True, DIAG_BBW2)
    _K54_ORIG.setdefault("backward", _k46_backward)
    _k46_backward = _k54_backward
    if _BBQ5_HAS_NKI and "grid" in _K46_CALL and "b3b5" not in _K46_CALL:
        from torch_neuronx.nki_hop import wrap_nki
        _K46_CALL["b3b5"] = wrap_nki(_bb_qkv_bwd5)
# END K54 NKI BLOCK BWD3


# BEGIN K59 NKI BBW DEDUP
NKI_BBW_DEDUP = False
_K59_ORIG = {}


def _k59_apply(blk, x, x0, cos, sin, ve, memory, doc=None):
    if x is x0:
        x = x.clone()
    if doc is not None:
        return _K59_ORIG["apply"](blk, x, x0, cos, sin, ve, memory, doc)
    return _K59_ORIG["apply"](blk, x, x0, cos, sin, ve, memory)


def k59_install(dedup: bool) -> None:
    global NKI_BBW_DEDUP, _k46_apply
    NKI_BBW_DEDUP = bool(dedup)
    if NKI_BBW_DEDUP and "apply" not in _K59_ORIG:
        _K59_ORIG["apply"] = _k46_apply
        _k46_apply = _k59_apply
# END K59 NKI BBW DEDUP


# BEGIN BB MLP BWD F8B
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_mlp_bwd_f8b(g, x2, r2, r, wfc, wproj):
        P = 128
        HC = 512
        N, D = g.shape
        H = r.shape[1]
        TH = min(512, N)
        NHS = N // TH
        TT = TH // P
        NT = N // P
        KD = D // P
        NC = H // HC
        HTOT = H // P
        dx2 = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        dwproj = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dwfcT = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dh_hbm = nl.ndarray((N, H), dtype=g.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        g8_hbm = nl.ndarray((N, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        xn8_hbm = nl.ndarray((N, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wfc_sb = nl.ndarray((P, 2, D), dtype=wfc.dtype, buffer=nl.sbuf)
        g_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        x_sb = nl.ndarray((P, TT, D), dtype=x2.dtype, buffer=nl.sbuf)
        r2_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        q8x = nl.ndarray((P, TT, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        q8g = nl.ndarray((P, TT, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        gT = nl.ndarray((P, KD, TH), dtype=g.dtype, buffer=nl.sbuf)
        wp_sb = nl.ndarray((P, 2, KD, HC), dtype=wproj.dtype, buffer=nl.sbuf)
        r_sb = nl.ndarray((P, TT, HC), dtype=r.dtype, buffer=nl.sbuf)
        ds2 = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dh_sb = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dha = nl.ndarray((P, TT, HC), dtype=nl.float32, buffer=nl.sbuf)
        dhT = nl.ndarray((P, 2, TH), dtype=g.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        out_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        ga = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        pr = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        pd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        gmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sqr = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        sg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        srt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dq0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dq1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rb = nl.ndarray((P, 2, 2, HC), dtype=r.dtype, buffer=nl.sbuf)
        mv8 = nl.ndarray((P, 2, 2, HC), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        st8 = nl.ndarray((P, 2, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        ob = nl.ndarray((P, KD, HC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        ds0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=gmx, value=0.0)
        nisa.memset(dst=rmx, value=0.0)
        nisa.memset(dst=dmx, value=0.0)
        for i in nl.sequential_range(NT):
            nisa.dma_copy(dst=g_sb[:, 0, :], src=g[nl.ds(i * P, P), :])
            nisa.activation(dst=ga, op=nl.abs, data=g_sb[:, 0, :])
            nisa.tensor_reduce(dst=part, op=nl.maximum, data=ga, axis=1, keepdims=True)
            nisa.tensor_tensor(dst=gmx, data1=gmx, data2=part, op=nl.maximum)
        nisa.tensor_copy(dst=sqr, src=gmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 0, :], data=sqr)
        nisa.tensor_reduce(dst=gmx, op=nl.maximum, data=tpf[:, 0, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=gmx, data=gmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=sg, data=gmx)
        nisa.tensor_scalar(dst=sg, data=sg, op0=nl.multiply, operand0=224.0)
        for hs in nl.sequential_range(NHS):
            base = hs * TH
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.dma_copy(dst=g_sb[:, t, :], src=g[nl.ds(row, P), :])
                nisa.dma_copy(dst=x_sb[:, t, :], src=x2[nl.ds(row, P), :])
                nisa.dma_copy(dst=r2_sb[:, t, :], src=r2[nl.ds(row, P), :])
                nisa.tensor_scalar(dst=xn_sb[:, t, :], data=x_sb[:, t, :], op0=nl.multiply, operand0=r2_sb[:, t, :])
                nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb[:, t, :])
                nisa.activation(dst=q8x[:, t, :], op=nl.copy, data=xn_sb[:, t, :], scale=7.0)
                nisa.dma_copy(dst=xn8_hbm[nl.ds(row, P), :], src=q8x[:, t, :])
                nisa.activation(dst=q8g[:, t, :], op=nl.copy, data=g_sb[:, t, :], scale=sg)
                nisa.dma_copy(dst=g8_hbm[nl.ds(row, P), :], src=q8g[:, t, :])
            for kd in nl.static_range(KD):
                nisa.dma_transpose(dst=gT[:, kd, :], src=g[nl.ds(base, TH), nl.ds(kd * P, P)])
            for c in nl.static_range(NC):
                wb = c % 2
                for kd in nl.static_range(KD):
                    nisa.dma_copy(dst=wp_sb[:, wb, kd, :], src=wproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.dma_copy(dst=r_sb[:, t, :], src=r[nl.ds(row, P), nl.ds(c * HC, HC)])
                    for kd in nl.static_range(KD):
                        nisa.nc_matmul(dst=ds0, stationary=gT[:, kd, nl.ds(t * P, P)], moving=wp_sb[:, wb, kd, :],
                                       accumulate=(kd > 0))
                    nisa.activation(dst=ds2[:, t, :], op=nl.copy, data=ds0, scale=2.0)
                    nisa.tensor_tensor(dst=dh_sb[:, t, :], data1=ds2[:, t, :], data2=r_sb[:, t, :], op=nl.multiply)
                    nisa.dma_copy(dst=dh_hbm[nl.ds(row, P), nl.ds(c * HC, HC)], src=dh_sb[:, t, :])
                    nisa.tensor_reduce(dst=pr[:, t, :], op=nl.maximum, data=r_sb[:, t, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rmx, data1=rmx, data2=pr[:, t, :], op=nl.maximum)
                    nisa.activation(dst=dha[:, t, :], op=nl.abs, data=dh_sb[:, t, :])
                    nisa.tensor_reduce(dst=pd[:, t, :], op=nl.maximum, data=dha[:, t, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=dmx, data1=dmx, data2=pd[:, t, :], op=nl.maximum)
            for h in nl.static_range(HTOT):
                hb = h % 2
                nisa.dma_transpose(dst=dhT[:, hb, :], src=dh_hbm[nl.ds(base, TH), nl.ds(h * P, P)])
                nisa.dma_copy(dst=wfc_sb[:, hb, :], src=wfc[nl.ds(h * P, P), :])
                nisa.nc_matmul(dst=a0, stationary=wfc_sb[:, hb, nl.ds(0 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a1, stationary=wfc_sb[:, hb, nl.ds(1 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a2, stationary=wfc_sb[:, hb, nl.ds(2 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a3, stationary=wfc_sb[:, hb, nl.ds(3 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a4, stationary=wfc_sb[:, hb, nl.ds(4 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a5, stationary=wfc_sb[:, hb, nl.ds(5 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
            nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
            nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
            nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
            nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
            nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
            nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
            for t in nl.static_range(TT):
                for kd in nl.static_range(KD):
                    q = (t * KD + kd) % 4
                    nisa.nc_transpose(dst=tpf[:, q, :], data=accf[:, kd, nl.ds(t * P, P)])
                    nisa.activation(dst=dxn[:, t, nl.ds(kd * P, P)], op=nl.copy, data=tpf[:, q, :])
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=x_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=ssum[:, t, :], op=nl.add, data=gx, axis=1, keepdims=True)
                nisa.tensor_tensor(dst=rsq[:, t, :], data1=r2_sb[:, t, :], data2=r2_sb[:, t, :], op=nl.multiply)
                nisa.scalar_tensor_tensor(dst=cc[:, t, :], data=ssum[:, t, :], op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rsq[:, t, :])
                nisa.scalar_tensor_tensor(dst=tt, data=x_sb[:, t, :], op0=nl.multiply, operand0=cc[:, t, :],
                                          op1=nl.add, operand1=dxn[:, t, :])
                nisa.activation(dst=nb[:, t, :], op=nl.copy, data=tt, scale=r2_sb[:, t, :])
                nisa.tensor_tensor(dst=out_sb[:, t, :], data1=g_sb[:, t, :], data2=nb[:, t, :], op=nl.add)
                nisa.dma_copy(dst=dx2[nl.ds(row, P), :], src=out_sb[:, t, :])
        nisa.tensor_copy(dst=sqr, src=rmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 1, :], data=sqr)
        nisa.tensor_reduce(dst=rmx, op=nl.maximum, data=tpf[:, 1, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=rmx, data=rmx, op0=nl.maximum, operand0=1e-30)
        nisa.tensor_copy(dst=sqr, src=dmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 2, :], data=sqr)
        nisa.tensor_reduce(dst=dmx, op=nl.maximum, data=tpf[:, 2, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=dmx, data=dmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=srt, data=rmx)
        nisa.tensor_scalar(dst=srt, data=srt, op0=nl.multiply, operand0=14.966629547095765)
        nisa.reciprocal(dst=sd, data=dmx)
        nisa.tensor_scalar(dst=sd, data=sd, op0=nl.multiply, operand0=224.0)
        nisa.tensor_tensor(dst=tmp, data1=rmx, data2=rmx, op=nl.multiply)
        nisa.tensor_tensor(dst=dq0, data1=tmp, data2=gmx, op=nl.multiply)
        nisa.tensor_scalar(dst=dq0, data=dq0, op0=nl.multiply, operand0=1.0 / (224.0 * 224.0))
        nisa.tensor_scalar(dst=dq1, data=dmx, op0=nl.multiply, operand0=1.0 / (7.0 * 224.0))
        for w in nl.static_range(2):
            for c in nl.static_range(NC):
                for ii in nl.static_range(NT // 2):
                    bb = ii % 2
                    for j in nl.static_range(2):
                        row = (2 * ii + j) * P
                        if w == 0:
                            nisa.dma_copy(dst=rb[:, bb, j, :], src=r[nl.ds(row, P), nl.ds(c * HC, HC)])
                            nisa.dma_copy(dst=st8[:, bb, j, :], src=g8_hbm[nl.ds(row, P), :])
                        else:
                            nisa.dma_copy(dst=rb[:, bb, j, :], src=dh_hbm[nl.ds(row, P), nl.ds(c * HC, HC)])
                            nisa.dma_copy(dst=st8[:, bb, j, :], src=xn8_hbm[nl.ds(row, P), :])
                    if w == 0:
                        nisa.activation(dst=mv8[:, bb, :, :], op=nl.square, data=rb[:, bb, :, :], scale=srt)
                    else:
                        nisa.activation(dst=mv8[:, bb, :, :], op=nl.copy, data=rb[:, bb, :, :], scale=sd)
                    nisa.nc_matmul(dst=a0, stationary=st8[:, bb, :, nl.ds(0 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a1, stationary=st8[:, bb, :, nl.ds(1 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a2, stationary=st8[:, bb, :, nl.ds(2 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a3, stationary=st8[:, bb, :, nl.ds(3 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a4, stationary=st8[:, bb, :, nl.ds(4 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a5, stationary=st8[:, bb, :, nl.ds(5 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                dq = dq0 if w == 0 else dq1
                nisa.activation(dst=ob[:, 0, :], op=nl.copy, data=a0, scale=dq)
                nisa.activation(dst=ob[:, 1, :], op=nl.copy, data=a1, scale=dq)
                nisa.activation(dst=ob[:, 2, :], op=nl.copy, data=a2, scale=dq)
                nisa.activation(dst=ob[:, 3, :], op=nl.copy, data=a3, scale=dq)
                nisa.activation(dst=ob[:, 4, :], op=nl.copy, data=a4, scale=dq)
                nisa.activation(dst=ob[:, 5, :], op=nl.copy, data=a5, scale=dq)
                for kd in nl.static_range(KD):
                    if w == 0:
                        nisa.dma_copy(dst=dwproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
                    else:
                        nisa.dma_copy(dst=dwfcT[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
        return dx2, dwproj, dwfcT, dh_hbm, xn_hbm

    _BBF8B_HAS_NKI = True
except Exception:
    _BBF8B_HAS_NKI = False
# END BB MLP BWD F8B


# BEGIN K60 NKI BBW FP8B
NKI_BBW_FP8B = False
DIAG_B1F8 = False
_K60_ORIG = {}


def _k60_q8(t, scale):
    return (t.float() * scale).to(torch.float8_e4m3fn).float()


def _k60_b1f8_t(g, x2, r2, r, wfc, wproj):
    """B1f8b's contract in PyTorch: v4's pass A, and pass B's weight gradients from e4m3-rounded operands."""
    dh = g.matmul(wproj) * (2 * r)
    xn = (x2.float() * r2).to(x2.dtype)
    dx2 = g + _k46_norm_bwd(x2, r2, dh.matmul(wfc))
    gm = g.float().abs().amax().clamp_min(1e-30)
    rm = r.float().amax().clamp_min(1e-30)
    dm = dh.float().abs().amax().clamp_min(1e-30)
    sg, srt, sd = 224.0 / gm, (224.0 ** 0.5) / rm, 224.0 / dm
    s8 = (r.float() * srt).square().to(torch.float8_e4m3fn).float()
    dwproj = _k60_q8(g, sg).t().matmul(s8) * (gm * rm * rm / (224.0 * 224.0))
    dwfcT = _k60_q8(xn, 7.0).t().matmul(_k60_q8(dh, sd)) * (dm / (7.0 * 224.0))
    return dx2, dwproj, dwfcT, dh, xn


def k60_diag_b1f8(device, rank):
    if getattr(device, "type", None) != "neuron" or not (_BBF8B_HAS_NKI and _BB45_HAS_NKI):
        if rank == 0:
            print("B1F8DIAG skipped: needs a neuron device and nki", flush=True)
        return None
    import torch_neuronx
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.utils import get_logical_neuron_cores
    grid = (int(get_logical_neuron_cores()),)
    N, D, H = 12288, 768, 7680
    bf = torch.bfloat16
    gen = torch.Generator().manual_seed(4321 + rank)
    rnd = lambda *s, sc=1.0: (torch.randn(*s, generator=gen) * sc).to(bf)
    x2 = rnd(N, D)
    r2 = torch.rsqrt(x2.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    wfc, wproj = rnd(H, D, sc=D ** -0.5), rnd(D, H, sc=H ** -0.5)
    r = torch.relu((x2.float() * r2).to(bf).float() @ wfc.float().t()).to(bf)
    g = rnd(N, D, sc=0.01)
    args = [t.to(device) for t in (g, x2, r2, r, wfc, wproj)]
    res = {}
    for key, ker in (("b1_v4", _bb_mlp_bwd4), ("b1_f8b", _bb_mlp_bwd_f8b)):
        try:
            call = wrap_nki(ker)
            f = torch.compile(lambda *a, c=call: c[grid](*a), backend="neuron", dynamic=False)
            out = f(*args); torch_neuronx.synchronize(device)
            ts = []
            for _ in range(10):
                torch_neuronx.synchronize(device)
                t0 = time.perf_counter()
                f(*args)
                torch_neuronx.synchronize(device)
                ts.append(time.perf_counter() - t0)
            res[key] = (sorted(ts)[5], [o.detach().float().to("cpu") for o in out])
        except Exception as e:
            if rank == 0:
                print(f"B1F8DIAG {key} failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
    if rank == 0:
        print("B1F8DIAG N=%d D=%d H=%d: " % (N, D, H) + ", ".join(f"{k} median {1000 * v[0]:.2f} ms" for k, v in res.items()),
              flush=True)
        if "b1_v4" in res and "b1_f8b" in res:
            rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
            names = ("dx2", "dwproj", "dwfcT", "dh", "xn2")
            print(f"B1F8DIAG speed f8b vs v4: {res['b1_v4'][0] / res['b1_f8b'][0]:.3f}x; rel_l2 f8b vs v4: " + " ".join(
                f"{n} {rel(a, b):.2e}" for n, a, b in zip(names, res["b1_f8b"][1], res["b1_v4"][1])), flush=True)
    return res


def k60_install(fp8b: bool, diag_b1f8: bool) -> None:
    global NKI_BBW_FP8B, DIAG_B1F8
    NKI_BBW_FP8B, DIAG_B1F8 = bool(fp8b), bool(diag_b1f8)
    if not NKI_BBW_FP8B or "b1" in _K60_ORIG:
        return
    _K60_ORIG["b1"] = _K46_CALL.get("b1")
    _K60_ORIG["b1_t"] = _K46_TORCH["b1"]
    _K46_TORCH["b1"] = _k60_b1f8_t
    if "b1" in _K46_CALL and _BBF8B_HAS_NKI:
        from torch_neuronx.nki_hop import wrap_nki
        _K46_CALL["b1"] = wrap_nki(_bb_mlp_bwd_f8b)
# END K60 NKI BBW FP8B




# BEGIN K74 FLAT CHUNKS AND COEF EARLY
FLAT_CHUNKS = 0
COEF_EARLY = False
_K74_ORIG = {}
_K74_SPECS = []
_K74_LAST = None
_K74_STATS = [0, 0]


def _k74_piece_len(pc):
    return pc[1] if pc[0] == "z" else pc[3] - pc[2]


def _k74_chunk_plan(pieces, ws, S, N):
    """K39's rank-major pack pieces -> per chunk: its bounds [lo, hi) inside a rank segment and its chunk-major pieces,
    each as (piece, rank, offset in the chunk buffer)."""
    ranks, cur, n = [], [], 0
    for pc in pieces:
        cur.append(pc)
        n += _k74_piece_len(pc)
        if n == S:
            ranks.append(cur)
            cur, n = [], 0
        elif n > S:
            raise RuntimeError("--flat-chunks: K39's pack pieces straddle a rank segment")
    if len(ranks) != ws or cur:
        raise RuntimeError("--flat-chunks: K39's pack pieces do not form one segment per rank")
    plan = []
    for lo in range(0, S, N):
        hi = min(S, lo + N)
        out, off = [], 0
        for r, rp in enumerate(ranks):
            pos = 0
            for pc in rp:
                ln = _k74_piece_len(pc)
                a, b = max(pos, lo), min(pos + ln, hi)
                if b > a:
                    sub = ("z", b - a) if pc[0] == "z" else ("g", pc[1], pc[2] + a - pos, pc[2] + b - pos)
                    out.append((sub, r, off))
                    off += b - a
                pos += ln
        if off != ws * (hi - lo):
            raise RuntimeError("--flat-chunks: a chunk's pieces do not fill it")
        plan.append(((lo, hi), out))
    return plan


def _k74_make_pack(plan):
    """K39's pack (the same micro-batch sums in autograd's order, the same zeros), one output buffer per chunk."""
    def pack(stashed, current):
        sums = {}

        def piece(pc):
            if pc[0] == "z":
                return current[0].new_zeros(pc[1])
            _, i, lo, hi = pc
            s = sums.get(i)
            if s is None:
                acc = None
                for mb in stashed:
                    acc = mb[i] if acc is None else acc + mb[i]
                s = (current[i] if acc is None else acc + current[i]).reshape(-1)
                sums[i] = s
            return s[lo:hi]
        return tuple(torch.cat([piece(pc) for pc, _, _ in pcs]) for _, pcs in plan)
    return pack


def _k74_capture_make_math(specs, world_size):
    """Stands in for _k39_make_math while K39 builds, to keep its group specs for the chunked math."""
    _K74_SPECS.append((specs, world_size))
    return _K74_ORIG["make_math"](specs, world_size)


def _k74_make_math(specs, world_size, n_chunks):
    inner = _K74_ORIG["make_math"](specs, world_size)

    def math(*a):
        inner(torch.cat(a[:n_chunks]), *a[n_chunks:])
    return math


def _k74_unpack_spec(plan, numels, ws):
    """Per flat parameter, its (chunk, offset, length) pieces of the gathered chunk buffers in element order. A
    parameter present in every rank's segment (K39's replicated small AdamW groups) is read from rank 0's copy, as K39's
    unpack does; every other parameter's elements appear exactly once."""
    found = {}
    for c, (_, pcs) in enumerate(plan):
        for pc, r, off in pcs:
            if pc[0] == "g":
                found.setdefault(pc[1], []).append((r, pc[2], pc[3], c, off))
    spec = []
    for i, n in enumerate(numels):
        items = found.get(i, [])
        tot = sum(hi - lo for _, lo, hi, _, _ in items)
        if tot == ws * n and ws > 1:
            items = [it for it in items if it[0] == 0]
        elif tot != n:
            raise RuntimeError(f"--flat-chunks: parameter {i} covered {tot} times its {n} elements")
        pos, out = 0, []
        for lo, hi, c, off in sorted((lo, hi, c, off) for _, lo, hi, c, off in items):
            if lo != pos:
                raise RuntimeError(f"--flat-chunks: parameter {i}'s pieces do not tile it")
            out.append((c, off, hi - lo))
            pos = hi
        if pos != n:
            raise RuntimeError(f"--flat-chunks: parameter {i}'s pieces do not cover it")
        spec.append(tuple(out))
    return spec


def _k74_make_unpack(spec):
    def unpack(*a):
        bufs, params = a[:-1], a[-1]
        for p, pieces in zip(params, spec):
            if len(pieces) == 1:
                c, o, n = pieces[0]
                p.copy_(bufs[c][o:o + n].view_as(p))
            else:
                p.copy_(torch.cat([bufs[c][o:o + n] for c, o, n in pieces]).view_as(p))
    return unpack


def _k74_init(self, param_groups, mode):
    del _K74_SPECS[:]
    _K74_ORIG["init"](self, param_groups, mode)
    k = self.__dict__.get("_k39")
    if not FLAT_CHUNKS or k is None:
        return
    if len(_K74_SPECS) != 1:
        raise RuntimeError("--flat-chunks: expected exactly one K39 math build")
    specs, ws = _K74_SPECS[0]
    S = k["segment"]
    plan = _k74_chunk_plan(k["pieces"], ws, S, FLAT_CHUNKS)
    dev, dt = k["local_w"].device, k["local_w"].dtype
    k["k74"] = dict(
        bounds=[b for b, _ in plan],
        pack=_k39_compile(_k74_make_pack(plan)),
        math=_k39_compile(_k74_make_math(specs, ws, len(plan))),
        unpack=_k39_compile(_k74_make_unpack(_k74_unpack_spec(plan, [p.numel() for p in k["params"]], ws))),
        local_gs=[torch.zeros(hi - lo, device=dev, dtype=dt) for (lo, hi), _ in plan],
        bufs=None)
    k["local_g"] = None
    if self.rank == 0:
        print(f"flat_chunks: {len(plan)} chunk(s) of {[hi - lo for (lo, hi), _ in plan]} elements per rank, "
              f"{sum(len(p) for _, p in plan)} pack pieces", flush=True)


@torch.no_grad()
def _k74_synchronize_gradients(self):
    k = self.__dict__.get("_k39")
    if k is None or "k74" not in k:
        return _K74_ORIG["sync"](self)
    if self._gradients_ready:
        raise RuntimeError("gradients already synchronized for this optimizer step")
    stash, self._stash = self._stash, []
    if not (LEAN_SYNC and self._validated):
        invalid = False
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                invalid |= (g is None and group["kind"] == "adamw")
                invalid |= (g is not None and (g.is_sparse or g.dtype != p.dtype or g.device != p.device))
        for grads in stash:
            for p, g in zip(k["params"], grads):
                invalid |= (g is not None and (g.is_sparse or g.dtype != p.dtype or g.device != p.device))
        flag = torch.tensor([int(invalid)], device=k["local_w"].device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if int(flag.item()):
            raise RuntimeError("distributed optimizer requires dense matching gradients for Adam; sparse gradients unsupported")
        self._validated = True
    current = [p.grad for p in k["params"]]
    if any(g is None for g in current) or any(g is None for mb in stash for g in mb):
        raise RuntimeError("--flat-optim needs every parameter's gradient in every micro-batch")
    kk = k["k74"]
    bufs = kk["pack"](stash, current)
    for p in k["params"]:
        p.grad = None
    for lg, buf in zip(kk["local_gs"], bufs):
        dist.reduce_scatter_tensor(lg, buf, op=dist.ReduceOp.SUM)
    kk["bufs"] = bufs
    self._gradients_ready = True


@torch.no_grad()
def _k74_step(self):
    k = self.__dict__.get("_k39")
    if k is None or "k74" not in k:
        return _K74_ORIG["step"](self)
    if not self._gradients_ready:
        raise RuntimeError("call sync_gradients(model, optimizer) exactly once before step")
    self._gradients_ready = False
    if [_k39_consts(group) for group in self.param_groups] != k["consts"]:
        raise RuntimeError("--flat-optim: an optimizer group's betas/eps/ns_steps changed after construction")
    self._refresh_coefficients()
    if not k["master_ready"]:
        k["local_w"].copy_(k["master"]([], k["params"]))
        k["master_ready"] = True
    kk = k["k74"]
    kk["math"](*kk["local_gs"], k["local_w"], k["states"], self._coefficient_values)
    for p in k["adam_params"]:
        self.state[p]["step"] = int(self.state[p].get("step", 0)) + 1
    bufs, kk["bufs"] = kk["bufs"], None
    for (lo, hi), buf in zip(kk["bounds"], bufs):
        dist.all_gather_into_tensor(buf, k["local_w"][lo:hi])
    kk["unpack"](*bufs, k["params"])


def _k74_values(self):
    """The coefficient list _k10_refresh_coefficients builds (the same code, in the same order)."""
    values = []
    for slot in self._coefficient_slots:
        group = slot[0]
        if len(slot) == 3:
            _, parameter, which = slot
            step = int(self.state[parameter].get("step", 0)) + 1
            beta = group["betas"][which - 1]
            values.append(1 - beta ** step)
            continue
        key = slot[1]
        if key == "decay":
            value = 1 - group["lr"] * group["weight_decay"]
        elif key == "negative_lr":
            value = -group["lr"]
        elif key == "momentum":
            value = group["momentum"]
        elif key == "one_minus_momentum":
            value = 1 - group["momentum"]
        else:
            shape = group["params"][0].shape
            value = group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5
            if key == "matrix_lr_wd":
                value *= group["weight_decay"]
        if not math.isfinite(value):
            raise ValueError("nonfinite optimizer coefficient")
        values.append(value)
    return values


def _k74_write_values(self, values):
    host = torch.tensor(values, device="cpu", dtype=torch.float32)
    self._coefficient_values.copy_(host, non_blocking=_k10_h2d_async(self._coefficient_values.device))


@torch.no_grad()
def _k74_refresh_coefficients(self):
    global _K74_LAST
    values = _k74_values(self)
    last, _K74_LAST = _K74_LAST, None
    if last is not None and last == values:
        _K74_STATS[0] += 1
        return
    _K74_STATS[1] += 1
    _k74_write_values(self, values)


@torch.no_grad()
def k74_coef_early(optimizer, step, args):
    """--coef-early, called right after micro-batch 0's end-of-iteration input upload: this step's coefficients, from
    the values the main loop will assign later in the step, written now. The groups are restored before returning."""
    global _K74_LAST
    _K74_LAST = None
    if (not COEF_EARLY or args.lr_schedule != "wsd" or _K10_FOLDED is None
            or not hasattr(optimizer, "_coefficient_values")):
        return
    progress = _K10_FOLDED
    aux_lrm = cooldown_multiplier(step, progress, args.cooldown_fraction, args.min_lr_ratio)
    muon_lrm = cooldown_multiplier(step, progress, MUON_COOLDOWN_FRACTION, args.min_lr_ratio)
    keys = ("lr", "momentum", "weight_decay")
    saved = [{kk: g[kk] for kk in keys if kk in g} for g in optimizer.param_groups]
    try:
        for group in optimizer.param_groups:
            group_lrm = muon_lrm if group["kind"] == "muon" else aux_lrm
            group["lr"] = group["initial_lr"] * group_lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum(step, progress)
                group["weight_decay"] = WEIGHT_DECAY
        values = _k74_values(optimizer)
    finally:
        for g, s in zip(optimizer.param_groups, saved):
            for kk in keys:
                if kk in s:
                    g[kk] = s[kk]
                else:
                    g.pop(kk, None)
    _k74_write_values(optimizer, values)
    _K74_LAST = values
    if step in (20, 100, 1000) and os.environ.get("RANK", "0") == "0":
        print(f"K74 coef-early: refreshes skipped {_K74_STATS[0]}, written {_K74_STATS[1]} (step {step})", flush=True)


def k74_install(flat_chunks: int, coef_early: bool) -> None:
    global FLAT_CHUNKS, COEF_EARLY
    FLAT_CHUNKS, COEF_EARLY = int(flat_chunks), bool(coef_early)
    if FLAT_CHUNKS and "init" not in _K74_ORIG:
        _K74_ORIG.update(init=DistributedMuonAdamW.__init__, sync=DistributedMuonAdamW.synchronize_gradients,
                         step=DistributedMuonAdamW.step, make_math=_k39_make_math)
        globals()["_k39_make_math"] = _k74_capture_make_math
        DistributedMuonAdamW.__init__ = _k74_init
        DistributedMuonAdamW.synchronize_gradients = _k74_synchronize_gradients
        DistributedMuonAdamW.step = _k74_step
    if COEF_EARLY and "refresh" not in _K74_ORIG:
        _K74_ORIG["refresh"] = MuonAdamW._refresh_coefficients
        MuonAdamW._refresh_coefficients = _k74_refresh_coefficients
# END K74 FLAT CHUNKS AND COEF EARLY


# BEGIN K75 HEAD FUSED KERNEL
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _hf_fwd(xn, wT, tgt, s, cap):
        P = 128
        VC = 512
        N, D = xn.shape
        V = wT.shape[1]
        KD = D // P
        NV = V // VC
        draw = nl.ndarray((N, V), dtype=xn.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        w_sb = nl.ndarray((P, KD, V), dtype=wT.dtype, buffer=nl.sbuf)
        xT = nl.ndarray((P, KD, P), dtype=xn.dtype, buffer=nl.sbuf)
        u = nl.ndarray((P, V), dtype=nl.float32, buffer=nl.sbuf)
        ej = nl.ndarray((P, 2, VC), dtype=nl.float32, buffer=nl.sbuf)
        e = nl.ndarray((P, 2, VC), dtype=nl.float32, buffer=nl.sbuf)
        g = nl.ndarray((P, 2, VC), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 2, VC), dtype=nl.float32, buffer=nl.sbuf)
        o = nl.ndarray((P, 2, VC), dtype=xn.dtype, buffer=nl.sbuf)
        col = nl.ndarray((P, VC), dtype=nl.float32, buffer=nl.sbuf)
        part = nl.ndarray((P, NV), dtype=nl.float32, buffer=nl.sbuf)
        tl = nl.ndarray((P, NV), dtype=nl.float32, buffer=nl.sbuf)
        tot = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        lo = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nlo = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nsc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        p0 = nl.ndarray((P, VC), dtype=nl.float32, buffer=nl.psum)
        p1 = nl.ndarray((P, VC), dtype=nl.float32, buffer=nl.psum)
        p2 = nl.ndarray((P, VC), dtype=nl.float32, buffer=nl.psum)
        p3 = nl.ndarray((P, VC), dtype=nl.float32, buffer=nl.psum)
        nisa.iota(dst=col, pattern=[[1, VC]], offset=0, channel_multiplier=0)
        for kd in nl.static_range(KD):
            nisa.dma_copy(dst=w_sb[:, kd, :], src=wT[nl.ds(kd * P, P), :])
        for t in nl.affine_range(N // P):
            row = t * P
            nisa.dma_copy(dst=tg, src=tgt[nl.ds(row, P), :])
            nisa.dma_copy(dst=sc, src=s[nl.ds(row, P), :])
            for kd in nl.static_range(KD):
                nisa.dma_transpose(dst=xT[:, kd, :], src=xn[nl.ds(row, P), nl.ds(kd * P, P)])
            for c in nl.static_range(NV):
                q = c % 4
                ps = p0 if q == 0 else (p1 if q == 1 else (p2 if q == 2 else p3))
                for kd in nl.static_range(KD):
                    nisa.nc_matmul(dst=ps, stationary=xT[:, kd, :], moving=w_sb[:, kd, nl.ds(c * VC, VC)],
                                   accumulate=(kd > 0))
                nisa.activation(dst=u[:, nl.ds(c * VC, VC)], op=nl.tanh, data=ps, scale=1.0 / cap)
                nisa.activation(dst=ej[:, c % 2, :], op=nl.exp, data=u[:, nl.ds(c * VC, VC)], scale=cap,
                                reduce_op=nl.add, reduce_cmd=nisa.reduce_cmd.reset_reduce, reduce_res=part[:, c:c + 1])
            nisa.tensor_reduce(dst=tot, op=nl.add, data=part, axis=1, keepdims=True)
            nisa.activation(dst=lo, op=nl.log, data=tot)
            nisa.dma_copy(dst=lse[nl.ds(row, P), :], src=lo)
            nisa.tensor_scalar(dst=nlo, data=lo, op0=nl.multiply, operand0=-1.0)
            nisa.tensor_scalar(dst=nsc, data=sc, op0=nl.multiply, operand0=-1.0)
            for c in nl.static_range(NV):
                k = c % 2
                uc = u[:, nl.ds(c * VC, VC)]
                nisa.activation(dst=e[:, k, :], op=nl.exp, data=uc, scale=cap, bias=nlo)
                nisa.tensor_scalar(dst=tl[:, c:c + 1], data=tg, op0=nl.subtract, operand0=float(VC * c))
                nisa.scalar_tensor_tensor(dst=g[:, k, :], data=col, op0=nl.equal, operand0=tl[:, c:c + 1],
                                          op1=nl.subtract, operand1=e[:, k, :], reverse1=True)
                nisa.scalar_tensor_tensor(dst=t1[:, k, :], data=uc, op0=nl.multiply, operand0=nsc,
                                          op1=nl.multiply, operand1=uc)
                nisa.scalar_tensor_tensor(dst=o[:, k, :], data=t1[:, k, :], op0=nl.add, operand0=sc,
                                          op1=nl.multiply, operand1=g[:, k, :])
                nisa.dma_copy(dst=draw[nl.ds(row, P), nl.ds(c * VC, VC)], src=o[:, k, :])
        return draw, lse

    _K75_HAS_NKI = True
except Exception:
    _K75_HAS_NKI = False
# END K75 HEAD FUSED KERNEL


# BEGIN K75 HEAD FUSED
HEAD_FUSED = False
DIAG_HEAD_FUSED = False


def _hf_fwd_t(xn, wT, tgt, s, cap):
    """_hf_fwd's arithmetic in PyTorch (CPU stand-in and proof reference): FP32 logits, same operation order."""
    lg = xn.float() @ wT.float()
    u = torch.tanh(lg / cap)
    lse = torch.log(torch.exp(cap * u).sum(-1, keepdim=True))
    e = torch.exp(cap * u - lse)
    g = e - (torch.arange(lg.shape[1], device=lg.device, dtype=torch.float32)[None, :] == tgt).float()
    o = (u * (-s) * u + s) * g
    return o.to(xn.dtype), lse


def _k75_kernel(xn, wT, tgt, s, cap):
    if xn.device.type == "neuron" and _K75_HAS_NKI:
        return _hf_fwd(xn, wT, tgt, s, cap)
    return _hf_fwd_t(xn, wT, tgt, s, cap)


class _HFSoftcapCE(torch.autograd.Function):
    """--head-fused-nki: lm_head (bf16 weight cast, as Linear) + softcap + mean CE (ignore -1) on normed x [..., D]."""

    @staticmethod
    def forward(ctx, xn, weight, targets, cap):
        D = xn.shape[-1]
        x2 = xn.reshape(-1, D).contiguous()
        wb = weight.to(dtype=xn.dtype)
        t = targets.reshape(-1)
        valid = (t != -1).to(torch.float32)
        total = valid.sum()
        inv = torch.where(total == 0, torch.zeros_like(total), torch.ones_like(total) / total)
        s = (valid * inv).unsqueeze(-1).contiguous()
        tf = t.to(torch.float32).unsqueeze(-1).contiguous()
        draw, lse = _k75_kernel(x2, wb.t().contiguous(), tf, s, float(cap))
        zt = cap * torch.tanh((x2.float() * wb[t.clamp(min=0)].float()).sum(-1) / cap)
        loss = ((lse.squeeze(-1) - zt) * valid).sum() * inv
        ctx.save_for_backward(draw, x2, wb)
        ctx.shape, ctx.wdtype = xn.shape, weight.dtype
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        draw, x2, wb = ctx.saved_tensors
        gs = grad.to(draw.dtype)
        dx = draw.matmul(wb) * gs
        dw = draw.t().matmul(x2) * gs
        return dx.view(ctx.shape), dw.to(ctx.wdtype), None, None


def _k75_usable(m, x, loss_reduction) -> bool:
    n = x.numel() // x.shape[-1]
    w = m.lm_head.weight
    return (HEAD_FUSED and HEAD_CE_NKI and FIXED_CE and m.training and loss_reduction == "mean"
            and not m.config.byte_head_rank and w.shape[0] == m.config.vocab_size and n % 128 == 0
            and w.shape[0] % 512 == 0 and x.shape[-1] % 128 == 0)


def _k75_head(self, x, targets, loss_reduction: str, x_back=None):
    m = self.gpt
    if not _k75_usable(m, x, loss_reduction):
        return _qh_head(self, x, targets, loss_reduction, x_back)
    if x_back is not None:
        x = x - m.backout_lambda.to(x.dtype) * x_back
    x = norm(x, m.config.norm_eps)
    cap = getattr(m.config, "logit_softcap", LOGIT_SOFTCAP)
    return _HFSoftcapCE.apply(x, m.lm_head.weight, targets.reshape(-1), float(cap))


def k75_diag_head(device, rank, config) -> None:
    """--diag-head-fused (never trains): one micro-batch's head at production shape (x [12, 1024, 768] bf16, W [8192, 768]
    FP32, 10% masked targets), QH's path (norm -> Linear -> _QHSoftcapCE) against the fused one (norm -> _HFSoftcapCE),
    each compiled with the neuron backend as training compiles the head. Prints HFDIAG lines on rank 0: loss both ways,
    dx and dW rel_l2 fused vs QH, and the median forward+backward time of each."""
    if getattr(device, "type", None) != "neuron" or not (_K75_HAS_NKI and _QH_HAS_NKI):
        if rank == 0:
            print("HFDIAG skipped: needs a neuron device and nki", flush=True)
        return
    import torch_neuronx
    gen = torch.Generator().manual_seed(7575 + rank)
    b, t, D, V = 12, 1024, config.n_embd, config.vocab_size
    cap, eps = float(getattr(config, "logit_softcap", LOGIT_SOFTCAP)), config.norm_eps
    x = (torch.randn(b, t, D, generator=gen)).to(torch.bfloat16).to(device).requires_grad_(True)
    w = torch.nn.Parameter((torch.randn(V, D, generator=gen) * D ** -0.5).to(device))
    tg = torch.randint(0, V, (b * t,), generator=gen)
    tg[torch.rand(b * t, generator=gen) < 0.1] = -1
    tg = tg.to(device)

    def qh(x_, w_, t_):
        xn = norm(x_, eps)
        raw = F.linear(xn, w_.to(dtype=xn.dtype))
        return _QHSoftcapCE.apply(raw.reshape(-1, V).contiguous(), t_, cap)

    def fused(x_, w_, t_):
        return _HFSoftcapCE.apply(norm(x_, eps), w_, t_, cap)
    res = {}
    for name, f in (("qh", qh), ("fused", fused)):
        try:
            fc = torch.compile(f, backend="neuron", dynamic=False)

            def step():
                x.grad = None; w.grad = None
                loss = fc(x, w, tg)
                (loss * 0.5).backward()
                return loss
            loss = step(); torch_neuronx.synchronize(device)
            out = (float(loss.detach().cpu()), x.grad.detach().float().cpu(), w.grad.detach().float().cpu())
            ts = []
            for _ in range(10):
                torch_neuronx.synchronize(device); t0 = time.perf_counter()
                step(); torch_neuronx.synchronize(device); ts.append(time.perf_counter() - t0)
            res[name] = out + (sorted(ts)[5],)
        except Exception as e:
            res[name] = None
            if rank == 0:
                print(f"HFDIAG {name} failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
    if rank == 0 and res.get("qh") and res.get("fused"):
        (lq, dxq, dwq, tq), (lf, dxf, dwf, tf_) = res["qh"], res["fused"]
        rel = lambda a, b_: float((a - b_).norm() / b_.norm().clamp_min(1e-30))
        print(f"HFDIAG loss qh {lq:.6f} fused {lf:.6f} rel {abs(lf - lq) / max(abs(lq), 1e-30):.2e}", flush=True)
        print(f"HFDIAG grad rel_l2 fused vs qh: dx {rel(dxf, dxq):.2e} dW {rel(dwf, dwq):.2e}", flush=True)
        print(f"HFDIAG time fwd+bwd per micro-batch: qh {1000 * tq:.2f} ms fused {1000 * tf_:.2f} ms", flush=True)


def k75_install(head_fused: bool, diag: bool = False) -> None:
    global HEAD_FUSED, DIAG_HEAD_FUSED
    HEAD_FUSED, DIAG_HEAD_FUSED = bool(head_fused), bool(diag)
    if HEAD_FUSED:
        SplitCompiledGPT._head = _k75_head
# END K75 HEAD FUSED


# BEGIN K80 NKI ATTN FWD
NKI_ATTN_FWD = False
DIAG_ATTN_FWD = False
_K80_CALL = {}
_K80_ORIG = {}

# BEGIN BF ATTN FWD V2
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_attn_fwd(q, k, v, scale):
        P = 128
        KC = 512
        N, C = q.shape
        HD = 128
        VW = HD + 1
        NH = C // HD
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        o = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, 2, TT, VW), dtype=q.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 2, KC), dtype=q.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, TPC, 1), dtype=nl.float32, buffer=nl.sbuf)
        lcol = nl.ndarray((P, TPC, 1), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)
        s_ps = nl.ndarray((P, 2, KC), dtype=nl.float32, buffer=nl.psum)
        o_ps = nl.ndarray((P, TPC, 256), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=v_sb[:, :, :, HD:VW], value=1.0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=q[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=k[rows, hs])
                for t in nl.static_range(TT):
                    nisa.dma_copy(dst=v_sb[:, b, t, 0:HD], src=v[nl.ds(sq * T + t * P, P), hs])
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        nisa.nc_matmul(dst=s_ps[:, u, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=s_ps[:, u, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=o_ps[:, t, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=v_sb[:, b, j, :], accumulate=(j > 0))
                    for t in nl.static_range(TPC):
                        row = sq * T + c * KC + t * P
                        nisa.reciprocal(dst=rinv[:, t, :], data=o_ps[:, t, HD:VW])
                        nisa.activation(dst=o_sb[:, t, :], op=nl.copy, data=o_ps[:, t, nl.ds(0, HD)], scale=rinv[:, t, :])
                        nisa.dma_copy(dst=o[nl.ds(row, P), hs], src=o_sb[:, t, :])
                        nisa.activation(dst=lcol[:, t, :], op=nl.log, data=o_ps[:, t, HD:VW])
                        nisa.tensor_scalar(dst=lcol[:, t, :], data=lcol[:, t, :], op0=nl.add, operand0=16.0)
                        nisa.dma_copy(dst=lse[nl.ds(row, P), h:h + 1], src=lcol[:, t, :])
        return o, lse

    _BFATTN2_HAS_NKI = True
except Exception:
    _BFATTN2_HAS_NKI = False
# END BF ATTN FWD V2


def _k80_attn(q2, k2, v2, scale, T):
    """softmax(scale q k^T) v with the causal mask, per 128-wide head, token-major [N, C] in and out."""
    N, C = q2.shape
    if (NKI_ATTN_FWD and "attn" in _K80_CALL and q2.device.type == "neuron" and q2.dtype == torch.bfloat16 and T == 1024
            and C % 128 == 0 and N % T == 0):
        o, _ = _K80_CALL["attn"][_K80_CALL["grid"]](q2.contiguous(), k2.contiguous(), v2.contiguous(), scale)
        return o
    qh, kh, vh = (z.view(N // T, T, C // 128, 128).transpose(1, 2) for z in (q2, k2, v2))
    return F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=scale).transpose(1, 2).reshape(N, C)


def _k80_forward(x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w, wfc_w, wproj_w,
                 NH, eps, scale, doc=None):
    """_k46_forward with the attention and the XSA / gate epilogue in token layout (see the block header).
    K145: doc (doc_bounds [b, t, 3]) = document-masked attention, and the bounds saved for B3a."""
    dt = x.dtype
    b, t, C = x.shape
    D = C // NH
    N = b * t
    if doc is not None and (not NKI_ATTN_FWD or D != 128 or t % 128):
        raise RuntimeError("K145 --doc-mask on the NKI block path needs --nki-attn-fwd, 128-wide heads and T % 128 == 0")
    if not NKI_ATTN_FWD or D != 128:
        return _K80_ORIG["forward"](x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w,
                                    wfc_w, wproj_w, NH, eps, scale)
    xm = resid_w.to(dt) * x + skip_w.to(dt) * x0
    xn, r1 = _k46_norm(xm, eps)
    wf = torch.cat([w.to(dtype=dt) for w in (wq, wk, wv, wg, wm)], dim=0)
    ya = None
    if doc is None and _k140_ok(xn, t, C, D) and "glue_attn" in _K141_CALL and N % 2048 == 0:
        q, k, rq, rk, qn, kn, vr, vm, gl, ml, ya = _k141_glue_attn(xn, wq, wk, wv, wg, wm, mix_w, ve, cf, sf, b, t, C, NH,
                                                                  D, eps, scale)
    elif _k140_ok(xn, t, C, D):
        q, k, rq, rk, qn, kn, vr, vm, gl, ml = _k140_glue(xn, wq, wk, wv, wg, wm, mix_w, ve, cf, sf, b, t, C, NH, D, eps)
    else:
        fused = F.linear(xn, wf)
        parts = fused.split([C, C, C, NH, 1], dim=-1)
        qk = fused[..., :2 * C]
        qk = rotary_flat(qk, swap_halves(qk, D), cf, sf)
        q = qk[..., :C].reshape(b, t, NH, D)
        k = qk[..., C:].reshape(b, t, NH, D)
        vr = parts[2].reshape(b, t, NH, D)
        gl, ml = parts[3], parts[4]
        mix = mix_w.to(dt)
        vm = mix[0] * vr + mix[1] * ve.view(b, t, NH, D)
        qn, rq = _k46_norm(q, eps)
        kn, rk = _k46_norm(k, eps)
    db = None if doc is None else (doc if doc.dim() == 2 else _k145_layout(doc, b, t))
    if ya is None:
        ya = (_k80_attn(qn.reshape(N, C), kn.reshape(N, C), vm.reshape(N, C), scale, t) if db is None
              else _k145_attn(qn.reshape(N, C), kn.reshape(N, C), vm.reshape(N, C), db, scale, t)).view(b, t, NH, D)
    vn = _k8_normalize(vm)
    y = ya - (ya * vn).sum(dim=-1, keepdim=True) * vn
    y = y * (2.0 * torch.sigmoid(gl)).unsqueeze(-1)
    wo = wo_w.to(dtype=dt)
    x1 = xm + F.linear(y.reshape(b, t, C), wo)
    x2 = x1 + lam_w.to(dt) * (2.0 * torch.sigmoid(ml)) * memory
    xn2, r2 = _k46_norm(x2, eps)
    wfc, wproj = wfc_w.to(dtype=dt), wproj_w.to(dtype=dt)
    r, out = _k98_mlp(xn2, x2, wfc, wproj)
    tm = lambda z: z.reshape(N, -1).contiguous()
    saved = dict(x=tm(x), x0=tm(x0), ve=tm(ve), memory=tm(memory), cf=cf.reshape(t, 2 * C).contiguous(),
                 sf=sf.reshape(t, 2 * C).contiguous(), xm=tm(xm), r1=tm(r1), q=tm(q), k=tm(k), rq=tm(rq), rk=tm(rk),
                 vr=tm(vr), qn=tm(qn), kn=tm(kn), vm=tm(vm), ya=tm(ya), gl=tm(gl), ml=tm(ml),
                 x2=tm(x2), r2=tm(r2), r=tm(r), wf=wf, wo=wo, wfc=wfc, wproj=wproj,
                 lam=lam_w.to(dt).float().reshape(1, 1),
                 coefs=torch.cat((mix_w.reshape(2), resid_w.reshape(1), skip_w.reshape(1))).to(dt).float().reshape(1, 4))
    if db is not None:
        saved["db"] = db
    return out, saved


def k80_diag_attn(device, rank, config):
    """--diag-attn-fwd (never trains): see the block header."""
    global NKI_ATTN_FWD
    if getattr(device, "type", None) != "neuron" or "attn" not in _K80_CALL:
        if rank == 0:
            print("ATTNDIAG skipped: needs a neuron device and nki", flush=True)
        return None
    import torch_neuronx
    bf = torch.bfloat16
    C, T, scale = config.n_embd, 1024, 0.12
    NH = C // 128
    gen = torch.Generator().manual_seed(8080 + rank)
    call = _K80_CALL["attn"][_K80_CALL["grid"]]
    sdpa = torch.compile(lambda q, k, v: F.scaled_dot_product_attention(
        *(z.view(-1, T, NH, 128).transpose(1, 2) for z in (q, k, v)), is_causal=True, scale=scale).transpose(1, 2)
        .reshape(-1, C), backend="neuron", dynamic=False)
    mine = torch.compile(lambda q, k, v: call(q, k, v, scale)[0], backend="neuron", dynamic=False)
    for seqs in (12, 24):
        N = seqs * T
        hn = lambda z: (z.view(N, NH, 128) * torch.rsqrt(z.view(N, NH, 128).pow(2).mean(-1, keepdim=True) + 1e-6)).view(N, C)
        q = hn(torch.randn(N, C, generator=gen)).to(bf).to(device)
        k = hn(torch.randn(N, C, generator=gen)).to(bf).to(device)
        v = torch.randn(N, C, generator=gen).to(bf).to(device)
        res = {}
        for key, f in (("sdpa", sdpa), ("nki", mine)):
            try:
                out = f(q, k, v); torch_neuronx.synchronize(device)
                ts = []
                for _ in range(10):
                    torch_neuronx.synchronize(device)
                    t0 = time.perf_counter()
                    f(q, k, v)
                    torch_neuronx.synchronize(device)
                    ts.append(time.perf_counter() - t0)
                res[key] = (sorted(ts)[5], out.detach().float().cpu())
            except Exception as e:
                if rank == 0:
                    print(f"ATTNDIAG {key} N={N} failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
        if rank == 0 and "sdpa" in res and "nki" in res:
            a, bb = res["nki"][1], res["sdpa"][1]
            print(f"ATTNDIAG N={N}: sdpa {1000 * res['sdpa'][0]:.2f} ms, nki {1000 * res['nki'][0]:.2f} ms "
                  f"({res['sdpa'][0] / res['nki'][0]:.2f}x); nki vs sdpa rel_l2 "
                  f"{float((a - bb).norm() / bb.norm()):.2e} maxabs {float((a - bb).abs().max()):.2e}", flush=True)
    keep = NKI_ATTN_FWD
    try:
        for on in (False, True):
            NKI_ATTN_FWD = on
            if rank == 0:
                print(f"ATTNDIAG block check with --nki-attn-fwd {'on' if on else 'off'}:", flush=True)
            k51_diag_bbw2(device, rank, config)
    finally:
        NKI_ATTN_FWD = keep
    return None


def k80_install(nki_attn_fwd: bool, diag: bool) -> None:
    global NKI_ATTN_FWD, DIAG_ATTN_FWD, _k46_forward
    NKI_ATTN_FWD, DIAG_ATTN_FWD = bool(nki_attn_fwd), bool(diag)
    if not (NKI_ATTN_FWD or DIAG_ATTN_FWD):
        return
    if _k46_forward is not _k80_forward:
        _K80_ORIG["forward"] = _k46_forward
        _k46_forward = _k80_forward
    if _BFATTN2_HAS_NKI and "grid" in _K46_CALL and "attn" not in _K80_CALL:
        from torch_neuronx.nki_hop import wrap_nki
        _K80_CALL["grid"] = _K46_CALL["grid"]
        _K80_CALL["attn"] = wrap_nki(_bf_attn_fwd)
# END K80 NKI ATTN FWD


# BEGIN K84 NKI ATTN FIX
NKI_ATTN_FIX = False

# BEGIN BF ATTN FWD V4
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_attn_fwd4(q, k, v, scale):
        P = 128
        KC = 512
        N, C = q.shape
        HD = 128
        VW = HD + 1
        NH = C // HD
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        o = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, 2, TT, VW), dtype=q.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 2, KC), dtype=q.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        lse_sb = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)
        s0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        o0 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o1 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o2 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o3 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        sbufs = (s0, s1)
        obufs = (o0, o1, o2, o3)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=v_sb[:, :, :, HD:VW], value=1.0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=q[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=k[rows, hs])
                for t in nl.static_range(TT):
                    nisa.dma_copy(dst=v_sb[:, b, t, 0:HD], src=v[nl.ds(sq * T + t * P, P), hs])
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=v_sb[:, b, j, :], accumulate=(j > 0))
                    for t in nl.static_range(TPC):
                        row = sq * T + c * KC + t * P
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:VW])
                        nisa.tensor_scalar(dst=o_sb[:, t, :], data=obufs[t][:, nl.ds(0, HD)], op0=nl.multiply,
                                           operand0=rinv[:, h, qt:qt + 1])
                        nisa.dma_copy(dst=o[nl.ds(row, P), hs], src=o_sb[:, t, :])
            nisa.activation(dst=lse_sb, op=nl.log, data=rinv)
            nisa.tensor_scalar(dst=lse_sb, data=lse_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=16.0)
            for t in nl.static_range(TT):
                nisa.dma_copy(dst=lse[nl.ds(sq * T + t * P, P), :], src=lse_sb[:, :, t])
        return o, lse

    _BFATTN4_HAS_NKI = True
except Exception:
    _BFATTN4_HAS_NKI = False
# END BF ATTN FWD V4


def k84_install(fix: bool) -> None:
    global NKI_ATTN_FIX
    NKI_ATTN_FIX = bool(fix)
    if not NKI_ATTN_FIX or "grid" not in _K46_CALL or not _BFATTN4_HAS_NKI:
        return
    from torch_neuronx.nki_hop import wrap_nki
    call = wrap_nki(_bf_attn_fwd4)
    if "attn" in _K80_CALL:
        _K80_CALL["attn"] = call
# END K84 NKI ATTN FIX


# BEGIN K85 NKI BBW B3B7
NKI_BBW_B3B7 = False
DIAG_BBW_B3B7 = False
_K85_CALL = {}

# BEGIN BB QKV BWD V7
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_qkv_bwd7(dqn, dkn, dva, dvx, dgl, dml, dx1, q, k, rq, rk, vr, ve, cf, sf, xm, r1, x, x0, wf, coefs):
        P = 128
        N, C = dx1.shape
        NH = rq.shape[1]
        HD = C // NH
        HH = HD // 2
        F = wf.shape[0]
        T = cf.shape[0]
        TH = min(512, T)
        NSQ = N // T
        NHALF = T // TH
        TT = TH // P
        NT = N // P
        KC = C // P
        NF = (F + P - 1) // P
        FL = F - (NF - 1) * P
        FC = 512
        NFC = (F + FC - 1) // FC
        dx = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dx0 = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dve = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dwfT = nl.ndarray((C, F), dtype=nl.float32, buffer=nl.shared_hbm)
        s_m0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_m1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_sk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        dxm_o = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dvm_o = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        df_hbm = nl.ndarray((N, F), dtype=dx1.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        co = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
        am0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        am1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        ars = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        ask = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dvm_b = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        qs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        dqs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        f3 = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        c3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        dqk = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        cfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        t2 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        va = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vx = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vrs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        ves = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dvm = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        dve_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        df_sb = nl.ndarray((P, F), dtype=dx1.dtype, buffer=nl.sbuf)
        dfT = nl.ndarray((P, NF, TH), dtype=dx1.dtype, buffer=nl.sbuf)
        wf_sb = nl.ndarray((P, 2, C), dtype=wf.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KC, TH), dtype=nl.float32, buffer=nl.sbuf)
        xm_sb = nl.ndarray((P, TT, C), dtype=xm.dtype, buffer=nl.sbuf)
        r1_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dx1_sb = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        x0s = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxm = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o1 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o2 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xb = nl.ndarray((P, 2, C), dtype=dx1.dtype, buffer=nl.sbuf)
        fb = nl.ndarray((P, 2, FC), dtype=dx1.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC, FC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        tpb = nl.ndarray((P, 4, P), dtype=dx1.dtype, buffer=nl.psum)
        nisa.dma_copy(dst=co, src=coefs.ap(pattern=[[0, P], [1, 4]], offset=0))
        nisa.memset(dst=am0, value=0.0)
        nisa.memset(dst=am1, value=0.0)
        nisa.memset(dst=ars, value=0.0)
        nisa.memset(dst=ask, value=0.0)
        for sq in nl.sequential_range(NSQ):
            for half in nl.static_range(NHALF):
                base = sq * T + half * TH
                for t in nl.static_range(TT):
                    row = base + t * P
                    pos = half * TH + t * P
                    nisa.dma_copy(dst=qs[:, nl.ds(0, NH), :], src=q[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_copy(dst=qs[:, nl.ds(NH, NH), :], src=k[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(0, C)], src=dqn[:, nl.ds(row, P)])
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(C, C)], src=dkn[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=rs[:, nl.ds(0, NH), :], src=rq[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=rs[:, nl.ds(NH, NH), :], src=rk[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=cfs, src=cf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.dma_copy(dst=sfs, src=sf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.tensor_tensor(dst=f3, data1=dqs, data2=qs, op=nl.multiply)
                    nisa.tensor_reduce(dst=s3, op=nl.add, data=f3, axis=2, keepdims=True)
                    nisa.tensor_tensor(dst=c3, data1=rs, data2=rs, op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=c3, data=s3, op0=nl.multiply, operand0=-1.0 / HD, op1=nl.multiply, operand1=c3)
                    nisa.tensor_tensor(dst=f3, data1=qs, data2=c3.broadcast(2, HD), op=nl.multiply)
                    nisa.tensor_tensor(dst=f3, data1=f3, data2=dqs, op=nl.add)
                    nisa.tensor_tensor(dst=dqk, data1=f3, data2=rs.broadcast(2, HD), op=nl.multiply)
                    nisa.tensor_tensor(dst=t1.reshape((P, 2 * NH, HD)), data1=dqk, data2=cfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=t2.reshape((P, 2 * NH, HD)), data1=dqk, data2=sfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 0, :],
                                         data1=t1[:, :, 0, :], data2=t2[:, :, 1, :], op=nl.add)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 1, :],
                                         data1=t1[:, :, 1, :], data2=t2[:, :, 0, :], op=nl.add)
                    nisa.dma_transpose(dst=va, src=dva[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=vx, src=dvx[nl.ds(row, P), :])
                    nisa.dma_copy(dst=vrs, src=vr[nl.ds(row, P), :])
                    nisa.dma_copy(dst=ves, src=ve[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=dvm, data1=va, data2=vx, op=nl.add)
                    nisa.activation(dst=dvm_b, op=nl.copy, data=dvm)
                    nisa.dma_copy(dst=dvm_o[nl.ds(row, P), :], src=dvm_b)
                    nisa.activation(dst=df_sb[:, nl.ds(2 * C, C)], op=nl.copy, data=dvm, scale=co[:, 0:1])
                    nisa.activation(dst=dve_sb, op=nl.copy, data=dvm, scale=co[:, 1:2])
                    nisa.dma_copy(dst=dve[nl.ds(row, P), :], src=dve_sb)
                    nisa.tensor_tensor(dst=prod, data1=vrs, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=am0, data1=am0, data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=ves, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=am1, data1=am1, data2=part, op=nl.add)
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C, NH)], src=dgl[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C + NH, 1)], src=dml[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_hbm[nl.ds(row, P), :], src=df_sb)
                    for fk in nl.static_range(NF):
                        rows_fk = P if fk < NF - 1 else FL
                        qb = (t * NF + fk) % 4
                        nisa.nc_transpose(dst=tpb[nl.ds(0, rows_fk), qb, :], data=df_sb[:, nl.ds(fk * P, rows_fk)])
                        nisa.activation(dst=dfT[nl.ds(0, rows_fk), fk, nl.ds(t * P, P)], op=nl.copy,
                                        data=tpb[nl.ds(0, rows_fk), qb, :])
                    nisa.dma_copy(dst=xm_sb[:, t, :], src=xm[nl.ds(row, P), :])
                    nisa.dma_copy(dst=r1_sb[:, t, :], src=r1[nl.ds(row, P), :])
                    nisa.dma_copy(dst=dx1_sb[:, t, :], src=dx1[nl.ds(row, P), :])
                    nisa.activation(dst=xn_sb, op=nl.copy, data=xm_sb[:, t, :], scale=r1_sb[:, t, :])
                    nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb)
                for f in nl.static_range(NF):
                    b = f % 2
                    rows_f = P if f < NF - 1 else FL
                    nisa.dma_copy(dst=wf_sb[nl.ds(0, rows_f), b, :], src=wf[nl.ds(f * P, rows_f), :])
                    nisa.nc_matmul(dst=a0, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(0 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a1, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(1 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a2, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(2 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a3, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(3 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a4, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(4 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a5, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(5 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
                nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
                nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
                nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
                nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
                nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
                for t in nl.static_range(TT):
                    for kc in nl.static_range(KC):
                        qq = (t * KC + kc) % 4
                        nisa.nc_transpose(dst=tpf[:, qq, :], data=accf[:, kc, nl.ds(t * P, P)])
                        nisa.activation(dst=dxn[:, t, nl.ds(kc * P, P)], op=nl.copy, data=tpf[:, qq, :])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=xm_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=ssum, op=nl.add, data=gx, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rsq, data1=r1_sb[:, t, :], data2=r1_sb[:, t, :], op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=cc, data=ssum, op0=nl.multiply, operand0=-1.0 / C, op1=nl.multiply, operand1=rsq)
                    nisa.scalar_tensor_tensor(dst=tt, data=xm_sb[:, t, :], op0=nl.multiply, operand0=cc,
                                                op1=nl.add, operand1=dxn[:, t, :])
                    nisa.activation(dst=nb, op=nl.copy, data=tt, scale=r1_sb[:, t, :])
                    nisa.tensor_tensor(dst=dxm, data1=dx1_sb[:, t, :], data2=nb, op=nl.add)
                    nisa.dma_copy(dst=dxm_o[nl.ds(row, P), :], src=dxm)
                    nisa.activation(dst=o1, op=nl.copy, data=dxm, scale=co[:, 2:3])
                    nisa.dma_copy(dst=dx[nl.ds(row, P), :], src=o1)
                    nisa.activation(dst=o2, op=nl.copy, data=dxm, scale=co[:, 3:4])
                    nisa.dma_copy(dst=dx0[nl.ds(row, P), :], src=o2)
                    nisa.dma_copy(dst=xs, src=x[nl.ds(row, P), :])
                    nisa.dma_copy(dst=x0s, src=x0[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=prod, data1=xs, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ars, data1=ars, data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=x0s, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ask, data1=ask, data2=part, op=nl.add)
        for fc in nl.static_range(NFC):
            wd = FC if fc < NFC - 1 else F - (NFC - 1) * FC
            for i in nl.static_range(NT):
                b = i % 2
                nisa.dma_copy(dst=fb[:, b, nl.ds(0, wd)], src=df_hbm[nl.ds(i * P, P), nl.ds(fc * FC, wd)])
                nisa.dma_copy(dst=xb[:, b, :], src=xn_hbm[nl.ds(i * P, P), :])
                nisa.nc_matmul(dst=a0[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(0 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a1[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(1 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a2[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(2 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a3[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(3 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a4[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(4 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a5[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(5 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
            nisa.activation(dst=ob[:, 0, nl.ds(0, wd)], op=nl.copy, data=a0[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 1, nl.ds(0, wd)], op=nl.copy, data=a1[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 2, nl.ds(0, wd)], op=nl.copy, data=a2[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 3, nl.ds(0, wd)], op=nl.copy, data=a3[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 4, nl.ds(0, wd)], op=nl.copy, data=a4[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 5, nl.ds(0, wd)], op=nl.copy, data=a5[:, nl.ds(0, wd)])
            for kc in nl.static_range(KC):
                nisa.dma_copy(dst=dwfT[nl.ds(kc * P, P), nl.ds(fc * FC, wd)], src=ob[:, kc, nl.ds(0, wd)])
        nisa.dma_copy(dst=s_m0, src=am0)
        nisa.dma_copy(dst=s_m1, src=am1)
        nisa.dma_copy(dst=s_rs, src=ars)
        nisa.dma_copy(dst=s_sk, src=ask)
        return dx, dx0, dve, dwfT, s_m0, s_m1, s_rs, s_sk, df_hbm, xn_hbm, dxm_o, dvm_o

    _BBQ7_HAS_NKI = True
except Exception:
    _BBQ7_HAS_NKI = False
# END BB QKV BWD V7


# BEGIN BB QKV BWD V9
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_qkv_bwd9(dqn, dkn, dva, dvx, dgl, dml, dx1, q, k, rq, rk, vr, ve, cf, sf, xm, r1, x, x0, wf, coefs):
        P = 128
        N, C = dx1.shape
        NH = rq.shape[1]
        HD = C // NH
        HH = HD // 2
        F = wf.shape[0]
        T = cf.shape[0]
        TH = min(512, T)
        NSQ = N // T
        NHALF = T // TH
        TT = TH // P
        NT = N // P
        KC = C // P
        NF = (F + P - 1) // P
        FL = F - (NF - 1) * P
        FC = 512
        NFC = (F + FC - 1) // FC
        dx = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dx0 = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dve = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dwfT = nl.ndarray((C, F), dtype=nl.float32, buffer=nl.shared_hbm)
        s_m0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_m1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        s_sk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        dxm_o = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        dvm_o = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        df_hbm = nl.ndarray((N, F), dtype=dx1.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, C), dtype=dx1.dtype, buffer=nl.shared_hbm)
        co = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
        am0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        am1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        ars = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        ask = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dvm_b = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        qs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        dqs = nl.ndarray((P, 2 * NH, HD), dtype=dx1.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        f3 = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        c3 = nl.ndarray((P, 2 * NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        dqk = nl.ndarray((P, 2 * NH, HD), dtype=nl.float32, buffer=nl.sbuf)
        cfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, 2 * NH, HD), dtype=cf.dtype, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        t2 = nl.ndarray((P, 2 * NH, 2, HH), dtype=nl.float32, buffer=nl.sbuf)
        va = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vx = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        vrs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        ves = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dvm = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        dve_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        df_sb = nl.ndarray((P, F), dtype=dx1.dtype, buffer=nl.sbuf)
        dfT = nl.ndarray((P, NF, TH), dtype=dx1.dtype, buffer=nl.sbuf)
        wf_sb = nl.ndarray((P, 2, C), dtype=wf.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KC, TH), dtype=nl.float32, buffer=nl.sbuf)
        xm_sb = nl.ndarray((P, TT, C), dtype=xm.dtype, buffer=nl.sbuf)
        r1_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dx1_sb = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xs = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        x0s = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, C), dtype=dx1.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        dxm = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o1 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        o2 = nl.ndarray((P, C), dtype=dx1.dtype, buffer=nl.sbuf)
        xb = nl.ndarray((P, 2, C), dtype=dx1.dtype, buffer=nl.sbuf)
        fb = nl.ndarray((P, 2, FC), dtype=dx1.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC, FC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, FC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        tpb = nl.ndarray((P, 4, P), dtype=dx1.dtype, buffer=nl.psum)
        nisa.dma_copy(dst=co, src=coefs.ap(pattern=[[0, P], [1, 4]], offset=0))
        nisa.memset(dst=am0, value=0.0)
        nisa.memset(dst=am1, value=0.0)
        nisa.memset(dst=ars, value=0.0)
        nisa.memset(dst=ask, value=0.0)
        for sq in nl.sequential_range(NSQ):
            for half in nl.static_range(NHALF):
                base = sq * T + half * TH
                for t in nl.static_range(TT):
                    row = base + t * P
                    pos = half * TH + t * P
                    nisa.dma_copy(dst=qs[:, nl.ds(0, NH), :], src=q[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_copy(dst=qs[:, nl.ds(NH, NH), :], src=k[nl.ds(row, P), :].reshape((P, NH, HD)))
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(0, C)], src=dqn[:, nl.ds(row, P)])
                    nisa.dma_transpose(dst=dqs.reshape((P, 2 * C))[:, nl.ds(C, C)], src=dkn[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=rs[:, nl.ds(0, NH), :], src=rq[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=rs[:, nl.ds(NH, NH), :], src=rk[nl.ds(row, P), :].reshape((P, NH, 1)))
                    nisa.dma_copy(dst=cfs, src=cf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.dma_copy(dst=sfs, src=sf[nl.ds(pos, P), :].reshape((P, 2 * NH, HD)))
                    nisa.tensor_tensor(dst=f3, data1=dqs, data2=qs, op=nl.multiply)
                    nisa.tensor_reduce(dst=s3, op=nl.add, data=f3, axis=2, keepdims=True)
                    nisa.tensor_tensor(dst=c3, data1=rs, data2=rs, op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=c3, data=s3, op0=nl.multiply, operand0=-1.0 / HD, op1=nl.multiply, operand1=c3)
                    for hh in nl.static_range(2 * NH):
                        nisa.scalar_tensor_tensor(dst=f3[:, hh, :], data=qs[:, hh, :], op0=nl.multiply,
                                                  operand0=c3[:, hh, :], op1=nl.add, operand1=dqs[:, hh, :])
                        nisa.activation(dst=dqk[:, hh, :], op=nl.copy, data=f3[:, hh, :], scale=rs[:, hh, :])
                    nisa.tensor_tensor(dst=t1.reshape((P, 2 * NH, HD)), data1=dqk, data2=cfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=t2.reshape((P, 2 * NH, HD)), data1=dqk, data2=sfs, op=nl.multiply)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 0, :],
                                         data1=t1[:, :, 0, :], data2=t2[:, :, 1, :], op=nl.add)
                    nisa.tensor_tensor(dst=df_sb[:, nl.ds(0, 2 * C)].reshape((P, 2 * NH, 2, HH))[:, :, 1, :],
                                         data1=t1[:, :, 1, :], data2=t2[:, :, 0, :], op=nl.add)
                    nisa.dma_transpose(dst=va, src=dva[:, nl.ds(row, P)])
                    nisa.dma_copy(dst=vx, src=dvx[nl.ds(row, P), :])
                    nisa.dma_copy(dst=vrs, src=vr[nl.ds(row, P), :])
                    nisa.dma_copy(dst=ves, src=ve[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=dvm, data1=va, data2=vx, op=nl.add)
                    nisa.activation(dst=dvm_b, op=nl.copy, data=dvm)
                    nisa.dma_copy(dst=dvm_o[nl.ds(row, P), :], src=dvm_b)
                    nisa.activation(dst=df_sb[:, nl.ds(2 * C, C)], op=nl.copy, data=dvm, scale=co[:, 0:1])
                    nisa.activation(dst=dve_sb, op=nl.copy, data=dvm, scale=co[:, 1:2])
                    nisa.dma_copy(dst=dve[nl.ds(row, P), :], src=dve_sb)
                    nisa.tensor_tensor(dst=prod, data1=vrs, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=am0, data1=am0, data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=ves, data2=dvm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=am1, data1=am1, data2=part, op=nl.add)
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C, NH)], src=dgl[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_sb[:, nl.ds(3 * C + NH, 1)], src=dml[nl.ds(row, P), :])
                    nisa.dma_copy(dst=df_hbm[nl.ds(row, P), :], src=df_sb)
                    for fk in nl.static_range(NF):
                        rows_fk = P if fk < NF - 1 else FL
                        qb = (t * NF + fk) % 4
                        nisa.nc_transpose(dst=tpb[nl.ds(0, rows_fk), qb, :], data=df_sb[:, nl.ds(fk * P, rows_fk)])
                        nisa.activation(dst=dfT[nl.ds(0, rows_fk), fk, nl.ds(t * P, P)], op=nl.copy,
                                        data=tpb[nl.ds(0, rows_fk), qb, :])
                    nisa.dma_copy(dst=xm_sb[:, t, :], src=xm[nl.ds(row, P), :])
                    nisa.dma_copy(dst=r1_sb[:, t, :], src=r1[nl.ds(row, P), :])
                    nisa.dma_copy(dst=dx1_sb[:, t, :], src=dx1[nl.ds(row, P), :])
                    nisa.activation(dst=xn_sb, op=nl.copy, data=xm_sb[:, t, :], scale=r1_sb[:, t, :])
                    nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb)
                for f in nl.static_range(NF):
                    b = f % 2
                    rows_f = P if f < NF - 1 else FL
                    nisa.dma_copy(dst=wf_sb[nl.ds(0, rows_f), b, :], src=wf[nl.ds(f * P, rows_f), :])
                    nisa.nc_matmul(dst=a0, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(0 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a1, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(1 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a2, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(2 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a3, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(3 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a4, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(4 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                    nisa.nc_matmul(dst=a5, stationary=wf_sb[nl.ds(0, rows_f), b, nl.ds(5 * P, P)], moving=dfT[nl.ds(0, rows_f), f, :], accumulate=(f > 0))
                nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
                nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
                nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
                nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
                nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
                nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
                for t in nl.static_range(TT):
                    for kc in nl.static_range(KC):
                        qq = (t * KC + kc) % 4
                        nisa.nc_transpose(dst=tpf[:, qq, :], data=accf[:, kc, nl.ds(t * P, P)])
                        nisa.activation(dst=dxn[:, t, nl.ds(kc * P, P)], op=nl.copy, data=tpf[:, qq, :])
                for t in nl.static_range(TT):
                    row = base + t * P
                    nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=xm_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=ssum, op=nl.add, data=gx, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rsq, data1=r1_sb[:, t, :], data2=r1_sb[:, t, :], op=nl.multiply)
                    nisa.scalar_tensor_tensor(dst=cc, data=ssum, op0=nl.multiply, operand0=-1.0 / C, op1=nl.multiply, operand1=rsq)
                    nisa.scalar_tensor_tensor(dst=tt, data=xm_sb[:, t, :], op0=nl.multiply, operand0=cc,
                                                op1=nl.add, operand1=dxn[:, t, :])
                    nisa.activation(dst=nb, op=nl.copy, data=tt, scale=r1_sb[:, t, :])
                    nisa.tensor_tensor(dst=dxm, data1=dx1_sb[:, t, :], data2=nb, op=nl.add)
                    nisa.dma_copy(dst=dxm_o[nl.ds(row, P), :], src=dxm)
                    nisa.activation(dst=o1, op=nl.copy, data=dxm, scale=co[:, 2:3])
                    nisa.dma_copy(dst=dx[nl.ds(row, P), :], src=o1)
                    nisa.activation(dst=o2, op=nl.copy, data=dxm, scale=co[:, 3:4])
                    nisa.dma_copy(dst=dx0[nl.ds(row, P), :], src=o2)
                    nisa.dma_copy(dst=xs, src=x[nl.ds(row, P), :])
                    nisa.dma_copy(dst=x0s, src=x0[nl.ds(row, P), :])
                    nisa.tensor_tensor(dst=prod, data1=xs, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ars, data1=ars, data2=part, op=nl.add)
                    nisa.tensor_tensor(dst=prod, data1=x0s, data2=dxm, op=nl.multiply)
                    nisa.tensor_reduce(dst=part, op=nl.add, data=prod, axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=ask, data1=ask, data2=part, op=nl.add)
        for fc in nl.static_range(NFC):
            wd = FC if fc < NFC - 1 else F - (NFC - 1) * FC
            for i in nl.static_range(NT):
                b = i % 2
                nisa.dma_copy(dst=fb[:, b, nl.ds(0, wd)], src=df_hbm[nl.ds(i * P, P), nl.ds(fc * FC, wd)])
                nisa.dma_copy(dst=xb[:, b, :], src=xn_hbm[nl.ds(i * P, P), :])
                nisa.nc_matmul(dst=a0[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(0 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a1[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(1 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a2[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(2 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a3[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(3 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a4[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(4 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
                nisa.nc_matmul(dst=a5[:, nl.ds(0, wd)], stationary=xb[:, b, nl.ds(5 * P, P)], moving=fb[:, b, nl.ds(0, wd)], accumulate=(i > 0))
            nisa.activation(dst=ob[:, 0, nl.ds(0, wd)], op=nl.copy, data=a0[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 1, nl.ds(0, wd)], op=nl.copy, data=a1[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 2, nl.ds(0, wd)], op=nl.copy, data=a2[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 3, nl.ds(0, wd)], op=nl.copy, data=a3[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 4, nl.ds(0, wd)], op=nl.copy, data=a4[:, nl.ds(0, wd)])
            nisa.activation(dst=ob[:, 5, nl.ds(0, wd)], op=nl.copy, data=a5[:, nl.ds(0, wd)])
            for kc in nl.static_range(KC):
                nisa.dma_copy(dst=dwfT[nl.ds(kc * P, P), nl.ds(fc * FC, wd)], src=ob[:, kc, nl.ds(0, wd)])
        nisa.dma_copy(dst=s_m0, src=am0)
        nisa.dma_copy(dst=s_m1, src=am1)
        nisa.dma_copy(dst=s_rs, src=ars)
        nisa.dma_copy(dst=s_sk, src=ask)
        return dx, dx0, dve, dwfT, s_m0, s_m1, s_rs, s_sk, df_hbm, xn_hbm, dxm_o, dvm_o

    _BBQ9_HAS_NKI = True
except Exception:
    _BBQ9_HAS_NKI = False
# END BB QKV BWD V9


# BEGIN K136 NKI BBW B3B9
NKI_BBW_B3B9 = False
_K136_CALL = {}


def k136_install(on: bool) -> None:
    global NKI_BBW_B3B9
    NKI_BBW_B3B9 = bool(on)
    if not NKI_BBW_B3B9 or "b3b5" not in _K46_CALL:
        return
    if not _BBQ9_HAS_NKI:
        raise RuntimeError("--nki-bbw-b3b9: the B3b v9 program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K136_CALL["b3b9"] = wrap_nki(_bb_qkv_bwd9)
    _K46_CALL["b3b5"] = _K136_CALL["b3b9"]
# END K136 NKI BBW B3B9


def k85_diag(device, rank, config):
    """--diag-bbw-b3b7 (never trains): see the block header."""
    if "b3b7" not in _K85_CALL or "b3b5" not in _K46_CALL:
        if rank == 0:
            print("B3B7DIAG skipped: needs a neuron device, nki and --nki-block-bwd3", flush=True)
        return None
    keep = _K46_CALL["b3b5"]
    try:
        for on in (False, True):
            _K46_CALL["b3b5"] = _K85_CALL["b3b7"] if on else _K85_CALL["b3b5_prev"]
            if rank == 0:
                print(f"B3B7DIAG block check with B3b {'v7' if on else 'v5'}:", flush=True)
            k51_diag_bbw2(device, rank, config)
    finally:
        _K46_CALL["b3b5"] = keep
    return None


def k85_install(b3b7: bool, diag: bool) -> None:
    global NKI_BBW_B3B7, DIAG_BBW_B3B7
    NKI_BBW_B3B7, DIAG_BBW_B3B7 = bool(b3b7), bool(diag)
    if not (NKI_BBW_B3B7 or DIAG_BBW_B3B7) or "b3b5" not in _K46_CALL:
        return
    if not _BBQ7_HAS_NKI:
        raise RuntimeError("--nki-bbw-b3b7: the B3b v7 program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K85_CALL["b3b5_prev"] = _K46_CALL["b3b5"]
    _K85_CALL["b3b7"] = wrap_nki(_bb_qkv_bwd7)
    if NKI_BBW_B3B7:
        _K46_CALL["b3b5"] = _K85_CALL["b3b7"]
# END K85 NKI BBW B3B7


# BEGIN K86 NKI BBW F8E
NKI_BBW_F8E = False
DIAG_BBW_F8E = False
_K86_CALL = {}

# BEGIN BB MLP BWD F8E
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_mlp_bwd_f8e(g, x2, r2, r, wfc, wproj):
        P = 128
        HC = 512
        N, D = g.shape
        H = r.shape[1]
        TH = min(512, N)
        NHS = N // TH
        TT = TH // P
        NT = N // P
        KD = D // P
        NC = H // HC
        HTOT = H // P
        dx2 = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        dwproj = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dwfcT = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dh_hbm = nl.ndarray((N, H), dtype=g.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        g8_hbm = nl.ndarray((N, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        xn8_hbm = nl.ndarray((N, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wfc_sb = nl.ndarray((P, 2, D), dtype=wfc.dtype, buffer=nl.sbuf)
        g_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        x_sb = nl.ndarray((P, TT, D), dtype=x2.dtype, buffer=nl.sbuf)
        r2_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        q8x = nl.ndarray((P, TT, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        q8g = nl.ndarray((P, TT, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        gT = nl.ndarray((P, KD, TH), dtype=g.dtype, buffer=nl.sbuf)
        wp_sb = nl.ndarray((P, 2, KD, HC), dtype=wproj.dtype, buffer=nl.sbuf)
        r_sb = nl.ndarray((P, 2, TT, HC), dtype=r.dtype, buffer=nl.sbuf)
        ds2 = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dh_sb = nl.ndarray((P, 2, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dha = nl.ndarray((P, TT, HC), dtype=nl.float32, buffer=nl.sbuf)
        dhT = nl.ndarray((P, 2, TH), dtype=g.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        out_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        ga = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        pr = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        pd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        gmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sqr = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        sg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        srt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dq0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dq1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rb = nl.ndarray((P, 3, 2, HC), dtype=r.dtype, buffer=nl.sbuf)
        mv8 = nl.ndarray((P, 3, 2, HC), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        st8 = nl.ndarray((P, 3, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        ob = nl.ndarray((P, KD, HC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        ds0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=gmx, value=0.0)
        nisa.memset(dst=rmx, value=0.0)
        nisa.memset(dst=dmx, value=0.0)
        for i in nl.sequential_range(NT):
            nisa.dma_copy(dst=g_sb[:, 0, :], src=g[nl.ds(i * P, P), :])
            nisa.activation(dst=ga, op=nl.abs, data=g_sb[:, 0, :])
            nisa.tensor_reduce(dst=part, op=nl.maximum, data=ga, axis=1, keepdims=True)
            nisa.tensor_tensor(dst=gmx, data1=gmx, data2=part, op=nl.maximum)
        nisa.tensor_copy(dst=sqr, src=gmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 0, :], data=sqr)
        nisa.tensor_reduce(dst=gmx, op=nl.maximum, data=tpf[:, 0, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=gmx, data=gmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=sg, data=gmx)
        nisa.tensor_scalar(dst=sg, data=sg, op0=nl.multiply, operand0=224.0)
        for hs in nl.sequential_range(NHS):
            base = hs * TH
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.dma_copy(dst=g_sb[:, t, :], src=g[nl.ds(row, P), :])
                nisa.dma_copy(dst=x_sb[:, t, :], src=x2[nl.ds(row, P), :])
                nisa.dma_copy(dst=r2_sb[:, t, :], src=r2[nl.ds(row, P), :])
                nisa.tensor_scalar(dst=xn_sb[:, t, :], data=x_sb[:, t, :], op0=nl.multiply, operand0=r2_sb[:, t, :])
                nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb[:, t, :])
                nisa.activation(dst=q8x[:, t, :], op=nl.copy, data=xn_sb[:, t, :], scale=7.0)
                nisa.dma_copy(dst=xn8_hbm[nl.ds(row, P), :], src=q8x[:, t, :])
                nisa.activation(dst=q8g[:, t, :], op=nl.copy, data=g_sb[:, t, :], scale=sg)
                nisa.dma_copy(dst=g8_hbm[nl.ds(row, P), :], src=q8g[:, t, :])
            for kd in nl.static_range(KD):
                nisa.dma_transpose(dst=gT[:, kd, :], src=g[nl.ds(base, TH), nl.ds(kd * P, P)])
            for c in nl.static_range(NC):
                wb = c % 2
                nisa.dma_copy(dst=wp_sb[:, wb, :, :], src=wproj.ap(pattern=[[H, P], [P * H, KD], [1, HC]], offset=c * HC))
                rbf = c % 2
                nisa.dma_copy(dst=r_sb[:, rbf, :, :], src=r.ap(pattern=[[H, P], [P * H, TT], [1, HC]],
                                                              offset=base * H + c * HC))
                for t in nl.static_range(TT):
                    row = base + t * P
                    for kd in nl.static_range(KD):
                        nisa.nc_matmul(dst=ds0, stationary=gT[:, kd, nl.ds(t * P, P)], moving=wp_sb[:, wb, kd, :],
                                       accumulate=(kd > 0))
                    nisa.activation(dst=ds2[:, t, :], op=nl.copy, data=ds0, scale=2.0)
                    nisa.tensor_tensor(dst=dh_sb[:, rbf, t, :], data1=ds2[:, t, :], data2=r_sb[:, rbf, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=pr[:, t, :], op=nl.maximum, data=r_sb[:, rbf, t, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rmx, data1=rmx, data2=pr[:, t, :], op=nl.maximum)
                    nisa.activation(dst=dha[:, t, :], op=nl.abs, data=dh_sb[:, rbf, t, :])
                    nisa.tensor_reduce(dst=pd[:, t, :], op=nl.maximum, data=dha[:, t, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=dmx, data1=dmx, data2=pd[:, t, :], op=nl.maximum)
                nisa.dma_copy(dst=dh_hbm.ap(pattern=[[H, P], [P * H, TT], [1, HC]], offset=base * H + c * HC),
                              src=dh_sb[:, rbf, :, :])
            for h in nl.static_range(HTOT):
                hb = h % 2
                nisa.dma_transpose(dst=dhT[:, hb, :], src=dh_hbm[nl.ds(base, TH), nl.ds(h * P, P)])
                nisa.dma_copy(dst=wfc_sb[:, hb, :], src=wfc[nl.ds(h * P, P), :])
                nisa.nc_matmul(dst=a0, stationary=wfc_sb[:, hb, nl.ds(0 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a1, stationary=wfc_sb[:, hb, nl.ds(1 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a2, stationary=wfc_sb[:, hb, nl.ds(2 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a3, stationary=wfc_sb[:, hb, nl.ds(3 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a4, stationary=wfc_sb[:, hb, nl.ds(4 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
                nisa.nc_matmul(dst=a5, stationary=wfc_sb[:, hb, nl.ds(5 * P, P)], moving=dhT[:, hb, :], accumulate=(h > 0))
            nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0)
            nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1)
            nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2)
            nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3)
            nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4)
            nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5)
            for t in nl.static_range(TT):
                for kd in nl.static_range(KD):
                    q = (t * KD + kd) % 4
                    nisa.nc_transpose(dst=tpf[:, q, :], data=accf[:, kd, nl.ds(t * P, P)])
                    nisa.activation(dst=dxn[:, t, nl.ds(kd * P, P)], op=nl.copy, data=tpf[:, q, :])
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=x_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=ssum[:, t, :], op=nl.add, data=gx, axis=1, keepdims=True)
                nisa.tensor_tensor(dst=rsq[:, t, :], data1=r2_sb[:, t, :], data2=r2_sb[:, t, :], op=nl.multiply)
                nisa.scalar_tensor_tensor(dst=cc[:, t, :], data=ssum[:, t, :], op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rsq[:, t, :])
                nisa.scalar_tensor_tensor(dst=tt, data=x_sb[:, t, :], op0=nl.multiply, operand0=cc[:, t, :],
                                          op1=nl.add, operand1=dxn[:, t, :])
                nisa.activation(dst=nb[:, t, :], op=nl.copy, data=tt, scale=r2_sb[:, t, :])
                nisa.tensor_tensor(dst=out_sb[:, t, :], data1=g_sb[:, t, :], data2=nb[:, t, :], op=nl.add)
                nisa.dma_copy(dst=dx2[nl.ds(row, P), :], src=out_sb[:, t, :])
        nisa.tensor_copy(dst=sqr, src=rmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 1, :], data=sqr)
        nisa.tensor_reduce(dst=rmx, op=nl.maximum, data=tpf[:, 1, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=rmx, data=rmx, op0=nl.maximum, operand0=1e-30)
        nisa.tensor_copy(dst=sqr, src=dmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 2, :], data=sqr)
        nisa.tensor_reduce(dst=dmx, op=nl.maximum, data=tpf[:, 2, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=dmx, data=dmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=srt, data=rmx)
        nisa.tensor_scalar(dst=srt, data=srt, op0=nl.multiply, operand0=14.966629547095765)
        nisa.reciprocal(dst=sd, data=dmx)
        nisa.tensor_scalar(dst=sd, data=sd, op0=nl.multiply, operand0=224.0)
        nisa.tensor_tensor(dst=tmp, data1=rmx, data2=rmx, op=nl.multiply)
        nisa.tensor_tensor(dst=dq0, data1=tmp, data2=gmx, op=nl.multiply)
        nisa.tensor_scalar(dst=dq0, data=dq0, op0=nl.multiply, operand0=1.0 / (224.0 * 224.0))
        nisa.tensor_scalar(dst=dq1, data=dmx, op0=nl.multiply, operand0=1.0 / (7.0 * 224.0))
        for w in nl.static_range(2):
            for c in nl.static_range(NC):
                for ii in nl.static_range(NT // 2):
                    bb = ii % 3
                    row0 = 2 * ii * P
                    if w == 0:
                        nisa.dma_copy(dst=rb[:, bb, :, :], src=r.ap(pattern=[[H, P], [P * H, 2], [1, HC]],
                                                                    offset=row0 * H + c * HC))
                        nisa.dma_copy(dst=st8[:, bb, :, :], src=g8_hbm.ap(pattern=[[D, P], [P * D, 2], [1, D]],
                                                                          offset=row0 * D))
                    else:
                        nisa.dma_copy(dst=rb[:, bb, :, :], src=dh_hbm.ap(pattern=[[H, P], [P * H, 2], [1, HC]],
                                                                         offset=row0 * H + c * HC))
                        nisa.dma_copy(dst=st8[:, bb, :, :], src=xn8_hbm.ap(pattern=[[D, P], [P * D, 2], [1, D]],
                                                                           offset=row0 * D))
                    if w == 0:
                        nisa.activation(dst=mv8[:, bb, :, :], op=nl.square, data=rb[:, bb, :, :], scale=srt)
                    else:
                        nisa.activation(dst=mv8[:, bb, :, :], op=nl.copy, data=rb[:, bb, :, :], scale=sd)
                    nisa.nc_matmul(dst=a0, stationary=st8[:, bb, :, nl.ds(0 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a1, stationary=st8[:, bb, :, nl.ds(1 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a2, stationary=st8[:, bb, :, nl.ds(2 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a3, stationary=st8[:, bb, :, nl.ds(3 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a4, stationary=st8[:, bb, :, nl.ds(4 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a5, stationary=st8[:, bb, :, nl.ds(5 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                dq = dq0 if w == 0 else dq1
                nisa.activation(dst=ob[:, 0, :], op=nl.copy, data=a0, scale=dq)
                nisa.activation(dst=ob[:, 1, :], op=nl.copy, data=a1, scale=dq)
                nisa.activation(dst=ob[:, 2, :], op=nl.copy, data=a2, scale=dq)
                nisa.activation(dst=ob[:, 3, :], op=nl.copy, data=a3, scale=dq)
                nisa.activation(dst=ob[:, 4, :], op=nl.copy, data=a4, scale=dq)
                nisa.activation(dst=ob[:, 5, :], op=nl.copy, data=a5, scale=dq)
                for kd in nl.static_range(KD):
                    if w == 0:
                        nisa.dma_copy(dst=dwproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
                    else:
                        nisa.dma_copy(dst=dwfcT[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
        return dx2, dwproj, dwfcT, dh_hbm, xn_hbm

    _BBF8E_HAS_NKI = True
except Exception:
    _BBF8E_HAS_NKI = False
# END BB MLP BWD F8E


def k86_diag(device, rank, config):
    """--diag-bbw-f8e (never trains): see the block header."""
    if "b1_f8e" not in _K86_CALL:
        if rank == 0:
            print("F8EDIAG skipped: needs a neuron device, nki and --nki-bbw-fp8b", flush=True)
        return None
    keep = _K46_CALL["b1"]
    try:
        for on in (False, True):
            _K46_CALL["b1"] = _K86_CALL["b1_f8e"] if on else _K86_CALL["b1_prev"]
            if rank == 0:
                print(f"F8EDIAG block check with B1 {'f8e' if on else 'f8b'}:", flush=True)
            k51_diag_bbw2(device, rank, config)
    finally:
        _K46_CALL["b1"] = keep
    return None


def k86_install(f8e: bool, diag: bool) -> None:
    global NKI_BBW_F8E, DIAG_BBW_F8E
    NKI_BBW_F8E, DIAG_BBW_F8E = bool(f8e), bool(diag)
    if not (NKI_BBW_F8E or DIAG_BBW_F8E) or "grid" not in _K46_CALL:
        return
    if not _BBF8E_HAS_NKI:
        raise RuntimeError("--nki-bbw-f8e: the B1 f8e program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K86_CALL["b1_prev"] = _K46_CALL["b1"]
    _K86_CALL["b1_f8e"] = wrap_nki(_bb_mlp_bwd_f8e)
    if NKI_BBW_F8E:
        _K46_CALL["b1"] = _K86_CALL["b1_f8e"]
# END K86 NKI BBW F8E


# BEGIN K101 NKI BBW F8X
NKI_BBW_F8X = False
DIAG_BBW_F8X = False
_K101_CALL = {}

# BEGIN BB MLP BWD F8X
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_mlp_bwd_f8x(g, x2, r2, r, wfc, wproj):
        P = 128
        HC = 512
        N, D = g.shape
        H = r.shape[1]
        TH = min(512, N)
        NHS = N // TH
        TT = TH // P
        NT = N // P
        KD = D // P
        NC = H // HC
        HTOT = H // P
        dx2 = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        dwproj = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dwfcT = nl.ndarray((D, H), dtype=nl.float32, buffer=nl.shared_hbm)
        dh_hbm = nl.ndarray((N, H), dtype=g.dtype, buffer=nl.shared_hbm)
        xn_hbm = nl.ndarray((N, D), dtype=g.dtype, buffer=nl.shared_hbm)
        g8_hbm = nl.ndarray((N, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        xn8_hbm = nl.ndarray((N, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wp8_hbm = nl.ndarray((D, H), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wf8_hbm = nl.ndarray((H, D), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wrow = nl.ndarray((P, H), dtype=wproj.dtype, buffer=nl.sbuf)
        w8row = nl.ndarray((P, H), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        wjunk = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        frow = nl.ndarray((P, D), dtype=wfc.dtype, buffer=nl.sbuf)
        f8row = nl.ndarray((P, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        wpmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wfmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wpart = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        swp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        swf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dsq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dmc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sdh = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dxq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        gT8 = nl.ndarray((P, KD, TH), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        wp8_sb = nl.ndarray((P, 2, KD, HC), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        wf8_sb = nl.ndarray((P, 2, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        dhT8 = nl.ndarray((P, 2, 2, TH), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        g_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        x_sb = nl.ndarray((P, TT, D), dtype=x2.dtype, buffer=nl.sbuf)
        r2_sb = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        xn_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        q8x = nl.ndarray((P, TT, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        q8g = nl.ndarray((P, TT, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        gT = nl.ndarray((P, KD, TH), dtype=g.dtype, buffer=nl.sbuf)
        r_sb = nl.ndarray((P, 2, TT, HC), dtype=r.dtype, buffer=nl.sbuf)
        ds2 = nl.ndarray((P, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dh_sb = nl.ndarray((P, 2, TT, HC), dtype=g.dtype, buffer=nl.sbuf)
        dha = nl.ndarray((P, TT, HC), dtype=nl.float32, buffer=nl.sbuf)
        dhT = nl.ndarray((P, 2, TH), dtype=g.dtype, buffer=nl.sbuf)
        accf = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        dxn = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        gx = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        rsq = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        tt = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        out_sb = nl.ndarray((P, TT, D), dtype=g.dtype, buffer=nl.sbuf)
        ga = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        part = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        pr = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        pd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        gmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sqr = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        sg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        srt = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dq0 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dq1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rb = nl.ndarray((P, 3, 2, HC), dtype=r.dtype, buffer=nl.sbuf)
        mv8 = nl.ndarray((P, 3, 2, HC), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        st8 = nl.ndarray((P, 3, 2, D), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        ob = nl.ndarray((P, KD, HC), dtype=nl.float32, buffer=nl.sbuf)
        a0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a1 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a2 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a3 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a4 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        a5 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        ds0 = nl.ndarray((P, HC), dtype=nl.float32, buffer=nl.psum)
        tpf = nl.ndarray((P, 4, P), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=gmx, value=0.0)
        nisa.memset(dst=rmx, value=0.0)
        nisa.memset(dst=dmx, value=0.0)
        for i in nl.sequential_range(NT):
            nisa.dma_copy(dst=g_sb[:, 0, :], src=g[nl.ds(i * P, P), :])
            nisa.activation(dst=ga, op=nl.abs, data=g_sb[:, 0, :])
            nisa.tensor_reduce(dst=part, op=nl.maximum, data=ga, axis=1, keepdims=True)
            nisa.tensor_tensor(dst=gmx, data1=gmx, data2=part, op=nl.maximum)
        nisa.tensor_copy(dst=sqr, src=gmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 0, :], data=sqr)
        nisa.tensor_reduce(dst=gmx, op=nl.maximum, data=tpf[:, 0, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=gmx, data=gmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=sg, data=gmx)
        nisa.tensor_scalar(dst=sg, data=sg, op0=nl.multiply, operand0=224.0)
        nisa.memset(dst=wpmx, value=0.0)
        nisa.memset(dst=wfmx, value=0.0)
        for i in nl.static_range(KD):
            nisa.dma_copy(dst=wrow, src=wproj[nl.ds(i * P, P), :])
            nisa.activation(dst=wjunk, op=nl.abs, data=wrow)
            nisa.tensor_reduce(dst=wpart, op=nl.maximum, data=wjunk, axis=1, keepdims=True)
            nisa.tensor_tensor(dst=wpmx, data1=wpmx, data2=wpart, op=nl.maximum)
        for i in nl.sequential_range(HTOT):
            nisa.dma_copy(dst=frow, src=wfc[nl.ds(i * P, P), :])
            nisa.activation(dst=wjunk[:, nl.ds(0, D)], op=nl.abs, data=frow)
            nisa.tensor_reduce(dst=wpart, op=nl.maximum, data=wjunk[:, nl.ds(0, D)], axis=1, keepdims=True)
            nisa.tensor_tensor(dst=wfmx, data1=wfmx, data2=wpart, op=nl.maximum)
        nisa.tensor_copy(dst=sqr, src=wpmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 1, :], data=sqr)
        nisa.tensor_reduce(dst=wpmx, op=nl.maximum, data=tpf[:, 1, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=wpmx, data=wpmx, op0=nl.maximum, operand0=1e-30)
        nisa.tensor_copy(dst=sqr, src=wfmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 2, :], data=sqr)
        nisa.tensor_reduce(dst=wfmx, op=nl.maximum, data=tpf[:, 2, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=wfmx, data=wfmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=swp, data=wpmx)
        nisa.tensor_scalar(dst=swp, data=swp, op0=nl.multiply, operand0=224.0)
        nisa.reciprocal(dst=swf, data=wfmx)
        nisa.tensor_scalar(dst=swf, data=swf, op0=nl.multiply, operand0=224.0)
        nisa.tensor_tensor(dst=dsq, data1=gmx, data2=wpmx, op=nl.multiply)
        nisa.tensor_scalar(dst=dsq, data=dsq, op0=nl.multiply, operand0=2.0 / (224.0 * 224.0))
        for i in nl.static_range(KD):
            nisa.dma_copy(dst=wrow, src=wproj[nl.ds(i * P, P), :])
            nisa.activation(dst=w8row, op=nl.copy, data=wrow, scale=swp)
            nisa.dma_copy(dst=wp8_hbm[nl.ds(i * P, P), :], src=w8row)
        for i in nl.sequential_range(HTOT):
            nisa.dma_copy(dst=frow, src=wfc[nl.ds(i * P, P), :])
            nisa.activation(dst=f8row, op=nl.copy, data=frow, scale=swf)
            nisa.dma_copy(dst=wf8_hbm[nl.ds(i * P, P), :], src=f8row)
        for hs in nl.sequential_range(NHS):
            base = hs * TH
            nisa.memset(dst=dmc, value=0.0)
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.dma_copy(dst=g_sb[:, t, :], src=g[nl.ds(row, P), :])
                nisa.dma_copy(dst=x_sb[:, t, :], src=x2[nl.ds(row, P), :])
                nisa.dma_copy(dst=r2_sb[:, t, :], src=r2[nl.ds(row, P), :])
                nisa.tensor_scalar(dst=xn_sb[:, t, :], data=x_sb[:, t, :], op0=nl.multiply, operand0=r2_sb[:, t, :])
                nisa.dma_copy(dst=xn_hbm[nl.ds(row, P), :], src=xn_sb[:, t, :])
                nisa.activation(dst=q8x[:, t, :], op=nl.copy, data=xn_sb[:, t, :], scale=7.0)
                nisa.dma_copy(dst=xn8_hbm[nl.ds(row, P), :], src=q8x[:, t, :])
                nisa.activation(dst=q8g[:, t, :], op=nl.copy, data=g_sb[:, t, :], scale=sg)
                nisa.dma_copy(dst=g8_hbm[nl.ds(row, P), :], src=q8g[:, t, :])
            for kd in nl.static_range(KD):
                nisa.dma_transpose(dst=gT[:, kd, :], src=g[nl.ds(base, TH), nl.ds(kd * P, P)])
            nisa.activation(dst=gT8, op=nl.copy, data=gT, scale=sg)
            for c in nl.static_range(NC):
                wb = c % 2
                nisa.dma_copy(dst=wp8_sb[:, wb, :, :], src=wp8_hbm.ap(pattern=[[H, P], [P * H, KD], [1, HC]], offset=c * HC))
                rbf = c % 2
                nisa.dma_copy(dst=r_sb[:, rbf, :, :], src=r.ap(pattern=[[H, P], [P * H, TT], [1, HC]],
                                                              offset=base * H + c * HC))
                for t in nl.static_range(TT):
                    row = base + t * P
                    for j in nl.static_range(KD // 2):
                        nisa.nc_matmul(dst=ds0, stationary=gT8[:, nl.ds(2 * j, 2), nl.ds(t * P, P)],
                                       moving=wp8_sb[:, wb, nl.ds(2 * j, 2), :], accumulate=(j > 0),
                                       perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.activation(dst=ds2[:, t, :], op=nl.copy, data=ds0, scale=dsq)
                    nisa.tensor_tensor(dst=dh_sb[:, rbf, t, :], data1=ds2[:, t, :], data2=r_sb[:, rbf, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=pr[:, t, :], op=nl.maximum, data=r_sb[:, rbf, t, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=rmx, data1=rmx, data2=pr[:, t, :], op=nl.maximum)
                    nisa.activation(dst=dha[:, t, :], op=nl.abs, data=dh_sb[:, rbf, t, :])
                    nisa.tensor_reduce(dst=pd[:, t, :], op=nl.maximum, data=dha[:, t, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=dmx, data1=dmx, data2=pd[:, t, :], op=nl.maximum)
                    nisa.tensor_tensor(dst=dmc, data1=dmc, data2=pd[:, t, :], op=nl.maximum)
                nisa.dma_copy(dst=dh_hbm.ap(pattern=[[H, P], [P * H, TT], [1, HC]], offset=base * H + c * HC),
                              src=dh_sb[:, rbf, :, :])
            nisa.tensor_copy(dst=sqr, src=dmc.broadcast(1, P))
            nisa.nc_transpose(dst=tpf[:, 3, :], data=sqr)
            nisa.tensor_reduce(dst=dmc, op=nl.maximum, data=tpf[:, 3, :], axis=1, keepdims=True)
            nisa.tensor_scalar(dst=dmc, data=dmc, op0=nl.maximum, operand0=1e-30)
            nisa.reciprocal(dst=sdh, data=dmc)
            nisa.tensor_scalar(dst=sdh, data=sdh, op0=nl.multiply, operand0=224.0)
            nisa.tensor_tensor(dst=dxq, data1=dmc, data2=wfmx, op=nl.multiply)
            nisa.tensor_scalar(dst=dxq, data=dxq, op0=nl.multiply, operand0=1.0 / (224.0 * 224.0))
            for pp in nl.static_range(HTOT // 2):
                pb = pp % 2
                for j in nl.static_range(2):
                    h = 2 * pp + j
                    nisa.dma_transpose(dst=dhT[:, j, :], src=dh_hbm[nl.ds(base, TH), nl.ds(h * P, P)])
                    nisa.activation(dst=dhT8[:, pb, j, :], op=nl.copy, data=dhT[:, j, :], scale=sdh)
                nisa.dma_copy(dst=wf8_sb[:, pb, :, :], src=wf8_hbm.ap(pattern=[[D, P], [P * D, 2], [1, D]],
                                                                      offset=2 * pp * P * D))
                nisa.nc_matmul(dst=a0, stationary=wf8_sb[:, pb, :, nl.ds(0 * P, P)], moving=dhT8[:, pb, :, :],
                               accumulate=(pp > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.nc_matmul(dst=a1, stationary=wf8_sb[:, pb, :, nl.ds(1 * P, P)], moving=dhT8[:, pb, :, :],
                               accumulate=(pp > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.nc_matmul(dst=a2, stationary=wf8_sb[:, pb, :, nl.ds(2 * P, P)], moving=dhT8[:, pb, :, :],
                               accumulate=(pp > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.nc_matmul(dst=a3, stationary=wf8_sb[:, pb, :, nl.ds(3 * P, P)], moving=dhT8[:, pb, :, :],
                               accumulate=(pp > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.nc_matmul(dst=a4, stationary=wf8_sb[:, pb, :, nl.ds(4 * P, P)], moving=dhT8[:, pb, :, :],
                               accumulate=(pp > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.nc_matmul(dst=a5, stationary=wf8_sb[:, pb, :, nl.ds(5 * P, P)], moving=dhT8[:, pb, :, :],
                               accumulate=(pp > 0), perf_mode=nisa.matmul_perf_mode.double_row)
            nisa.activation(dst=accf[:, 0, :], op=nl.copy, data=a0, scale=dxq)
            nisa.activation(dst=accf[:, 1, :], op=nl.copy, data=a1, scale=dxq)
            nisa.activation(dst=accf[:, 2, :], op=nl.copy, data=a2, scale=dxq)
            nisa.activation(dst=accf[:, 3, :], op=nl.copy, data=a3, scale=dxq)
            nisa.activation(dst=accf[:, 4, :], op=nl.copy, data=a4, scale=dxq)
            nisa.activation(dst=accf[:, 5, :], op=nl.copy, data=a5, scale=dxq)
            for t in nl.static_range(TT):
                for kd in nl.static_range(KD):
                    q = (t * KD + kd) % 4
                    nisa.nc_transpose(dst=tpf[:, q, :], data=accf[:, kd, nl.ds(t * P, P)])
                    nisa.activation(dst=dxn[:, t, nl.ds(kd * P, P)], op=nl.copy, data=tpf[:, q, :])
            for t in nl.static_range(TT):
                row = base + t * P
                nisa.tensor_tensor(dst=gx, data1=dxn[:, t, :], data2=x_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=ssum[:, t, :], op=nl.add, data=gx, axis=1, keepdims=True)
                nisa.tensor_tensor(dst=rsq[:, t, :], data1=r2_sb[:, t, :], data2=r2_sb[:, t, :], op=nl.multiply)
                nisa.scalar_tensor_tensor(dst=cc[:, t, :], data=ssum[:, t, :], op0=nl.multiply, operand0=-1.0 / D,
                                          op1=nl.multiply, operand1=rsq[:, t, :])
                nisa.scalar_tensor_tensor(dst=tt, data=x_sb[:, t, :], op0=nl.multiply, operand0=cc[:, t, :],
                                          op1=nl.add, operand1=dxn[:, t, :])
                nisa.activation(dst=nb[:, t, :], op=nl.copy, data=tt, scale=r2_sb[:, t, :])
                nisa.tensor_tensor(dst=out_sb[:, t, :], data1=g_sb[:, t, :], data2=nb[:, t, :], op=nl.add)
                nisa.dma_copy(dst=dx2[nl.ds(row, P), :], src=out_sb[:, t, :])
        nisa.tensor_copy(dst=sqr, src=rmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 1, :], data=sqr)
        nisa.tensor_reduce(dst=rmx, op=nl.maximum, data=tpf[:, 1, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=rmx, data=rmx, op0=nl.maximum, operand0=1e-30)
        nisa.tensor_copy(dst=sqr, src=dmx.broadcast(1, P))
        nisa.nc_transpose(dst=tpf[:, 2, :], data=sqr)
        nisa.tensor_reduce(dst=dmx, op=nl.maximum, data=tpf[:, 2, :], axis=1, keepdims=True)
        nisa.tensor_scalar(dst=dmx, data=dmx, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=srt, data=rmx)
        nisa.tensor_scalar(dst=srt, data=srt, op0=nl.multiply, operand0=14.966629547095765)
        nisa.reciprocal(dst=sd, data=dmx)
        nisa.tensor_scalar(dst=sd, data=sd, op0=nl.multiply, operand0=224.0)
        nisa.tensor_tensor(dst=tmp, data1=rmx, data2=rmx, op=nl.multiply)
        nisa.tensor_tensor(dst=dq0, data1=tmp, data2=gmx, op=nl.multiply)
        nisa.tensor_scalar(dst=dq0, data=dq0, op0=nl.multiply, operand0=1.0 / (224.0 * 224.0))
        nisa.tensor_scalar(dst=dq1, data=dmx, op0=nl.multiply, operand0=1.0 / (7.0 * 224.0))
        for w in nl.static_range(2):
            for c in nl.static_range(NC):
                for ii in nl.static_range(NT // 2):
                    bb = ii % 3
                    row0 = 2 * ii * P
                    if w == 0:
                        nisa.dma_copy(dst=rb[:, bb, :, :], src=r.ap(pattern=[[H, P], [P * H, 2], [1, HC]],
                                                                    offset=row0 * H + c * HC))
                        nisa.dma_copy(dst=st8[:, bb, :, :], src=g8_hbm.ap(pattern=[[D, P], [P * D, 2], [1, D]],
                                                                          offset=row0 * D))
                    else:
                        nisa.dma_copy(dst=rb[:, bb, :, :], src=dh_hbm.ap(pattern=[[H, P], [P * H, 2], [1, HC]],
                                                                         offset=row0 * H + c * HC))
                        nisa.dma_copy(dst=st8[:, bb, :, :], src=xn8_hbm.ap(pattern=[[D, P], [P * D, 2], [1, D]],
                                                                           offset=row0 * D))
                    if w == 0:
                        nisa.activation(dst=mv8[:, bb, :, :], op=nl.square, data=rb[:, bb, :, :], scale=srt)
                    else:
                        nisa.activation(dst=mv8[:, bb, :, :], op=nl.copy, data=rb[:, bb, :, :], scale=sd)
                    nisa.nc_matmul(dst=a0, stationary=st8[:, bb, :, nl.ds(0 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a1, stationary=st8[:, bb, :, nl.ds(1 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a2, stationary=st8[:, bb, :, nl.ds(2 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a3, stationary=st8[:, bb, :, nl.ds(3 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a4, stationary=st8[:, bb, :, nl.ds(4 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.nc_matmul(dst=a5, stationary=st8[:, bb, :, nl.ds(5 * P, P)], moving=mv8[:, bb, :, :],
                                   accumulate=(ii > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                dq = dq0 if w == 0 else dq1
                nisa.activation(dst=ob[:, 0, :], op=nl.copy, data=a0, scale=dq)
                nisa.activation(dst=ob[:, 1, :], op=nl.copy, data=a1, scale=dq)
                nisa.activation(dst=ob[:, 2, :], op=nl.copy, data=a2, scale=dq)
                nisa.activation(dst=ob[:, 3, :], op=nl.copy, data=a3, scale=dq)
                nisa.activation(dst=ob[:, 4, :], op=nl.copy, data=a4, scale=dq)
                nisa.activation(dst=ob[:, 5, :], op=nl.copy, data=a5, scale=dq)
                for kd in nl.static_range(KD):
                    if w == 0:
                        nisa.dma_copy(dst=dwproj[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
                    else:
                        nisa.dma_copy(dst=dwfcT[nl.ds(kd * P, P), nl.ds(c * HC, HC)], src=ob[:, kd, :])
        return dx2, dwproj, dwfcT, dh_hbm, xn_hbm

    _BBF8X_HAS_NKI = True
except Exception:
    _BBF8X_HAS_NKI = False
# END BB MLP BWD F8X


def k101_diag(device, rank, config):
    """--diag-bbw-f8x (never trains): see the block header."""
    if "b1_f8x" not in _K101_CALL:
        if rank == 0:
            print("F8XDIAG skipped: needs a neuron device, nki and the NKI block programs", flush=True)
        return None
    prev = _K46_CALL["b1"]
    try:
        for tag, prog in (("installed", _K101_CALL["b1_prev"]), ("f8x", _K101_CALL["b1_f8x"])):
            _K46_CALL["b1"] = prog
            if rank == 0:
                print(f"F8XDIAG block check with B1 {tag}:", flush=True)
            k51_diag_bbw2(device, rank, config)
    finally:
        _K46_CALL["b1"] = prev
    return None


def k101_install(f8x: bool, diag: bool) -> None:
    global NKI_BBW_F8X, DIAG_BBW_F8X
    NKI_BBW_F8X, DIAG_BBW_F8X = bool(f8x), bool(diag)
    if not (NKI_BBW_F8X or DIAG_BBW_F8X) or "grid" not in _K46_CALL:
        return
    if not _BBF8X_HAS_NKI:
        raise RuntimeError("--nki-bbw-f8x: the B1 f8x program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K101_CALL["b1_prev"] = _K46_CALL["b1"]
    _K101_CALL["b1_f8x"] = wrap_nki(_bb_mlp_bwd_f8x)
    if NKI_BBW_F8X:
        _K46_CALL["b1"] = _K101_CALL["b1_f8x"]
# END K101 NKI BBW F8X


# BEGIN K89 NKI DMA COALESCE
NKI_DMA_COALESCE = False
DIAG_DMA_COALESCE = False
_K89_CALL = {}

# BEGIN BB ATTN BWD V3C
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_bwd3c(q, k, v, o, do, scale):
        P = 128
        KC = 512
        N, C = q.shape
        NH = C // 128
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        dqT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dkT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dvT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        k_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        do_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        qT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        vT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        doT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        nlse = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        dd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)
        mask = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        p_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ds_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        dsT = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC), dtype=q.dtype, buffer=nl.sbuf)
        ex = nl.ndarray((P, 2, KC), dtype=nl.float32, buffer=nl.sbuf)
        rsum = nl.ndarray((P, TT, 2), dtype=nl.float32, buffer=nl.sbuf)
        tsum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        s_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dp_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        nisa.memset(dst=ones, value=1.0)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.affine_select(dst=mask, pattern=[[-1, P]], channel_multiplier=1, on_true_tile=ones,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_copy(dst=q_sb, src=q.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=k_sb, src=k.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=o_sb, src=o.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=do_sb, src=do.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                for t in nl.static_range(TT):
                    nisa.tensor_tensor(dst=prod, data1=do_sb[:, t, :], data2=o_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=dd[:, t, :], op=nl.add, data=prod, axis=1, keepdims=True)
                nisa.dma_transpose(dst=qT, src=q[rows, hs])
                nisa.dma_transpose(dst=kT, src=k[rows, hs])
                nisa.dma_transpose(dst=vT, src=v[rows, hs])
                nisa.dma_transpose(dst=doT, src=do[rows, hs])
                for i in nl.static_range(TT):
                    ncs = i // TPC + 1
                    for c in nl.static_range(ncs):
                        u = (i + c) % 2
                        if u == 0:
                            nisa.nc_matmul(dst=s_ps, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                           accumulate=False)
                            nisa.activation(dst=ex[:, u, :], op=nl.exp, data=s_ps, scale=scale, bias=nb16)
                        else:
                            nisa.nc_matmul(dst=dp_ps, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                           accumulate=False)
                            nisa.activation(dst=ex[:, u, :], op=nl.exp, data=dp_ps, scale=scale, bias=nb16)
                        for jj in nl.static_range(TPC):
                            j = c * TPC + jj
                            if j == i:
                                nisa.tensor_tensor(dst=ex[:, u, nl.ds(jj * P, P)], data1=ex[:, u, nl.ds(jj * P, P)],
                                                   data2=mask, op=nl.multiply)
                            if j > i:
                                nisa.memset(dst=ex[:, u, nl.ds(jj * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                        nisa.tensor_reduce(dst=rsum[:, i, c:c + 1], op=nl.add, data=ex[:, u, :], axis=1, keepdims=True)
                    if ncs == 1:
                        nisa.activation(dst=tsum[:, i, :], op=nl.log, data=rsum[:, i, 0:1], scale=1.0)
                    else:
                        nisa.tensor_tensor(dst=tsum[:, i, :], data1=rsum[:, i, 0:1], data2=rsum[:, i, 1:2], op=nl.add)
                        nisa.activation(dst=tsum[:, i, :], op=nl.log, data=tsum[:, i, :], scale=1.0)
                    nisa.tensor_scalar(dst=nlse[:, i, :], data=tsum[:, i, :], op0=nl.add, operand0=16.0, op1=nl.multiply,
                                       operand1=-1.0)
                for i in nl.static_range(TT):
                    for c in nl.static_range(i // TPC + 1):
                        nisa.nc_matmul(dst=s_ps, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.nc_matmul(dst=dp_ps, stationary=doT[:, nl.ds(i * P, P)], moving=vT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.activation(dst=p_all[:, i, nl.ds(c * KC, KC)], op=nl.exp, data=s_ps, scale=scale,
                                        bias=nlse[:, i, :])
                        for jj in nl.static_range(TPC):
                            j = c * TPC + jj
                            if j == i:
                                nisa.tensor_tensor(dst=p_all[:, i, nl.ds(j * P, P)], data1=p_all[:, i, nl.ds(j * P, P)],
                                                   data2=mask, op=nl.multiply)
                            if j > i:
                                nisa.memset(dst=p_all[:, i, nl.ds(j * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                        nisa.scalar_tensor_tensor(dst=ds_all[:, i, nl.ds(c * KC, KC)], data=dp_ps, op0=nl.subtract,
                                                  operand0=dd[:, i, :], op1=nl.multiply, operand1=p_all[:, i, nl.ds(c * KC, KC)])
                for c in nl.static_range(NCH):
                    i0 = c * TPC
                    for i in nl.static_range(i0, TT):
                        if c == 0:
                            nisa.nc_matmul(dst=dv0, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk0, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                        else:
                            nisa.nc_matmul(dst=dv1, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk1, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                    if c == 0:
                        nisa.activation(dst=ob, op=nl.copy, data=dv0)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                        nisa.activation(dst=ob, op=nl.copy, data=dk0, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=dv1)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                        nisa.activation(dst=ob, op=nl.copy, data=dk1, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                for j in nl.static_range(TT):
                    for i in nl.static_range((j // TPC) * TPC, j):
                        nisa.memset(dst=dsT[:, j, nl.ds(i * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                    for i in nl.static_range(j, TT):
                        nisa.dma_transpose(dst=dsT[:, j, nl.ds(i * P, P)], src=ds_all[:, i, nl.ds(j * P, P)])
                for c in nl.static_range(NCH):
                    jmax = (c + 1) * TPC
                    for j in nl.static_range(jmax):
                        if c == 0:
                            nisa.nc_matmul(dst=dq0, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                           accumulate=(j > 0))
                        else:
                            nisa.nc_matmul(dst=dq1, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                           accumulate=(j > 0))
                    if c == 0:
                        nisa.activation(dst=ob, op=nl.copy, data=dq0, scale=scale)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=dq1, scale=scale)
                    nisa.dma_copy(dst=dqT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
        return dqT, dkT, dvT

    _BBA3C_HAS_NKI = True
except Exception:
    _BBA3C_HAS_NKI = False
# END BB ATTN BWD V3C


# BEGIN BF ATTN FWD V4C
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_attn_fwd4c(q, k, v, scale):
        P = 128
        KC = 512
        N, C = q.shape
        HD = 128
        VW = HD + 1
        NH = C // HD
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        o = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, 2, TT, VW), dtype=q.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 2, KC), dtype=q.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        lse_sb = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, 2, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)
        s0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        o0 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o1 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o2 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o3 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        sbufs = (s0, s1)
        obufs = (o0, o1, o2, o3)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=v_sb[:, :, :, HD:VW], value=1.0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=q[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=k[rows, hs])
                nisa.dma_copy(dst=v_sb[:, b, :, 0:HD], src=v.ap(pattern=[[C, P], [P * C, TT], [1, HD]],
                                                                offset=sq * T * C + h * HD))
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=v_sb[:, b, j, :], accumulate=(j > 0))
                    cb = c % 2
                    for t in nl.static_range(TPC):
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:VW])
                        nisa.tensor_scalar(dst=o_sb[:, cb, t, :], data=obufs[t][:, nl.ds(0, HD)], op0=nl.multiply,
                                           operand0=rinv[:, h, qt:qt + 1])
                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=(sq * T + c * KC) * C + h * HD),
                                  src=o_sb[:, cb, :, :])
            nisa.activation(dst=lse_sb, op=nl.log, data=rinv)
            nisa.tensor_scalar(dst=lse_sb, data=lse_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=16.0)
            for t in nl.static_range(TT):
                nisa.dma_copy(dst=lse[nl.ds(sq * T + t * P, P), :], src=lse_sb[:, :, t])
        return o, lse

    _BFATTN4C_HAS_NKI = True
except Exception:
    _BFATTN4C_HAS_NKI = False
# END BF ATTN FWD V4C


# BEGIN BB ATTN OUT BWD V3C
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_out_bwd3c(dx2, memory, ya, vm, gl, ml, wo, lam):
        P = 128
        N, C = dx2.shape
        NH = gl.shape[1]
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        KC = C // P
        CH = C // 2
        dmem = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dya = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dvx = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dgl = nl.ndarray((N, NH), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dml = nl.ndarray((N, 1), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dwo = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        dlam = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.sbuf)
        lam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dlam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wo_sb = nl.ndarray((P, KC, C), dtype=wo.dtype, buffer=nl.sbuf)
        dx_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dxT = nl.ndarray((P, KC, T), dtype=dx2.dtype, buffer=nl.sbuf)
        mem_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        ya_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        vm_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        gl_sb = nl.ndarray((P, TT, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        ml_sb = nl.ndarray((P, TT, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        gate = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        vn = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        inv = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        yx = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        yt = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3a = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3b = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3c = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        prodc = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        sq = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s2 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        mg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        gm = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dml_sb = nl.ndarray((P, TT, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dmem_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dyt = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dyx = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dgl_sb = nl.ndarray((P, TT, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dya_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dvx_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        fl = nl.ndarray((P, 2, CH), dtype=nl.float32, buffer=nl.sbuf)
        tps = nl.ndarray((P, 8, P), dtype=dx2.dtype, buffer=nl.psum)
        dy0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        dy1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        HB = NH // 2
        nisa.memset(dst=zero, value=0.0)
        nisa.memset(dst=dlam_sb, value=0.0)
        nisa.dma_copy(dst=lam_sb, src=lam.ap(pattern=[[0, P], [1, 1]], offset=0))
        for i in nl.static_range(KC):
            nisa.dma_copy(dst=wo_sb[:, i, :], src=wo[nl.ds(i * P, P), :])
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(0, CH)], src=zero)
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(CH, CH)], src=zero)
        for sq_i in nl.sequential_range(NS):
            r0 = sq_i * T
            nisa.dma_copy(dst=dx_sb, src=dx2.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=r0 * C))
            nisa.dma_copy(dst=mem_sb, src=memory.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=r0 * C))
            nisa.dma_copy(dst=ya_sb, src=ya.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C))
            nisa.dma_copy(dst=vm_sb, src=vm.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C))
            nisa.dma_copy(dst=gl_sb, src=gl.ap(pattern=[[NH, P], [P * NH, TT], [1, NH], [1, 1]], offset=r0 * NH))
            nisa.dma_copy(dst=ml_sb, src=ml.ap(pattern=[[1, P], [P, TT], [1, 1]], offset=r0))
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                nisa.activation(dst=mg, op=nl.sigmoid, data=ml_sb[:, t, :], scale=1.0)
                nisa.tensor_scalar(dst=mg, data=mg, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=t1, data1=lam_sb, data2=mg, op=nl.multiply)
                nisa.tensor_scalar(dst=dmem_sb[:, t, :], data=dx_sb[:, t, :], op0=nl.multiply, operand0=t1)
                nisa.tensor_tensor(dst=prodc, data1=dx_sb[:, t, :], data2=mem_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=gm, op=nl.add, data=prodc, axis=1, keepdims=True)
                nisa.scalar_tensor_tensor(dst=dlam_sb, data=gm, op0=nl.multiply, operand0=mg, op1=nl.add, operand1=dlam_sb)
                nisa.tensor_tensor(dst=tmp1, data1=gm, data2=t1, op=nl.multiply)
                nisa.tensor_scalar(dst=tmp2, data=mg, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=dml_sb[:, t, :], data1=tmp1, data2=tmp2, op=nl.multiply)
                nisa.activation(dst=gate[:, t, :, :], op=nl.sigmoid, data=gl_sb[:, t, :, :], scale=1.0)
                nisa.tensor_scalar(dst=gate[:, t, :, :], data=gate[:, t, :, :], op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=f3a, data1=vm_sb[:, t, :, :], data2=vm_sb[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=sq, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.activation(dst=sq, op=nl.sqrt, data=sq, scale=1.0)
                nisa.tensor_scalar(dst=sq, data=sq, op0=nl.maximum, operand0=1e-12)
                nisa.reciprocal(dst=inv[:, t, :, :], data=sq)
                nisa.tensor_tensor(dst=vn[:, t, :, :], data1=vm_sb[:, t, :, :], data2=inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3a, data1=ya_sb[:, t, :, :], data2=vn[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=cc[:, t, :, :], op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=f3b, data1=vn[:, t, :, :], data2=cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=yx[:, t, :, :], data1=ya_sb[:, t, :, :], data2=f3b, op=nl.subtract)
                nisa.tensor_tensor(dst=yt[:, t, :, :], data1=yx[:, t, :, :], data2=gate[:, t, :, :].broadcast(2, HD),
                                   op=nl.multiply)
                for k in nl.static_range(KC):
                    q = (t * KC + k) % 8
                    nisa.nc_transpose(dst=tps[:, q, :], data=dx_sb[:, t, nl.ds(k * P, P)])
                    nisa.activation(dst=dxT[:, k, nl.ds(t * P, P)], op=nl.copy, data=tps[:, q, :])
            nisa.dma_copy(dst=dmem.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=r0 * C), src=dmem_sb)
            nisa.dma_copy(dst=dml.ap(pattern=[[1, P], [P, TT], [1, 1]], offset=r0), src=dml_sb)
            for i in nl.static_range(KC):
                for t in nl.static_range(TT):
                    nisa.nc_matmul(dst=wo0, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(0, HB), :], accumulate=(t > 0))
                    nisa.nc_matmul(dst=wo1, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(HB, HB), :], accumulate=(t > 0))
                nisa.activation(dst=fl[:, 0, :], op=nl.copy, data=wo0)
                nisa.activation(dst=fl[:, 1, :], op=nl.copy, data=wo1)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C), fl[:, 0, :]], reduce_op=nl.add)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH), fl[:, 1, :]], reduce_op=nl.add)
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                for k in nl.static_range(KC):
                    nisa.nc_matmul(dst=dy0, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(0, CH)],
                                   accumulate=(k > 0))
                    nisa.nc_matmul(dst=dy1, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(CH, CH)],
                                   accumulate=(k > 0))
                nisa.activation(dst=dyt[:, nl.ds(0, HB), :], op=nl.copy, data=dy0.reshape((P, HB, HD)))
                nisa.activation(dst=dyt[:, nl.ds(HB, HB), :], op=nl.copy, data=dy1.reshape((P, HB, HD)))
                g4 = gate[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyt, data2=yx[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s2, data=g4, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=s2, data1=s2, data2=g4, op=nl.multiply)
                nisa.tensor_tensor(dst=dgl_sb[:, t, :, :], data1=s1, data2=s2, op=nl.multiply)
                nisa.tensor_tensor(dst=dyx, data1=dyt, data2=g4.broadcast(2, HD), op=nl.multiply)
                vn4 = vn[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyx, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s1, data=s1, op0=nl.multiply, operand0=-1.0)
                nisa.tensor_tensor(dst=f3b, data1=vn4, data2=s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=dya_sb[:, t, :, :], data1=dyx, data2=f3b, op=nl.add)
                nisa.tensor_tensor(dst=f3b, data1=ya_sb[:, t, :, :], data2=s1.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3c, data1=dyx, data2=cc[:, t, :, :].broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=f3a, data1=f3b, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s3, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_tensor(dst=f3c, data1=vn4, data2=s3.broadcast(2, HD), op=nl.multiply)
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=dvx_sb[:, t, :, :], data1=f3b, data2=inv[:, t, :, :].broadcast(2, HD), op=nl.multiply)
            nisa.dma_copy(dst=dgl.ap(pattern=[[NH, P], [P * NH, TT], [1, NH], [1, 1]], offset=r0 * NH), src=dgl_sb)
            nisa.dma_copy(dst=dya.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C), src=dya_sb)
            nisa.dma_copy(dst=dvx.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C), src=dvx_sb)
        nisa.dma_copy(dst=dlam, src=dlam_sb)
        return dmem, dya, dvx, dgl, dml, dwo, dlam

    _BB2V3C_HAS_NKI = True
except Exception:
    _BB2V3C_HAS_NKI = False
# END BB ATTN OUT BWD V3C


# BEGIN BB ATTN OUT BWD V3S
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_out_bwd3s(dx2, memory, ya, vm, gl, ml, wo, lam):
        P = 128
        N, C = dx2.shape
        NH = gl.shape[1]
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        KC = C // P
        CH = C // 2
        dmem = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dya = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dvx = nl.ndarray((N, C), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dgl = nl.ndarray((N, NH), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dml = nl.ndarray((N, 1), dtype=dx2.dtype, buffer=nl.shared_hbm)
        dwo = nl.ndarray((C, C), dtype=nl.float32, buffer=nl.shared_hbm)
        dlam = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.sbuf)
        lam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dlam_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wo_sb = nl.ndarray((P, KC, C), dtype=wo.dtype, buffer=nl.sbuf)
        dx_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dxT = nl.ndarray((P, KC, T), dtype=dx2.dtype, buffer=nl.sbuf)
        mem_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        ya_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        vm_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        gl_sb = nl.ndarray((P, TT, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        ml_sb = nl.ndarray((P, TT, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        gate = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        vn = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        inv = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        cc = nl.ndarray((P, TT, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        yx = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        yt = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3a = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3b = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        f3c = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        prodc = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        sq = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s1 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s2 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        s3 = nl.ndarray((P, NH, 1), dtype=nl.float32, buffer=nl.sbuf)
        mg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        t1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        gm = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp1 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        tmp2 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dml_sb = nl.ndarray((P, TT, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dmem_sb = nl.ndarray((P, TT, C), dtype=dx2.dtype, buffer=nl.sbuf)
        dyt = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dyx = nl.ndarray((P, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dgl_sb = nl.ndarray((P, TT, NH, 1), dtype=dx2.dtype, buffer=nl.sbuf)
        dya_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        dvx_sb = nl.ndarray((P, TT, NH, HD), dtype=dx2.dtype, buffer=nl.sbuf)
        fl = nl.ndarray((P, 2, CH), dtype=nl.float32, buffer=nl.sbuf)
        tps = nl.ndarray((P, 8, P), dtype=dx2.dtype, buffer=nl.psum)
        dy0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        dy1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo0 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        wo1 = nl.ndarray((P, CH), dtype=nl.float32, buffer=nl.psum)
        HB = NH // 2
        nisa.memset(dst=zero, value=0.0)
        nisa.memset(dst=dlam_sb, value=0.0)
        nisa.dma_copy(dst=lam_sb, src=lam.ap(pattern=[[0, P], [1, 1]], offset=0))
        for i in nl.static_range(KC):
            nisa.dma_copy(dst=wo_sb[:, i, :], src=wo[nl.ds(i * P, P), :])
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(0, CH)], src=zero)
            nisa.dma_copy(dst=dwo[nl.ds(i * P, P), nl.ds(CH, CH)], src=zero)
        for sq_i in nl.sequential_range(NS):
            r0 = sq_i * T
            nisa.dma_copy(dst=dx_sb, src=dx2.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=r0 * C))
            nisa.dma_copy(dst=mem_sb, src=memory.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=r0 * C))
            nisa.dma_copy(dst=ya_sb, src=ya.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C))
            nisa.dma_copy(dst=vm_sb, src=vm.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C))
            nisa.dma_copy(dst=gl_sb, src=gl.ap(pattern=[[NH, P], [P * NH, TT], [1, NH], [1, 1]], offset=r0 * NH))
            nisa.dma_copy(dst=ml_sb, src=ml.ap(pattern=[[1, P], [P, TT], [1, 1]], offset=r0))
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                nisa.activation(dst=mg, op=nl.sigmoid, data=ml_sb[:, t, :], scale=1.0)
                nisa.tensor_scalar(dst=mg, data=mg, op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=t1, data1=lam_sb, data2=mg, op=nl.multiply)
                nisa.tensor_scalar(dst=dmem_sb[:, t, :], data=dx_sb[:, t, :], op0=nl.multiply, operand0=t1)
                nisa.tensor_tensor(dst=prodc, data1=dx_sb[:, t, :], data2=mem_sb[:, t, :], op=nl.multiply)
                nisa.tensor_reduce(dst=gm, op=nl.add, data=prodc, axis=1, keepdims=True)
                nisa.scalar_tensor_tensor(dst=dlam_sb, data=gm, op0=nl.multiply, operand0=mg, op1=nl.add, operand1=dlam_sb)
                nisa.tensor_tensor(dst=tmp1, data1=gm, data2=t1, op=nl.multiply)
                nisa.tensor_scalar(dst=tmp2, data=mg, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=dml_sb[:, t, :], data1=tmp1, data2=tmp2, op=nl.multiply)
                nisa.activation(dst=gate[:, t, :, :], op=nl.sigmoid, data=gl_sb[:, t, :, :], scale=1.0)
                nisa.tensor_scalar(dst=gate[:, t, :, :], data=gate[:, t, :, :], op0=nl.multiply, operand0=2.0)
                nisa.tensor_tensor(dst=f3a, data1=vm_sb[:, t, :, :], data2=vm_sb[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=sq, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.activation(dst=sq, op=nl.sqrt, data=sq, scale=1.0)
                nisa.tensor_scalar(dst=sq, data=sq, op0=nl.maximum, operand0=1e-12)
                nisa.reciprocal(dst=inv[:, t, :, :], data=sq)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=vn[:, t, hh, :], op=nl.copy, data=vm_sb[:, t, hh, :], scale=inv[:, t, hh, :])
                nisa.tensor_tensor(dst=f3a, data1=ya_sb[:, t, :, :], data2=vn[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=cc[:, t, :, :], op=nl.add, data=f3a, axis=2, keepdims=True)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=f3b[:, hh, :], op=nl.copy, data=vn[:, t, hh, :], scale=cc[:, t, hh, :])
                nisa.tensor_tensor(dst=yx[:, t, :, :], data1=ya_sb[:, t, :, :], data2=f3b, op=nl.subtract)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=yt[:, t, hh, :], op=nl.copy, data=yx[:, t, hh, :], scale=gate[:, t, hh, :])
                for k in nl.static_range(KC):
                    q = (t * KC + k) % 8
                    nisa.nc_transpose(dst=tps[:, q, :], data=dx_sb[:, t, nl.ds(k * P, P)])
                    nisa.activation(dst=dxT[:, k, nl.ds(t * P, P)], op=nl.copy, data=tps[:, q, :])
            nisa.dma_copy(dst=dmem.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=r0 * C), src=dmem_sb)
            nisa.dma_copy(dst=dml.ap(pattern=[[1, P], [P, TT], [1, 1]], offset=r0), src=dml_sb)
            for i in nl.static_range(KC):
                for t in nl.static_range(TT):
                    nisa.nc_matmul(dst=wo0, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(0, HB), :], accumulate=(t > 0))
                    nisa.nc_matmul(dst=wo1, stationary=dx_sb[:, t, nl.ds(i * P, P)],
                                   moving=yt[:, t, nl.ds(HB, HB), :], accumulate=(t > 0))
                nisa.activation(dst=fl[:, 0, :], op=nl.copy, data=wo0)
                nisa.activation(dst=fl[:, 1, :], op=nl.copy, data=wo1)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C), fl[:, 0, :]], reduce_op=nl.add)
                nisa.dma_compute(dst=dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH),
                                 srcs=[dwo.ap(pattern=[[C, P], [1, CH]], offset=i * P * C + CH), fl[:, 1, :]], reduce_op=nl.add)
            for t in nl.static_range(TT):
                row = sq_i * T + t * P
                for k in nl.static_range(KC):
                    nisa.nc_matmul(dst=dy0, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(0, CH)],
                                   accumulate=(k > 0))
                    nisa.nc_matmul(dst=dy1, stationary=dxT[:, k, nl.ds(t * P, P)], moving=wo_sb[:, k, nl.ds(CH, CH)],
                                   accumulate=(k > 0))
                nisa.activation(dst=dyt[:, nl.ds(0, HB), :], op=nl.copy, data=dy0.reshape((P, HB, HD)))
                nisa.activation(dst=dyt[:, nl.ds(HB, HB), :], op=nl.copy, data=dy1.reshape((P, HB, HD)))
                g4 = gate[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyt, data2=yx[:, t, :, :], op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s2, data=g4, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.0)
                nisa.tensor_tensor(dst=s2, data1=s2, data2=g4, op=nl.multiply)
                nisa.tensor_tensor(dst=dgl_sb[:, t, :, :], data1=s1, data2=s2, op=nl.multiply)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=dyx[:, hh, :], op=nl.copy, data=dyt[:, hh, :], scale=gate[:, t, hh, :])
                vn4 = vn[:, t, :, :]
                nisa.tensor_tensor(dst=f3a, data1=dyx, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s1, op=nl.add, data=f3a, axis=2, keepdims=True)
                nisa.tensor_scalar(dst=s1, data=s1, op0=nl.multiply, operand0=-1.0)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=f3b[:, hh, :], op=nl.copy, data=vn[:, t, hh, :], scale=s1[:, hh, :])
                nisa.tensor_tensor(dst=dya_sb[:, t, :, :], data1=dyx, data2=f3b, op=nl.add)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=f3b[:, hh, :], op=nl.copy, data=ya_sb[:, t, hh, :], scale=s1[:, hh, :])
                for hh in nl.static_range(NH):
                    nisa.activation(dst=f3c[:, hh, :], op=nl.copy, data=dyx[:, hh, :], scale=cc[:, t, hh, :])
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                nisa.tensor_tensor(dst=f3a, data1=f3b, data2=vn4, op=nl.multiply)
                nisa.tensor_reduce(dst=s3, op=nl.add, data=f3a, axis=2, keepdims=True)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=f3c[:, hh, :], op=nl.copy, data=vn[:, t, hh, :], scale=s3[:, hh, :])
                nisa.tensor_tensor(dst=f3b, data1=f3b, data2=f3c, op=nl.subtract)
                for hh in nl.static_range(NH):
                    nisa.activation(dst=dvx_sb[:, t, hh, :], op=nl.copy, data=f3b[:, hh, :], scale=inv[:, t, hh, :])
            nisa.dma_copy(dst=dgl.ap(pattern=[[NH, P], [P * NH, TT], [1, NH], [1, 1]], offset=r0 * NH), src=dgl_sb)
            nisa.dma_copy(dst=dya.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C), src=dya_sb)
            nisa.dma_copy(dst=dvx.ap(pattern=[[C, P], [P * C, TT], [HD, NH], [1, HD]], offset=r0 * C), src=dvx_sb)
        nisa.dma_copy(dst=dlam, src=dlam_sb)
        return dmem, dya, dvx, dgl, dml, dwo, dlam

    _BB2V3S_HAS_NKI = True
except Exception:
    _BB2V3S_HAS_NKI = False
# END BB ATTN OUT BWD V3S


# BEGIN K137 NKI BBW B2S
NKI_BBW_B2S = False
_K137_CALL = {}


def k137_install(on: bool) -> None:
    global NKI_BBW_B2S
    NKI_BBW_B2S = bool(on)
    if not NKI_BBW_B2S or "b2" not in _K46_CALL:
        return
    if not _BB2V3S_HAS_NKI:
        raise RuntimeError("--nki-bbw-b2s: the B2 v3s program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K137_CALL["b2s"] = wrap_nki(_bb_attn_out_bwd3s)
    _K46_CALL["b2"] = _K137_CALL["b2s"]
    if "b2" in _K89_CALL.get("new", {}):
        _K89_CALL["new"]["b2"] = _K137_CALL["b2s"]
# END K137 NKI BBW B2S


def _k89_swap(on):
    for key, (tab, slot) in _K89_CALL["slots"].items():
        tab[slot] = _K89_CALL["new" if on else "old"][key]


def k89_diag(device, rank, config):
    """--diag-dma-coalesce (never trains): see the block header."""
    if not _K89_CALL.get("slots"):
        if rank == 0:
            print("COALDIAG skipped: needs a neuron device, nki and --nki-block-bwd3", flush=True)
        return None
    try:
        for on in (False, True):
            _k89_swap(on)
            if rank == 0:
                print(f"COALDIAG block check with the {'coalesced' if on else 'installed'} programs "
                      f"({', '.join(sorted(_K89_CALL['slots']))}):", flush=True)
            k51_diag_bbw2(device, rank, config)
    finally:
        _k89_swap(NKI_DMA_COALESCE)
    return None


def k89_install(on: bool, diag: bool) -> None:
    global NKI_DMA_COALESCE, DIAG_DMA_COALESCE
    NKI_DMA_COALESCE, DIAG_DMA_COALESCE = bool(on), bool(diag)
    if not (NKI_DMA_COALESCE or DIAG_DMA_COALESCE) or "grid" not in _K46_CALL:
        return
    if not (_BBA3C_HAS_NKI and _BFATTN4C_HAS_NKI and _BB2V3C_HAS_NKI):
        raise RuntimeError("--nki-dma-coalesce: a coalesced program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    slots, old, new = {}, {}, {}
    for key, tab, slot, ker in (("b3a", _K46_CALL, "b3a", _bb_attn_bwd3c), ("b2", _K46_CALL, "b2", _bb_attn_out_bwd3c),
                                ("attn", _K80_CALL, "attn", _bf_attn_fwd4c)):
        if slot in tab:
            slots[key] = (tab, slot)
            old[key] = tab[slot]
            new[key] = wrap_nki(ker)
    _K89_CALL.update(slots=slots, old=old, new=new)
    if NKI_DMA_COALESCE:
        _k89_swap(True)
# END K89 NKI DMA COALESCE






# BEGIN K93 FLAT PACK REP
FLAT_PACK_REP = False
_K93_ORIG = {}


def _k93_pieces(pieces, specs, ws, S):
    """K39's rank-major pack pieces with each rep group's per-parameter pieces and zero pad replaced by one
    ("r", gi, 0, span) per rank segment. Returns (pieces, groups), groups[gi] = ([(parameter index, numel)], span)."""
    reps = sorted((off, (ln + _K39_ALIGN - 1) // _K39_ALIGN * _K39_ALIGN, ln)
                  for kind, off, ln, *_ in specs if kind == "rep")
    at = {off: (gi, span, ln) for gi, (off, span, ln) in enumerate(reps)}
    ranks, cur, n = [], [], 0
    for pc in pieces:
        cur.append(pc)
        n += _k74_piece_len(pc)
        if n == S:
            ranks.append(cur)
            cur, n = [], 0
    if len(ranks) != ws or cur:
        raise RuntimeError("--flat-pack-rep: K39's pack pieces do not form one segment per rank")
    groups, out = {}, []
    for rp in ranks:
        pos, i = 0, 0
        while i < len(rp):
            if pos not in at:
                out.append(rp[i])
                pos += _k74_piece_len(rp[i])
                i += 1
                continue
            gi, span, ln = at[pos]
            members, got = [], 0
            while got < ln:
                q = rp[i]
                if q[0] != "g" or q[2] != 0:
                    raise RuntimeError("--flat-pack-rep: a rep group's piece is not a whole parameter")
                members.append((q[1], q[3]))
                got += q[3]
                i += 1
            if got != ln:
                raise RuntimeError("--flat-pack-rep: a rep group's parameters do not fill it")
            if span > ln:
                if not (i < len(rp) and rp[i] == ("z", span - ln)):
                    raise RuntimeError("--flat-pack-rep: a rep group's zero pad is missing")
                i += 1
            if groups.setdefault(gi, (members, span)) != (members, span):
                raise RuntimeError("--flat-pack-rep: a rep group differs between rank segments")
            out.append(("r", gi, 0, span))
            pos += span
    return out, groups


def _k93_chunk_plan(pieces, ws, S, N):
    """_k74_chunk_plan with rep pieces ("r", gi, lo, hi) cut at chunk bounds like parameter pieces."""
    ranks, cur, n = [], [], 0
    for pc in pieces:
        cur.append(pc)
        n += _k74_piece_len(pc)
        if n == S:
            ranks.append(cur)
            cur, n = [], 0
        elif n > S:
            raise RuntimeError("--flat-pack-rep: pieces straddle a rank segment")
    if len(ranks) != ws or cur:
        raise RuntimeError("--flat-pack-rep: pieces do not form one segment per rank")
    plan = []
    for lo in range(0, S, N):
        hi = min(S, lo + N)
        out, off = [], 0
        for r, rp in enumerate(ranks):
            pos = 0
            for pc in rp:
                ln = _k74_piece_len(pc)
                a, b = max(pos, lo), min(pos + ln, hi)
                if b > a:
                    sub = ("z", b - a) if pc[0] == "z" else (pc[0], pc[1], pc[2] + a - pos, pc[2] + b - pos)
                    out.append((sub, r, off))
                    off += b - a
                pos += ln
        if off != ws * (hi - lo):
            raise RuntimeError("--flat-pack-rep: a chunk's pieces do not fill it")
        plan.append(((lo, hi), out))
    return plan


def _k93_make_pack(plan, groups):
    """K74's pack with rep pieces cut from one concatenation of the group's micro-batch sums (and its zero pad)."""
    def pack(stashed, current):
        sums, reps = {}, {}

        def full(i):
            s = sums.get(i)
            if s is None:
                acc = None
                for mb in stashed:
                    acc = mb[i] if acc is None else acc + mb[i]
                s = (current[i] if acc is None else acc + current[i]).reshape(-1)
                sums[i] = s
            return s

        def piece(pc):
            if pc[0] == "z":
                return current[0].new_zeros(pc[1])
            if pc[0] == "r":
                v = reps.get(pc[1])
                if v is None:
                    members, span = groups[pc[1]]
                    parts = [full(i) for i, _ in members]
                    ln = sum(nm for _, nm in members)
                    if span > ln:
                        parts.append(current[0].new_zeros(span - ln))
                    v = torch.cat(parts)
                    reps[pc[1]] = v
                return v[pc[2]:pc[3]]
            return full(pc[1])[pc[2]:pc[3]]
        return tuple(torch.cat([piece(pc) for pc, _, _ in pcs]) for _, pcs in plan)
    return pack


def _k93_init(self, param_groups, mode):
    _K93_ORIG["init"](self, param_groups, mode)
    k = self.__dict__.get("_k39")
    if not FLAT_PACK_REP or k is None or "k74" not in k:
        return
    specs, ws = _K74_SPECS[0]
    S = k["segment"]
    pieces, groups = _k93_pieces(k["pieces"], specs, ws, S)
    plan = _k93_chunk_plan(pieces, ws, S, FLAT_CHUNKS)
    if [b for b, _ in plan] != k["k74"]["bounds"]:
        raise RuntimeError("--flat-pack-rep: chunk bounds differ from --flat-chunks'")
    k["k74"]["pack"] = _k39_compile(_k93_make_pack(plan, groups))
    if self.rank == 0:
        n74 = sum(len(p) for _, p in _k74_chunk_plan(k["pieces"], ws, S, FLAT_CHUNKS))
        print(f"flat_pack_rep: {len(groups)} rep group(s) ({sum(len(m) for m, _ in groups.values())} parameters); "
              f"pack pieces {n74} -> {sum(len(p) for _, p in plan)}", flush=True)


def k93_install(on: bool) -> None:
    global FLAT_PACK_REP
    FLAT_PACK_REP = bool(on)
    if FLAT_PACK_REP and "init" not in _K93_ORIG:
        _K93_ORIG["init"] = DistributedMuonAdamW.__init__
        DistributedMuonAdamW.__init__ = _k93_init
# END K93 FLAT PACK REP


# BEGIN K131 BF ATTN FWD V4C W
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_attn_fwd4c_w(q, k, v, scale):
        P = 128
        KC = 512
        N, C = q.shape
        HD = 128
        VW = HD + 2
        NH = C // HD
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        o = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, 2, TT, VW), dtype=q.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 2, KC), dtype=q.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        lse_sb = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, 2, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)
        s0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        o0 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o1 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o2 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o3 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        sbufs = (s0, s1)
        obufs = (o0, o1, o2, o3)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=v_sb[:, :, :, HD:VW], value=1.0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=q[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=k[rows, hs])
                nisa.dma_copy(dst=v_sb[:, b, :, 0:HD], src=v.ap(pattern=[[C, P], [P * C, TT], [1, HD]],
                                                                offset=sq * T * C + h * HD))
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=v_sb[:, b, j, :], accumulate=(j > 0))
                    cb = c % 2
                    for t in nl.static_range(TPC):
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                        nisa.tensor_scalar(dst=o_sb[:, cb, t, :], data=obufs[t][:, nl.ds(0, HD)], op0=nl.multiply,
                                           operand0=rinv[:, h, qt:qt + 1])
                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=(sq * T + c * KC) * C + h * HD),
                                  src=o_sb[:, cb, :, :])
            nisa.activation(dst=lse_sb, op=nl.log, data=rinv)
            nisa.tensor_scalar(dst=lse_sb, data=lse_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=16.0)
            for t in nl.static_range(TT):
                nisa.dma_copy(dst=lse[nl.ds(sq * T + t * P, P), :], src=lse_sb[:, :, t])
        return o, lse

    _BFATTN4CW_HAS_NKI = True
except Exception:
    _BFATTN4CW_HAS_NKI = False
# END K131 BF ATTN FWD V4C W


# BEGIN K139 BF ATTN FWD V4C V
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_attn_fwd4c_v(q, k, v, scale):
        P = 128
        KC = 512
        N, C = q.shape
        HD = 128
        VW = HD + 2
        NH = C // HD
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        o = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, 2, TT, VW), dtype=q.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 2, KC), dtype=q.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        lse_sb = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, 2, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)
        s0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        o0 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o1 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o2 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o3 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        sbufs = (s0, s1)
        obufs = (o0, o1, o2, o3)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=v_sb[:, :, :, HD:VW], value=1.0)
        for sq in nl.sequential_range(NS):
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=q[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=k[rows, hs])
                nisa.dma_copy(dst=v_sb[:, b, :, 0:HD], src=v.ap(pattern=[[C, P], [P * C, TT], [1, HD]],
                                                                offset=sq * T * C + h * HD))
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=v_sb[:, b, j, :], accumulate=(j > 0))
                    cb = c % 2
                    for t in nl.static_range(TPC):
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                        nisa.tensor_tensor(dst=o_sb[:, cb, t, :], data1=obufs[t][:, nl.ds(0, HD)],
                                           data2=rinv[:, h, qt:qt + 1].broadcast(1, HD), op=nl.multiply)
                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=(sq * T + c * KC) * C + h * HD),
                                  src=o_sb[:, cb, :, :])
            nisa.activation(dst=lse_sb, op=nl.log, data=rinv)
            nisa.tensor_scalar(dst=lse_sb, data=lse_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=16.0)
            for t in nl.static_range(TT):
                nisa.dma_copy(dst=lse[nl.ds(sq * T + t * P, P), :], src=lse_sb[:, :, t])
        return o, lse

    _BFATTN4CV_HAS_NKI = True
except Exception:
    _BFATTN4CV_HAS_NKI = False
# END K139 BF ATTN FWD V4C V


# BEGIN K139 NKI ATTN V
NKI_ATTN_V = False
_K139_CALL = {}


def k139_install(on: bool) -> None:
    global NKI_ATTN_V
    NKI_ATTN_V = bool(on)
    if not NKI_ATTN_V or "attn" not in _K97_CALL:
        return
    if not _BFATTN4CV_HAS_NKI:
        raise RuntimeError("--nki-attn-v: the attention v4c_v program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    new = wrap_nki(_bf_attn_fwd4c_v)
    _K139_CALL["attn"] = new
    _K97_CALL["attn"] = new
    _K89_CALL["new"]["attn"] = new
    slots = _K89_CALL.get("slots") or {}
    if NKI_DMA_COALESCE and "attn" in slots:
        tab, slot = slots["attn"]
        tab[slot] = new
# END K139 NKI ATTN V


# BEGIN K140 BF GLUE
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_glue(qk, vr, ve, mix, cf, sf, eps):
        P = 128
        N, C2 = qk.shape
        C = C2 // 2
        HD = 128
        HH = HD // 2
        NH2 = C2 // HD
        NH = NH2 // 2
        T = cf.shape[0]
        NS = N // T
        TT = T // P
        q = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        k = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        rq = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        rk = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        kn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        vm = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        cfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        mixs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        XS = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T1 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T2 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        XR = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        SQ = (nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf))
        SS = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        RR = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        MM = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        R0 = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        TN = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        XN = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        VR = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VE = (nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf))
        A1 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        A2 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VM = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        nisa.dma_copy(dst=mixs, src=mix.ap(pattern=[[0, P], [1, 2]], offset=0))
        for t in nl.static_range(TT):
            nisa.dma_copy(dst=cfs[:, t, :, :, :], src=cf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=sfs[:, t, :, :, :], src=sf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm, r0, tn = MM[b], R0[b], TN[b]
                vrs, ves, a1, a2, vms = VR[b], VE[b], A1[b], A2[b], VM[b]
                rows = nl.ds(sq_i * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
                nisa.dma_copy(dst=vrs, src=vr[rows, :])
                nisa.dma_copy(dst=ves, src=ve[rows, :])
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :])
                for hh in nl.static_range(NH2):
                    nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                           reduce_res=ss[:, hh, :])
                nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
                nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
                nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
                nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
                nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :])
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :])
                nisa.activation(dst=a1, op=nl.copy, data=vrs, scale=mixs[:, 0:1])
                nisa.activation(dst=a2, op=nl.copy, data=ves, scale=mixs[:, 1:2])
                nisa.tensor_tensor(dst=vms, data1=a1, data2=a2, op=nl.add)
                nisa.dma_copy(dst=vm[rows, :], src=vms)
        return q, k, rq, rk, qn, kn, vm

    _BFGLUE_HAS_NKI = True
except Exception:
    _BFGLUE_HAS_NKI = False
# END K140 BF GLUE


# BEGIN K140 NKI GLUE
NKI_GLUE = False
DIAG_GLUE = False
_K140_CALL = {}


def _k140_ok(xn, t, C, D):
    return (NKI_GLUE and "glue" in _K140_CALL and xn.device.type == "neuron" and xn.dtype == torch.bfloat16
            and t == 1024 and C == 768 and D == 128)


def _k140_glue(xn, wq, wk, wv, wg, wm, mix_w, ve, cf, sf, b, t, C, NH, D, eps):
    """(q, k, rq, rk, qn, kn, vr, vm, gl, ml) in K80's shapes, from the split QKV matmul and the glue program."""
    dt = xn.dtype
    N = b * t
    if NKI_GLUE_FUSED:
        fused = F.linear(xn, torch.cat([w.to(dtype=dt) for w in (wq, wk, wv, wg, wm)], dim=0))
        qk, vr, gm = fused[..., :2 * C], fused[..., 2 * C:3 * C], fused[..., 3 * C:]
    else:
        qk = F.linear(xn, torch.cat([wq.to(dtype=dt), wk.to(dtype=dt)], dim=0))
        vr = F.linear(xn, wv.to(dtype=dt))
        gm = F.linear(xn, torch.cat([wg.to(dtype=dt), wm.to(dtype=dt)], dim=0))
    mixf = mix_w.to(dt).float().reshape(1, 2)
    q, k, rq, rk, qn, kn, vm = _K140_CALL["glue"][_K80_CALL["grid"]](
        qk.reshape(N, 2 * C).contiguous(), vr.reshape(N, C).contiguous(), ve.reshape(N, C).contiguous(), mixf,
        cf.reshape(t, 2 * C).contiguous(), sf.reshape(t, 2 * C).contiguous(), float(eps))
    v4 = lambda z: z.view(b, t, NH, -1)
    return (v4(q), v4(k), v4(rq), v4(rk), v4(qn), v4(kn), vr.reshape(b, t, NH, D), v4(vm), gm[..., :NH], gm[..., NH:])


def k140_diag(device, rank, config):
    """--diag-glue (never trains): at 24,576 tokens, the compiled glue (K80's own ops as one compiled graph) against the
    glue program on the same inputs. Per output: equality, max |diff|, differing elements, max relative diff; then the
    median time of 10 calls each. Expected: q, k, vm equal; rq/rk within ~1e-6 relative; qn/kn a few ulp-level diffs."""
    if getattr(device, "type", None) != "neuron" or "glue" not in _K140_CALL:
        if rank == 0:
            print("GLUEDIAG skipped: needs a neuron device, nki and --nki-attn-fwd", flush=True)
        return None
    import torch_neuronx
    bf = torch.bfloat16
    C, T, N, eps = config.n_embd, 1024, 24576, 1e-6
    NH = C // 128
    g = torch.Generator().manual_seed(4040 + rank)
    qk = (torch.randn(N, 2 * C, generator=g) * 0.7).to(bf).to(device)
    vr = torch.randn(N, C, generator=g).to(bf).to(device)
    ve = torch.randn(N, C, generator=g).to(bf).to(device)
    ang = torch.rand(T, 2 * C, generator=g) * 6.3
    sgn = torch.where(torch.arange(2 * C) % 128 < 64, 1.0, -1.0)
    cf, sf = ang.cos().to(bf).to(device), (ang.sin() * sgn).to(bf).to(device)
    mixb = torch.tensor([0.83, 0.41]).to(bf)
    mixd, mixf = mixb.to(device), mixb.float().reshape(1, 2).to(device)

    def ref_fn(qk_, vr_, ve_, mix_, cf_, sf_):
        x = qk_.view(N // T, T, 2 * C)
        rot = rotary_flat(x, swap_halves(x, 128), cf_.view(1, T, 2 * C), sf_.view(1, T, 2 * C)).view(N, 2 * C)
        q, k = rot[:, :C], rot[:, C:]
        qn, rq = _k46_norm(q.reshape(N, NH, 128), eps)
        kn, rk = _k46_norm(k.reshape(N, NH, 128), eps)
        vm = mix_[0] * vr_ + mix_[1] * ve_
        return (q.contiguous(), k.contiguous(), rq.reshape(N, NH), rk.reshape(N, NH), qn.reshape(N, C),
                kn.reshape(N, C), vm)
    call = _K140_CALL["glue"][_K80_CALL["grid"]]
    fns = {"compiled": (ref_fn, (qk, vr, ve, mixd, cf, sf)),
           "nki": (lambda a, b, c, d, e, f: call(a, b, c, d, e, f, eps), (qk, vr, ve, mixf, cf, sf))}
    outs, ms = {}, {}
    for name, (fn, args) in fns.items():
        try:
            f = torch.compile(fn, backend="neuron", dynamic=False)
            t0 = time.perf_counter()
            o = f(*args)
            torch_neuronx.synchronize(device)
            first = time.perf_counter() - t0
            ts = []
            for _ in range(10):
                torch_neuronx.synchronize(device)
                t0 = time.perf_counter()
                f(*args)
                torch_neuronx.synchronize(device)
                ts.append(time.perf_counter() - t0)
            outs[name] = [z.detach().float().cpu() for z in o]
            ms[name] = sorted(ts)[5] * 1000
            print(f"GLUEDIAG r{rank} {name}: {ms[name]:.3f} ms at N={N} (compile + first {first:.0f} s)", flush=True)
        except Exception as e:
            print(f"GLUEDIAG r{rank} {name} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if len(outs) == 2:
        parts = []
        for n, a, b in zip(("q", "k", "rq", "rk", "qn", "kn", "vm"), outs["compiled"], outs["nki"]):
            d = (a - b).abs()
            rel = float((d / a.abs().clamp_min(1e-30)).max())
            parts.append(f"{n} {'==' if torch.equal(a, b) else 'DIFF'} max {float(d.max()):.3e} n {int((d > 0).sum())} "
                         f"rel {rel:.2e} nan {int(torch.isnan(b).sum())}")
        print(f"GLUEDIAG r{rank} compare: " + "; ".join(parts), flush=True)
        print(f"GLUEDIAG r{rank} summary: nki - compiled = {ms['nki'] - ms['compiled']:+.3f} ms", flush=True)
    return None


def k140_install(on: bool, diag: bool = False) -> None:
    global NKI_GLUE, DIAG_GLUE
    NKI_GLUE, DIAG_GLUE = bool(on), bool(diag)
    if not (NKI_GLUE or DIAG_GLUE) or "grid" not in _K80_CALL:
        return
    if not _BFGLUE_HAS_NKI:
        raise RuntimeError("--nki-glue/--diag-glue: the glue program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K140_CALL["glue"] = wrap_nki(_bf_glue)
# END K140 NKI GLUE


# BEGIN K164 BF GLUE EXACT
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_glue_x(qk, vr, ve, mix, cf, sf, eps):
        P = 128
        N, C2 = qk.shape
        C = C2 // 2
        HD = 128
        HH = HD // 2
        NH2 = C2 // HD
        NH = NH2 // 2
        T = cf.shape[0]
        NS = N // T
        TT = T // P
        q = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        k = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        rq = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        rk = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        kn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        vm = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        cfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        mixs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        XS = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T1 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T2 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        XR = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        SQ = (nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf))
        SS = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        RR = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        MM = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        epsb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        XN = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        VR = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VE = (nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf))
        A1 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        A2 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VM = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        nisa.dma_copy(dst=mixs, src=mix.ap(pattern=[[0, P], [1, 2]], offset=0))
        nisa.memset(dst=epsb, value=eps)
        for t in nl.static_range(TT):
            nisa.dma_copy(dst=cfs[:, t, :, :, :], src=cf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=sfs[:, t, :, :, :], src=sf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm = MM[b]
                vrs, ves, a1, a2, vms = VR[b], VE[b], A1[b], A2[b], VM[b]
                rows = nl.ds(sq_i * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
                nisa.dma_copy(dst=vrs, src=vr[rows, :])
                nisa.dma_copy(dst=ves, src=ve[rows, :])
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :])
                nisa.activation(dst=sqf, op=nl.square, data=xr)
                nisa.tensor_reduce(dst=ss, op=nl.add, data=sqf, axis=2, keepdims=True)
                nisa.activation(dst=mm, op=nl.copy, data=ss, scale=1.0 / HD, bias=epsb)
                nisa.tensor_scalar(dst=rr, data=mm, op0=nl.rsqrt, operand0=None, engine=nisa.gpsimd_engine)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :])
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :])
                nisa.activation(dst=a1, op=nl.copy, data=vrs, scale=mixs[:, 0:1])
                nisa.activation(dst=a2, op=nl.copy, data=ves, scale=mixs[:, 1:2])
                nisa.tensor_tensor(dst=vms, data1=a1, data2=a2, op=nl.add)
                nisa.dma_copy(dst=vm[rows, :], src=vms)
        return q, k, rq, rk, qn, kn, vm

    _BFGLUEX_HAS_NKI = True
except Exception:
    _BFGLUEX_HAS_NKI = False
# END K164 BF GLUE EXACT


# BEGIN K164 NKI GLUE EXACT
NKI_GLUE_EXACT = False
DIAG_GLUE_EXACT = False


def k164_diag(device, rank, config):
    """--diag-glue-exact (never trains): at 24,576 tokens, the compiled glue (K80's ops as one compiled graph) against
    K142's program and K164's, on the same inputs at q|k scales 0.7, 3 and 10. Per program, scale and output: equal or
    the differing count and max |diff|; then each one's median time of 10 calls (scale 0.7). GLUEXDIAG lines, rank 0."""
    say = print if rank == 0 else (lambda *a, **k: None)
    if getattr(device, "type", None) != "neuron" or not (_BFGLUE_HAS_NKI and _BFGLUEX_HAS_NKI and "grid" in _K80_CALL):
        say("GLUEXDIAG skipped: needs a neuron device, nki and --nki-attn-fwd", flush=True)
        return None
    import torch_neuronx
    from torch_neuronx.nki_hop import wrap_nki
    bf = torch.bfloat16
    C, T, N, eps = config.n_embd, 1024, 24576, 1e-6
    NH = C // 128
    gen = torch.Generator().manual_seed(4040 + rank)
    base = torch.randn(N, 2 * C, generator=gen)
    vr = torch.randn(N, C, generator=gen).to(bf).to(device)
    ve = torch.randn(N, C, generator=gen).to(bf).to(device)
    ang = torch.rand(T, 2 * C, generator=gen) * 6.3
    sgn = torch.where(torch.arange(2 * C) % 128 < 64, 1.0, -1.0)
    cf, sf = ang.cos().to(bf).to(device), (ang.sin() * sgn).to(bf).to(device)
    mixb = torch.tensor([0.83, 0.41]).to(bf)
    mixd, mixf = mixb.to(device), mixb.float().reshape(1, 2).to(device)

    def ref_fn(qk_, vr_, ve_, mix_, cf_, sf_):
        x = qk_.view(N // T, T, 2 * C)
        rot = rotary_flat(x, swap_halves(x, 128), cf_.view(1, T, 2 * C), sf_.view(1, T, 2 * C)).view(N, 2 * C)
        q, k = rot[:, :C], rot[:, C:]
        qn, rq = _k46_norm(q.reshape(N, NH, 128), eps)
        kn, rk = _k46_norm(k.reshape(N, NH, 128), eps)
        vm = mix_[0] * vr_ + mix_[1] * ve_
        return (q.contiguous(), k.contiguous(), rq.reshape(N, NH), rk.reshape(N, NH), qn.reshape(N, C),
                kn.reshape(N, C), vm)
    grid = _K80_CALL["grid"]
    progs = {"k142": wrap_nki(_bf_glue)[grid], "k164": wrap_nki(_bf_glue_x)[grid]}
    fns = {"compiled": torch.compile(ref_fn, backend="neuron", dynamic=False)}
    for name, call in progs.items():
        fns[name] = torch.compile(lambda a, b, c, d, e, f, _c=call: _c(a, b, c, d, e, f, eps), backend="neuron",
                                  dynamic=False)
    exact = {n: True for n in progs}
    ms = {}
    for scale in (0.7, 3.0, 10.0):
        qk = (base * scale).to(bf).to(device)
        outs = {}
        for name, fn in fns.items():
            try:
                args = (qk, vr, ve, mixd if name == "compiled" else mixf, cf, sf)
                o = fn(*args)
                torch_neuronx.synchronize(device)
                if scale == 0.7:
                    ts = []
                    for _ in range(10):
                        torch_neuronx.synchronize(device)
                        t0 = time.perf_counter()
                        fn(*args)
                        torch_neuronx.synchronize(device)
                        ts.append(time.perf_counter() - t0)
                    ms[name] = sorted(ts)[5] * 1000
                outs[name] = [z.detach().float().cpu() for z in o]
            except Exception as e:
                say(f"GLUEXDIAG {name} failed at scale {scale}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        if "compiled" not in outs:
            return None
        for name in progs:
            if name not in outs:
                exact[name] = False
                continue
            parts = []
            for n, a, b in zip(("q", "k", "rq", "rk", "qn", "kn", "vm"), outs["compiled"], outs[name]):
                d = (a - b).abs()
                eq = torch.equal(a, b)
                exact[name] &= eq
                parts.append(f"{n} " + ("==" if eq else f"n {int((d > 0).sum())} max {float(d.max()):.2e}"))
            say(f"GLUEXDIAG s{scale:g} {name} vs compiled: " + "; ".join(parts), flush=True)
    say("GLUEXDIAG times (ms, median of 10): " + " ".join(f"{n} {v:.3f}" for n, v in ms.items()), flush=True)
    say("GLUEXDIAG summary: " + " ".join(f"{n} {'EXACT' if v else 'NOT exact'}" for n, v in exact.items()), flush=True)
    return None


def k164_install(on: bool, diag: bool) -> None:
    global NKI_GLUE_EXACT, DIAG_GLUE_EXACT
    NKI_GLUE_EXACT, DIAG_GLUE_EXACT = bool(on), bool(diag)
    if not NKI_GLUE_EXACT or "glue" not in _K140_CALL:
        return
    if not _BFGLUEX_HAS_NKI:
        raise RuntimeError("--nki-glue-exact: the exact glue program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K140_CALL["glue"] = wrap_nki(_bf_glue_x)
# END K164 NKI GLUE EXACT


# BEGIN K143 BF GLUE ST
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_glue_st(qk, vr, ve, mix, cf, sf, eps):
        P = 128
        N, C2 = qk.shape
        C = C2 // 2
        HD = 128
        HH = HD // 2
        NH2 = C2 // HD
        NH = NH2 // 2
        T = cf.shape[0]
        NS = N // T
        TT = T // P
        q = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        k = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        rq = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        rk = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        kn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        vm = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        cfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        mixs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        XS = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T1 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T2 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        XR = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        SQ = (nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf))
        SS = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        RR = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        MM = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        R0 = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        TN = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        XN = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        VR = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VE = (nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf))
        A1 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        A2 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VM = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        nisa.dma_copy(dst=mixs, src=mix.ap(pattern=[[0, P], [1, 2]], offset=0))
        for t in nl.static_range(TT):
            nisa.dma_copy(dst=cfs[:, t, :, :, :], src=cf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=sfs[:, t, :, :, :], src=sf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm, r0, tn = MM[b], R0[b], TN[b]
                vrs, ves, a1, a2, vms = VR[b], VE[b], A1[b], A2[b], VM[b]
                rows = nl.ds(sq_i * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
                nisa.dma_copy(dst=vrs, src=vr[rows, :])
                nisa.dma_copy(dst=ves, src=ve[rows, :])
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                for hh in nl.static_range(NH2):
                    nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                           reduce_res=ss[:, hh, :])
                nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
                nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
                nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
                nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
                nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.activation(dst=a1, op=nl.copy, data=vrs, scale=mixs[:, 0:1])
                nisa.activation(dst=a2, op=nl.copy, data=ves, scale=mixs[:, 1:2])
                nisa.tensor_tensor(dst=vms, data1=a1, data2=a2, op=nl.add)
                nisa.dma_copy(dst=vm[rows, :], src=vms, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        return q, k, rq, rk, qn, kn, vm

    _BFGLUEST_HAS_NKI = True
except Exception:
    _BFGLUEST_HAS_NKI = False
# END K143 BF GLUE ST


# BEGIN K143 BF GLUE ALL
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_glue_all(qk, vr, ve, mix, cf, sf, eps):
        P = 128
        N, C2 = qk.shape
        C = C2 // 2
        HD = 128
        HH = HD // 2
        NH2 = C2 // HD
        NH = NH2 // 2
        T = cf.shape[0]
        NS = N // T
        TT = T // P
        q = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        k = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        rq = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        rk = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        kn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        vm = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        cfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        mixs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        XS = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T1 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T2 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        XR = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        SQ = (nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf))
        SS = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        RR = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        MM = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        R0 = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        TN = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        XN = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        VR = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VE = (nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf))
        A1 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        A2 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VM = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        nisa.dma_copy(dst=mixs, src=mix.ap(pattern=[[0, P], [1, 2]], offset=0))
        for t in nl.static_range(TT):
            nisa.dma_copy(dst=cfs[:, t, :, :, :], src=cf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=sfs[:, t, :, :, :], src=sf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm, r0, tn = MM[b], R0[b], TN[b]
                vrs, ves, a1, a2, vms = VR[b], VE[b], A1[b], A2[b], VM[b]
                rows = nl.ds(sq_i * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=vrs, src=vr[rows, :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=ves, src=ve[rows, :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                for hh in nl.static_range(NH2):
                    nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                           reduce_res=ss[:, hh, :])
                nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
                nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
                nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
                nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
                nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.activation(dst=a1, op=nl.copy, data=vrs, scale=mixs[:, 0:1])
                nisa.activation(dst=a2, op=nl.copy, data=ves, scale=mixs[:, 1:2])
                nisa.tensor_tensor(dst=vms, data1=a1, data2=a2, op=nl.add)
                nisa.dma_copy(dst=vm[rows, :], src=vms, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        return q, k, rq, rk, qn, kn, vm

    _BFGLUEALL_HAS_NKI = True
except Exception:
    _BFGLUEALL_HAS_NKI = False
# END K143 BF GLUE ALL


# BEGIN K144 BF GLUE STV
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_glue_stv(qk, vr, ve, mix, cf, sf, eps):
        P = 128
        N, C2 = qk.shape
        C = C2 // 2
        HD = 128
        HH = HD // 2
        NH2 = C2 // HD
        NH = NH2 // 2
        T = cf.shape[0]
        NS = N // T
        TT = T // P
        q = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        k = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        rq = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        rk = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        kn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        vm = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        cfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        mixs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        k128 = nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf)
        keps = nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf)
        khalf = nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf)
        k15 = nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf)
        XS = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T1 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T2 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        XR = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        SQ = (nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf))
        SS = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        RR = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        MM = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        R0 = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        TN = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        XN = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        VR = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VE = (nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf))
        A1 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        A2 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VM = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        nisa.dma_copy(dst=mixs, src=mix.ap(pattern=[[0, P], [1, 2]], offset=0))
        nisa.memset(dst=k128, value=1.0 / HD)
        nisa.memset(dst=keps, value=eps)
        nisa.memset(dst=khalf, value=-0.5)
        nisa.memset(dst=k15, value=1.5)
        for t in nl.static_range(TT):
            nisa.dma_copy(dst=cfs[:, t, :, :, :], src=cf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=sfs[:, t, :, :, :], src=sf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
        for sq_i in nl.sequential_range(NS):
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm, r0, tn = MM[b], R0[b], TN[b]
                vrs, ves, a1, a2, vms = VR[b], VE[b], A1[b], A2[b], VM[b]
                rows = nl.ds(sq_i * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
                nisa.dma_copy(dst=vrs, src=vr[rows, :])
                nisa.dma_copy(dst=ves, src=ve[rows, :])
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                for hh in nl.static_range(NH2):
                    nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                           reduce_res=ss[:, hh, :])
                nisa.tensor_tensor(dst=mm, data1=ss, data2=k128, op=nl.multiply)
                nisa.tensor_tensor(dst=mm, data1=mm, data2=keps, op=nl.add)
                nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
                nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=khalf, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=k15, op=nl.add)
                nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :], dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                nisa.tensor_tensor(dst=a1, data1=vrs, data2=mixs[:, 0:1].broadcast(1, C),
                                   op=nl.multiply)
                nisa.tensor_tensor(dst=a2, data1=ves, data2=mixs[:, 1:2].broadcast(1, C),
                                   op=nl.multiply)
                nisa.tensor_tensor(dst=vms, data1=a1, data2=a2, op=nl.add)
                nisa.dma_copy(dst=vm[rows, :], src=vms, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        return q, k, rq, rk, qn, kn, vm

    _BFGLUESTV_HAS_NKI = True
except Exception:
    _BFGLUESTV_HAS_NKI = False
# END K144 BF GLUE STV


# BEGIN K143 NKI GLUE DMA
NKI_GLUE_DMA = "base"
DIAG_GLUE_DMA = False
_K143_CALL = {}


def k143_diag(device, rank, config):
    """--diag-glue-dma (never trains): at 24,576 tokens, K142's glue program against its st/all routings on the same
    inputs: the median of 10 calls each, and every output torch.equal to K142's."""
    if getattr(device, "type", None) != "neuron" or "base" not in _K143_CALL:
        if rank == 0:
            print("GLUEDMA skipped: needs a neuron device, nki and --nki-attn-fwd", flush=True)
        return None
    import torch_neuronx
    bf = torch.bfloat16
    C, T, N, eps = config.n_embd, 1024, 24576, 1e-6
    g = torch.Generator().manual_seed(4343 + rank)
    qk = (torch.randn(N, 2 * C, generator=g) * 0.7).to(bf).to(device)
    vr = torch.randn(N, C, generator=g).to(bf).to(device)
    ve = torch.randn(N, C, generator=g).to(bf).to(device)
    ang = torch.rand(T, 2 * C, generator=g) * 6.3
    sgn = torch.where(torch.arange(2 * C) % 128 < 64, 1.0, -1.0)
    cf, sf = ang.cos().to(bf).to(device), (ang.sin() * sgn).to(bf).to(device)
    mixf = torch.tensor([0.83, 0.41]).to(bf).float().reshape(1, 2).to(device)
    outs, ms = {}, {}
    for name in ("base", "st", "all", "stv"):
        call = _K143_CALL[name][_K80_CALL["grid"]]
        try:
            f = torch.compile(lambda a, b, c, d, e, h, _c=call: _c(a, b, c, d, e, h, eps), backend="neuron", dynamic=False)
            t0 = time.perf_counter()
            o = f(qk, vr, ve, mixf, cf, sf)
            torch_neuronx.synchronize(device)
            first = time.perf_counter() - t0
            ts = []
            for _ in range(10):
                torch_neuronx.synchronize(device)
                t0 = time.perf_counter()
                f(qk, vr, ve, mixf, cf, sf)
                torch_neuronx.synchronize(device)
                ts.append(time.perf_counter() - t0)
            outs[name] = [z.detach().cpu() for z in o]
            ms[name] = sorted(ts)[5] * 1000
            same = "" if name == "base" else ("; outputs == base" if all(torch.equal(a, b) for a, b in zip(outs[name], outs["base"]))
                                              else "; OUTPUTS DIFFER from base")
            print(f"GLUEDMA r{rank} {name}: {ms[name]:.3f} ms at N={N} (compile + first {first:.0f} s){same}", flush=True)
        except Exception as e:
            print(f"GLUEDMA r{rank} {name} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if "base" in ms:
        print(f"GLUEDMA r{rank} summary (ms, variant - base): " + ", ".join(f"{n} {ms[n] - ms['base']:+.3f}" for n in ("st", "all", "stv") if n in ms), flush=True)
    return None


def k143_install(mode: str, diag: bool) -> None:
    global NKI_GLUE_DMA, DIAG_GLUE_DMA
    NKI_GLUE_DMA, DIAG_GLUE_DMA = str(mode or "base"), bool(diag)
    if (NKI_GLUE_DMA == "base" and not DIAG_GLUE_DMA) or "grid" not in _K80_CALL:
        return
    if not (_BFGLUE_HAS_NKI and _BFGLUEST_HAS_NKI and _BFGLUEALL_HAS_NKI and _BFGLUESTV_HAS_NKI):
        raise RuntimeError("--nki-glue-dma/--diag-glue-dma: a glue program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K143_CALL.update(base=wrap_nki(_bf_glue), st=wrap_nki(_bf_glue_st), all=wrap_nki(_bf_glue_all),
                      stv=wrap_nki(_bf_glue_stv))
    if NKI_GLUE_DMA != "base" and "glue" in _K140_CALL:
        _K140_CALL["glue"] = _K143_CALL[NKI_GLUE_DMA]
# END K143 NKI GLUE DMA


# BEGIN K145 BF ATTN FWD V4C D3
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_attn_fwd4c_d3(q, k, v, db, scale):
        P = 128
        KC = 512
        N, C = q.shape
        HD = 128
        VW = HD + 2
        NH = C // HD
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        o = nl.ndarray((N, C), dtype=q.dtype, buffer=nl.shared_hbm)
        lse = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=q.dtype, buffer=nl.sbuf)
        v_sb = nl.ndarray((P, 2, TT, VW), dtype=q.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 3, KC), dtype=q.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        db_sb = nl.ndarray((P, TT * 3), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        lse_sb = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, 2, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)
        s0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s2 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        o0 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o1 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o2 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o3 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        sbufs = (s0, s1, s2)
        obufs = (o0, o1, o2, o3)
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=v_sb[:, :, :, HD:VW], value=1.0)
        for sq in nl.sequential_range(NS):
            nisa.dma_copy(dst=db_sb, src=db.ap(pattern=[[TT * 3, P], [1, TT * 3]], offset=sq * T * 3))
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=q[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=k[rows, hs])
                nisa.dma_copy(dst=v_sb[:, b, :, 0:HD], src=v.ap(pattern=[[C, P], [P * C, TT], [1, HD]],
                                                                offset=sq * T * C + h * HD))
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 3
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.range_select(dst=sp[:, nl.ds(0, w)], on_true_tile=sp[:, nl.ds(0, w)],
                                          comp_op0=nl.greater_equal, comp_op1=nl.less,
                                          bound0=db_sb[:, 3 * j:3 * j + 1], bound1=db_sb[:, 3 * j + 2:3 * j + 3],
                                          range_start=c * KC + t0 * P, on_false_value=-3.4028235e38)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=v_sb[:, b, j, :], accumulate=(j > 0))
                    cb = c % 2
                    for t in nl.static_range(TPC):
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                        nisa.tensor_scalar(dst=o_sb[:, cb, t, :], data=obufs[t][:, nl.ds(0, HD)], op0=nl.multiply,
                                           operand0=rinv[:, h, qt:qt + 1])
                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=(sq * T + c * KC) * C + h * HD),
                                  src=o_sb[:, cb, :, :])
            nisa.activation(dst=lse_sb, op=nl.log, data=rinv)
            nisa.tensor_scalar(dst=lse_sb, data=lse_sb, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=16.0)
            for t in nl.static_range(TT):
                nisa.dma_copy(dst=lse[nl.ds(sq * T + t * P, P), :], src=lse_sb[:, :, t])
        return o, lse

    _BFATTN4CD3_HAS_NKI = True
except Exception:
    _BFATTN4CD3_HAS_NKI = False
# END K145 BF ATTN FWD V4C D3


# BEGIN K145 BB ATTN BWD V3F
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_bwd3f(q, k, v, o, do, db, scale):
        P = 128
        KC = 512
        N, C = q.shape
        NH = C // 128
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        dqT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dkT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dvT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        k_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        do_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        qT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        vT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        doT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        rinv = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        dd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)
        db_sb = nl.ndarray((P, TT * 3), dtype=nl.float32, buffer=nl.sbuf)
        p_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ds_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        dsT = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ob = nl.ndarray((P, KC), dtype=q.dtype, buffer=nl.sbuf)
        ex = nl.ndarray((P, 2, KC), dtype=nl.float32, buffer=nl.sbuf)
        rsum = nl.ndarray((P, TT, 2), dtype=nl.float32, buffer=nl.sbuf)
        tsum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        s_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dp_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        sbk = (s_ps, dp_ps)
        nisa.memset(dst=nb16, value=-16.0)
        for sq in nl.sequential_range(NS):
            nisa.dma_copy(dst=db_sb, src=db.ap(pattern=[[TT * 3, P], [1, TT * 3]], offset=sq * T * 3))
            for h in nl.static_range(NH):
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_copy(dst=q_sb, src=q.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=k_sb, src=k.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=o_sb, src=o.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=do_sb, src=do.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                for t in nl.static_range(TT):
                    nisa.tensor_tensor(dst=prod, data1=do_sb[:, t, :], data2=o_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=dd[:, t, :], op=nl.add, data=prod, axis=1, keepdims=True)
                nisa.dma_transpose(dst=qT, src=q[rows, hs])
                nisa.dma_transpose(dst=kT, src=k[rows, hs])
                nisa.dma_transpose(dst=vT, src=v[rows, hs])
                nisa.dma_transpose(dst=doT, src=do[rows, hs])
                for i in nl.static_range(TT):
                    ncs = i // TPC + 1
                    for c in nl.static_range(ncs):
                        sp = sbk[(i + c) % 2]
                        nisa.nc_matmul(dst=sp, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.range_select(dst=sp, on_true_tile=sp, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=db_sb[:, 3 * i + 1:3 * i + 2], bound1=db_sb[:, 3 * i:3 * i + 1],
                                          range_start=c * KC, on_false_value=-3.4028235e38)
                        nisa.activation_reduce(dst=ex[:, (i + c) % 2, :], op=nl.exp, data=sp, reduce_op=nl.add,
                                               reduce_res=rsum[:, i, c:c + 1], scale=scale, bias=nb16)
                    if ncs == 1:
                        nisa.reciprocal(dst=rinv[:, i, :], data=rsum[:, i, 0:1])
                    else:
                        nisa.tensor_tensor(dst=tsum[:, i, :], data1=rsum[:, i, 0:1], data2=rsum[:, i, 1:2], op=nl.add)
                        nisa.reciprocal(dst=rinv[:, i, :], data=tsum[:, i, :])
                    for c in nl.static_range(ncs):
                        sp = sbk[(i + c) % 2]
                        nisa.nc_matmul(dst=sp, stationary=doT[:, nl.ds(i * P, P)], moving=vT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.activation(dst=p_all[:, i, nl.ds(c * KC, KC)], op=nl.copy, data=ex[:, (i + c) % 2, :],
                                        scale=rinv[:, i, :])
                        nisa.scalar_tensor_tensor(dst=ds_all[:, i, nl.ds(c * KC, KC)], data=sp, op0=nl.subtract,
                                                  operand0=dd[:, i, :], op1=nl.multiply, operand1=p_all[:, i, nl.ds(c * KC, KC)])
                for c in nl.static_range(NCH):
                    i0 = c * TPC
                    for i in nl.static_range(i0, TT):
                        if c == 0:
                            nisa.nc_matmul(dst=dv0, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk0, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                        else:
                            nisa.nc_matmul(dst=dv1, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk1, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                    if c == 0:
                        nisa.activation(dst=ob, op=nl.copy, data=dv0)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                        nisa.activation(dst=ob, op=nl.copy, data=dk0, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=dv1)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                        nisa.activation(dst=ob, op=nl.copy, data=dk1, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
                for j in nl.static_range(TT):
                    for i in nl.static_range((j // TPC) * TPC, j):
                        nisa.memset(dst=dsT[:, j, nl.ds(i * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                    for i in nl.static_range(j, TT):
                        nisa.dma_transpose(dst=dsT[:, j, nl.ds(i * P, P)], src=ds_all[:, i, nl.ds(j * P, P)])
                for c in nl.static_range(NCH):
                    jmax = (c + 1) * TPC
                    for j in nl.static_range(jmax):
                        if c == 0:
                            nisa.nc_matmul(dst=dq0, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                           accumulate=(j > 0))
                        else:
                            nisa.nc_matmul(dst=dq1, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                           accumulate=(j > 0))
                    if c == 0:
                        nisa.activation(dst=ob, op=nl.copy, data=dq0, scale=scale)
                    else:
                        nisa.activation(dst=ob, op=nl.copy, data=dq1, scale=scale)
                    nisa.dma_copy(dst=dqT[hs, nl.ds(sq * T + c * KC, KC)], src=ob)
        return dqT, dkT, dvT

    _BBA3F_HAS_NKI = True
except Exception:
    _BBA3F_HAS_NKI = False
# END K145 BB ATTN BWD V3F


# BEGIN K145 DOC MASK
DOC_MASK = False
DIAG_DOC_MASK = False
_K145_CALL = {}


def _k145_layout(doc, b, t):
    """doc_bounds [b, t, 3] -> the programs' layout: [b, 128, t / 128, 3] (token s*t + j*128 + p at [s, p, j]) as [N, 3]."""
    return doc.reshape(b, t // 128, 128, 3).permute(0, 2, 1, 3).contiguous().reshape(b * t, 3)


def _k145_unlayout(db, b, t):
    return db.reshape(b, 128, t // 128, 3).permute(0, 2, 1, 3).reshape(b, t, 3)


def _k145_doc(split, idx):
    """SplitCompiledGPT: doc_bounds for this step's tokens (its own small compiled graph on the chip), or None. K148: on
    the chip with K145's programs installed, already in their layout (_k145_layout), once per step, not per block."""
    bos = getattr(split.gpt.config, "doc_bos", -1)
    if bos < 0:
        return None
    fn = split.__dict__.get("_k145_doc_fn")
    if fn is None:
        if idx.device.type == "neuron":
            laid = "attn" in _K145_CALL and idx.shape[1] % 128 == 0
            fn = torch.compile((lambda i, bo: _k145_layout(doc_bounds(i, bo), i.shape[0], i.shape[1])) if laid else doc_bounds,
                               backend="neuron", dynamic=False)
        else:
            fn = doc_bounds
        split.__dict__["_k145_doc_fn"] = fn
    return fn(idx, bos)


def _k145_attn(q2, k2, v2, db, scale, T):
    """_k80_attn with document masking: the K145 program on the chip, else doc_sdpa. Token-major [N, C] in and out."""
    N, C = q2.shape
    if ("attn" in _K145_CALL and q2.device.type == "neuron" and q2.dtype == torch.bfloat16 and T == 1024
            and C % 128 == 0 and N % T == 0):
        o, _ = _K145_CALL["attn"][_K80_CALL["grid"]](q2.contiguous(), k2.contiguous(), v2.contiguous(), db, scale)
        return o
    qh, kh, vh = (z.view(N // T, T, C // 128, 128).transpose(1, 2) for z in (q2, k2, v2))
    return doc_sdpa(qh, kh, vh, scale, _k145_unlayout(db, N // T, T)).transpose(1, 2).reshape(N, C)


def _k145_b3a_t(q, k, v, o, do, db, scale, T=1024):
    """_k46_b3a_t with document masking (FP32 math, bf16 out)."""
    N, C = q.shape
    T, D = min(T, N), 128
    b, NH = N // T, C // D
    heads = lambda z: z.reshape(b, T, NH, D).transpose(1, 2).float()
    qh, kh, vh, oh, doh = map(heads, (q, k, v, o, do))
    s = (qh @ kh.transpose(-1, -2)) * scale
    bd = _k145_unlayout(db, b, T).float()
    kp = torch.arange(T, device=q.device, dtype=torch.float32)
    allowed = ((kp[None, None, :] <= bd[:, :, 0:1]) & (kp[None, None, :] >= bd[:, :, 1:2])).unsqueeze(1)
    p = torch.softmax(s.masked_fill(~allowed, float("-inf")), dim=-1)
    dv = p.transpose(-1, -2) @ doh
    ds = p * (doh @ vh.transpose(-1, -2) - (doh * oh).sum(-1, keepdim=True))
    dq, dk = scale * (ds @ kh), scale * (ds.transpose(-1, -2) @ qh)
    back = lambda z: z.transpose(1, 2).reshape(N, C).t().contiguous().to(q.dtype)
    return back(dq), back(dk), back(dv)


def _k145_b3a_call(db, T, nki):
    """calls["b3a"] for a block saved with document bounds: B3a's contract (q, k, v, o, do, scale) with db bound."""
    if nki:
        prog = _K145_CALL["b3a"][_K80_CALL["grid"]]
        return lambda q, k, v, o, do, scale: prog(q, k, v, o, do, db, scale)
    return lambda q, k, v, o, do, scale: _k145_b3a_t(q, k, v, o, do, db, scale, T=T)


def k145_diag(device, rank, config):
    """--diag-doc-mask (never trains): at 24,576 tokens (24 sequences), K145's programs against the production ones on the
    same inputs, the median of 10 calls each: forward v4c_d3 vs v4c_w, B3a v3f vs v3c. With no BOS, v4c_d3's outputs
    must equal v4c_w's and v3f's be within 1e-3 rel_l2 of v3c's; with about 1.4 BOS per sequence (the eval stream's
    rate), the masked outputs against torch's masked math in fp32 on the CPU (doc_sdpa and _k145_b3a_t)."""
    if getattr(device, "type", None) != "neuron" or "attn" not in _K145_CALL:
        if rank == 0:
            print("DOCDIAG skipped: needs a neuron device, nki and --nki-attn-fwd", flush=True)
        return None
    import torch_neuronx
    from torch_neuronx.nki_hop import wrap_nki
    bf = torch.bfloat16
    C, T, N, scale = config.n_embd, 1024, 24576, 0.12
    NH, B = C // 128, N // T
    g = torch.Generator().manual_seed(1450 + rank)
    hn = lambda z: (z.view(N, NH, 128) * torch.rsqrt(z.view(N, NH, 128).pow(2).mean(-1, keepdim=True) + 1e-6)).view(N, C)
    q = hn(torch.randn(N, C, generator=g)).to(bf)
    k = hn(torch.randn(N, C, generator=g)).to(bf)
    v = torch.randn(N, C, generator=g).to(bf)
    do = (torch.randn(N, C, generator=g) * 0.1).to(bf)
    none = torch.full((B, T), -1, dtype=torch.int64)
    some = torch.where(torch.rand(B, T, generator=g) < 1.4 / T, 0, -1)
    grid = _K80_CALL["grid"]
    prod_f, prod_b = wrap_nki(_bf_attn_fwd4c_w)[grid], wrap_nki(_bb_attn_bwd3c)[grid]
    mine_f, mine_b = _K145_CALL["attn"][grid], _K145_CALL["b3a"][grid]

    def timed(fn, *a):
        f = torch.compile(lambda *z: fn(*z, scale), backend="neuron", dynamic=False)
        out = f(*a)
        torch_neuronx.synchronize(device)
        ts = []
        for _ in range(10):
            torch_neuronx.synchronize(device)
            t0 = time.perf_counter()
            f(*a)
            torch_neuronx.synchronize(device)
            ts.append(time.perf_counter() - t0)
        return [z.detach().cpu() for z in out], sorted(ts)[5] * 1000
    rel = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
    dev = lambda *z: [y.to(device) for y in z]
    try:
        (o_w, l_w), ms_w = timed(prod_f, *dev(q, k, v))
        (dq_c, dk_c, dv_c), ms_c = timed(prod_b, *dev(q, k, v, o_w.to(bf), do))
        for name, ids in (("no BOS", none), ("BOS", some)):
            doc = doc_bounds(ids, 0)
            db = _k145_layout(doc, B, T)
            (o_d, l_d), ms_d = timed(mine_f, *dev(q, k, v, db))
            (dq_f, dk_f, dv_f), ms_f = timed(mine_b, *dev(q, k, v, o_d.to(bf), do, db))
            if name == "no BOS":
                chk = (f"fwd outputs {'== v4c_w' if torch.equal(o_d, o_w) and torch.equal(l_d, l_w) else 'DIFFER from v4c_w'}; "
                       f"bwd rel vs v3c dq {rel(dq_f, dq_c):.1e} dk {rel(dk_f, dk_c):.1e} dv {rel(dv_f, dv_c):.1e}")
            else:
                qh, kh, vh = (z.float().view(B, T, NH, 128).transpose(1, 2) for z in (q, k, v))
                o_ref = doc_sdpa(qh, kh, vh, scale, doc).transpose(1, 2).reshape(N, C)
                gq, gk, gv = _k145_b3a_t(q.float(), k.float(), v.float(), o_ref, do.float(), db, scale)
                chk = (f"rel vs fp32 torch: o {rel(o_d, o_ref):.1e}, dq {rel(dq_f, gq):.1e} dk {rel(dk_f, gk):.1e} "
                       f"dv {rel(dv_f, gv):.1e}")
            print(f"DOCDIAG r{rank} {name}: fwd {ms_d:.3f} ms (v4c_w {ms_w:.3f}, {ms_d - ms_w:+.3f}); bwd {ms_f:.3f} ms "
                  f"(v3c {ms_c:.3f}, {ms_f - ms_c:+.3f}); {chk}", flush=True)
    except Exception as e:
        print(f"DOCDIAG r{rank} failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
    return None


def k145_install(on: bool, diag: bool) -> None:
    global DOC_MASK, DIAG_DOC_MASK
    DOC_MASK, DIAG_DOC_MASK = bool(on), bool(diag)
    if not (DOC_MASK or DIAG_DOC_MASK) or "grid" not in _K80_CALL:
        return
    if not (_BFATTN4CD3_HAS_NKI and _BBA3F_HAS_NKI):
        raise RuntimeError("--doc-mask/--diag-doc-mask: a K145 program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K145_CALL.update(attn=wrap_nki(_bf_attn_fwd4c_d3), b3a=wrap_nki(_bb_attn_bwd3f))
# END K145 DOC MASK


# BEGIN K146 DIAG GLUE REAL
DIAG_GLUE_REAL = ""


def k146_diag(device, rank, path):
    """--diag-glue-real CKPT: GLUEREAL lines per layer (split, glue, near-zero heads); every rank runs it, rank 0 prints."""
    say = print if rank == 0 else (lambda *a, **k: None)
    if getattr(device, "type", None) != "neuron" or "grid" not in _K80_CALL or not _BFGLUE_HAS_NKI:
        say("GLUEREAL skipped: needs a neuron device, nki and --nki-attn-fwd", flush=True)
        return None
    global COMPUTE_DTYPE
    import torch_neuronx
    from torch_neuronx.nki_hop import wrap_nki
    bf = torch.bfloat16
    payload = torch_load_weights(path, map_location="cpu")
    cfg = GPTConfig(**payload["model_config"])
    keep = COMPUTE_DTYPE
    COMPUTE_DTYPE = torch.float32
    try:
        m = GPT(cfg)
        m.init_weights()
        m.load_state_dict(payload["model_state"], strict=True)
        m.train(False)
        tok = ensure_tokenizer(build_if_missing=False)
        x, _y, _s = next(_protected_prepare.make_eval_dataloader(tok, 2, 1024, "public_val", "cpu"))
        cap = {}
        hooks = [blk.attn.register_forward_pre_hook(
                     lambda mod, args, _i=i: (cap.setdefault(_i, (args[0].detach(), args[3].detach())), None)[1])
                 for i, blk in enumerate(m.transformer.h)]
        with torch.no_grad():
            m(x.long())
        for h_ in hooks:
            h_.remove()
    finally:
        COMPUTE_DTYPE = keep
    C, T, NH, eps = cfg.n_embd, 1024, cfg.n_head, float(cfg.norm_eps)
    N = 24 * T
    glue = wrap_nki(_bf_glue)[_K80_CALL["grid"]]
    cf = m.rope_cf.reshape(T, 2 * C).to(bf).to(device)
    sf = m.rope_sf.reshape(T, 2 * C).to(bf).to(device)

    def ref_fn(qk_, vr_, ve_, mix_, cf_, sf_):
        z = qk_.view(N // T, T, 2 * C)
        rot = rotary_flat(z, swap_halves(z, 128), cf_.view(1, T, 2 * C), sf_.view(1, T, 2 * C)).view(N, 2 * C)
        q, k = rot[:, :C], rot[:, C:]
        qn, rq = _k46_norm(q.reshape(N, NH, 128), eps)
        kn, rk = _k46_norm(k.reshape(N, NH, 128), eps)
        vm = mix_[0] * vr_ + mix_[1] * ve_
        return (q.contiguous(), k.contiguous(), rq.reshape(N, NH), rk.reshape(N, NH), qn.reshape(N, C),
                kn.reshape(N, C), vm)

    def fused_fn(xn_, wf_):
        return F.linear(xn_, wf_)

    def split_fn(xn_, wqk_, wv_, wgm_):
        return F.linear(xn_, wqk_), F.linear(xn_, wv_), F.linear(xn_, wgm_)
    comp = lambda f: torch.compile(f, backend="neuron", dynamic=False)
    ref_c, glue_c, fused_c, split_c = comp(ref_fn), comp(lambda *a: glue(*a, eps)), comp(fused_fn), comp(split_fn)
    rep = lambda z: z.detach().to(bf).reshape(2 * T, -1).repeat(12, 1).contiguous().to(device)
    for i, blk in enumerate(m.transformer.h):
        try:
            a = blk.attn
            xn, ve = rep(cap[i][0]), rep(cap[i][1])
            w = [p.detach().to(bf) for p in (a.c_q.weight, a.c_k.weight, a.c_v.weight, a.attn_gate.weight,
                                              blk.memory_gate.weight)]
            fused = fused_c(xn, torch.cat(w, dim=0).to(device))
            split = split_c(xn, torch.cat(w[:2], 0).to(device), w[2].to(device), torch.cat(w[3:], 0).to(device))
            torch_neuronx.synchronize(device)
            fu, sp = fused.cpu().float(), torch.cat([z.cpu().float() for z in split], dim=-1)
            ds = (fu - sp).abs()
            qk, vr = split[0], split[1]
            mixb = a.value_mix.detach().to(bf)
            o_ref = [z.cpu().float() for z in ref_c(qk, vr, ve, mixb.to(device), cf, sf)]
            o_nki = [z.cpu().float() for z in glue_c(qk, vr, ve, mixb.float().reshape(1, 2).to(device), cf, sf)]
            parts = []
            for n_, r_, g_ in zip(("q", "k", "rq", "rk", "qn", "kn", "vm"), o_ref, o_nki):
                d_ = (r_ - g_).abs()
                parts.append(f"{n_} n {int((d_ > 0).sum())} max {float(d_.max()):.2e} "
                             f"rel {float((d_ / r_.abs().clamp_min(1e-30)).max()):.1e}")
            msq = lambda r: (1.0 / r.square() - eps).clamp_min(0).amin(0)
            say(f"GLUEREAL L{i} split vs fused: n {int((ds > 0).sum())} of {ds.numel()} max {float(ds.max()):.2e}; "
                  f"glue vs compiled: " + "; ".join(parts), flush=True)
            say(f"GLUEREAL L{i} min mean(q^2) per head " + " ".join(f"{v:.1e}" for v in msq(o_ref[2]).tolist())
                  + " | k " + " ".join(f"{v:.1e}" for v in msq(o_ref[3]).tolist()), flush=True)
        except Exception as e:
            say(f"GLUEREAL L{i} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return None
# END K146 DIAG GLUE REAL


# BEGIN K147 BB ATTN BWD V3G
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bb_attn_bwd3g(q, k, v, o, do, db, scale):
        P = 128
        KC = 512
        N, C = q.shape
        NH = C // 128
        HD = C // NH
        T = min(1024, N)
        NS = N // T
        TT = T // P
        NCH = T // KC
        TPC = KC // P
        dqT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dkT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        dvT = nl.ndarray((C, N), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        k_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        do_sb = nl.ndarray((P, TT, HD), dtype=q.dtype, buffer=nl.sbuf)
        qT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        vT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        doT = nl.ndarray((P, T), dtype=q.dtype, buffer=nl.sbuf)
        rinv = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        dd = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        prod = nl.ndarray((P, HD), dtype=nl.float32, buffer=nl.sbuf)
        db_sb = nl.ndarray((P, TT * 3), dtype=nl.float32, buffer=nl.sbuf)
        p_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ds_all = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        dsT = nl.ndarray((P, TT, T), dtype=q.dtype, buffer=nl.sbuf)
        ob0 = nl.ndarray((P, KC), dtype=q.dtype, buffer=nl.sbuf)
        ob1 = nl.ndarray((P, KC), dtype=q.dtype, buffer=nl.sbuf)
        ex = nl.ndarray((P, 2, KC), dtype=nl.float32, buffer=nl.sbuf)
        rsum = nl.ndarray((P, TT, 2), dtype=nl.float32, buffer=nl.sbuf)
        tsum = nl.ndarray((P, TT, 1), dtype=nl.float32, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        s_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dp_ps = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dv1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dk1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dq0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        dpb = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        sbk = (s_ps, dp_ps)
        nisa.memset(dst=nb16, value=-16.0)
        for sq in nl.sequential_range(NS):
            nisa.dma_copy(dst=db_sb, src=db.ap(pattern=[[TT * 3, P], [1, TT * 3]], offset=sq * T * 3))
            for h in nl.static_range(NH):
                hs = nl.ds(h * HD, HD)
                rows = nl.ds(sq * T, T)
                nisa.dma_copy(dst=q_sb, src=q.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=k_sb, src=k.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=o_sb, src=o.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                nisa.dma_copy(dst=do_sb, src=do.ap(pattern=[[C, P], [P * C, TT], [1, HD]], offset=sq * T * C + h * HD))
                for t in nl.static_range(TT):
                    nisa.tensor_tensor(dst=prod, data1=do_sb[:, t, :], data2=o_sb[:, t, :], op=nl.multiply)
                    nisa.tensor_reduce(dst=dd[:, t, :], op=nl.add, data=prod, axis=1, keepdims=True)
                nisa.dma_transpose(dst=qT, src=q[rows, hs])
                nisa.dma_transpose(dst=kT, src=k[rows, hs])
                nisa.dma_transpose(dst=vT, src=v[rows, hs])
                nisa.dma_transpose(dst=doT, src=do[rows, hs])
                for i in nl.static_range(TT):
                    ncs = i // TPC + 1
                    for c in nl.static_range(ncs):
                        sp = sbk[(i + c) % 2]
                        nisa.nc_matmul(dst=sp, stationary=qT[:, nl.ds(i * P, P)], moving=kT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.range_select(dst=sp, on_true_tile=sp, comp_op0=nl.greater_equal, comp_op1=nl.less_equal,
                                          bound0=db_sb[:, 3 * i + 1:3 * i + 2], bound1=db_sb[:, 3 * i:3 * i + 1],
                                          range_start=c * KC, on_false_value=-3.4028235e38)
                        nisa.activation_reduce(dst=ex[:, (i + c) % 2, :], op=nl.exp, data=sp, reduce_op=nl.add,
                                               reduce_res=rsum[:, i, c:c + 1], scale=scale, bias=nb16)
                    if ncs == 1:
                        nisa.reciprocal(dst=rinv[:, i, :], data=rsum[:, i, 0:1])
                    else:
                        nisa.tensor_tensor(dst=tsum[:, i, :], data1=rsum[:, i, 0:1], data2=rsum[:, i, 1:2], op=nl.add)
                        nisa.reciprocal(dst=rinv[:, i, :], data=tsum[:, i, :])
                    for c in nl.static_range(ncs):
                        nisa.nc_matmul(dst=dpb, stationary=doT[:, nl.ds(i * P, P)], moving=vT[:, nl.ds(c * KC, KC)],
                                       accumulate=False)
                        nisa.activation(dst=p_all[:, i, nl.ds(c * KC, KC)], op=nl.copy, data=ex[:, (i + c) % 2, :],
                                        scale=rinv[:, i, :])
                        nisa.scalar_tensor_tensor(dst=ds_all[:, i, nl.ds(c * KC, KC)], data=dpb, op0=nl.subtract,
                                                  operand0=dd[:, i, :], op1=nl.multiply, operand1=p_all[:, i, nl.ds(c * KC, KC)])
                for c in nl.static_range(NCH):
                    i0 = c * TPC
                    for i in nl.static_range(i0, TT):
                        if c == 0:
                            nisa.nc_matmul(dst=dv0, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk0, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                        else:
                            nisa.nc_matmul(dst=dv1, stationary=do_sb[:, i, :], moving=p_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                            nisa.nc_matmul(dst=dk1, stationary=q_sb[:, i, :], moving=ds_all[:, i, nl.ds(c * KC, KC)],
                                           accumulate=(i > i0))
                    if c == 0:
                        nisa.activation(dst=ob0, op=nl.copy, data=dv0)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob0)
                        nisa.activation(dst=ob1, op=nl.copy, data=dk0, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob1)
                    else:
                        nisa.activation(dst=ob0, op=nl.copy, data=dv1)
                        nisa.dma_copy(dst=dvT[hs, nl.ds(sq * T + c * KC, KC)], src=ob0)
                        nisa.activation(dst=ob1, op=nl.copy, data=dk1, scale=scale)
                        nisa.dma_copy(dst=dkT[hs, nl.ds(sq * T + c * KC, KC)], src=ob1)
                for j in nl.static_range(TT):
                    for i in nl.static_range((j // TPC) * TPC, j):
                        nisa.memset(dst=dsT[:, j, nl.ds(i * P, P)], value=0.0, engine=nisa.engine.gpsimd)
                    for i in nl.static_range(j, TT):
                        nisa.dma_transpose(dst=dsT[:, j, nl.ds(i * P, P)], src=ds_all[:, i, nl.ds(j * P, P)])
                for c in nl.static_range(NCH):
                    jmax = (c + 1) * TPC
                    for j in nl.static_range(jmax):
                        nisa.nc_matmul(dst=dq0, stationary=k_sb[:, j, :], moving=dsT[:, j, nl.ds(c * KC, KC)],
                                       accumulate=(j > 0))
                    obq = ob0 if c == 0 else ob1
                    nisa.activation(dst=obq, op=nl.copy, data=dq0, scale=scale)
                    nisa.dma_copy(dst=dqT[hs, nl.ds(sq * T + c * KC, KC)], src=obq)
        return dqT, dkT, dvT

    _BBA3G_HAS_NKI = True
except Exception:
    _BBA3G_HAS_NKI = False
# END K147 BB ATTN BWD V3G


# BEGIN K147 NKI DOC B3A
NKI_DOC_B3A = "f"
DIAG_DOC_B3A = False


def k147_diag(device, rank):
    """--diag-doc-b3a: v3f against v3g at 24,576 tokens (24 sequences, ~1.4 BOS each): outputs torch.equal, and the
    median of 10 calls each. Prints one DOCB3A line per rank."""
    if getattr(device, "type", None) != "neuron" or "grid" not in _K80_CALL or not (_BBA3F_HAS_NKI and _BBA3G_HAS_NKI):
        if rank == 0:
            print("DOCB3A skipped: needs a neuron device, nki and --nki-attn-fwd", flush=True)
        return None
    import torch_neuronx
    from torch_neuronx.nki_hop import wrap_nki
    bf = torch.bfloat16
    C, T, N, NH, B, scale = 768, 1024, 24576, 6, 24, 0.12
    g_ = torch.Generator().manual_seed(1470 + rank)
    hn = lambda z: (z.view(N, NH, 128) * torch.rsqrt(z.view(N, NH, 128).pow(2).mean(-1, keepdim=True) + 1e-6)).view(N, C)
    q, k = hn(torch.randn(N, C, generator=g_)).to(bf), hn(torch.randn(N, C, generator=g_)).to(bf)
    v, o = torch.randn(N, C, generator=g_).to(bf), torch.randn(N, C, generator=g_).to(bf)
    do = (torch.randn(N, C, generator=g_) * 0.1).to(bf)
    ids = torch.where(torch.rand(B, T, generator=g_) < 1.4 / T, 0, -1)
    db = _k145_layout(doc_bounds(ids, 0), B, T)
    args = [z.to(device) for z in (q, k, v, o, do, db)]
    outs, ms = {}, {}
    for name, fn in (("v3f", _bb_attn_bwd3f), ("v3g", _bb_attn_bwd3g)):
        try:
            call = wrap_nki(fn)[_K80_CALL["grid"]]
            f = torch.compile(lambda *a, _c=call: _c(*a, scale), backend="neuron", dynamic=False)
            out = f(*args)
            torch_neuronx.synchronize(device)
            ts = []
            for _ in range(10):
                torch_neuronx.synchronize(device)
                t0 = time.perf_counter()
                f(*args)
                torch_neuronx.synchronize(device)
                ts.append(time.perf_counter() - t0)
            outs[name] = [z.detach().cpu() for z in out]
            ms[name] = sorted(ts)[5] * 1000
        except Exception as e:
            print(f"DOCB3A r{rank} {name} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if len(outs) == 2:
        same = all(torch.equal(a, b) for a, b in zip(outs["v3f"], outs["v3g"]))
        print(f"DOCB3A r{rank}: v3f {ms['v3f']:.3f} ms, v3g {ms['v3g']:.3f} ms ({ms['v3g'] - ms['v3f']:+.3f}); "
              f"outputs {'== v3f' if same else 'DIFFER from v3f'}", flush=True)
    return None


def k147_install(choice: str, diag: bool) -> None:
    global NKI_DOC_B3A, DIAG_DOC_B3A
    NKI_DOC_B3A, DIAG_DOC_B3A = str(choice or "f"), bool(diag)
    if NKI_DOC_B3A == "g" and "b3a" in _K145_CALL:
        if not _BBA3G_HAS_NKI:
            raise RuntimeError("--nki-doc-b3a g: the v3g program failed to import")
        from torch_neuronx.nki_hop import wrap_nki
        _K145_CALL["b3a"] = wrap_nki(_bb_attn_bwd3g)
# END K147 NKI DOC B3A


NKI_GLUE_FUSED = False


# BEGIN K149 NKI B3A G
NKI_B3A_G = False
_K149_DB = {}


def _k149_nodoc_db(N, T, device):
    """The "no documents" bounds in the programs' layout, fp32 [N, 3], one per (N, T, device)."""
    key = (N, T, str(device))
    if key not in _K149_DB:
        pos = torch.arange(T, dtype=torch.float32)
        one = torch.stack((pos, torch.zeros(T), torch.full((T,), float(T))), dim=-1)
        _K149_DB[key] = _k145_layout(one.expand(N // T, T, 3).contiguous(), N // T, T).to(device)
    return _K149_DB[key]


def _k149_b3a_call(T, nki):
    """calls["b3a"] for a block without document bounds under --nki-b3a-g."""
    if nki:
        prog = _K149_CALL["b3a"][_K80_CALL["grid"]]
        return lambda q, k, v, o, do, scale: prog(q, k, v, o, do, _k149_nodoc_db(q.shape[0], T, q.device), scale)
    return lambda q, k, v, o, do, scale: _k145_b3a_t(q, k, v, o, do, _k149_nodoc_db(q.shape[0], T, q.device), scale, T=T)


_K149_CALL = {}


def k149_install(on: bool) -> None:
    global NKI_B3A_G
    NKI_B3A_G = bool(on)
    if not NKI_B3A_G or "grid" not in _K80_CALL:
        return
    if not _BBA3G_HAS_NKI:
        raise RuntimeError("--nki-b3a-g: the v3g program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K149_CALL["b3a"] = wrap_nki(_bb_attn_bwd3g)
# END K149 NKI B3A G


# BEGIN K141 BF GLUE ATTN
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_glue_attn(qk, vr, ve, mix, cf, sf, eps, scale):
        P = 128
        N, C2 = qk.shape
        C = C2 // 2
        HD = 128
        HH = HD // 2
        NH2 = C2 // HD
        NH = NH2 // 2
        T = cf.shape[0]
        NS = N // T
        TT = T // P
        KC = 512
        NCH = T // KC
        TPC = KC // P
        VW = HD + 2
        o = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        q = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        k = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        rq = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        rk = nl.ndarray((N, NH), dtype=nl.float32, buffer=nl.shared_hbm)
        qn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        kn = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        vm = nl.ndarray((N, C), dtype=qk.dtype, buffer=nl.shared_hbm)
        cfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        sfs = nl.ndarray((P, TT, NH2, 2, HH), dtype=cf.dtype, buffer=nl.sbuf)
        mixs = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        XS = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T1 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        T2 = (nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, 2, HH), dtype=qk.dtype, buffer=nl.sbuf))
        XR = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        SQ = (nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=nl.float32, buffer=nl.sbuf))
        SS = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        RR = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        MM = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        R0 = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        TN = (nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((P, NH2, 1), dtype=nl.float32, buffer=nl.sbuf))
        XN = (nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf), nl.ndarray((P, NH2, HD), dtype=qk.dtype, buffer=nl.sbuf))
        VR = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        VE = (nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=ve.dtype, buffer=nl.sbuf))
        A1 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        A2 = (nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf), nl.ndarray((P, C), dtype=vr.dtype, buffer=nl.sbuf))
        va0 = nl.ndarray((P, TT, NH, VW), dtype=qk.dtype, buffer=nl.sbuf)
        va1 = nl.ndarray((P, TT, NH, VW), dtype=qk.dtype, buffer=nl.sbuf)
        qT = nl.ndarray((P, 2, T), dtype=qk.dtype, buffer=nl.sbuf)
        kT = nl.ndarray((P, 2, T), dtype=qk.dtype, buffer=nl.sbuf)
        pT = nl.ndarray((P, 2, KC), dtype=qk.dtype, buffer=nl.sbuf)
        nb16 = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rinv = nl.ndarray((P, NH, TT), dtype=nl.float32, buffer=nl.sbuf)
        o_sb = nl.ndarray((P, 2, TPC, HD), dtype=qk.dtype, buffer=nl.sbuf)
        s0 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        s1 = nl.ndarray((P, KC), dtype=nl.float32, buffer=nl.psum)
        o0 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o1 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o2 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        o3 = nl.ndarray((P, 256), dtype=nl.float32, buffer=nl.psum)
        sbufs = (s0, s1)
        obufs = (o0, o1, o2, o3)
        nisa.dma_copy(dst=mixs, src=mix.ap(pattern=[[0, P], [1, 2]], offset=0))
        nisa.memset(dst=nb16, value=-16.0)
        nisa.memset(dst=va0[:, :, :, HD:VW], value=1.0)
        nisa.memset(dst=va1[:, :, :, HD:VW], value=1.0)
        for t in nl.static_range(TT):
            nisa.dma_copy(dst=cfs[:, t, :, :, :], src=cf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=sfs[:, t, :, :, :], src=sf[nl.ds(t * P, P), :].reshape((P, NH2, 2, HH)))
        for t in nl.static_range(TT):
            b = t % 2
            xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
            mm, r0, tn = MM[b], R0[b], TN[b]
            vrs, ves, a1, a2 = VR[b], VE[b], A1[b], A2[b]
            rows = nl.ds((0) * T + t * P, P)
            nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=vrs, src=vr[rows, :])
            nisa.dma_copy(dst=ves, src=ve[rows, :])
            nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
            nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
            nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
            nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
            nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :])
            nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :])
            for hh in nl.static_range(NH2):
                nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                       reduce_res=ss[:, hh, :])
            nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
            nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
            nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
            nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
            nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
            nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
            nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
            nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :])
            nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :])
            nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :])
            nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :])
            nisa.tensor_tensor(dst=a1, data1=vrs, data2=mixs[:, 0:1].broadcast(1, C), op=nl.multiply)
            nisa.tensor_tensor(dst=a2, data1=ves, data2=mixs[:, 1:2].broadcast(1, C), op=nl.multiply)
            nisa.tensor_tensor(dst=va0[:, t, :, 0:HD], data1=a1.reshape((P, NH, HD)), data2=a2.reshape((P, NH, HD)), op=nl.add)
            nisa.dma_copy(dst=vm[rows, :].reshape((P, NH, HD)), src=va0[:, t, :, 0:HD])
        for sq2 in nl.sequential_range(NS // 2 - 1):
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm, r0, tn = MM[b], R0[b], TN[b]
                vrs, ves, a1, a2 = VR[b], VE[b], A1[b], A2[b]
                rows = nl.ds((2 * sq2 + 1) * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
                nisa.dma_copy(dst=vrs, src=vr[rows, :])
                nisa.dma_copy(dst=ves, src=ve[rows, :])
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :])
                for hh in nl.static_range(NH2):
                    nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                           reduce_res=ss[:, hh, :])
                nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
                nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
                nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
                nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
                nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :])
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :])
                nisa.tensor_tensor(dst=a1, data1=vrs, data2=mixs[:, 0:1].broadcast(1, C), op=nl.multiply)
                nisa.tensor_tensor(dst=a2, data1=ves, data2=mixs[:, 1:2].broadcast(1, C), op=nl.multiply)
                nisa.tensor_tensor(dst=va1[:, t, :, 0:HD], data1=a1.reshape((P, NH, HD)), data2=a2.reshape((P, NH, HD)), op=nl.add)
                nisa.dma_copy(dst=vm[rows, :].reshape((P, NH, HD)), src=va1[:, t, :, 0:HD])
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds((2 * sq2) * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=qn[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=kn[rows, hs])
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=va0[:, j, h, :], accumulate=(j > 0))
                    cb = c % 2
                    for t in nl.static_range(TPC):
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                        nisa.tensor_tensor(dst=o_sb[:, cb, t, :], data1=obufs[t][:, nl.ds(0, HD)],
                                           data2=rinv[:, h, qt:qt + 1].broadcast(1, HD), op=nl.multiply)
                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=((2 * sq2) * T + c * KC) * C + h * HD),
                                  src=o_sb[:, cb, :, :])
            for t in nl.static_range(TT):
                b = t % 2
                xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
                mm, r0, tn = MM[b], R0[b], TN[b]
                vrs, ves, a1, a2 = VR[b], VE[b], A1[b], A2[b]
                rows = nl.ds((2 * sq2 + 2) * T + t * P, P)
                nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
                nisa.dma_copy(dst=vrs, src=vr[rows, :])
                nisa.dma_copy(dst=ves, src=ve[rows, :])
                nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
                nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
                nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
                nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :])
                for hh in nl.static_range(NH2):
                    nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                           reduce_res=ss[:, hh, :])
                nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
                nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
                nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
                nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
                nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
                nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
                nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
                nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :])
                nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :])
                nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :])
                nisa.tensor_tensor(dst=a1, data1=vrs, data2=mixs[:, 0:1].broadcast(1, C), op=nl.multiply)
                nisa.tensor_tensor(dst=a2, data1=ves, data2=mixs[:, 1:2].broadcast(1, C), op=nl.multiply)
                nisa.tensor_tensor(dst=va0[:, t, :, 0:HD], data1=a1.reshape((P, NH, HD)), data2=a2.reshape((P, NH, HD)), op=nl.add)
                nisa.dma_copy(dst=vm[rows, :].reshape((P, NH, HD)), src=va0[:, t, :, 0:HD])
            for h in nl.static_range(NH):
                b = h % 2
                hs = nl.ds(h * HD, HD)
                rows = nl.ds((2 * sq2 + 1) * T, T)
                nisa.dma_transpose(dst=qT[:, b, :], src=qn[rows, hs])
                nisa.dma_transpose(dst=kT[:, b, :], src=kn[rows, hs])
                for c in nl.static_range(NCH):
                    for j in nl.static_range((c + 1) * TPC):
                        jj = j - c * TPC
                        t0 = jj if jj > 0 else 0
                        w = KC - t0 * P
                        u = j % 2
                        sp = sbufs[u]
                        nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                       moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                        nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                        bias=nb16)
                        if jj >= 0:
                            nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                               on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                               cmp_op=nl.greater_equal, offset=0)
                        for t in nl.static_range(t0, TPC):
                            nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                           moving=va1[:, j, h, :], accumulate=(j > 0))
                    cb = c % 2
                    for t in nl.static_range(TPC):
                        qt = c * TPC + t
                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                        nisa.tensor_tensor(dst=o_sb[:, cb, t, :], data1=obufs[t][:, nl.ds(0, HD)],
                                           data2=rinv[:, h, qt:qt + 1].broadcast(1, HD), op=nl.multiply)
                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=((2 * sq2 + 1) * T + c * KC) * C + h * HD),
                                  src=o_sb[:, cb, :, :])
        for t in nl.static_range(TT):
            b = t % 2
            xs, t1, t2, xr, sqf, ss, rr, xn = XS[b], T1[b], T2[b], XR[b], SQ[b], SS[b], RR[b], XN[b]
            mm, r0, tn = MM[b], R0[b], TN[b]
            vrs, ves, a1, a2 = VR[b], VE[b], A1[b], A2[b]
            rows = nl.ds((NS - 1) * T + t * P, P)
            nisa.dma_copy(dst=xs, src=qk[rows, :].reshape((P, NH2, 2, HH)))
            nisa.dma_copy(dst=vrs, src=vr[rows, :])
            nisa.dma_copy(dst=ves, src=ve[rows, :])
            nisa.tensor_tensor(dst=t1, data1=xs, data2=cfs[:, t, :, :, :], op=nl.multiply)
            nisa.tensor_tensor(dst=t2[:, :, 0, :], data1=xs[:, :, 1, :], data2=sfs[:, t, :, 0, :], op=nl.multiply)
            nisa.tensor_tensor(dst=t2[:, :, 1, :], data1=xs[:, :, 0, :], data2=sfs[:, t, :, 1, :], op=nl.multiply)
            nisa.tensor_tensor(dst=xr.reshape((P, NH2, 2, HH)), data1=t1, data2=t2, op=nl.add)
            nisa.dma_copy(dst=q[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(0, NH), :])
            nisa.dma_copy(dst=k[rows, :].reshape((P, NH, HD)), src=xr[:, nl.ds(NH, NH), :])
            for hh in nl.static_range(NH2):
                nisa.activation_reduce(dst=sqf[:, hh, :], op=nl.square, data=xr[:, hh, :], reduce_op=nl.add,
                                       reduce_res=ss[:, hh, :])
            nisa.tensor_scalar(dst=mm, data=ss, op0=nl.multiply, operand0=1.0 / HD, op1=nl.add, operand1=eps)
            nisa.activation(dst=r0, op=nl.rsqrt, data=mm)
            nisa.tensor_tensor(dst=tn, data1=r0, data2=r0, op=nl.multiply)
            nisa.tensor_tensor(dst=tn, data1=tn, data2=mm, op=nl.multiply)
            nisa.tensor_scalar(dst=tn, data=tn, op0=nl.multiply, operand0=-0.5, op1=nl.add, operand1=1.5)
            nisa.tensor_tensor(dst=rr, data1=r0, data2=tn, op=nl.multiply)
            nisa.tensor_tensor(dst=xn, data1=xr, data2=rr.broadcast(2, HD), op=nl.multiply)
            nisa.dma_copy(dst=rq[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(0, NH), :])
            nisa.dma_copy(dst=rk[rows, :].reshape((P, NH, 1)), src=rr[:, nl.ds(NH, NH), :])
            nisa.dma_copy(dst=qn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(0, NH), :])
            nisa.dma_copy(dst=kn[rows, :].reshape((P, NH, HD)), src=xn[:, nl.ds(NH, NH), :])
            nisa.tensor_tensor(dst=a1, data1=vrs, data2=mixs[:, 0:1].broadcast(1, C), op=nl.multiply)
            nisa.tensor_tensor(dst=a2, data1=ves, data2=mixs[:, 1:2].broadcast(1, C), op=nl.multiply)
            nisa.tensor_tensor(dst=va1[:, t, :, 0:HD], data1=a1.reshape((P, NH, HD)), data2=a2.reshape((P, NH, HD)), op=nl.add)
            nisa.dma_copy(dst=vm[rows, :].reshape((P, NH, HD)), src=va1[:, t, :, 0:HD])
        for h in nl.static_range(NH):
            b = h % 2
            hs = nl.ds(h * HD, HD)
            rows = nl.ds((NS - 2) * T, T)
            nisa.dma_transpose(dst=qT[:, b, :], src=qn[rows, hs])
            nisa.dma_transpose(dst=kT[:, b, :], src=kn[rows, hs])
            for c in nl.static_range(NCH):
                for j in nl.static_range((c + 1) * TPC):
                    jj = j - c * TPC
                    t0 = jj if jj > 0 else 0
                    w = KC - t0 * P
                    u = j % 2
                    sp = sbufs[u]
                    nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                   moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                    nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                    bias=nb16)
                    if jj >= 0:
                        nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                           on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                           cmp_op=nl.greater_equal, offset=0)
                    for t in nl.static_range(t0, TPC):
                        nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                       moving=va0[:, j, h, :], accumulate=(j > 0))
                cb = c % 2
                for t in nl.static_range(TPC):
                    qt = c * TPC + t
                    nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                    nisa.tensor_tensor(dst=o_sb[:, cb, t, :], data1=obufs[t][:, nl.ds(0, HD)],
                                       data2=rinv[:, h, qt:qt + 1].broadcast(1, HD), op=nl.multiply)
                nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=((NS - 2) * T + c * KC) * C + h * HD),
                              src=o_sb[:, cb, :, :])
        for h in nl.static_range(NH):
            b = h % 2
            hs = nl.ds(h * HD, HD)
            rows = nl.ds((NS - 1) * T, T)
            nisa.dma_transpose(dst=qT[:, b, :], src=qn[rows, hs])
            nisa.dma_transpose(dst=kT[:, b, :], src=kn[rows, hs])
            for c in nl.static_range(NCH):
                for j in nl.static_range((c + 1) * TPC):
                    jj = j - c * TPC
                    t0 = jj if jj > 0 else 0
                    w = KC - t0 * P
                    u = j % 2
                    sp = sbufs[u]
                    nisa.nc_matmul(dst=sp[:, nl.ds(0, w)], stationary=kT[:, b, nl.ds(j * P, P)],
                                   moving=qT[:, b, nl.ds(c * KC + t0 * P, w)], accumulate=False)
                    nisa.activation(dst=pT[:, u, nl.ds(0, w)], op=nl.exp, data=sp[:, nl.ds(0, w)], scale=scale,
                                    bias=nb16)
                    if jj >= 0:
                        nisa.affine_select(dst=pT[:, u, nl.ds(0, P)], pattern=[[1, P]], channel_multiplier=-1,
                                           on_true_tile=pT[:, u, nl.ds(0, P)], on_false_value=0.0,
                                           cmp_op=nl.greater_equal, offset=0)
                    for t in nl.static_range(t0, TPC):
                        nisa.nc_matmul(dst=obufs[t][:, nl.ds(0, VW)], stationary=pT[:, u, nl.ds((t - t0) * P, P)],
                                       moving=va1[:, j, h, :], accumulate=(j > 0))
                cb = c % 2
                for t in nl.static_range(TPC):
                    qt = c * TPC + t
                    nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])
                    nisa.tensor_tensor(dst=o_sb[:, cb, t, :], data1=obufs[t][:, nl.ds(0, HD)],
                                       data2=rinv[:, h, qt:qt + 1].broadcast(1, HD), op=nl.multiply)
                nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=((NS - 1) * T + c * KC) * C + h * HD),
                              src=o_sb[:, cb, :, :])
        return o, q, k, rq, rk, qn, kn, vm

    _BFGLUEATTN_HAS_NKI = True
except Exception:
    _BFGLUEATTN_HAS_NKI = False
# END K141 BF GLUE ATTN


# BEGIN K141 NKI GLUE ATTN
NKI_GLUE_ATTN = False
_K141_CALL = {}


def _k141_glue_attn(xn, wq, wk, wv, wg, wm, mix_w, ve, cf, sf, b, t, C, NH, D, eps, scale):
    """K140's (q, k, rq, rk, qn, kn, vr, vm, gl, ml) and the attention output ya, from one program."""
    dt = xn.dtype
    N = b * t
    qk = F.linear(xn, torch.cat([wq.to(dtype=dt), wk.to(dtype=dt)], dim=0))
    vr = F.linear(xn, wv.to(dtype=dt))
    gm = F.linear(xn, torch.cat([wg.to(dtype=dt), wm.to(dtype=dt)], dim=0))
    mixf = mix_w.to(dt).float().reshape(1, 2)
    o, q, k, rq, rk, qn, kn, vm = _K141_CALL["glue_attn"][_K80_CALL["grid"]](
        qk.reshape(N, 2 * C).contiguous(), vr.reshape(N, C).contiguous(), ve.reshape(N, C).contiguous(), mixf,
        cf.reshape(t, 2 * C).contiguous(), sf.reshape(t, 2 * C).contiguous(), float(eps), scale)
    v4 = lambda z: z.view(b, t, NH, -1)
    return (v4(q), v4(k), v4(rq), v4(rk), v4(qn), v4(kn), vr.reshape(b, t, NH, D), v4(vm), gm[..., :NH], gm[..., NH:],
            v4(o))


def k141_install(on: bool) -> None:
    global NKI_GLUE_ATTN
    NKI_GLUE_ATTN = bool(on)
    if not NKI_GLUE_ATTN or "glue" not in _K140_CALL:
        return
    if not _BFGLUEATTN_HAS_NKI:
        raise RuntimeError("--nki-glue-attn: the glue + attention program failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K141_CALL["glue_attn"] = wrap_nki(_bf_glue_attn)
# END K141 NKI GLUE ATTN


# BEGIN K97 DIAG COAL EACH
DIAG_COAL_EACH = False
NKI_DMA_COAL_ATTN = "c"
NKI_DMA_COAL_B3A = "c"
NKI_DMA_COAL_B2 = "c"
_K97_CALL = {}
_K97_V4C_V = [("                for t in nl.static_range(TT):\n"
               "                    nisa.dma_copy(dst=v_sb[:, b, t, 0:HD], src=v[nl.ds(sq * T + t * P, P), hs])\n",
               "                nisa.dma_copy(dst=v_sb[:, b, :, 0:HD], src=v.ap(pattern=[[C, P], [P * C, TT], [1, HD]],\n"
               "                                                                offset=sq * T * C + h * HD))\n")]
_K97_V4C_O = [("        o_sb = nl.ndarray((P, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)\n",
               "        o_sb = nl.ndarray((P, 2, TPC, HD), dtype=q.dtype, buffer=nl.sbuf)\n"),
              ("                    for t in nl.static_range(TPC):\n"
               "                        row = sq * T + c * KC + t * P\n",
               "                    cb = c % 2\n"
               "                    for t in nl.static_range(TPC):\n"),
              ("                        nisa.tensor_scalar(dst=o_sb[:, t, :], data=obufs[t][:, nl.ds(0, HD)], op0=nl.multiply,\n",
               "                        nisa.tensor_scalar(dst=o_sb[:, cb, t, :], data=obufs[t][:, nl.ds(0, HD)], op0=nl.multiply,\n"),
              ("                                           operand0=rinv[:, h, qt:qt + 1])\n"
               "                        nisa.dma_copy(dst=o[nl.ds(row, P), hs], src=o_sb[:, t, :])\n",
               "                                           operand0=rinv[:, h, qt:qt + 1])\n"
               "                    nisa.dma_copy(dst=o.ap(pattern=[[C, P], [P * C, TPC], [1, HD]], offset=(sq * T + c * KC) * C + h * HD),\n"
               "                                  src=o_sb[:, cb, :, :])\n")]
_K97_V4C_W = [("        VW = HD + 1\n", "        VW = HD + 2\n"),
              ("                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:VW])\n",
               "                        nisa.reciprocal(dst=rinv[:, h, qt:qt + 1], data=obufs[t][:, HD:HD + 1])\n")]
_K97_B2D = [("            nisa.dma_copy(dst=dml.ap(pattern=[[1, P], [P, TT], [1, 1]], offset=r0), src=dml_sb)\n", ""),
            ("                nisa.tensor_tensor(dst=dml_sb[:, t, :], data1=tmp1, data2=tmp2, op=nl.multiply)\n",
             "                nisa.tensor_tensor(dst=dml_sb[:, t, :], data1=tmp1, data2=tmp2, op=nl.multiply)\n"
             "                nisa.dma_copy(dst=dml[nl.ds(row, P), :], src=dml_sb[:, t, :])\n"),
            ("            nisa.dma_copy(dst=dgl.ap(pattern=[[NH, P], [P * NH, TT], [1, NH], [1, 1]], offset=r0 * NH), src=dgl_sb)\n", ""),
            ("                nisa.tensor_tensor(dst=dgl_sb[:, t, :, :], data1=s1, data2=s2, op=nl.multiply)\n",
             "                nisa.tensor_tensor(dst=dgl_sb[:, t, :, :], data1=s1, data2=s2, op=nl.multiply)\n"
             "                nisa.dma_copy(dst=dgl[nl.ds(row, P), :].reshape((P, NH, 1)), src=dgl_sb[:, t, :, :])\n")]
_K97_B2E = _K97_B2D + [
    ("            nisa.dma_copy(dst=gl_sb, src=gl.ap(pattern=[[NH, P], [P * NH, TT], [1, NH], [1, 1]], offset=r0 * NH))\n", ""),
    ("            nisa.dma_copy(dst=ml_sb, src=ml.ap(pattern=[[1, P], [P, TT], [1, 1]], offset=r0))\n", ""),
    ("                row = sq_i * T + t * P\n"
     "                nisa.activation(dst=mg, op=nl.sigmoid, data=ml_sb[:, t, :], scale=1.0)\n",
     "                row = sq_i * T + t * P\n"
     "                nisa.dma_copy(dst=gl_sb[:, t, :, :], src=gl[nl.ds(row, P), :].reshape((P, NH, 1)))\n"
     "                nisa.dma_copy(dst=ml_sb[:, t, :], src=ml[nl.ds(row, P), :])\n"
     "                nisa.activation(dst=mg, op=nl.sigmoid, data=ml_sb[:, t, :], scale=1.0)\n")]
_K97_VARIANTS = {
    "attn_v4c_v": ("BF ATTN FWD V4", "_bf_attn_fwd4", "_BFATTN4_HAS_NKI", _K97_V4C_V),
    "attn_v4c_o": ("BF ATTN FWD V4", "_bf_attn_fwd4", "_BFATTN4_HAS_NKI", _K97_V4C_O),
    "attn_v4c_vo": ("BF ATTN FWD V4", "_bf_attn_fwd4", "_BFATTN4_HAS_NKI", _K97_V4C_V + _K97_V4C_O),
    "attn_v4c_w": ("BF ATTN FWD V4C", "_bf_attn_fwd4c", "_BFATTN4C_HAS_NKI", _K97_V4C_W),
    "b2_v3d": ("BB ATTN OUT BWD V3C", "_bb_attn_out_bwd3c", "_BB2V3C_HAS_NKI", _K97_B2D),
    "b2_v3e": ("BB ATTN OUT BWD V3C", "_bb_attn_out_bwd3c", "_BB2V3C_HAS_NKI", _K97_B2E),
}


def k97_source(text, variant):
    """(module source, function name) of VARIANT, generated from TEXT (this file's source) by exact edits."""
    tag, fname, flag, edits = _K97_VARIANTS[variant]
    a = text.index(f"# BEGIN {tag}\n")
    b = text.index(f"# END {tag}\n", a)
    body = [l.rstrip() + "\n" for l in text[a:b].splitlines()[1:] if not l.lstrip().startswith("#")]
    src = "".join(body)
    for old, new in edits:
        assert src.count(old) == 1, f"K97 {variant}: edit anchor found {src.count(old)} times: {old[:70]!r}"
        src = src.replace(old, new)
    new_name = f"_k97_{variant}"
    assert src.count(f"def {fname}(") == 1 and src.count(flag) == 2
    return src.replace(f"def {fname}(", f"def {new_name}(").replace(flag, "_K97_OK"), new_name


def _k97_load(text, variant, tmp):
    """Not in the official-safe build (K131): it generated program source at runtime."""
    raise RuntimeError("K97 generated variants: not in the official-safe build (K131)")



def k97_diag(device, rank, config):
    """Not in the official-safe build (K131): it generated program source at runtime."""
    raise RuntimeError("--diag-coal-each: not in the official-safe build (K131)")



def k97_install(attn: str, b3a: str, b2: str, diag: bool) -> None:
    """Record the flags; with --nki-dma-coalesce, swap K89's programs for the chosen ones (runs after k89_install)."""
    global DIAG_COAL_EACH, NKI_DMA_COAL_ATTN, NKI_DMA_COAL_B3A, NKI_DMA_COAL_B2
    DIAG_COAL_EACH = bool(diag)
    NKI_DMA_COAL_ATTN, NKI_DMA_COAL_B3A, NKI_DMA_COAL_B2 = str(attn or "c"), str(b3a or "c"), str(b2 or "c")
    slots = _K89_CALL.get("slots") or {}
    picks = {"attn": (NKI_DMA_COAL_ATTN, {"w": "attn_v4c_w", "o": "attn_v4c_o"}, "v4"),
             "b3a": (NKI_DMA_COAL_B3A, {}, "v3"), "b2": (NKI_DMA_COAL_B2, {"d": "b2_v3d", "e": "b2_v3e"}, "v3")}
    for key, (choice, gen, parent) in picks.items():
        if choice == "c" or key not in slots:
            continue
        if choice == parent:
            new = _K89_CALL["old"][key]
        else:
            from torch_neuronx.nki_hop import wrap_nki
            if gen[choice] != "attn_v4c_w" or not _BFATTN4CW_HAS_NKI:
                raise RuntimeError(f"--nki-dma-coal-{key} {choice}: not in the official-safe build (K131)")
            new = wrap_nki(_bf_attn_fwd4c_w)
        _K89_CALL["new"][key] = new
        _K97_CALL[key] = new
        if NKI_DMA_COALESCE:
            tab, slot = slots[key]
            tab[slot] = new
# END K97 DIAG COAL EACH


# BEGIN K98 NKI MLP FWD
NKI_MLP_FWD = ""
DIAG_MLP_FWD = False
_K98_CALL = {}

# BEGIN BF MLP FWD F8
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_mlp_fwd_f8(xn, wfc, wproj, wamax):
        P = 128
        N, C = xn.shape
        H = wfc.shape[0]
        TH = 512
        NB = N // TH
        TT = TH // P
        KD = C // P
        KP = KD // 2
        HT = H // P
        HP = HT // 2
        CH = KD // 2
        y = nl.ndarray((N, C), dtype=xn.dtype, buffer=nl.shared_hbm)
        r = nl.ndarray((N, H), dtype=xn.dtype, buffer=nl.shared_hbm)
        wf8_hbm = nl.ndarray((C, H), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wp8_hbm = nl.ndarray((H, C), dtype=nl.float8_e4m3, buffer=nl.hbm)
        wa = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        sw = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
        dqf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        iswp = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        wrow = nl.ndarray((P, C), dtype=wfc.dtype, buffer=nl.sbuf)
        w8t = nl.ndarray((P, KD, P), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        prow = nl.ndarray((P, H), dtype=wproj.dtype, buffer=nl.sbuf)
        p8t = nl.ndarray((P, 4, P), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        xT = nl.ndarray((P, KD, TH), dtype=xn.dtype, buffer=nl.sbuf)
        xT8 = nl.ndarray((P, KD, TH), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        wf8 = nl.ndarray((P, 2, KD, P), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        rT = nl.ndarray((P, HT, TH), dtype=xn.dtype, buffer=nl.sbuf)
        pmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        rtok = nl.ndarray((P, 2, TT, P), dtype=xn.dtype, buffer=nl.sbuf)
        bmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        sqr = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        sr = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        dqy = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        s8T = nl.ndarray((P, HT, TH), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        wp8 = nl.ndarray((P, 2, 2, CH * P), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        yT = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        y_sb = nl.ndarray((P, TT, C), dtype=xn.dtype, buffer=nl.sbuf)
        hp0 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        hp1 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        ac0 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        ac1 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        ac2 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        tpr = nl.ndarray((P, TT * P), dtype=xn.dtype, buffer=nl.psum)
        tpq = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
        tpy = nl.ndarray((P, TT * P), dtype=nl.float32, buffer=nl.psum)
        hps = (hp0, hp1)
        accs = (ac0, ac1, ac2)
        nisa.dma_copy(dst=wa, src=wamax[:, :])
        nisa.tensor_scalar(dst=wa, data=wa, op0=nl.maximum, operand0=1e-30)
        nisa.reciprocal(dst=sw, data=wa)
        nisa.tensor_scalar(dst=sw, data=sw, op0=nl.multiply, operand0=224.0)
        nisa.tensor_scalar(dst=dqf, data=wa[:, 0:1], op0=nl.multiply, operand0=1.0 / (7.0 * 224.0))
        nisa.tensor_scalar(dst=iswp, data=wa[:, 1:2], op0=nl.multiply, operand0=1.0 / (224.0 * 224.0))
        for h in nl.static_range(HT):
            nisa.dma_copy(dst=wrow, src=wfc[nl.ds(h * P, P), :])
            for k in nl.static_range(KD):
                q = k % 4
                nisa.nc_transpose(dst=tpr[:, nl.ds(q * P, P)], data=wrow[:, nl.ds(k * P, P)])
                nisa.activation(dst=w8t[:, k, :], op=nl.copy, data=tpr[:, nl.ds(q * P, P)], scale=sw[:, 0:1])
            nisa.dma_copy(dst=wf8_hbm.ap(pattern=[[H, P], [P * H, KD], [1, P]], offset=h * P), src=w8t)
        for c in nl.static_range(KD):
            nisa.dma_copy(dst=prow, src=wproj[nl.ds(c * P, P), :])
            for g4 in nl.static_range(HT // 4):
                for u in nl.static_range(4):
                    h = g4 * 4 + u
                    nisa.nc_transpose(dst=tpr[:, nl.ds(u * P, P)], data=prow[:, nl.ds(h * P, P)])
                nisa.activation(dst=p8t, op=nl.copy, data=tpr.reshape((P, 4, P)), scale=sw[:, 1:2])
                nisa.dma_copy(dst=wp8_hbm.ap(pattern=[[C, P], [P * C, 4], [1, P]], offset=g4 * 4 * P * C + c * P), src=p8t)
        for b in nl.sequential_range(NB):
            base = b * TH
            for k in nl.static_range(KD):
                nisa.dma_transpose(dst=xT[:, k, :], src=xn[nl.ds(base, TH), nl.ds(k * P, P)])
            nisa.activation(dst=xT8, op=nl.copy, data=xT, scale=7.0)
            nisa.memset(dst=bmx, value=0.0)
            for h in nl.static_range(HT + 1):
                if h < HT:
                    wb = h % 2
                    hp = hps[h % 2]
                    nisa.dma_copy(dst=wf8[:, wb, :, :], src=wf8_hbm.ap(pattern=[[H, P], [P * H, KD], [1, P]], offset=h * P))
                    for j in nl.static_range(KP):
                        nisa.nc_matmul(dst=hp, stationary=wf8[:, wb, nl.ds(2 * j, 2), :], moving=xT8[:, nl.ds(2 * j, 2), :],
                                       accumulate=(j > 0), perf_mode=nisa.matmul_perf_mode.double_row)
                    nisa.activation(dst=rT[:, h, :], op=nl.relu, data=hp, scale=dqf)
                    nisa.tensor_reduce(dst=pmx, op=nl.maximum, data=rT[:, h, :], axis=1, keepdims=True)
                    nisa.tensor_tensor(dst=bmx, data1=bmx, data2=pmx, op=nl.maximum)
                if h > 0:
                    hh = h - 1
                    rb = hh % 2
                    for t in nl.static_range(TT):
                        nisa.nc_transpose(dst=tpr[:, nl.ds(t * P, P)], data=rT[:, hh, nl.ds(t * P, P)])
                    nisa.tensor_copy(dst=rtok[:, rb, :, :], src=tpr.reshape((P, TT, P)))
                    nisa.dma_copy(dst=r.ap(pattern=[[H, P], [P * H, TT], [1, P]], offset=base * H + hh * P),
                                  src=rtok[:, rb, :, :])
            nisa.tensor_copy(dst=sqr, src=bmx.broadcast(1, P))
            nisa.nc_transpose(dst=tpq, data=sqr)
            nisa.tensor_reduce(dst=bmx, op=nl.maximum, data=tpq, axis=1, keepdims=True)
            nisa.tensor_scalar(dst=bmx, data=bmx, op0=nl.maximum, operand0=1e-30)
            nisa.reciprocal(dst=sr, data=bmx)
            nisa.tensor_scalar(dst=sr, data=sr, op0=nl.multiply, operand0=14.966629547095765)
            nisa.tensor_tensor(dst=dqy, data1=bmx, data2=bmx, op=nl.multiply)
            nisa.tensor_tensor(dst=dqy, data1=dqy, data2=iswp, op=nl.multiply)
            for h in nl.static_range(HT):
                nisa.activation(dst=s8T[:, h, :], op=nl.square, data=rT[:, h, :], scale=sr)
            for half in nl.static_range(2):
                for p in nl.static_range(HP):
                    pb = p % 2
                    nisa.dma_copy(dst=wp8[:, pb, :, :], src=wp8_hbm.ap(pattern=[[C, P], [P * C, 2], [1, CH * P]],
                                                                       offset=2 * p * P * C + half * CH * P))
                    for c in nl.static_range(CH):
                        nisa.nc_matmul(dst=accs[c], stationary=wp8[:, pb, :, nl.ds(c * P, P)],
                                       moving=s8T[:, nl.ds(2 * p, 2), :], accumulate=(p > 0),
                                       perf_mode=nisa.matmul_perf_mode.double_row)
                for c in nl.static_range(CH):
                    nisa.activation(dst=yT[:, half * CH + c, :], op=nl.copy, data=accs[c], scale=dqy)
            for t in nl.static_range(TT):
                for c in nl.static_range(KD):
                    q = (t * KD + c) % TT
                    nisa.nc_transpose(dst=tpy[:, nl.ds(q * P, P)], data=yT[:, c, nl.ds(t * P, P)])
                    nisa.activation(dst=y_sb[:, t, nl.ds(c * P, P)], op=nl.copy, data=tpy[:, nl.ds(q * P, P)])
            nisa.dma_copy(dst=y.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=base * C), src=y_sb)
        return y, r

    @nki.jit
    def _bf_mlp_fwd_b16(xn, wfc, wproj):
        """F8's schedule in bf16 (no quantization): the model's rounding points (h and s = r^2 rounded to bf16, FP32
        accumulation, one bf16 rounding of y). Weights transposed once per call into internal HBM scratch."""
        P = 128
        N, C = xn.shape
        H = wfc.shape[0]
        TH = 512
        NB = N // TH
        TT = TH // P
        KD = C // P
        HT = H // P
        CH = KD // 2
        y = nl.ndarray((N, C), dtype=xn.dtype, buffer=nl.shared_hbm)
        r = nl.ndarray((N, H), dtype=xn.dtype, buffer=nl.shared_hbm)
        wfT_hbm = nl.ndarray((C, H), dtype=xn.dtype, buffer=nl.hbm)
        wpT_hbm = nl.ndarray((H, C), dtype=xn.dtype, buffer=nl.hbm)
        wrow = nl.ndarray((P, C), dtype=wfc.dtype, buffer=nl.sbuf)
        wt = nl.ndarray((P, KD, P), dtype=xn.dtype, buffer=nl.sbuf)
        prow = nl.ndarray((P, H), dtype=wproj.dtype, buffer=nl.sbuf)
        pt = nl.ndarray((P, 4, P), dtype=xn.dtype, buffer=nl.sbuf)
        xT = nl.ndarray((P, KD, TH), dtype=xn.dtype, buffer=nl.sbuf)
        wf = nl.ndarray((P, 2, KD, P), dtype=xn.dtype, buffer=nl.sbuf)
        rT = nl.ndarray((P, HT, TH), dtype=xn.dtype, buffer=nl.sbuf)
        rtok = nl.ndarray((P, 2, TT, P), dtype=xn.dtype, buffer=nl.sbuf)
        sT = nl.ndarray((P, HT, TH), dtype=xn.dtype, buffer=nl.sbuf)
        wp = nl.ndarray((P, 2, CH * P), dtype=xn.dtype, buffer=nl.sbuf)
        yT = nl.ndarray((P, KD, TH), dtype=nl.float32, buffer=nl.sbuf)
        y_sb = nl.ndarray((P, TT, C), dtype=xn.dtype, buffer=nl.sbuf)
        hp0 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        hp1 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        ac0 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        ac1 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        ac2 = nl.ndarray((P, TH), dtype=nl.float32, buffer=nl.psum)
        tpr = nl.ndarray((P, TT * P), dtype=xn.dtype, buffer=nl.psum)
        tpy = nl.ndarray((P, TT * P), dtype=nl.float32, buffer=nl.psum)
        hps = (hp0, hp1)
        accs = (ac0, ac1, ac2)
        for h in nl.static_range(HT):
            nisa.dma_copy(dst=wrow, src=wfc[nl.ds(h * P, P), :])
            for k in nl.static_range(KD):
                q = k % 4
                nisa.nc_transpose(dst=tpr[:, nl.ds(q * P, P)], data=wrow[:, nl.ds(k * P, P)])
                nisa.tensor_copy(dst=wt[:, k, :], src=tpr[:, nl.ds(q * P, P)])
            nisa.dma_copy(dst=wfT_hbm.ap(pattern=[[H, P], [P * H, KD], [1, P]], offset=h * P), src=wt)
        for c in nl.static_range(KD):
            nisa.dma_copy(dst=prow, src=wproj[nl.ds(c * P, P), :])
            for g4 in nl.static_range(HT // 4):
                for u in nl.static_range(4):
                    h = g4 * 4 + u
                    nisa.nc_transpose(dst=tpr[:, nl.ds(u * P, P)], data=prow[:, nl.ds(h * P, P)])
                nisa.tensor_copy(dst=pt, src=tpr.reshape((P, 4, P)))
                nisa.dma_copy(dst=wpT_hbm.ap(pattern=[[C, P], [P * C, 4], [1, P]], offset=g4 * 4 * P * C + c * P), src=pt)
        for b in nl.sequential_range(NB):
            base = b * TH
            for k in nl.static_range(KD):
                nisa.dma_transpose(dst=xT[:, k, :], src=xn[nl.ds(base, TH), nl.ds(k * P, P)])
            for h in nl.static_range(HT + 1):
                if h < HT:
                    wb = h % 2
                    hp = hps[h % 2]
                    nisa.dma_copy(dst=wf[:, wb, :, :], src=wfT_hbm.ap(pattern=[[H, P], [P * H, KD], [1, P]], offset=h * P))
                    for k in nl.static_range(KD):
                        nisa.nc_matmul(dst=hp, stationary=wf[:, wb, k, :], moving=xT[:, k, :], accumulate=(k > 0))
                    nisa.activation(dst=rT[:, h, :], op=nl.relu, data=hp)
                    nisa.tensor_tensor(dst=sT[:, h, :], data1=rT[:, h, :], data2=rT[:, h, :], op=nl.multiply)
                if h > 0:
                    hh = h - 1
                    rb = hh % 2
                    for t in nl.static_range(TT):
                        nisa.nc_transpose(dst=tpr[:, nl.ds(t * P, P)], data=rT[:, hh, nl.ds(t * P, P)])
                    nisa.tensor_copy(dst=rtok[:, rb, :, :], src=tpr.reshape((P, TT, P)))
                    nisa.dma_copy(dst=r.ap(pattern=[[H, P], [P * H, TT], [1, P]], offset=base * H + hh * P),
                                  src=rtok[:, rb, :, :])
            for half in nl.static_range(2):
                for h in nl.static_range(HT):
                    hb = h % 2
                    nisa.dma_copy(dst=wp[:, hb, :], src=wpT_hbm[nl.ds(h * P, P), nl.ds(half * CH * P, CH * P)])
                    for c in nl.static_range(CH):
                        nisa.nc_matmul(dst=accs[c], stationary=wp[:, hb, nl.ds(c * P, P)], moving=sT[:, h, :],
                                       accumulate=(h > 0))
                for c in nl.static_range(CH):
                    nisa.activation(dst=yT[:, half * CH + c, :], op=nl.copy, data=accs[c])
            for t in nl.static_range(TT):
                for c in nl.static_range(KD):
                    q = (t * KD + c) % TT
                    nisa.nc_transpose(dst=tpy[:, nl.ds(q * P, P)], data=yT[:, c, nl.ds(t * P, P)])
                    nisa.activation(dst=y_sb[:, t, nl.ds(c * P, P)], op=nl.copy, data=tpy[:, nl.ds(q * P, P)])
            nisa.dma_copy(dst=y.ap(pattern=[[C, P], [P * C, TT], [1, C]], offset=base * C), src=y_sb)
        return y, r

    _BFMLPF8_HAS_NKI = True
except Exception:
    _BFMLPF8_HAS_NKI = False
# END BF MLP FWD F8

def _k98_mlp(xn2, x2, wfc, wproj):
    """K80's forward MLP: (r, out). With --nki-mlp-fwd on a neuron device, one NKI program; otherwise the model's lines."""
    mode = NKI_MLP_FWD
    if mode and mode in _K98_CALL and xn2.device.type == "neuron" and xn2.dtype == torch.bfloat16:
        b, t, C = xn2.shape
        N, H = b * t, wfc.shape[0]
        if N % 512 == 0 and C % 256 == 0 and H % 256 == 0:
            call = _K98_CALL[mode][_K46_CALL["grid"]]
            xf = xn2.reshape(N, C).contiguous()
            if mode == "f8":
                wamax = torch.stack((wfc.abs().amax(), wproj.abs().amax())).float().reshape(1, 2).expand(128, 2).contiguous()
                y, r = call(xf, wfc.contiguous(), wproj.contiguous(), wamax)
            else:
                y, r = call(xf, wfc.contiguous(), wproj.contiguous())
            return r.view(b, t, H), x2 + y.view(b, t, C)
    r = F.relu(F.linear(xn2, wfc))
    return r, x2 + F.linear(r.square(), wproj)


def k98_diag(device, rank, config):
    """--diag-mlp-fwd (never trains): see the block header."""
    if getattr(device, "type", None) != "neuron" or "f8" not in _K98_CALL:
        if rank == 0:
            print("MLPFWD skipped: needs a neuron device and nki", flush=True)
        return None
    import torch_neuronx
    bf = torch.bfloat16
    C = config.n_embd
    H = C * config.mlp_ratio
    N = 24576
    g = torch.Generator().manual_seed(9898 + rank)
    x2 = torch.randn(N, C, generator=g)
    xn = (x2 * torch.rsqrt(x2.square().mean(-1, keepdim=True) + 1e-6)).to(bf).to(device)
    wfc = (torch.randn(H, C, generator=g) * C ** -0.5).to(bf).to(device)
    wproj = (torch.randn(C, H, generator=g) * H ** -0.5 * 0.5).to(bf).to(device)
    grid = _K46_CALL["grid"]

    def ref_fn(a, w1, w2):
        r_ = F.relu(F.linear(a, w1))
        return F.linear(r_.square(), w2), r_
    fns = {"compiled": ref_fn,
           "bf16": lambda a, w1, w2: _K98_CALL["bf16"][grid](a, w1, w2),
           "f8": lambda a, w1, w2: _K98_CALL["f8"][grid](
               a, w1, w2, torch.stack((w1.abs().amax(), w2.abs().amax())).float().reshape(1, 2).expand(128, 2).contiguous())}
    outs, ms = {}, {}
    rel = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-30))
    for name, fn in fns.items():
        try:
            f = torch.compile(fn, backend="neuron", dynamic=False)
            t0 = time.perf_counter()
            o = f(xn, wfc, wproj)
            torch_neuronx.synchronize(device)
            first = time.perf_counter() - t0
            ts = []
            for _ in range(10):
                torch_neuronx.synchronize(device)
                t0 = time.perf_counter()
                f(xn, wfc, wproj)
                torch_neuronx.synchronize(device)
                ts.append(time.perf_counter() - t0)
            outs[name] = [z.detach().float().cpu() for z in o]
            ms[name] = sorted(ts)[5] * 1000
            cmp = ""
            if name != "compiled" and "compiled" in outs:
                (y0, r0), (y1, r1) = outs["compiled"], outs[name]
                nan = int(torch.isnan(y1).sum()) + int(torch.isnan(r1).sum())
                cmp = (f"; vs compiled: y rel_l2 {rel(y1, y0):.2e}, r rel_l2 {rel(r1, r0):.2e}"
                       + (f", NaN {nan}" if nan else ""))
            print(f"MLPFWD r{rank} {name}: {ms[name]:.3f} ms at N={N}{cmp} (compile + first {first:.0f} s)", flush=True)
        except Exception as e:
            print(f"MLPFWD r{rank} {name} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if rank == 0 and "compiled" in ms:
        print("MLPFWD summary r0 (ms, program - compiled): " + ", ".join(
            f"{k} {v - ms['compiled']:+.3f}" for k, v in ms.items() if k != "compiled"), flush=True)
    return None


def k98_install(mode: str, diag: bool) -> None:
    global NKI_MLP_FWD, DIAG_MLP_FWD
    NKI_MLP_FWD, DIAG_MLP_FWD = str(mode or ""), bool(diag)
    if not (NKI_MLP_FWD or DIAG_MLP_FWD) or "grid" not in _K46_CALL:
        return
    if not _BFMLPF8_HAS_NKI:
        raise RuntimeError("--nki-mlp-fwd/--diag-mlp-fwd: the MLP programs failed to import")
    from torch_neuronx.nki_hop import wrap_nki
    _K98_CALL["f8"] = wrap_nki(_bf_mlp_fwd_f8)
    _K98_CALL["bf16"] = wrap_nki(_bf_mlp_fwd_b16)
# END K98 NKI MLP FWD


# BEGIN K99 DIAG COAL RACE
DIAG_COAL_RACE = 0


def k99_diag(device, rank, config):
    """Not in the official-safe build (K131): it generated program source at runtime."""
    raise RuntimeError("--diag-coal-race: not in the official-safe build (K131)")



def k99_install(reps: int) -> None:
    global DIAG_COAL_RACE
    DIAG_COAL_RACE = int(reps or 0)
# END K99 DIAG COAL RACE








# BEGIN K106 EMBED DMA6
EMBED_DMA6 = False
DIAG_EMBED_DMA6 = False
_K106_ORIG = {}

# BEGIN K106 EMBED6 PROGRAM
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _k106_embed6(idx, c0, c1, c2, c3, gte, gve, g0, g1, g2, g3, lower_in, pid_in, n_tv, n_ng):
        P = 128
        ZF = 2048
        CH = 4
        K, DW = gte.shape
        DN = g0.shape[1]
        NT = K // P
        ote = nl.ndarray((n_tv + P, DW), dtype=nl.float32, buffer=nl.shared_hbm)
        ove = nl.ndarray((n_tv + P, DW), dtype=nl.float32, buffer=nl.shared_hbm)
        o0 = nl.ndarray((n_ng + P, DN), dtype=nl.float32, buffer=nl.shared_hbm)
        o1 = nl.ndarray((n_ng + P, DN), dtype=nl.float32, buffer=nl.shared_hbm)
        o2 = nl.ndarray((n_ng + P, DN), dtype=nl.float32, buffer=nl.shared_hbm)
        o3 = nl.ndarray((n_ng + P, DN), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((P, ZF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        for z in nl.affine_range((n_tv * DW) // (P * ZF)):
            nisa.dma_copy(dst=ote.ap(pattern=[[ZF, P], [1, ZF]], offset=z * P * ZF), src=zero)
            nisa.dma_copy(dst=ove.ap(pattern=[[ZF, P], [1, ZF]], offset=z * P * ZF), src=zero)
        for z in nl.affine_range((n_ng * DN) // (P * ZF)):
            nisa.dma_copy(dst=o0.ap(pattern=[[ZF, P], [1, ZF]], offset=z * P * ZF), src=zero)
            nisa.dma_copy(dst=o1.ap(pattern=[[ZF, P], [1, ZF]], offset=z * P * ZF), src=zero)
            nisa.dma_copy(dst=o2.ap(pattern=[[ZF, P], [1, ZF]], offset=z * P * ZF), src=zero)
            nisa.dma_copy(dst=o3.ap(pattern=[[ZF, P], [1, ZF]], offset=z * P * ZF), src=zero)
        lower = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=lower, src=lower_in, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        pidf = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pidf, src=pid_in, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
        dmy_tv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dmy_tv, data=pidf, op0=nl.add, operand0=float(n_tv))
        dmy_ng = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=dmy_ng, data=pidf, op0=nl.add, operand0=float(n_ng))
        s_te = nl.ndarray((P, 2, CH, DW), dtype=nl.float32, buffer=nl.sbuf)
        s_ve = nl.ndarray((P, 2, CH, DW), dtype=nl.float32, buffer=nl.sbuf)
        s_n = nl.ndarray((P, 4, 2, CH, DN), dtype=nl.float32, buffer=nl.sbuf)
        ie = nl.ndarray((P, 5, 2, CH), dtype=nl.int32, buffer=nl.sbuf)
        ic = nl.ndarray((P, 5, CH), dtype=nl.int32, buffer=nl.sbuf)
        ir = nl.ndarray((P, 5, CH, P), dtype=nl.int32, buffer=nl.sbuf)
        gtw = nl.ndarray((P, 2, CH, DW), dtype=nl.float32, buffer=nl.sbuf)
        gtn = nl.ndarray((P, 4, CH, DN), dtype=nl.float32, buffer=nl.sbuf)
        icf = nl.ndarray((P, 5, 1), dtype=nl.float32, buffer=nl.sbuf)
        irf = nl.ndarray((P, 5, P), dtype=nl.float32, buffer=nl.sbuf)
        eq = nl.ndarray((P, 5, P), dtype=nl.float32, buffer=nl.sbuf)
        eql = nl.ndarray((P, 5, P), dtype=nl.float32, buffer=nl.sbuf)
        before = nl.ndarray((P, 5, 1), dtype=nl.float32, buffer=nl.sbuf)
        rep = nl.ndarray((P, 5, 1), dtype=nl.float32, buffer=nl.sbuf)
        delta = nl.ndarray((P, 5, 1), dtype=nl.float32, buffer=nl.sbuf)
        shift = nl.ndarray((P, 5, 1), dtype=nl.float32, buffer=nl.sbuf)
        ief = nl.ndarray((P, 5, 1), dtype=nl.float32, buffer=nl.sbuf)
        pte0 = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
        pte1 = nl.ndarray((P, DW - 512), dtype=nl.float32, buffer=nl.psum)
        pve0 = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
        pve1 = nl.ndarray((P, DW - 512), dtype=nl.float32, buffer=nl.psum)
        pn0 = nl.ndarray((P, DN), dtype=nl.float32, buffer=nl.psum)
        pn1 = nl.ndarray((P, DN), dtype=nl.float32, buffer=nl.psum)
        pn2 = nl.ndarray((P, DN), dtype=nl.float32, buffer=nl.psum)
        pn3 = nl.ndarray((P, DN), dtype=nl.float32, buffer=nl.psum)
        for ci in nl.static_range((NT + CH - 1) // CH):
            t0 = ci * CH
            nch = min(CH, NT - t0)
            b = ci % 2
            nisa.dma_copy(dst=ic[:, 0, 0:nch], src=idx.ap(pattern=[[1, P], [P, nch]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ir[:, 0, 0:nch, :], src=idx.ap(pattern=[[0, P], [P, nch], [1, P]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ic[:, 1, 0:nch], src=c0.ap(pattern=[[1, P], [P, nch]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ir[:, 1, 0:nch, :], src=c0.ap(pattern=[[0, P], [P, nch], [1, P]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ic[:, 2, 0:nch], src=c1.ap(pattern=[[1, P], [P, nch]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ir[:, 2, 0:nch, :], src=c1.ap(pattern=[[0, P], [P, nch], [1, P]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ic[:, 3, 0:nch], src=c2.ap(pattern=[[1, P], [P, nch]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ir[:, 3, 0:nch, :], src=c2.ap(pattern=[[0, P], [P, nch], [1, P]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ic[:, 4, 0:nch], src=c3.ap(pattern=[[1, P], [P, nch]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=ir[:, 4, 0:nch, :], src=c3.ap(pattern=[[0, P], [P, nch], [1, P]], offset=t0 * P),
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=gtw[:, 0, 0:nch, :], src=gte.ap(pattern=[[DW, P], [P * DW, nch], [1, DW]],
                                                               offset=t0 * P * DW), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=gtw[:, 1, 0:nch, :], src=gve.ap(pattern=[[DW, P], [P * DW, nch], [1, DW]],
                                                               offset=t0 * P * DW), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=gtn[:, 0, 0:nch, :], src=g0.ap(pattern=[[DN, P], [P * DN, nch], [1, DN]],
                                                               offset=t0 * P * DN), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=gtn[:, 1, 0:nch, :], src=g1.ap(pattern=[[DN, P], [P * DN, nch], [1, DN]],
                                                               offset=t0 * P * DN), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=gtn[:, 2, 0:nch, :], src=g2.ap(pattern=[[DN, P], [P * DN, nch], [1, DN]],
                                                               offset=t0 * P * DN), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            nisa.dma_copy(dst=gtn[:, 3, 0:nch, :], src=g3.ap(pattern=[[DN, P], [P * DN, nch], [1, DN]],
                                                               offset=t0 * P * DN), dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            for j in nl.static_range(nch):
                for s in nl.static_range(5):
                    dmy = dmy_tv if s == 0 else dmy_ng
                    nisa.tensor_copy(dst=icf[:, s, :], src=ic[:, s, j:j + 1])
                    nisa.tensor_copy(dst=irf[:, s, :], src=ir[:, s, j, :])
                    nisa.tensor_scalar(dst=eq[:, s, :], data=irf[:, s, :], op0=nl.equal, operand0=icf[:, s, :])
                    nisa.tensor_tensor(dst=eql[:, s, :], data1=eq[:, s, :], data2=lower, op=nl.multiply)
                    nisa.tensor_reduce(dst=before[:, s, :], op=nl.add, data=eql[:, s, :], axis=1, keepdims=True)
                    nisa.tensor_scalar(dst=rep[:, s, :], data=before[:, s, :], op0=nl.minimum, operand0=1.0)
                    nisa.tensor_tensor(dst=delta[:, s, :], data1=dmy, data2=icf[:, s, :], op=nl.subtract)
                    nisa.tensor_tensor(dst=shift[:, s, :], data1=rep[:, s, :], data2=delta[:, s, :], op=nl.multiply)
                    nisa.tensor_tensor(dst=ief[:, s, :], data1=icf[:, s, :], data2=shift[:, s, :], op=nl.add)
                    nisa.tensor_copy(dst=ie[:, s, b, j:j + 1], src=ief[:, s, :])
                    if s == 0:
                        nisa.nc_matmul(dst=pte0, stationary=eq[:, s, :], moving=gtw[:, 0, j, 0:512], accumulate=False)
                        nisa.tensor_copy(dst=s_te[:, b, j, 0:512], src=pte0)
                        nisa.nc_matmul(dst=pte1, stationary=eq[:, s, :], moving=gtw[:, 0, j, 512:DW], accumulate=False)
                        nisa.tensor_copy(dst=s_te[:, b, j, 512:DW], src=pte1)
                        nisa.nc_matmul(dst=pve0, stationary=eq[:, s, :], moving=gtw[:, 1, j, 0:512], accumulate=False)
                        nisa.tensor_copy(dst=s_ve[:, b, j, 0:512], src=pve0)
                        nisa.nc_matmul(dst=pve1, stationary=eq[:, s, :], moving=gtw[:, 1, j, 512:DW], accumulate=False)
                        nisa.tensor_copy(dst=s_ve[:, b, j, 512:DW], src=pve1)
                    else:
                        pn = pn0 if s == 1 else (pn1 if s == 2 else (pn2 if s == 3 else pn3))
                        nisa.nc_matmul(dst=pn, stationary=eq[:, s, :], moving=gtn[:, s - 1, j, :], accumulate=False)
                        nisa.tensor_copy(dst=s_n[:, s - 1, b, j, :], src=pn)
            for j in nl.sequential_range(nch):
                nisa.dma_compute(
                    dst=ote.ap(pattern=[[DW, P], [1, DW]], offset=0, vector_offset=ie[:, 0, b, j:j + 1], indirect_dim=0),
                    srcs=[ote.ap(pattern=[[DW, P], [1, DW]], offset=0, vector_offset=ie[:, 0, b, j:j + 1], indirect_dim=0),
                          s_te[:, b, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
                nisa.dma_compute(
                    dst=ove.ap(pattern=[[DW, P], [1, DW]], offset=0, vector_offset=ie[:, 0, b, j:j + 1], indirect_dim=0),
                    srcs=[ove.ap(pattern=[[DW, P], [1, DW]], offset=0, vector_offset=ie[:, 0, b, j:j + 1], indirect_dim=0),
                          s_ve[:, b, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
                nisa.dma_compute(
                    dst=o0.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 1, b, j:j + 1], indirect_dim=0),
                    srcs=[o0.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 1, b, j:j + 1], indirect_dim=0),
                          s_n[:, 0, b, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
                nisa.dma_compute(
                    dst=o1.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 2, b, j:j + 1], indirect_dim=0),
                    srcs=[o1.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 2, b, j:j + 1], indirect_dim=0),
                          s_n[:, 1, b, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
                nisa.dma_compute(
                    dst=o2.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 3, b, j:j + 1], indirect_dim=0),
                    srcs=[o2.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 3, b, j:j + 1], indirect_dim=0),
                          s_n[:, 2, b, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
                nisa.dma_compute(
                    dst=o3.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 4, b, j:j + 1], indirect_dim=0),
                    srcs=[o3.ap(pattern=[[DN, P], [1, DN]], offset=0, vector_offset=ie[:, 4, b, j:j + 1], indirect_dim=0),
                          s_n[:, 3, b, j, :]],
                    reduce_op=nl.add, unique_indices=True,
                )
        return ote, ove, o0, o1, o2, o3

    _K106_HAS_NKI = True
except Exception:
    _K106_HAS_NKI = False
# END K106 EMBED6 PROGRAM


def _k106_one(indices, grad_output, n):
    """One table's weight gradient exactly as the installed _IndexedEmbedding backward computes it (Q2 or index_add_)."""
    dim = grad_output.shape[-1]
    if _q2_usable(indices, grad_output, n):
        flat_idx = indices.reshape(-1).to(torch.int32).contiguous()
        flat_g = grad_output.reshape(-1, dim).to(torch.float32).contiguous()
        return _q2_embed_grad(flat_idx, flat_g, n)[:n].to(grad_output.dtype)
    grad_weight = torch.zeros((n, dim), dtype=grad_output.dtype, device=grad_output.device)
    grad_weight.index_add_(0, indices.reshape(-1), grad_output.reshape(-1, dim))
    return grad_weight


def _k106_usable(ids, grads, nw) -> bool:
    k = ids[0].numel()
    return (EMBED_DMA6 and _K106_HAS_NKI and all(_q2_usable(i, g, n) for i, g, n in zip(ids, grads, nw))
            and all(i.numel() == k for i in ids) and nw[0] == nw[1] and len(set(nw[2:])) == 1
            and grads[0].shape[-1] == grads[1].shape[-1] and 512 < grads[0].shape[-1] <= 1024
            and len({g.shape[-1] for g in grads[2:]}) == 1 and grads[2].shape[-1] <= 512)


class _K106Embed6(torch.autograd.Function):
    """F.embedding for wte, wve (token ids) and four n-gram tables (codes); backward = one NKI program for all six."""

    @staticmethod
    def forward(ctx, wte, wve, t0, t1, t2, t3, idx, c0, c1, c2, c3):
        ctx.save_for_backward(idx, c0, c1, c2, c3)
        ctx.nw = tuple(int(w.shape[0]) for w in (wte, wve, t0, t1, t2, t3))
        return (F.embedding(idx, wte), F.embedding(idx, wve), F.embedding(c0, t0), F.embedding(c1, t1),
                F.embedding(c2, t2), F.embedding(c3, t3))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gte, gve, g0, g1, g2, g3):
        idx, c0, c1, c2, c3 = ctx.saved_tensors
        ids, grads, nw = (idx, idx, c0, c1, c2, c3), (gte, gve, g0, g1, g2, g3), ctx.nw
        if _k106_usable(ids, grads, nw):
            fi = lambda t: t.reshape(-1).to(torch.int32).contiguous()
            fg = lambda g: g.reshape(-1, g.shape[-1]).to(torch.float32).contiguous()
            dev = gte.device
            lower = torch.tril(torch.ones((128, 128), dtype=torch.float32, device=dev), diagonal=-1)
            pid = torch.arange(128, dtype=torch.float32, device=dev).reshape(128, 1)
            outs = _k106_embed6(fi(idx), fi(c0), fi(c1), fi(c2), fi(c3), fg(gte), fg(gve), fg(g0), fg(g1), fg(g2),
                                fg(g3), lower, pid, nw[0], nw[2])
            out = tuple(o[:n].to(g.dtype) for o, n, g in zip(outs, nw, grads))
        else:
            out = tuple(_k106_one(i, g, n) for i, g, n in zip(ids, grads, nw))
        return out + (None, None, None, None, None)


def _k106_model_ok(m) -> bool:
    ng = getattr(m.transformer, "ngram", None) if m.config.ngram_buckets else None
    mods = [m.transformer.wte, getattr(m.transformer, "wve", None)] + (list(ng.tables) if ng is not None else [])
    return (EMBED_DMA6 and EMBED_GRAD == "scatter" and torch.is_grad_enabled() and bool(m.config.value_embedding)
            and ng is not None and len(ng.tables) == 4 and len(ng.orders) == 4 and len(mods) == 6
            and all(isinstance(e, nn.Embedding) and e.weight.requires_grad and e.padding_idx is None
                    and not e.scale_grad_by_freq and not e.sparse for e in mods))


def _k106_embed(self, idx):
    """SplitCompiledGPT._embed with the six lookups in one _K106Embed6; every other op as the parent's (and as
    NGramMemory.forward's), so the values are the same."""
    m = self.gpt
    if not _k106_model_ok(m):
        return _K106_ORIG["embed"](self, idx)
    ng = m.transformer.ngram
    codes = ng.indices(idx)
    tb = ng.tables
    ete, eve, e0, e1, e2, e3 = _K106Embed6.apply(m.transformer.wte.weight, m.transformer.wve.weight, tb[0].weight,
                                                 tb[1].weight, tb[2].weight, tb[3].weight, idx, *codes)
    x = ete.to(COMPUTE_DTYPE)
    if getattr(m.config, "smear", False):
        x = smear_tokens(x, m.smear_gate, m.smear_lambda)
    x = norm(x, m.config.norm_eps)
    x0 = x
    ve = norm(eve.to(COMPUTE_DTYPE), m.config.norm_eps)
    pos = torch.arange(idx.size(1), device=idx.device, dtype=torch.int32)
    parts = []
    for e, order in zip((e0, e1, e2, e3), ng.orders):
        valid = (pos >= order - 1).to(COMPUTE_DTYPE)[None, :, None]
        parts.append(e.to(COMPUTE_DTYPE) * valid)
    memory = torch.cat(parts, dim=-1)
    memory = ng.proj(norm(memory, ng.norm_eps))
    return x, x0, ve, memory


def k106_diag(device, rank) -> None:
    """--diag-embed-dma6 (never trains): six Q2 calls vs one _k106_embed6 on production-shaped inputs (24,576 tokens;
    token ids for the two 8192 x 768 tables, four hash codes for the 131072 x 128 tables, skewed so tiles repeat rows;
    bf16-valued fp32 gradients), eager on the device: every table's rows compared bit-exactly, and the median of 7
    synchronized timings of each. Prints one K106DIAG line per rank."""
    if getattr(device, "type", None) != "neuron" or not (_Q2_HAS_NKI and _K106_HAS_NKI):
        if rank == 0:
            print("K106DIAG skipped: needs a neuron device and nki", flush=True)
        return
    import torch_neuronx
    gen = torch.Generator().manual_seed(1060 + rank)
    k, ntv, nng, dw, dn = 24576, 8192, 131072, 768, 128
    ids = (torch.rand(k, generator=gen) ** 3 * ntv).to(torch.int32).clamp_(0, ntv - 1)
    codes = [(torch.rand(k, generator=gen) ** (2 + j) * nng).to(torch.int32).clamp_(0, nng - 1) for j in range(4)]
    grads = [(torch.randn(k, d, generator=gen) * 0.01).to(torch.bfloat16).to(torch.float32) for d in (dw, dw, dn, dn, dn, dn)]
    ids_d, codes_d, g_d = ids.to(device), [c.to(device) for c in codes], [g.to(device) for g in grads]
    lower = torch.tril(torch.ones((128, 128), dtype=torch.float32), diagonal=-1).to(device)
    pid = torch.arange(128, dtype=torch.float32).reshape(128, 1).to(device)

    def q2x6():
        return ([_q2_embed_grad(ids_d, g_d[0], ntv), _q2_embed_grad(ids_d, g_d[1], ntv)]
                + [_q2_embed_grad(codes_d[j], g_d[2 + j], nng) for j in range(4)])

    def k106():
        return list(_k106_embed6(ids_d, *codes_d, *g_d, lower, pid, ntv, nng))
    outs, times = {}, {}
    for name, fn in (("q2x6", q2x6), ("k106", k106)):
        o = fn()
        torch_neuronx.synchronize(device)
        ts = []
        for _ in range(7):
            torch_neuronx.synchronize(device)
            t0 = time.perf_counter()
            o = fn()
            torch_neuronx.synchronize(device)
            ts.append(time.perf_counter() - t0)
        outs[name] = [x.cpu() for x in o]
        times[name] = sorted(ts)[3]
    ns = (ntv, ntv) + (nng,) * 4
    same = [bool(torch.equal(a[:n], b[:n])) for a, b, n in zip(outs["q2x6"], outs["k106"], ns)]
    dmax = max(float((a[:n] - b[:n]).abs().max()) for a, b, n in zip(outs["q2x6"], outs["k106"], ns))
    print(f"K106DIAG rank {rank}: bitexact {'ALL' if all(same) else same} max_abs_diff {dmax:.3e} "
          f"q2x6_ms {1000 * times['q2x6']:.3f} k106_ms {1000 * times['k106']:.3f} "
          f"delta_ms {1000 * (times['k106'] - times['q2x6']):+.3f}", flush=True)


def k106_install(embed_dma6: bool, diag: bool) -> None:
    global EMBED_DMA6, DIAG_EMBED_DMA6
    EMBED_DMA6, DIAG_EMBED_DMA6 = bool(embed_dma6), bool(diag)
    if EMBED_DMA6 and "embed" not in _K106_ORIG:
        _K106_ORIG["embed"] = SplitCompiledGPT._embed
        SplitCompiledGPT._embed = _k106_embed
# END K106 EMBED DMA6


# BEGIN K108 FLAT AG16
FLAT_AG16 = False
_K108_ORIG = {}


def _k108_rep(plan, numels, ws):
    """Parameters present in every rank's segment (K39's replicated small AdamW groups), as _k74_unpack_spec finds them."""
    tot = {}
    for _, pcs in plan:
        for pc, _r, _off in pcs:
            if pc[0] == "g":
                tot[pc[1]] = tot.get(pc[1], 0) + pc[3] - pc[2]
    return frozenset(i for i, n in enumerate(numels) if ws > 1 and tot.get(i, 0) == ws * n)


def _k108_make_unpack(spec, rep, bounds):
    """K74's unpack reading the bf16 chunk buffers (a converting copy into the FP32 parameters), except for the
    replicated parameters, read from this rank's FP32 segment at rank 0's positions."""
    def unpack(*a):
        bufs16, local_w, params = a[:-2], a[-2], a[-1]
        for i, (p, pieces) in enumerate(zip(params, spec)):
            if i in rep:
                srcs = [local_w[bounds[c][0] + o:bounds[c][0] + o + n] for c, o, n in pieces]
            else:
                srcs = [bufs16[c][o:o + n] for c, o, n in pieces]
            p.copy_((srcs[0] if len(srcs) == 1 else torch.cat(srcs)).view_as(p))
    return unpack


def _k108_init(self, param_groups, mode):
    _K108_ORIG["init"](self, param_groups, mode)
    k = self.__dict__.get("_k39")
    if not FLAT_AG16 or k is None or "k74" not in k:
        return
    kk, ws = k["k74"], self.world_size
    plan = _k74_chunk_plan(k["pieces"], ws, k["segment"], FLAT_CHUNKS)
    if [b for b, _ in plan] != kk["bounds"]:
        raise RuntimeError("--flat-ag16: the chunk plan disagrees with K74's")
    numels = [p.numel() for p in k["params"]]
    rep = _k108_rep(plan, numels, ws)
    dev = k["local_w"].device
    kk["ag16"] = dict(
        local=[torch.empty(hi - lo, device=dev, dtype=torch.bfloat16) for lo, hi in kk["bounds"]],
        unpack=_k39_compile(_k108_make_unpack(_k74_unpack_spec(plan, numels, ws), rep, tuple(kk["bounds"]))))
    if self.rank == 0:
        print(f"flat_ag16: {len(kk['bounds'])} bf16 all-gather(s); {len(rep)} replicated parameters unpacked from the "
              f"local FP32 segment", flush=True)


@torch.no_grad()
def _k108_step(self):
    k = self.__dict__.get("_k39")
    if k is None or "k74" not in k or "ag16" not in k["k74"]:
        return _K108_ORIG["step"](self)
    if not self._gradients_ready:
        raise RuntimeError("call sync_gradients(model, optimizer) exactly once before step")
    self._gradients_ready = False
    if [_k39_consts(group) for group in self.param_groups] != k["consts"]:
        raise RuntimeError("--flat-optim: an optimizer group's betas/eps/ns_steps changed after construction")
    self._refresh_coefficients()
    if not k["master_ready"]:
        k["local_w"].copy_(k["master"]([], k["params"]))
        k["master_ready"] = True
    kk = k["k74"]
    kk["math"](*kk["local_gs"], k["local_w"], k["states"], self._coefficient_values)
    for p in k["adam_params"]:
        self.state[p]["step"] = int(self.state[p].get("step", 0)) + 1
    kk["bufs"] = None
    ag = kk["ag16"]
    full = []
    for (lo, hi), loc in zip(kk["bounds"], ag["local"]):
        loc.copy_(k["local_w"][lo:hi])
        f16 = torch.empty(self.world_size * (hi - lo), device=loc.device, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(f16, loc)
        full.append(f16)
    ag["unpack"](*full, k["local_w"], k["params"])


@torch.no_grad()
def k108_restore(optimizer) -> None:
    """--flat-ag16: gather the FP32 master segments into the parameters, as the parent's last step leaves them
    (collective: every rank calls it)."""
    k = getattr(optimizer, "__dict__", {}).get("_k39")
    if not FLAT_AG16 or k is None or "k74" not in k or "ag16" not in k["k74"] or not k["master_ready"]:
        return
    kk = k["k74"]
    bufs = []
    for lo, hi in kk["bounds"]:
        buf = torch.empty(optimizer.world_size * (hi - lo), device=k["local_w"].device, dtype=k["local_w"].dtype)
        dist.all_gather_into_tensor(buf, k["local_w"][lo:hi])
        bufs.append(buf)
    kk["unpack"](*bufs, k["params"])


def k108_install(flat_ag16: bool) -> None:
    global FLAT_AG16
    FLAT_AG16 = bool(flat_ag16)
    if FLAT_AG16 and "init" not in _K108_ORIG:
        _K108_ORIG.update(init=DistributedMuonAdamW.__init__, step=DistributedMuonAdamW.step)
        DistributedMuonAdamW.__init__ = _k108_init
        DistributedMuonAdamW.step = _k108_step
# END K108 FLAT AG16


# BEGIN K132 BF FLAT PACK PROD
_BF_PACK_N = 104
_BF_PACK_SPECS = "1cce8a22c1d3943cb337bdf733d523e5f0ae1cd1772f7513198887a3cae0ab8c"
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_flat_pack_prod(g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17, g18, g19, g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31, g32, g33, g34, g35, g36, g37, g38, g39, g40, g41, g42, g43, g44, g45, g46, g47, g48, g49, g50, g51, g52, g53, g54, g55, g56, g57, g58, g59, g60, g61, g62, g63, g64, g65, g66, g67, g68, g69, g70, g71, g72, g73, g74, g75, g76, g77, g78, g79, g80, g81, g82, g83, g84, g85, g86, g87, g88, g89, g90, g91, g92, g93, g94, g95, g96, g97, g98, g99, g100, g101, g102, g103):
        o0 = nl.ndarray((134217728,), dtype=nl.float32, buffer=nl.shared_hbm)
        o1 = nl.ndarray((68505600,), dtype=nl.float32, buffer=nl.shared_hbm)
        zero = nl.ndarray((128, 2048), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=0), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=1572864), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359296), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359297), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359298), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359300), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359301), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359302), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359303), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359305), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359306), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359307), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359308), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359310), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359311), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359312), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359313), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359315), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359316), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359317), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359318), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359320), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359321), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359322), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359323), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359325), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359326), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359327), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359328), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359330), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359331), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359332), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359333), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359335), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=2359336), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=2359808), src=g35.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10748416), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10753024), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10753792), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10758400), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10759168), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10763776), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10764544), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10769152), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10769920), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10774528), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10775296), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10779904), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10780672), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10785280), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10786048), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10790656), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=10791424), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=11184640), src=g56.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=11774464), src=g57.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=12364288), src=g58.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=12954112), src=g59.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=13543936), src=g88.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=16777216), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=1572864))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=18350080), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=786432))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136512), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136513), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136514), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136516), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136517), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136518), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136519), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136521), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136522), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136523), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136524), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136526), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136527), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136528), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136529), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136531), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136532), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136533), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136534), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136536), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136537), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136538), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136539), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136541), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136542), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136543), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136544), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136546), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136547), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136548), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136549), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136551), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=19136552), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=19137024), src=g35.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27525632), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27530240), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27531008), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27535616), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27536384), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27540992), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27541760), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27546368), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27547136), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27551744), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27552512), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27557120), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27557888), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27562496), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27563264), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27567872), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=27568640), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=27961856), src=g60.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=28551680), src=g61.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=29141504), src=g62.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=29731328), src=g63.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=30321152), src=g89.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=33554432), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=3145728))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=35127296), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=1572864))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913728), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913729), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913730), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913732), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913733), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913734), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913735), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913737), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913738), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913739), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913740), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913742), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913743), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913744), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913745), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913747), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913748), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913749), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913750), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913752), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913753), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913754), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913755), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913757), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913758), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913759), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913760), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913762), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913763), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913764), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913765), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913767), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=35913768), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=35914240), src=g36.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44302848), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44307456), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44308224), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44312832), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44313600), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44318208), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44318976), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44323584), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44324352), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44328960), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44329728), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44334336), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44335104), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44339712), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44340480), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44345088), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=44345856), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=44739072), src=g64.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=45328896), src=g65.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=45918720), src=g66.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=46508544), src=g67.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=47098368), src=g90.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=50331648), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=4718592))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=51904512), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=2359296))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690944), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690945), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690946), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690948), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690949), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690950), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690951), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690953), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690954), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690955), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690956), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690958), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690959), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690960), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690961), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690963), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690964), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690965), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690966), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690968), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690969), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690970), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690971), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690973), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690974), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690975), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690976), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690978), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690979), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690980), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690981), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690983), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=52690984), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=52691456), src=g36.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61080064), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61084672), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61085440), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61090048), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61090816), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61095424), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61096192), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61100800), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61101568), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61106176), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61106944), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61111552), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61112320), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61116928), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61117696), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61122304), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=61123072), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=61516288), src=g68.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=62106112), src=g69.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=62695936), src=g70.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=63285760), src=g71.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=63875584), src=g91.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=67108864), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=68681728), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=3145728))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468160), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468161), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468162), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468164), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468165), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468166), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468167), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468169), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468170), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468171), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468172), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468174), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468175), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468176), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468177), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468179), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468180), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468181), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468182), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468184), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468185), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468186), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468187), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468189), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468190), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468191), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468192), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468194), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468195), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468196), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468197), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468199), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=69468200), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=69468672), src=g37.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77857280), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77861888), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77862656), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77867264), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77868032), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77872640), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77873408), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77878016), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77878784), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77883392), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77884160), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77888768), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77889536), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77894144), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77894912), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77899520), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=77900288), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=78293504), src=g72.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=78883328), src=g73.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=79473152), src=g74.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=80062976), src=g75.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=80652800), src=g92.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=83886080), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=1572864))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=85458944), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=3932160))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245376), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245377), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245378), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245380), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245381), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245382), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245383), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245385), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245386), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245387), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245388), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245390), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245391), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245392), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245393), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245395), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245396), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245397), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245398), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245400), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245401), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245402), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245403), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245405), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245406), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245407), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245408), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245410), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245411), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245412), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245413), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245415), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=86245416), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=86245888), src=g37.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94634496), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94639104), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94639872), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94644480), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94645248), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94649856), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94650624), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94655232), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94656000), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94660608), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94661376), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94665984), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94666752), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94671360), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94672128), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94676736), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=94677504), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=95070720), src=g76.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=95660544), src=g77.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=96250368), src=g78.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=96840192), src=g79.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=97430016), src=g93.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=100663296), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=3145728))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=102236160), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=4718592))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022592), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022593), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022594), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022596), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022597), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022598), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022599), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022601), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022602), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022603), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022604), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022606), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022607), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022608), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022609), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022611), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022612), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022613), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022614), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022616), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022617), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022618), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022619), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022621), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022622), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022623), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022624), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022626), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022627), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022628), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022629), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022631), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=103022632), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=103023104), src=g38.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111411712), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111416320), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111417088), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111421696), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111422464), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111427072), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111427840), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111432448), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111433216), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111437824), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111438592), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111443200), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111443968), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111448576), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111449344), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111453952), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=111454720), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=111847936), src=g80.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=112437760), src=g81.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=113027584), src=g82.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=113617408), src=g83.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=114207232), src=g94.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=117440512), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=4718592))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=119013376), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=5505024))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799808), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799809), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799810), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799812), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799813), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799814), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799815), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799817), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799818), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799819), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799820), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799822), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799823), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799824), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799825), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799827), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799828), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799829), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799830), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799832), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799833), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799834), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799835), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799837), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799838), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799839), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799840), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799842), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799843), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799844), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799845), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799847), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=119799848), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=119800320), src=g38.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128188928), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128193536), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128194304), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128198912), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128199680), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128204288), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128205056), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128209664), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128210432), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128215040), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128215808), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128220416), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128221184), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128225792), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128226560), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128231168), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=128231936), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=128625152), src=g84.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=129214976), src=g85.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=129804800), src=g86.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=130394624), src=g87.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=130984448), src=g95.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=0), src=g88.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=2664960), src=g96.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=8563200), src=g89.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=11228160), src=g97.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=17126400), src=g90.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=19791360), src=g98.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=25689600), src=g91.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=28354560), src=g99.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=34252800), src=g92.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=36917760), src=g100.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=42816000), src=g93.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=45480960), src=g101.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=51379200), src=g94.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=54044160), src=g102.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=59942400), src=g95.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=62607360), src=g103.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        return o0, o1

    _BFPACK_HAS_NKI = True
except Exception:
    _BFPACK_HAS_NKI = False


def _k132_static_pack(specs, n_params):
    """The static production pack program if SPECS (_k109_specs of the runtime plan) is its DMA list, else None."""
    if not _BFPACK_HAS_NKI or n_params != _BF_PACK_N:
        return None
    import hashlib
    return _bf_flat_pack_prod if hashlib.sha256(repr(specs).encode()).hexdigest() == _BF_PACK_SPECS else None
# END K132 BF FLAT PACK PROD


# BEGIN K163 BF FLAT PACK PROD16
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_flat_pack_prod16(g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17, g18, g19, g20, g21, g22, g23, g24, g25, g26, g27, g28, g29, g30, g31, g32, g33, g34, g35, g36, g37, g38, g39, g40, g41, g42, g43, g44, g45, g46, g47, g48, g49, g50, g51, g52, g53, g54, g55, g56, g57, g58, g59, g60, g61, g62, g63, g64, g65, g66, g67, g68, g69, g70, g71, g72, g73, g74, g75, g76, g77, g78, g79, g80, g81, g82, g83, g84, g85, g86, g87, g88, g89, g90, g91, g92, g93, g94, g95, g96, g97, g98, g99, g100, g101, g102, g103):
        o0 = nl.ndarray((134217728,), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        o1 = nl.ndarray((68505600,), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        zero = nl.ndarray((128, 2048), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0)
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=0), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=1572864), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359296), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359297), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359298), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359300), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359301), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359302), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359303), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359305), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359306), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359307), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359308), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359310), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359311), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359312), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359313), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359315), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359316), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359317), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359318), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359320), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359321), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359322), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359323), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359325), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359326), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359327), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359328), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359330), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359331), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359332), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=2359333), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=2359335), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=2359336), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=2359808), src=g35.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10748416), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10753024), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10753792), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10758400), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10759168), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10763776), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10764544), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10769152), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10769920), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10774528), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10775296), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10779904), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10780672), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10785280), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=10786048), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=10790656), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=10791424), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=11184640), src=g56.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=11774464), src=g57.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=12364288), src=g58.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=12954112), src=g59.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=13543936), src=g88.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=16777216), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=1572864))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=18350080), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=786432))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136512), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136513), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136514), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136516), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136517), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136518), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136519), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136521), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136522), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136523), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136524), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136526), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136527), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136528), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136529), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136531), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136532), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136533), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136534), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136536), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136537), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136538), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136539), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136541), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136542), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136543), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136544), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136546), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136547), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136548), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=19136549), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=19136551), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=19136552), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=19137024), src=g35.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27525632), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27530240), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27531008), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27535616), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27536384), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27540992), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27541760), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27546368), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27547136), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27551744), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27552512), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27557120), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27557888), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27562496), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=27563264), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=27567872), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=27568640), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=27961856), src=g60.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=28551680), src=g61.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=29141504), src=g62.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=29731328), src=g63.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=30321152), src=g89.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=33554432), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=3145728))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=35127296), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=1572864))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913728), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913729), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913730), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913732), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913733), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913734), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913735), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913737), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913738), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913739), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913740), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913742), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913743), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913744), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913745), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913747), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913748), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913749), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913750), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913752), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913753), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913754), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913755), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913757), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913758), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913759), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913760), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913762), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913763), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913764), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=35913765), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=35913767), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=35913768), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=35914240), src=g36.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44302848), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44307456), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44308224), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44312832), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44313600), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44318208), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44318976), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44323584), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44324352), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44328960), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44329728), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44334336), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44335104), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44339712), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=44340480), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=44345088), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=44345856), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=44739072), src=g64.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=45328896), src=g65.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=45918720), src=g66.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=46508544), src=g67.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=47098368), src=g90.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=50331648), src=g0.ap(pattern=[[12288, 128], [1, 12288]], offset=4718592))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=51904512), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=2359296))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690944), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690945), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690946), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690948), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690949), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690950), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690951), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690953), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690954), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690955), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690956), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690958), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690959), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690960), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690961), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690963), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690964), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690965), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690966), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690968), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690969), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690970), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690971), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690973), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690974), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690975), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690976), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690978), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690979), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690980), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=52690981), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=52690983), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=52690984), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=52691456), src=g36.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61080064), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61084672), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61085440), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61090048), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61090816), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61095424), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61096192), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61100800), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61101568), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61106176), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61106944), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61111552), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61112320), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61116928), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=61117696), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=61122304), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=61123072), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=61516288), src=g68.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=62106112), src=g69.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=62695936), src=g70.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=63285760), src=g71.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=63875584), src=g91.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=67108864), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=68681728), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=3145728))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468160), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468161), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468162), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468164), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468165), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468166), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468167), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468169), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468170), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468171), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468172), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468174), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468175), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468176), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468177), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468179), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468180), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468181), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468182), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468184), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468185), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468186), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468187), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468189), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468190), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468191), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468192), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468194), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468195), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468196), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=69468197), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=69468199), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=69468200), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=69468672), src=g37.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77857280), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77861888), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77862656), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77867264), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77868032), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77872640), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77873408), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77878016), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77878784), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77883392), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77884160), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77888768), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77889536), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77894144), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=77894912), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=77899520), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=77900288), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=78293504), src=g72.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=78883328), src=g73.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=79473152), src=g74.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=80062976), src=g75.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=80652800), src=g92.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=83886080), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=1572864))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=85458944), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=3932160))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245376), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245377), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245378), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245380), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245381), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245382), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245383), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245385), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245386), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245387), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245388), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245390), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245391), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245392), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245393), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245395), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245396), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245397), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245398), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245400), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245401), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245402), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245403), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245405), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245406), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245407), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245408), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245410), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245411), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245412), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=86245413), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=86245415), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=86245416), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=86245888), src=g37.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94634496), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94639104), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94639872), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94644480), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94645248), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94649856), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94650624), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94655232), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94656000), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94660608), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94661376), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94665984), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94666752), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94671360), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=94672128), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=94676736), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=94677504), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=95070720), src=g76.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=95660544), src=g77.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=96250368), src=g78.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=96840192), src=g79.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=97430016), src=g93.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=100663296), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=3145728))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=102236160), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=4718592))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022592), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022593), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022594), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022596), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022597), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022598), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022599), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022601), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022602), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022603), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022604), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022606), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022607), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022608), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022609), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022611), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022612), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022613), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022614), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022616), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022617), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022618), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022619), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022621), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022622), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022623), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022624), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022626), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022627), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022628), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=103022629), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=103022631), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=103022632), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=103023104), src=g38.ap(pattern=[[65536, 128], [1, 65536]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111411712), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111416320), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111417088), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111421696), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111422464), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111427072), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111427840), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111432448), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111433216), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111437824), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111438592), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111443200), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111443968), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111448576), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=111449344), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=111453952), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=111454720), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=111847936), src=g80.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=112437760), src=g81.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=113027584), src=g82.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=113617408), src=g83.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=114207232), src=g94.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[12288, 128], [1, 12288]], offset=117440512), src=g1.ap(pattern=[[12288, 128], [1, 12288]], offset=4718592))
        nisa.dma_copy(dst=o0.ap(pattern=[[6144, 128], [1, 6144]], offset=119013376), src=g2.ap(pattern=[[6144, 128], [1, 6144]], offset=5505024))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799808), src=g3.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799809), src=g4.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799810), src=g5.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799812), src=g6.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799813), src=g7.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799814), src=g8.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799815), src=g9.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799817), src=g10.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799818), src=g11.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799819), src=g12.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799820), src=g13.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799822), src=g14.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799823), src=g15.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799824), src=g16.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799825), src=g17.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799827), src=g18.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799828), src=g19.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799829), src=g20.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799830), src=g21.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799832), src=g22.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799833), src=g23.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799834), src=g24.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799835), src=g25.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799837), src=g26.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799838), src=g27.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799839), src=g28.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799840), src=g29.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799842), src=g30.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799843), src=g31.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799844), src=g32.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[2, 1], [1, 2]], offset=119799845), src=g33.ap(pattern=[[2, 1], [1, 2]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[1, 1], [1, 1]], offset=119799847), src=g34.ap(pattern=[[1, 1], [1, 1]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[472, 1], [1, 472]], offset=119799848), src=zero[0:1, 0:472])
        nisa.dma_copy(dst=o0.ap(pattern=[[65536, 128], [1, 65536]], offset=119800320), src=g38.ap(pattern=[[65536, 128], [1, 65536]], offset=8388608))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128188928), src=g39.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128193536), src=g40.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128194304), src=g41.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128198912), src=g42.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128199680), src=g43.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128204288), src=g44.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128205056), src=g45.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128209664), src=g46.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128210432), src=g47.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128215040), src=g48.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128215808), src=g49.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128220416), src=g50.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128221184), src=g51.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128225792), src=g52.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 1], [1, 4608]], offset=128226560), src=g53.ap(pattern=[[4608, 1], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[768, 1], [1, 768]], offset=128231168), src=g54.ap(pattern=[[768, 1], [1, 768]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[3072, 128], [1, 3072]], offset=128231936), src=g55.ap(pattern=[[3072, 128], [1, 3072]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=128625152), src=g84.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=129214976), src=g85.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=129804800), src=g86.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[4608, 128], [1, 4608]], offset=130394624), src=g87.ap(pattern=[[4608, 128], [1, 4608]], offset=0))
        nisa.dma_copy(dst=o0.ap(pattern=[[25260, 128], [1, 25260]], offset=130984448), src=g95.ap(pattern=[[25260, 128], [1, 25260]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=0), src=g88.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=2664960), src=g96.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=8563200), src=g89.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=11228160), src=g97.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=17126400), src=g90.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=19791360), src=g98.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=25689600), src=g91.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=28354560), src=g99.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=34252800), src=g92.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=36917760), src=g100.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=42816000), src=g93.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=45480960), src=g101.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=51379200), src=g94.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=54044160), src=g102.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        nisa.dma_copy(dst=o1.ap(pattern=[[20820, 128], [1, 20820]], offset=59942400), src=g95.ap(pattern=[[20820, 128], [1, 20820]], offset=3233280))
        nisa.dma_copy(dst=o1.ap(pattern=[[46080, 128], [1, 46080]], offset=62607360), src=g103.ap(pattern=[[46080, 128], [1, 46080]], offset=0))
        return o0, o1

    _BFPACK16_HAS_NKI = True
except Exception:
    _BFPACK16_HAS_NKI = False
# END K163 BF FLAT PACK PROD16


# BEGIN K109 FLAT PACK NKI
FLAT_PACK_NKI = False
_K109_ORIG = {}
_K109_ROWS = 8192
_K109_ZF = 2048


def _k109_specs(plan, numels):
    """K74's chunk plan -> per chunk (buffer length, DMA list). A DMA is ("g", param, src_off, dst_off, rows, cols) or
    ("z", dst_off, rows, cols): rows x cols elements, row-major and contiguous on both sides."""
    out = []
    for (lo, hi), pcs in plan:
        n_chunk = 0
        dmas = []
        for sub, _r, off in pcs:
            n = sub[1] if sub[0] == "z" else sub[3] - sub[2]
            n_chunk = max(n_chunk, off + n)
            if sub[0] == "z":
                pos = off
                while n > 0:
                    rows = min(128, n // _K109_ZF)
                    if rows:
                        dmas.append(("z", pos, rows, _K109_ZF))
                        pos += rows * _K109_ZF; n -= rows * _K109_ZF
                    else:
                        dmas.append(("z", pos, 1, n))
                        n = 0
                continue
            i, s0 = sub[1], sub[2]
            if n >= _K109_ROWS:
                q = n // 128
                dmas.append(("g", i, s0, off, 128, q))
                if n - 128 * q:
                    dmas.append(("g", i, s0 + 128 * q, off + 128 * q, 1, n - 128 * q))
            else:
                dmas.append(("g", i, s0, off, 1, n))
        out.append((n_chunk, dmas))
    return out


def _k109_apply(specs, grads):
    """The DMA list executed with torch on the host (the CPU proof's model of the program)."""
    bufs = []
    for n_chunk, dmas in specs:
        b = grads[0].new_zeros(n_chunk)
        for d in dmas:
            if d[0] == "z":
                _, dst, rows, cols = d
                b[dst:dst + rows * cols] = 0
            else:
                _, i, src, dst, rows, cols = d
                b[dst:dst + rows * cols] = grads[i].reshape(-1)[src:src + rows * cols]
        bufs.append(b)
    return tuple(bufs)


def _k109_source(specs, n_params):
    """Render the DMA list as an NKI program: one argument per gradient, one output per chunk."""
    args = ", ".join(f"g{i}" for i in range(n_params))
    L = ["import nki", "import nki.isa as nisa", "import nki.language as nl", "", "",
         "@nki.jit", f"def _k109_pack({args}):"]
    for c, (n_chunk, _) in enumerate(specs):
        L.append(f"    o{c} = nl.ndarray(({n_chunk},), dtype=nl.float32, buffer=nl.shared_hbm)")
    if any(d[0] == "z" for _, dmas in specs for d in dmas):
        L.append(f"    zero = nl.ndarray((128, {_K109_ZF}), dtype=nl.float32, buffer=nl.sbuf)")
        L.append("    nisa.memset(dst=zero, value=0.0)")
    for c, (_, dmas) in enumerate(specs):
        for d in dmas:
            if d[0] == "z":
                _, dst, rows, cols = d
                L.append(f"    nisa.dma_copy(dst=o{c}.ap(pattern=[[{cols}, {rows}], [1, {cols}]], offset={dst}), "
                         f"src=zero[0:{rows}, 0:{cols}])")
            else:
                _, i, src, dst, rows, cols = d
                L.append(f"    nisa.dma_copy(dst=o{c}.ap(pattern=[[{cols}, {rows}], [1, {cols}]], offset={dst}), "
                         f"src=g{i}.ap(pattern=[[{cols}, {rows}], [1, {cols}]], offset={src}))")
    L.append("    return " + ", ".join(f"o{c}" for c in range(len(specs))) + ("," if len(specs) == 1 else ""))
    return "\n".join(L) + "\n"


def _k109_load(src, rank):
    """Not in the official-safe build (K131): it generated program source at runtime."""
    raise RuntimeError("--flat-rs16: not in the official-safe build (K131)")



def _k109_make_pack(prog, compiled):
    def pack(stashed, current):
        if stashed or prog is None or current[0].device.type != "neuron":
            return compiled(stashed, current)
        return tuple(prog(*[g.contiguous() for g in current]))
    return pack


def _k109_init(self, param_groups, mode):
    _K109_ORIG["init"](self, param_groups, mode)
    k = self.__dict__.get("_k39")
    if not FLAT_PACK_NKI or k is None or "k74" not in k:
        return
    kk, ws = k["k74"], self.world_size
    plan = _k74_chunk_plan(k["pieces"], ws, k["segment"], FLAT_CHUNKS)
    if [b for b, _ in plan] != kk["bounds"]:
        raise RuntimeError("--flat-pack-nki: the chunk plan disagrees with K74's")
    specs = _k109_specs(plan, [p.numel() for p in k["params"]])
    if [n for n, _ in specs] != [ws * (hi - lo) for lo, hi in kk["bounds"]]:
        raise RuntimeError("--flat-pack-nki: the DMA list does not fill the chunks")
    prog = None
    on_dev = k["local_w"].device.type == "neuron"
    if on_dev:
        prog = _k132_static_pack(specs, len(k["params"]))
    kk["pack"] = _k109_make_pack(prog, kk["pack"])
    kk["k109_specs"] = specs
    if self.rank == 0:
        how = ("static NKI program (K132, production layout)" if prog is not None else
               "compiled pack (the layout is not the static program's)" if on_dev else "compiled pack (off the device)")
        print(f"flat_pack_nki: {sum(len(d) for _, d in specs)} DMA copies over {len(specs)} chunk(s), {how}", flush=True)


def k109_install(flat_pack_nki: bool) -> None:
    global FLAT_PACK_NKI
    FLAT_PACK_NKI = bool(flat_pack_nki)
    if FLAT_PACK_NKI and "init" not in _K109_ORIG:
        _K109_ORIG["init"] = DistributedMuonAdamW.__init__
        DistributedMuonAdamW.__init__ = _k109_init
# END K109 FLAT PACK NKI






# BEGIN K114 DIAG CAST16
DIAG_CAST16 = False

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _k114_cast(x, mode):
        P = 128
        N = x.shape[0] // P
        out = nl.ndarray((P * N,), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        a = nl.ndarray((P, N), dtype=nl.float32, buffer=nl.sbuf)
        b = nl.ndarray((P, N), dtype=nl.bfloat16, buffer=nl.sbuf)
        if mode == 2:
            nisa.dma_copy(dst=out.ap(pattern=[[N, P], [1, N]], offset=0), src=x.ap(pattern=[[N, P], [1, N]], offset=0))
        else:
            nisa.dma_copy(dst=a, src=x.ap(pattern=[[N, P], [1, N]], offset=0))
            if mode == 0:
                nisa.tensor_copy(dst=b, src=a, engine=nisa.engine.vector)
            else:
                nisa.activation(dst=b, op=nl.copy, data=a)
            nisa.dma_copy(dst=out.ap(pattern=[[N, P], [1, N]], offset=0), src=b)
        return out

    _K114_HAS_NKI = True
except Exception:
    _K114_HAS_NKI = False


def _k114_values(n_rand=1 << 20, seed=1140):
    """FP32 test values: random weights, exact ties (low 16 bits 0x8000) with even and odd bf16 last bits, and near-ties
    (0x7FFF, 0x8001); total a multiple of 128 * 768."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(n_rand, generator=g) * 0.05
    base = (torch.randn(1 << 18, generator=g) * 0.05).to(torch.bfloat16).float().view(torch.int32)
    parts = [r]
    for low in (0x8000, 0x7FFF, 0x8001):
        v = (base & ~0xFFFF) | low
        parts.append(v.view(torch.float32))
    x = torch.cat(parts)
    blk = 128 * 768
    return x[: (x.numel() // blk) * blk].contiguous()


def k114_diag(device, rank) -> None:
    """Not in the official-safe build (K131): a device diag with a watchdog thread."""
    raise RuntimeError("--diag-cast16: not in the official-safe build (K131)")



def k114_install(diag: bool) -> None:
    global DIAG_CAST16
    DIAG_CAST16 = bool(diag)
# END K114 DIAG CAST16


# BEGIN K117 FLAT AG VIEWS
FLAT_AG_VIEWS = "off"
_K117_ORIG = {}


def _k117_ranges(specs, S, bf16):
    """[(a, b, fp32)] over the rank segment [0, S): each sharded AdamW group alone, runs of the other groups merged; with
    bf16 each replicated group alone and gathered in FP32."""
    gs = sorted((off, off + (ln + _K39_ALIGN - 1) // _K39_ALIGN * _K39_ALIGN, kind) for kind, off, ln, *_ in specs)
    out, open_ = [], False
    for off, end, kind in gs:
        if out and out[-1][1] != off:
            raise RuntimeError("--flat-ag-views: K39's groups do not tile the segment")
        alone = kind == "adam" or (bf16 and kind == "rep")
        fp32 = not bf16 or kind == "rep"
        if out and open_ and not alone:
            out[-1] = (out[-1][0], end, out[-1][2])
        else:
            out.append((off, end, fp32))
        open_ = not alone
    if not out or out[0][0] != 0 or out[-1][1] != S:
        raise RuntimeError("--flat-ag-views: K39's groups do not tile the segment")
    return tuple(out)


def _k117_views(pieces, ws, S, ranges, numels):
    """Per parameter, (range, offset) of its elements, contiguous and in order, in that range's gathered buffer (rank 0's
    copy for a replicated parameter), or None; and the pieces (a, b, range, offset) of the others."""
    tot, where, pos = {}, {}, 0
    for pc in pieces:
        n = pc[3] - pc[2] if pc[0] == "g" else pc[1]
        if pc[0] == "g":
            r, s = divmod(pos, S)
            j = next(j for j, (a, b, _) in enumerate(ranges) if a <= s < b)
            a, b, _ = ranges[j]
            if s + n > b:
                raise RuntimeError("--flat-ag-views: a piece crosses an all-gather range")
            tot[pc[1]] = tot.get(pc[1], 0) + n
            where.setdefault(pc[1], []).append((r, pc[2], pc[3], j, r * (b - a) + s - a))
        pos += n
    views, residual = [], []
    for i, n in enumerate(numels):
        items = where.get(i, [])
        if ws > 1 and tot.get(i, 0) == ws * n:
            items = [it for it in items if it[0] == 0]
        elif tot.get(i, 0) != n:
            raise RuntimeError("--flat-ag-views: a parameter's elements are not in the segments exactly once")
        items = sorted(items, key=lambda it: it[1])
        if (items[0][1] == 0 and items[-1][2] == n and all(it[3] == items[0][3] for it in items)
                and all(y[1] == x[2] and y[4] == x[4] + x[2] - x[1] for x, y in zip(items, items[1:]))):
            views.append((items[0][3], items[0][4]))
        else:
            views.append(None)
            residual.append((i, tuple((it[1], it[2], it[3], it[4]) for it in items)))
    return views, tuple(residual)


def _k117_init(self, param_groups, mode):
    _K117_ORIG["init"](self, param_groups, mode)
    k = self.__dict__.get("_k39")
    if FLAT_AG_VIEWS == "off" or k is None or "k74" not in k:
        return
    if len(_K74_SPECS) != 1:
        raise RuntimeError("--flat-ag-views: expected exactly one K39 math build")
    ws, S = self.world_size, k["segment"]
    ranges = _k117_ranges(_K74_SPECS[0][0], S, FLAT_AG_VIEWS == "bf16")
    numels = [p.numel() for p in k["params"]]
    views, residual = _k117_views(k["pieces"], ws, S, ranges, numels)
    dev, dt = k["local_w"].device, k["local_w"].dtype
    bufs = [torch.zeros(ws * (b - a), device=dev, dtype=dt) for a, b, _ in ranges]
    with torch.no_grad():
        for p, v in zip(k["params"], views):
            if v is not None:
                dst = bufs[v[0]][v[1]:v[1] + p.numel()]
                dst.copy_(p.data.reshape(-1))
                p.data = dst.view(p.shape)
    k["k117"] = dict(ranges=ranges, bufs=bufs, residual=residual)
    if self.rank == 0:
        print(f"flat_ag_views ({FLAT_AG_VIEWS}): {len(ranges)} all-gather(s) of {[b - a for a, b, _ in ranges]} elements "
              f"per rank ({sum(not f for _, _, f in ranges)} in bf16); {sum(v is not None for v in views)} of "
              f"{len(views)} parameters are views of the gathered buffers, {len(residual)} copied", flush=True)


@torch.no_grad()
def _k117_gather(k, ws, bf16):
    v, lw = k["k117"], k["local_w"]
    for (a, b, fp32), g in zip(v["ranges"], v["bufs"]):
        if bf16 and not fp32:
            loc = torch.empty(b - a, device=g.device, dtype=torch.bfloat16)
            loc.copy_(lw[a:b])
            g16 = torch.empty(ws * (b - a), device=g.device, dtype=torch.bfloat16)
            dist.all_gather_into_tensor(g16, loc)
            g.copy_(g16)
        else:
            dist.all_gather_into_tensor(g, lw[a:b])
    for i, pcs in v["residual"]:
        flat = k["params"][i].data.view(-1)
        for a, b, j, o in pcs:
            flat[a:b].copy_(v["bufs"][j][o:o + b - a])


@torch.no_grad()
def _k117_step(self):
    k = self.__dict__.get("_k39")
    if k is None or "k117" not in k:
        return _K117_ORIG["step"](self)
    if not self._gradients_ready:
        raise RuntimeError("call sync_gradients(model, optimizer) exactly once before step")
    self._gradients_ready = False
    if [_k39_consts(group) for group in self.param_groups] != k["consts"]:
        raise RuntimeError("--flat-optim: an optimizer group's betas/eps/ns_steps changed after construction")
    self._refresh_coefficients()
    if not k["master_ready"]:
        k["local_w"].copy_(k["master"]([], k["params"]))
        k["master_ready"] = True
    kk = k["k74"]
    kk["math"](*kk["local_gs"], k["local_w"], k["states"], self._coefficient_values)
    for p in k["adam_params"]:
        self.state[p]["step"] = int(self.state[p].get("step", 0)) + 1
    kk["bufs"] = None
    _k117_gather(k, self.world_size, FLAT_AG_VIEWS == "bf16")


@torch.no_grad()
def k117_restore(optimizer) -> None:
    """--flat-ag-views bf16: the FP32 masters gathered into the parameters, as the parent's last step leaves them
    (collective: every rank calls it)."""
    k = getattr(optimizer, "__dict__", {}).get("_k39")
    if FLAT_AG_VIEWS != "bf16" or k is None or "k117" not in k or not k["master_ready"]:
        return
    _k117_gather(k, optimizer.world_size, False)


def k117_install(flat_ag_views: str) -> None:
    global FLAT_AG_VIEWS
    FLAT_AG_VIEWS = str(flat_ag_views)
    if FLAT_AG_VIEWS != "off" and "init" not in _K117_ORIG:
        _K117_ORIG.update(init=DistributedMuonAdamW.__init__, step=DistributedMuonAdamW.step)
        DistributedMuonAdamW.__init__ = _k117_init
        DistributedMuonAdamW.step = _k117_step
# END K117 FLAT AG VIEWS


# BEGIN K163 FLAT RS16
FLAT_RS16 = False
_K163_ORIG = {}


def _k163_make_pack(inner):
    def pack(stashed, current):
        return tuple(b if b.dtype == torch.bfloat16 else b.to(torch.bfloat16) for b in inner(stashed, current))
    return pack


def _k163_make_math(inner):
    def math(*a):
        n = len(a) - 3
        return inner(*[g.float() for g in a[:n]], *a[n:])
    return math


def _k163_init(self, param_groups, mode):
    _K163_ORIG["init"](self, param_groups, mode)
    k = self.__dict__.get("_k39")
    if not FLAT_RS16 or k is None or "k74" not in k or "k109_specs" not in k["k74"] or "k117" not in k:
        return
    kk = k["k74"]
    fallback = _k163_make_pack(kk["pack"])
    prog = None
    if k["local_w"].device.type == "neuron" and _BFPACK16_HAS_NKI:
        if _k132_static_pack(kk["k109_specs"], len(k["params"])) is not None:
            prog = _bf_flat_pack_prod16
    kk["pack"] = _k109_make_pack(prog, fallback)
    kk["local_gs"] = [torch.zeros(hi - lo, device=k["local_w"].device, dtype=torch.bfloat16) for lo, hi in kk["bounds"]]
    kk["math"] = _k163_make_math(kk["math"])
    kk["rs16"] = True
    if self.rank == 0:
        how = "static bf16 NKI pack (K163)" if prog is not None else "compiled pack rounded to bf16"
        print(f"flat_rs16: {len(kk['bounds'])} bf16 reduce-scatter(s), {how} (NUMERICS CHANGE: bf16 gradient sums)",
              flush=True)


def k163_install(flat_rs16: bool) -> None:
    global FLAT_RS16
    FLAT_RS16 = bool(flat_rs16)
    if FLAT_RS16 and "init" not in _K163_ORIG:
        _K163_ORIG["init"] = DistributedMuonAdamW.__init__
        DistributedMuonAdamW.__init__ = _k163_init
# END K163 FLAT RS16


# BEGIN K156 EMA
EMA_HALFLIVES = ()
EMA_START = 0.75
EMA_SWEEP = False
EMA_FINAL = 0
EMA_SWEEP_RESERVE = 15.0


def _k156_local_w(optimizer):
    k = getattr(optimizer, "__dict__", {}).get("_k39")
    if FLAT_AG_VIEWS != "bf16" or k is None or "k117" not in k or not k["master_ready"]:
        raise RuntimeError("--ema-*: needs the flat optimizer with --flat-ag-views bf16 (the production optimizer)")
    return k["local_w"]


@torch.no_grad()
def k156_step(optimizer, state: dict, progress: float) -> None:
    """After optimizer.step(): state {} at step 0 allocates and warms the EMAs (a copy and one update each, so the
    device programs exist before the charged window); later calls copy at the first step with progress >= EMA_START,
    then update. Every rank runs it on its own shard."""
    if not EMA_HALFLIVES:
        return
    w = _k156_local_w(optimizer)
    if "emas" not in state:
        state["emas"] = {h: torch.empty_like(w) for h in EMA_HALFLIVES}
        state["active"] = False
        for h, e in state["emas"].items():
            b = 0.5 ** (1.0 / h)
            e.copy_(w)
            e.mul_(b).add_(w, alpha=1.0 - b)
        return
    if not state["active"]:
        if progress >= EMA_START:
            for e in state["emas"].values():
                e.copy_(w)
            state["active"] = True
        return
    for h, e in state["emas"].items():
        b = 0.5 ** (1.0 / h)
        e.mul_(b).add_(w, alpha=1.0 - b)


@torch.no_grad()
def k156_load(optimizer, state: dict, h: int) -> None:
    """Copy EMA h into the FP32 master shard (every rank); K117's restore then gathers it into the parameters."""
    if not state.get("active"):
        raise RuntimeError(f"--ema-*: the EMA never started (progress never reached --ema-start {EMA_START})")
    _k156_local_w(optimizer).copy_(state["emas"][h])


def k156_install(halflives: str, start: float, sweep: bool, final: int, reserve: float) -> None:
    global EMA_HALFLIVES, EMA_START, EMA_SWEEP, EMA_FINAL, EMA_SWEEP_RESERVE
    EMA_HALFLIVES = tuple(int(x) for x in halflives.split(",") if x.strip()) if halflives else ()
    EMA_START, EMA_SWEEP, EMA_FINAL, EMA_SWEEP_RESERVE = float(start), bool(sweep), int(final), float(reserve)
# END K156 EMA


# BEGIN K118 DIAG OPTIM
DIAG_OPTIM = 0


@torch.no_grad()
def k118_diag(make_optimizer, device, rank, world_size) -> None:
    """Not in the official-safe build (K131): a device diag with a watchdog thread."""
    raise RuntimeError("--diag-optim: not in the official-safe build (K131)")



def k118_install(diag: int) -> None:
    global DIAG_OPTIM
    DIAG_OPTIM = int(diag)
# END K118 DIAG OPTIM


# BEGIN K134 BF GRAD HUB SUMS
_BF_HUB_KEY = ((7, 8, 8), 72)
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def _bf_grad_hub_sums(s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7, s2_0, s2_1, s2_2, s2_3, s2_4, s2_5, s2_6, s2_7):
        N, D = s0_0.shape
        o0 = nl.ndarray((N, D), dtype=s0_0.dtype, buffer=nl.shared_hbm)
        o1 = nl.ndarray((N, D), dtype=s0_0.dtype, buffer=nl.shared_hbm)
        o2 = nl.ndarray((N, D), dtype=s0_0.dtype, buffer=nl.shared_hbm)
        buf = nl.ndarray((128, 2, 8, 2048), dtype=s0_0.dtype, buffer=nl.sbuf)
        for b in nl.static_range(72):
            s = b % 2
            nisa.dma_copy(dst=buf[:, s, 0, :], src=s0_0.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 1, :], src=s0_1.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 2, :], src=s0_2.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 3, :], src=s0_3.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 4, :], src=s0_4.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 5, :], src=s0_5.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 6, :], src=s0_6.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 1, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 2, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 3, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 4, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 5, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 6, :], op=nl.add)
            nisa.dma_copy(dst=o0.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048), src=buf[:, s, 0, :])
        for b in nl.static_range(72):
            s = b % 2
            nisa.dma_copy(dst=buf[:, s, 0, :], src=s1_0.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 1, :], src=s1_1.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 2, :], src=s1_2.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 3, :], src=s1_3.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 4, :], src=s1_4.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 5, :], src=s1_5.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 6, :], src=s1_6.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 7, :], src=s1_7.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 1, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 2, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 3, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 4, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 5, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 6, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 7, :], op=nl.add)
            nisa.dma_copy(dst=o1.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048), src=buf[:, s, 0, :])
        for b in nl.static_range(72):
            s = b % 2
            nisa.dma_copy(dst=buf[:, s, 0, :], src=s2_0.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 1, :], src=s2_1.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 2, :], src=s2_2.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 3, :], src=s2_3.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 4, :], src=s2_4.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 5, :], src=s2_5.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 6, :], src=s2_6.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.dma_copy(dst=buf[:, s, 7, :], src=s2_7.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048))
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 1, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 2, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 3, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 4, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 5, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 6, :], op=nl.add)
            nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, 7, :], op=nl.add)
            nisa.dma_copy(dst=o2.ap(pattern=[[147456, 128], [1, 2048]], offset=b * 2048), src=buf[:, s, 0, :])
        return o0, o1, o2

    _BFHUB_HAS_NKI = True
except Exception:
    _BFHUB_HAS_NKI = False
# END K134 BF GRAD HUB SUMS


# BEGIN K119 GRAD HUB
GRAD_HUB = False
_K119_ORIG = {}
_K119_F = 2048


def _k119_source(counts, nb, F):
    """The sums program: per sum, a statically unrolled loop over [128 x F] blocks of the flat tensors (partition p holds
    the elements p*nb*F onward) with double-buffered SBUF slots; the first addend is loaded into slot 0 (the accumulator),
    every further addend into its own slot and added in place (one Vector add, bf16 result, per addend)."""
    args = ", ".join(f"s{i}_{j}" for i, n in enumerate(counts) for j in range(n))
    T = nb * F
    L = ["import nki", "import nki.isa as nisa", "import nki.language as nl", "", "",
         "@nki.jit", f"def _k119_sums({args}):", "    N, D = s0_0.shape"]
    for i in range(len(counts)):
        L.append(f"    o{i} = nl.ndarray((N, D), dtype=s0_0.dtype, buffer=nl.shared_hbm)")
    L.append(f"    buf = nl.ndarray((128, 2, {max(counts)}, {F}), dtype=s0_0.dtype, buffer=nl.sbuf)")
    for i, n in enumerate(counts):
        L.append(f"    for b in nl.static_range({nb}):")
        L.append("        s = b % 2")
        for j in range(n):
            L.append(f"        nisa.dma_copy(dst=buf[:, s, {j}, :], src=s{i}_{j}.ap(pattern=[[{T}, 128], [1, {F}]], offset=b * {F}))")
        for j in range(1, n):
            L.append(f"        nisa.tensor_tensor(dst=buf[:, s, 0, :], data1=buf[:, s, 0, :], data2=buf[:, s, {j}, :], op=nl.add)")
        L.append(f"        nisa.dma_copy(dst=o{i}.ap(pattern=[[{T}, 128], [1, {F}]], offset=b * {F}), src=buf[:, s, 0, :])")
    L.append("    return " + ", ".join(f"o{i}" for i in range(len(counts))) + ("," if len(counts) == 1 else ""))
    return "\n".join(L) + "\n"


def _k119_load(src, rank):
    """Not in the official-safe build (K131): it generated program source at runtime."""
    raise RuntimeError("--grad-hub: not in the official-safe build (K131)")



def _k119_sums(groups):
    """groups: per sum, its addends in accumulation order (None skipped, as autograd skips them). Returns the sums."""
    groups = [[g for g in grp if g is not None] for grp in groups]
    t0 = groups[0][0] if groups and groups[0] else None
    ok = (t0 is not None and t0.device.type == "neuron" and all(grp for grp in groups)
          and all(g.dtype == torch.bfloat16 and g.shape == t0.shape and g.is_contiguous() for grp in groups for g in grp)
          and t0.numel() % (128 * _K119_F) == 0)
    if ok:
        key = (tuple(len(grp) for grp in groups), t0.numel() // (128 * _K119_F))
        if _BFHUB_HAS_NKI and key == _BF_HUB_KEY:
            flat = [g.reshape(-1, t0.shape[-1]) for grp in groups for g in grp]
            outs = _bf_grad_hub_sums(*flat)
            outs = outs if isinstance(outs, (tuple, list)) else (outs,)
            return [o.view(t0.shape) for o in outs]
    sums = []
    for grp in groups:
        acc = None
        for g in grp:
            acc = g if acc is None else acc + g
        sums.append(acc)
    return sums


class _K119Hub(torch.autograd.Function):
    """n - 1 aliases of x0 (chunks 1..n-1), n of ve and n of memory (chunks 0..n-1); the backward sums each set's
    gradients in autograd's accumulation order (the last chunk's first)."""

    @staticmethod
    def forward(ctx, x0, ve, memory, n):
        ctx.n = n
        return tuple([x0.view_as(x0) for _ in range(n - 1)] + [ve.view_as(ve) for _ in range(n)]
                     + [memory.view_as(memory) for _ in range(n)])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *g):
        n = ctx.n
        sx, sv, sm = _k119_sums([list(reversed(g[:n - 1])), list(reversed(g[n - 1:2 * n - 1])),
                                 list(reversed(g[2 * n - 1:]))])
        return sx, sv, sm, None


def _k119_call(self, idx, targets, loss_reduction: str = "mean"):
    c = self.gpt.config
    if (not GRAD_HUB or self.unet or self.backout_layer or len(self.chunks) < 2 or not c.value_embedding
            or not c.ngram_buckets or not torch.is_grad_enabled()):
        return _K119_ORIG["call"](self, idx, targets, loss_reduction)
    _b, t = idx.shape
    assert t <= c.sequence_len
    cos, sin = self.gpt.rope(t)
    x, x0, ve, memory = self.embed(idx)
    doc = _k145_doc(self, idx)
    kw = {} if doc is None else {"doc": doc}
    n = len(self.chunks)
    hub = _K119Hub.apply(x0, ve, memory, n)
    x0s, ves, mems = hub[:n - 1], hub[n - 1:2 * n - 1], hub[2 * n - 1:]
    x = self.chunks[0](x, x0, cos, sin, ves[0], mems[0], **kw)
    for i in range(1, n):
        x = self.chunks[i](x, x0s[i - 1], cos, sin, ves[i], mems[i], **kw)
    return self.head(x, targets, loss_reduction)


def k119_install(grad_hub: bool) -> None:
    global GRAD_HUB
    GRAD_HUB = bool(grad_hub)
    if GRAD_HUB and "call" not in _K119_ORIG:
        _K119_ORIG["call"] = SplitCompiledGPT.__call__
        SplitCompiledGPT.__call__ = _k119_call
# END K119 GRAD HUB




# BEGIN K122 DIAG CC
DIAG_CC = False


def k122_diag(device, rank, world_size) -> None:
    """Not in the official-safe build (K131): a device diag with a watchdog thread."""
    raise RuntimeError("--diag-cc: not in the official-safe build (K131)")



def k122_install(diag: bool) -> None:
    global DIAG_CC
    DIAG_CC = bool(diag)
# END K122 DIAG CC


# BEGIN K123 FLAT AG VIEWS SPLIT
FLAT_AG_VIEWS_SPLIT = "run"
_K123_ORIG = {}


def _k123_ranges(specs, S, bf16):
    """K117's all-gather ranges with every group alone: [(a, b, fp32)] over [0, S)."""
    gs = sorted((off, off + (ln + _K39_ALIGN - 1) // _K39_ALIGN * _K39_ALIGN, kind) for kind, off, ln, *_ in specs)
    out = [(off, end, not bf16 or kind == "rep") for off, end, kind in gs]
    if not out or out[0][0] != 0 or out[-1][1] != S or any(x[1] != y[0] for x, y in zip(out, out[1:])):
        raise RuntimeError("--flat-ag-views-split: K39's groups do not tile the segment")
    return tuple(out)


def k123_install(split: str) -> None:
    global FLAT_AG_VIEWS_SPLIT
    FLAT_AG_VIEWS_SPLIT = str(split)
    if FLAT_AG_VIEWS_SPLIT == "group" and "ranges" not in _K123_ORIG:
        _K123_ORIG["ranges"] = _k117_ranges
        globals()["_k117_ranges"] = _k123_ranges
# END K123 FLAT AG VIEWS SPLIT










# BEGIN K129 NKI BBW SAVE RAW
NKI_BBW_SAVE_RAW = False
_K129_ORIG = {}


class _K129BlockFn(torch.autograd.Function):
    """_K46BlockFn saving its own inputs x, x0, cf, sf, ve, memory as they are (--nki-bbw-save-raw)."""

    @staticmethod
    def forward(ctx, x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w, wfc_w, wproj_w,
                NH, eps, scale, doc=None):
        out, sv = _k46_forward(x, x0, cf, sf, ve, memory, resid_w, skip_w, wq, wk, wv, wg, wm, mix_w, wo_w, lam_w,
                               wfc_w, wproj_w, NH, eps, scale, **({} if doc is None else {"doc": doc}))
        ctx.k145 = "db" in sv
        raw = dict(x=x, x0=x0, cf=cf, sf=sf, ve=ve, memory=memory)
        ctx.save_for_backward(*(raw[n] if n in raw else sv[n] for n in _K46_SAVED), *((sv['db'],) if ctx.k145 else ()))
        ctx.NH, ctx.scale, ctx.shape = NH, scale, x.shape
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        sv = dict(zip(_K46_SAVED, ctx.saved_tensors))
        g = grad.reshape(-1, grad.shape[-1]).contiguous()
        N, C = g.shape
        for n in ("x", "x0", "ve", "memory"):
            sv[n] = sv[n].reshape(N, -1).contiguous()
        for n in ("cf", "sf"):
            sv[n] = sv[n].reshape(-1, 2 * C).contiguous()
        if _k46_nki_ok(g, sv):
            calls = {key: _K46_CALL[key][_K46_CALL["grid"]] for key in ("b1", "b2", "b3a", "b3b")}
        else:
            calls = dict(_K46_TORCH, b3a=lambda *a: _k46_b3a_t(*a, T=sv["cf"].shape[0]))
        if NKI_B3A_G and not ctx.k145:
            calls["b3a"] = _k149_b3a_call(sv["cf"].shape[0], "b3a" in _K149_CALL and _k46_nki_ok(g, sv))
        if ctx.k145:
            sv["db"] = ctx.saved_tensors[-1]
            calls["b3a"] = _k145_b3a_call(sv["db"], sv["cf"].shape[0], "b3a" in _K145_CALL and _k46_nki_ok(g, sv))
        G = _k46_backward(sv, g, calls, ctx.NH, ctx.scale)
        shp = ctx.shape
        return (G["x"].view(shp), G["x0"].view(shp), None, None, G["ve"].view(shp), G["memory"].view(shp),
                G["resid"], G["skip"], G["wq"], G["wk"], G["wv"], G["wg"], G["wm"], G["mix"], G["wo"], G["lam"],
                G["wfc"], G["wproj"], None, None, None) + ((None,) if ctx.k145 else ())


def k129_install(on: bool) -> None:
    global NKI_BBW_SAVE_RAW
    NKI_BBW_SAVE_RAW = bool(on)
    if NKI_BBW_SAVE_RAW and "fn" not in _K129_ORIG:
        _K129_ORIG["fn"] = globals()["_K46BlockFn"]
        globals()["_K46BlockFn"] = _K129BlockFn
# END K129 NKI BBW SAVE RAW


# BEGIN K135 NKI MUON
NKI_MUON = False
_K135_CALL = {}
try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    _BFMUON_PE = ((8.156554524902461, -22.48329292557795, 15.878769915207462),
           (4.042929935166739, -2.808917465908714, 0.5000178451051316),
           (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
           (3.285753657755655, -2.3681294933425376, 0.46449024233003106))


    @nki.jit
    def _bf_muon(g, w, mb, second, coef):
        """g, w, mb: [M, R, C] fp32 (gradient, weights, momentum of M matrices [R, C]); second: [M, R, 1] if R >= C else
        [M, 1, C] fp32; coef: [1, 4] fp32 = (1 - momentum, momentum, lr, lr * wd). Returns (w_new, mb_new, second_new, ns_out)."""
        P = 128
        M, R, C = g.shape
        f32 = nl.float32
        b16 = nl.bfloat16
        WIDE = R <= C
        ROWMEAN = R >= C
        ZROW = not (WIDE and ROWMEAN)
        ZR = C if WIDE else R
        ZC = R if WIDE else C
        ZT = ZR // P
        KC = ZC // P
        CA = min(ZC, 512)
        CB = ZC - CA
        XT = R // P
        CH = 384 if C % 384 == 0 else (256 if C % 256 == 0 else 128)
        NCH = C // CH
        QCH = CH // P
        RD = float(ZC) if ZROW else float(ZR)
        NV = ZT if ZROW else ZC
        w_new = nl.ndarray((M, R, C), dtype=f32, buffer=nl.shared_hbm)
        mb_new = nl.ndarray((M, R, C), dtype=f32, buffer=nl.shared_hbm)
        sec_new = nl.ndarray(second.shape, dtype=f32, buffer=nl.shared_hbm)
        ns_out = nl.ndarray((M, R, C), dtype=b16, buffer=nl.shared_hbm)

        co = nl.ndarray((P, 4), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=co, src=coef.ap(pattern=[[0, P], [1, 4]], offset=0))
        mm1 = nl.ndarray((P, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mm1, data=co[:, 1:2], op0=nl.subtract, operand0=1.0)
        ones = nl.ndarray((P, P), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        Z = nl.ndarray((P, ZT, ZC), dtype=b16, buffer=nl.sbuf)
        XTX = nl.ndarray((P, KC, ZC), dtype=b16, buffer=nl.sbuf)
        T1 = nl.ndarray((P, KC, ZC), dtype=b16, buffer=nl.sbuf)
        BB = nl.ndarray((P, KC, ZC), dtype=b16, buffer=nl.sbuf)
        tb = nl.ndarray((P, ZC), dtype=b16, buffer=nl.sbuf)
        tc = nl.ndarray((P, ZC), dtype=b16, buffer=nl.sbuf)
        zT = nl.ndarray((P, KC, P), dtype=b16, buffer=nl.sbuf)
        az = nl.ndarray((P, ZC), dtype=b16, buffer=nl.sbuf)
        zb = nl.ndarray((P, ZC), dtype=b16, buffer=nl.sbuf)
        psA0 = nl.ndarray((P, CA), dtype=f32, buffer=nl.psum)
        psA1 = nl.ndarray((P, CA), dtype=f32, buffer=nl.psum)
        psB0 = nl.ndarray((P, max(CB, 1)), dtype=f32, buffer=nl.psum)
        psB1 = nl.ndarray((P, max(CB, 1)), dtype=f32, buffer=nl.psum)
        tp0 = nl.ndarray((P, P), dtype=b16, buffer=nl.psum)
        tp1 = nl.ndarray((P, P), dtype=b16, buffer=nl.psum)
        psS = nl.ndarray((P, 2), dtype=f32, buffer=nl.psum)
        ssq = nl.ndarray((P, XT, NCH), dtype=f32, buffer=nl.sbuf)
        vm = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        sec = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        fac = nl.ndarray((P, NV), dtype=b16, buffer=nl.sbuf)
        facf = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        pu = nl.ndarray((P, XT, NCH), dtype=f32, buffer=nl.sbuf)
        pw = nl.ndarray((P, XT, NCH), dtype=f32, buffer=nl.sbuf)
        pbl = nl.ndarray((P, XT, NCH), dtype=f32, buffer=nl.sbuf)
        rs = nl.ndarray((P, XT), dtype=f32, buffer=nl.sbuf)
        small = nl.ndarray((P, 16), dtype=f32, buffer=nl.sbuf)
        smallb = nl.ndarray((P, 4), dtype=b16, buffer=nl.sbuf)
        FA0 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FA1 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FA2 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FA3 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FA4 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FB0 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FB1 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FB2 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FB3 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        FB4 = nl.ndarray((P, CH), dtype=f32, buffer=nl.sbuf)
        HA0 = nl.ndarray((P, CH), dtype=b16, buffer=nl.sbuf)
        HA1 = nl.ndarray((P, CH), dtype=b16, buffer=nl.sbuf)
        HA2 = nl.ndarray((P, CH), dtype=b16, buffer=nl.sbuf)
        HB0 = nl.ndarray((P, CH), dtype=b16, buffer=nl.sbuf)
        HB1 = nl.ndarray((P, CH), dtype=b16, buffer=nl.sbuf)
        HB2 = nl.ndarray((P, CH), dtype=b16, buffer=nl.sbuf)
        ZFA = nl.ndarray((P, ZC), dtype=f32, buffer=nl.sbuf)
        ZFB = nl.ndarray((P, ZC), dtype=f32, buffer=nl.sbuf)
        zT2 = nl.ndarray((P, KC, P), dtype=b16, buffer=nl.sbuf)
        az2 = nl.ndarray((P, ZC), dtype=b16, buffer=nl.sbuf)
        zb2 = nl.ndarray((P, ZC), dtype=b16, buffer=nl.sbuf)
        sd = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        sn = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        st = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        sc = nl.ndarray((P, NV), dtype=f32, buffer=nl.sbuf)
        ru2 = nl.ndarray((P, XT), dtype=f32, buffer=nl.sbuf)
        rw2 = nl.ndarray((P, XT), dtype=f32, buffer=nl.sbuf)

        for m in nl.static_range(M):
            for rt in nl.static_range(XT):
                for j in nl.static_range(NCH):
                    gt = FA0 if (rt * NCH + j) % 2 == 0 else FB0
                    mt = FA1 if (rt * NCH + j) % 2 == 0 else FB1
                    nisa.dma_copy(dst=gt, src=g[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    nisa.dma_copy(dst=mt, src=mb[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    d = FA2 if (rt * NCH + j) % 2 == 0 else FB2
                    nisa.tensor_tensor(dst=d, data1=gt, data2=mt, op=nl.subtract)
                    mbn = FA3 if (rt * NCH + j) % 2 == 0 else FB3
                    nisa.scalar_tensor_tensor(dst=mbn, data=d, op0=nl.multiply, operand0=co[:, 0:1], op1=nl.add,
                                              operand1=mt)
                    nisa.dma_copy(dst=mb_new[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)], src=mbn)
                    nisa.tensor_tensor(dst=d, data1=mbn, data2=gt, op=nl.subtract)
                    gn = FA4 if (rt * NCH + j) % 2 == 0 else FB4
                    nisa.scalar_tensor_tensor(dst=gn, data=d, op0=nl.multiply, operand0=mm1, op1=nl.add,
                                              operand1=mbn)
                    xb = (HA0 if (rt * NCH + j) % 2 == 0 else HB0) if WIDE else Z[:, rt, nl.ds(j * CH, CH)]
                    nisa.tensor_copy(dst=xb, src=gn, engine=nisa.engine.scalar)
                    sq = HA1 if (rt * NCH + j) % 2 == 0 else HB1
                    nisa.activation_reduce(dst=sq, op=nl.square, data=xb, reduce_op=nl.add,
                                           reduce_res=ssq[:, rt, nl.ds(j, 1)])
                    if WIDE:
                        for q in nl.static_range(QCH):
                            tp = tp0 if q % 2 == 0 else tp1
                            nisa.nc_transpose(dst=tp, data=xb[:, nl.ds(q * P, P)])
                            nisa.tensor_copy(dst=Z[:, j * QCH + q, nl.ds(rt * P, P)], src=tp,
                                             engine=(nisa.engine.vector if q % 2 == 0 else nisa.engine.scalar))
            nisa.tensor_reduce(dst=small[:, 0:1], op=nl.add, data=ssq, axis=(1, 2), keepdims=False)
            nisa.nc_matmul(dst=psS[:, 0:1], stationary=ones, moving=small[:, 0:1], accumulate=False)
            nisa.tensor_copy(dst=smallb[:, 0:1], src=psS[:, 0:1])
            nisa.activation(dst=smallb[:, 1:2], op=nl.sqrt, data=smallb[:, 0:1])
            nisa.tensor_scalar(dst=smallb[:, 2:3], data=smallb[:, 1:2], op0=nl.multiply, operand0=1.01)
            nisa.tensor_scalar(dst=smallb[:, 3:4], data=smallb[:, 2:3], op0=nl.add, operand0=1e-6)
            nisa.tensor_copy(dst=small[:, 1:2], src=smallb[:, 3:4])
            nisa.reciprocal(dst=small[:, 2:3], data=small[:, 1:2])
            for zt in nl.static_range(ZT):
                nisa.activation(dst=Z[:, zt, :], op=nl.copy, data=Z[:, zt, :], scale=small[:, 2:3])

            for s in nl.static_range(4):
                ca, cb, cc = _BFMUON_PE[s]
                for c1 in nl.static_range(KC):
                    pa = psA0 if c1 % 2 == 0 else psA1
                    nisa.nc_matmul(dst=pa, stationary=Z[:, 0, nl.ds(c1 * P, P)], moving=Z[:, 0, nl.ds(0, CA)],
                                   accumulate=False)
                    for t in nl.static_range(1, ZT):
                        nisa.nc_matmul(dst=pa, stationary=Z[:, t, nl.ds(c1 * P, P)], moving=Z[:, t, nl.ds(0, CA)],
                                       accumulate=True)
                    nisa.tensor_copy(dst=XTX[:, c1, nl.ds(0, CA)], src=pa, engine=nisa.engine.scalar)
                    if CB > 0:
                        pb = psB0 if c1 % 2 == 0 else psB1
                        nisa.nc_matmul(dst=pb, stationary=Z[:, 0, nl.ds(c1 * P, P)], moving=Z[:, 0, nl.ds(CA, CB)],
                                       accumulate=False)
                        for t in nl.static_range(1, ZT):
                            nisa.nc_matmul(dst=pb, stationary=Z[:, t, nl.ds(c1 * P, P)], moving=Z[:, t, nl.ds(CA, CB)],
                                           accumulate=True)
                        nisa.tensor_copy(dst=XTX[:, c1, nl.ds(CA, CB)], src=pb, engine=nisa.engine.vector)
                for c1 in nl.static_range(KC):
                    pa = psA0 if c1 % 2 == 0 else psA1
                    for k in nl.static_range(KC):
                        nisa.nc_matmul(dst=pa, stationary=XTX[:, k, nl.ds(c1 * P, P)], moving=XTX[:, k, nl.ds(0, CA)],
                                       accumulate=(k > 0))
                    nisa.tensor_copy(dst=T1[:, c1, nl.ds(0, CA)], src=pa)
                    if CB > 0:
                        pb = psB0 if c1 % 2 == 0 else psB1
                        for k in nl.static_range(KC):
                            nisa.nc_matmul(dst=pb, stationary=XTX[:, k, nl.ds(c1 * P, P)],
                                           moving=XTX[:, k, nl.ds(CA, CB)], accumulate=(k > 0))
                        nisa.tensor_copy(dst=T1[:, c1, nl.ds(CA, CB)], src=pb)
                    nisa.activation(dst=tb, op=nl.copy, data=XTX[:, c1, :], scale=cb)
                    nisa.activation(dst=tc, op=nl.copy, data=T1[:, c1, :], scale=cc)
                    nisa.tensor_tensor(dst=BB[:, c1, :], data1=tb, data2=tc, op=nl.add)
                for t in nl.static_range(ZT):
                    zTt = zT if t % 2 == 0 else zT2
                    azt = az if t % 2 == 0 else az2
                    zbt = zb if t % 2 == 0 else zb2
                    pa = psA0 if t % 2 == 0 else psA1
                    pb = psB0 if t % 2 == 0 else psB1
                    for k in nl.static_range(KC):
                        tp = tp0 if k % 2 == 0 else tp1
                        nisa.nc_transpose(dst=tp, data=Z[:, t, nl.ds(k * P, P)])
                        nisa.tensor_copy(dst=zTt[:, k, :], src=tp, engine=(nisa.engine.vector if k % 2 == 0 else nisa.engine.scalar))
                    nisa.activation(dst=azt, op=nl.copy, data=Z[:, t, :], scale=ca)
                    for k in nl.static_range(KC):
                        nisa.nc_matmul(dst=pa, stationary=zTt[:, k, :], moving=BB[:, k, nl.ds(0, CA)],
                                       accumulate=(k > 0))
                    nisa.tensor_copy(dst=zbt[:, nl.ds(0, CA)], src=pa, engine=nisa.engine.scalar)
                    if CB > 0:
                        for k in nl.static_range(KC):
                            nisa.nc_matmul(dst=pb, stationary=zTt[:, k, :], moving=BB[:, k, nl.ds(CA, CB)],
                                           accumulate=(k > 0))
                        nisa.tensor_copy(dst=zbt[:, nl.ds(CA, CB)], src=pb, engine=nisa.engine.scalar)
                    nisa.tensor_tensor(dst=Z[:, t, :], data1=azt, data2=zbt, op=nl.add)

            if ZROW:
                for zt in nl.static_range(ZT):
                    z2 = ZFA if zt % 2 == 0 else ZFB
                    nisa.activation_reduce(dst=z2, op=nl.square, data=Z[:, zt, :], reduce_op=nl.add,
                                           reduce_res=vm[:, nl.ds(zt, 1)])
                nisa.tensor_scalar(dst=vm, data=vm, op0=nl.multiply, operand0=1.0 / RD)
                nisa.dma_copy(dst=sec, src=second.ap(pattern=[[1, P], [P, ZT]], offset=m * ZR))
            else:
                z2 = ZFA
                nisa.activation(dst=z2, op=nl.square, data=Z[:, 0, :])
                nisa.nc_matmul(dst=psA0, stationary=ones, moving=z2[:, nl.ds(0, CA)], accumulate=False)
                if CB > 0:
                    nisa.nc_matmul(dst=psB0, stationary=ones, moving=z2[:, nl.ds(CA, CB)], accumulate=False)
                for zt in nl.static_range(1, ZT):
                    z3 = ZFA if zt % 2 == 0 else ZFB
                    nisa.activation(dst=z3, op=nl.square, data=Z[:, zt, :])
                    nisa.nc_matmul(dst=psA0, stationary=ones, moving=z3[:, nl.ds(0, CA)], accumulate=True)
                    if CB > 0:
                        nisa.nc_matmul(dst=psB0, stationary=ones, moving=z3[:, nl.ds(CA, CB)], accumulate=True)
                nisa.tensor_scalar(dst=vm[:, nl.ds(0, CA)], data=psA0, op0=nl.multiply, operand0=1.0 / RD)
                if CB > 0:
                    nisa.tensor_scalar(dst=vm[:, nl.ds(CA, CB)], data=psB0, op0=nl.multiply, operand0=1.0 / RD)
                nisa.dma_copy(dst=sec, src=second.ap(pattern=[[0, P], [1, ZC]], offset=m * R))
            nisa.tensor_reduce(dst=small[:, 3:4], op=nl.add, data=vm, axis=1, keepdims=True)
            if ZROW:
                nisa.nc_matmul(dst=psS[:, 0:1], stationary=ones, moving=small[:, 3:4], accumulate=False)
                nisa.tensor_copy(dst=small[:, 3:4], src=psS[:, 0:1])
            nisa.tensor_scalar(dst=small[:, 3:4], data=small[:, 3:4], op0=nl.multiply, operand0=RD)
            nisa.activation(dst=small[:, 3:4], op=nl.sqrt, data=small[:, 3:4])
            nisa.tensor_tensor(dst=sd, data1=vm, data2=sec, op=nl.subtract)
            nisa.scalar_tensor_tensor(dst=sn, data=sd, op0=nl.multiply, operand0=1.0 - 0.9, op1=nl.add, operand1=sec)
            if ZROW:
                nisa.dma_copy(dst=sec_new.ap(pattern=[[1, P], [P, ZT]], offset=m * ZR), src=sn)
            else:
                nisa.dma_copy(dst=sec_new.ap(pattern=[[1, 1], [1, ZC]], offset=m * R), src=sn[0:1, :])
            nisa.tensor_scalar(dst=st, data=sn, op0=nl.maximum, operand0=1e-10)
            nisa.activation(dst=st, op=nl.rsqrt, data=st)
            nisa.tensor_scalar(dst=sc, data=vm, op0=nl.multiply, operand0=RD)
            nisa.tensor_tensor(dst=sd, data1=st, data2=st, op=nl.multiply)
            nisa.tensor_tensor(dst=sc, data1=sc, data2=sd, op=nl.multiply)
            nisa.tensor_reduce(dst=small[:, 4:5], op=nl.add, data=sc, axis=1, keepdims=True)
            if ZROW:
                nisa.nc_matmul(dst=psS[:, 0:1], stationary=ones, moving=small[:, 4:5], accumulate=False)
                nisa.tensor_copy(dst=small[:, 4:5], src=psS[:, 0:1])
            nisa.activation(dst=small[:, 4:5], op=nl.sqrt, data=small[:, 4:5])
            nisa.tensor_scalar(dst=small[:, 4:5], data=small[:, 4:5], op0=nl.maximum, operand0=1e-10)
            nisa.reciprocal(dst=small[:, 5:6], data=small[:, 4:5])
            nisa.tensor_tensor(dst=small[:, 5:6], data1=small[:, 3:4], data2=small[:, 5:6], op=nl.multiply)
            nisa.tensor_scalar(dst=facf, data=st, op0=nl.multiply, operand0=small[:, 5:6])
            nisa.tensor_copy(dst=fac, src=facf)
            nisa.tensor_copy(dst=facf, src=fac)
            for zt in nl.static_range(ZT):
                if ZROW:
                    nisa.activation(dst=Z[:, zt, :], op=nl.copy, data=Z[:, zt, :], scale=facf[:, nl.ds(zt, 1)])
                else:
                    nisa.tensor_tensor(dst=Z[:, zt, :], data1=Z[:, zt, :], data2=fac, op=nl.multiply)

            if WIDE:
                for rt in nl.static_range(XT):
                    for j in nl.static_range(NCH):
                        xo = HA0 if (rt * NCH + j) % 2 == 0 else HB0
                        for q in nl.static_range(QCH):
                            tp = tp0 if q % 2 == 0 else tp1
                            nisa.nc_transpose(dst=tp, data=Z[:, j * QCH + q, nl.ds(rt * P, P)])
                            nisa.tensor_copy(dst=xo[:, nl.ds(q * P, P)], src=tp, engine=(nisa.engine.vector if q % 2 == 0 else nisa.engine.scalar))
                        nisa.dma_copy(dst=ns_out[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)], src=xo)
            else:
                for rt in nl.static_range(XT):
                    nisa.dma_copy(dst=ns_out[m, nl.ds(rt * P, P), :], src=Z[:, rt, :])

            for rt in nl.static_range(XT):
                for j in nl.static_range(NCH):
                    ub = HA0 if (rt * NCH + j) % 2 == 0 else HB0
                    nisa.dma_copy(dst=ub, src=ns_out[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    u2 = FA0 if (rt * NCH + j) % 2 == 0 else FB0
                    nisa.activation_reduce(dst=u2, op=nl.square, data=ub, reduce_op=nl.add, reduce_res=pu[:, rt, nl.ds(j, 1)])
                    wt = FA1 if (rt * NCH + j) % 2 == 0 else FB1
                    nisa.dma_copy(dst=wt, src=w[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    nisa.activation_reduce(dst=u2, op=nl.square, data=wt, reduce_op=nl.add, reduce_res=pw[:, rt, nl.ds(j, 1)])
            nisa.tensor_reduce(dst=ru2, op=nl.add, data=pu, axis=2, keepdims=False)
            nisa.tensor_reduce(dst=rw2, op=nl.add, data=pw, axis=2, keepdims=False)
            nisa.tensor_reduce(dst=small[:, 6:7], op=nl.add, data=ru2, axis=1, keepdims=True)
            nisa.tensor_reduce(dst=small[:, 7:8], op=nl.add, data=rw2, axis=1, keepdims=True)
            nisa.nc_matmul(dst=psS[:, 0:2], stationary=ones, moving=small[:, 6:8], accumulate=False)
            nisa.activation(dst=small[:, 6:8], op=nl.sqrt, data=psS[:, 0:2])
            nisa.tensor_scalar(dst=small[:, 6:8], data=small[:, 6:8], op0=nl.maximum, operand0=1e-10)
            nisa.reciprocal(dst=small[:, 8:9], data=small[:, 7:8])
            nisa.tensor_tensor(dst=small[:, 8:9], data1=small[:, 6:7], data2=small[:, 8:9], op=nl.multiply)
            nisa.activation(dst=rw2, op=nl.sqrt, data=rw2)
            nisa.activation(dst=ru2, op=nl.sqrt, data=ru2)
            nisa.tensor_scalar(dst=ru2, data=ru2, op0=nl.maximum, operand0=1e-10)
            nisa.reciprocal(dst=ru2, data=ru2)
            nisa.tensor_scalar(dst=rs, data=rw2, op0=nl.multiply, operand0=small[:, 8:9])
            nisa.tensor_tensor(dst=rs, data1=rs, data2=ru2, op=nl.multiply)
            nisa.tensor_scalar(dst=rs, data=rs, op0=nl.maximum, operand0=1.0)

            for rt in nl.static_range(XT):
                for j in nl.static_range(NCH):
                    ub = HA0 if (rt * NCH + j) % 2 == 0 else HB0
                    nisa.dma_copy(dst=ub, src=ns_out[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    bal = FA0 if (rt * NCH + j) % 2 == 0 else FB0
                    nisa.activation_reduce(dst=bal, op=nl.square, data=ub, scale=rs[:, nl.ds(rt, 1)], reduce_op=nl.add,
                                           reduce_res=pbl[:, rt, nl.ds(j, 1)])
            nisa.tensor_reduce(dst=small[:, 9:10], op=nl.add, data=pbl, axis=(1, 2), keepdims=False)
            nisa.nc_matmul(dst=psS[:, 0:1], stationary=ones, moving=small[:, 9:10], accumulate=False)
            nisa.activation(dst=small[:, 9:10], op=nl.sqrt, data=psS[:, 0:1])
            nisa.tensor_scalar(dst=small[:, 9:10], data=small[:, 9:10], op0=nl.maximum, operand0=1e-10)
            nisa.reciprocal(dst=small[:, 10:11], data=small[:, 9:10])
            nisa.tensor_tensor(dst=small[:, 10:11], data1=small[:, 6:7], data2=small[:, 10:11], op=nl.multiply)
            nisa.tensor_scalar(dst=rs, data=rs, op0=nl.multiply, operand0=small[:, 10:11])

            for rt in nl.static_range(XT):
                for j in nl.static_range(NCH):
                    ub = HA0 if (rt * NCH + j) % 2 == 0 else HB0
                    nisa.dma_copy(dst=ub, src=ns_out[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    bal = FA0 if (rt * NCH + j) % 2 == 0 else FB0
                    gf = HA1 if (rt * NCH + j) % 2 == 0 else HB1
                    nisa.activation(dst=gf, op=nl.copy, data=ub, scale=rs[:, nl.ds(rt, 1)])
                    wt = FA1 if (rt * NCH + j) % 2 == 0 else FB1
                    nisa.dma_copy(dst=wt, src=w[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)])
                    nisa.tensor_tensor(dst=bal, data1=gf, data2=wt, op=nl.multiply)
                    mk = FA2 if (rt * NCH + j) % 2 == 0 else FB2
                    nisa.tensor_scalar(dst=mk, data=bal, op0=nl.greater_equal, operand0=0.0, engine=nisa.engine.gpsimd)
                    su = HA2 if (rt * NCH + j) % 2 == 0 else HB2
                    nisa.activation(dst=su, op=nl.copy, data=gf, scale=co[:, 2:3])
                    nisa.scalar_tensor_tensor(dst=bal, data=wt, op0=nl.multiply, operand0=co[:, 3:4], op1=nl.multiply,
                                              operand1=mk)
                    nisa.tensor_tensor(dst=mk, data1=su, data2=bal, op=nl.add)
                    nisa.tensor_tensor(dst=bal, data1=wt, data2=mk, op=nl.subtract)
                    nisa.dma_copy(dst=w_new[m, nl.ds(rt * P, P), nl.ds(j * CH, CH)], src=bal)
        return w_new, mb_new, sec_new, ns_out

    _BFMUON_HAS_NKI = True
except Exception:
    _BFMUON_HAS_NKI = False


def _k135_muon_math(g, w, momentum_buffer, second, one_minus_momentum, momentum,
                    matrix_lr, matrix_lr_wd, beta2: float, ns_steps: int):
    """_muon_math with --nki-muon: the NKI program for the production group shapes, else the compiled math."""
    R, C = w.shape[-2:]
    ok = (NKI_MUON and "muon" in _K135_CALL and g.device.type == "neuron" and g.dim() == 3
          and all(z.dtype == torch.float32 for z in (g, w, momentum_buffer, second))
          and beta2 == 0.9 and ns_steps == 4 and R % 128 == 0 and C % 128 == 0 and min(R, C) <= 768
          and max(R, C) <= 7680 and COMPUTE_DTYPE == torch.bfloat16 and ROW_FLOOR_RHO == 1.0
          and row_update_floor_lr_preserve is _k7_row_floor_mm
          and tuple(second.shape) == ((g.shape[0], R, 1) if R >= C else (g.shape[0], 1, C)))
    if not ok:
        return _K135_CALL["orig"](g, w, momentum_buffer, second, one_minus_momentum, momentum,
                                  matrix_lr, matrix_lr_wd, beta2, ns_steps)
    coef = torch.stack((one_minus_momentum, momentum, matrix_lr, matrix_lr_wd)).reshape(1, 4).float()
    w_new, mb_new, sec_new, _ = _K135_CALL["muon"][_K135_CALL["grid"]](g, w, momentum_buffer, second, coef)
    w.copy_(w_new)
    momentum_buffer.copy_(mb_new)
    second.copy_(sec_new)


def k135_install(on: bool) -> None:
    global NKI_MUON, _muon_math
    NKI_MUON = bool(on)
    if not NKI_MUON:
        return
    if "orig" not in _K135_CALL:
        _K135_CALL["orig"] = _muon_math
        _muon_math = _k135_muon_math
    if _BFMUON_HAS_NKI and "grid" in _K46_CALL and "muon" not in _K135_CALL:
        from torch_neuronx.nki_hop import wrap_nki
        _K135_CALL.update(grid=_K46_CALL["grid"], muon=wrap_nki(_bf_muon))
# END K135 NKI MUON


def sync_gradients(model: nn.Module, optimizer=None) -> None:
    if isinstance(optimizer, DistributedMuonAdamW):
        optimizer.synchronize_gradients()
        return
    if not (dist.is_available() and dist.is_initialized()):
        return
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)



def save_checkpoint(path: Path, model: GPT, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": asdict(model.config),
        "meta": meta,
    }
    torch.save(payload, path)


def torch_load_weights(path: str | Path, map_location):
    return torch.load(path, map_location=map_location, weights_only=True)


def load_for_eval(checkpoint_path: str, device: torch.device) -> nn.Module:
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)
    payload = torch_load_weights(checkpoint_path, map_location="cpu")
    config = GPTConfig(**payload["model_config"])
    model = GPT(config)
    model.init_weights()
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model



def lr_multiplier(step: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / max(1, WARMUP_STEPS)
    return 1.0


def cooldown_multiplier(step: int, progress: float, cooldown_fraction: float,
                        min_lr_ratio: float) -> float:
    """Warmup-stable-cosine-decay; only changes optimizer LR, never the budget."""
    if not 0.0 < cooldown_fraction <= 1.0 or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("cooldown_fraction must be in (0,1], min_lr_ratio in [0,1]")
    progress = min(1.0, max(0.0, progress))
    decay_progress = max(0.0, (progress - (1.0 - cooldown_fraction)) / cooldown_fraction)
    if COOLDOWN_SHAPE == "cos":
        decay = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * decay_progress))
    elif COOLDOWN_SHAPE == "linear":
        decay = min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - decay_progress)
    else:
        decay = min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(decay_progress))
    return lr_multiplier(step) * decay


def cooldown_progress(step: int, num_steps: int, charged_elapsed: float,
                      max_seconds: float, predicted_step_seconds: float) -> float:
    """Read-only schedule horizon: finish for either the step or time stop.

    The look-ahead mirrors the baseline's checkpoint/next-step reserve; the
    startup reset and the runner's observation clock remain unchanged.
    """
    by_step = step / max(1, num_steps - 1)
    by_time = (max(0.0, charged_elapsed) + max(0.0, predicted_step_seconds)) / max(
        1.0, max_seconds - CHECKPOINT_RESERVE_SECONDS)
    return min(1.0, max(0.0, by_step, by_time))


def synchronize_progress(progress: float, device: torch.device) -> float:
    """All ranks use identical LR despite different host clocks.

    One scalar MAX reduction per WSD step, outside the compiled model. Do not
    use rank-local wall-clock LR values with sharded optimizer ownership.
    """
    fixed = torch.tensor(round(min(1.0, max(0.0, progress)) * 1000000),
                         dtype=torch.int32, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(fixed, op=dist.ReduceOp.MAX)
    return int(fixed.item()) / 1000000.0



def make_tailcarry4_dataloader(
    tokenizer: Tokenizer,
    batch_size: int,
    seq_len: int,
    split: str,
    device: torch.device | str,
    tokenizer_threads: int = 4,
    tokenizer_batch_size: int = 128,
    shard_ids=None,
):
    """Lossless B1x4096 source packing with one-token tail continuation.

    This is the FUN5 data mechanism transplanted without its model lineage. A
    document suffix that would otherwise be discarded is carried to the start
    of the next source row with one-token overlap. The overlap is input-only on
    the next row, so every next-token transition is supervised exactly once.
    BOS targets are preserved; the ordinary next-token loss is unchanged.
    """
    if split != "train":
        yield from make_dataloader(
            tokenizer, batch_size, seq_len, split, device,
            tokenizer_threads=tokenizer_threads, tokenizer_batch_size=tokenizer_batch_size,
            shard_ids=shard_ids,
        )
        return
    if batch_size <= 0 or seq_len != SEQ_LEN:
        raise ValueError("tailcarry training requires a positive batch and T1024")

    if batch_size != 4:
        source = make_tailcarry4_dataloader(
            tokenizer, 4, seq_len, split, "cpu", tokenizer_threads,
            tokenizer_batch_size, shard_ids,
        )
        dev = torch.device(device)
        pin_memory = dev.type == "cuda"
        cpu_inputs = torch.empty((batch_size, seq_len), dtype=torch.int32,
                                 pin_memory=pin_memory)
        cpu_targets = torch.empty((batch_size, seq_len), dtype=torch.long,
                                  pin_memory=pin_memory)
        inputs = torch.empty((batch_size, seq_len), dtype=torch.int32, device=dev)
        targets = torch.empty((batch_size, seq_len), dtype=torch.long, device=dev)
        pending: list[tuple[torch.Tensor, torch.Tensor]] = []
        state = {"epoch": 0, "tail_splits": 0, "tail_tokens_saved": 0}
        while True:
            while len(pending) < batch_size:
                x, y, state = next(source)
                pending.extend((x[i].clone(), y[i].clone()) for i in range(4))
            rows, pending = pending[:batch_size], pending[batch_size:]
            torch.stack([row[0] for row in rows], out=cpu_inputs)
            torch.stack([row[1] for row in rows], out=cpu_targets)
            if MASK_BOS:
                cpu_targets.masked_fill_(cpu_targets == tokenizer.get_bos_token_id(), -1)
            if FIXED_CE:
                validate_cpu_targets(cpu_targets, TOKENIZER_VOCAB_SIZE)
            inputs.copy_(cpu_inputs, non_blocking=pin_memory)
            targets.copy_(cpu_targets, non_blocking=pin_memory)
            yield inputs, targets, state

    _ddp, rank, _local_rank, world_size = get_dist_info()
    source_seq_len = seq_len * 4
    row_capacity = source_seq_len + 1
    if DATA_ORDER == "freshlast":
        batches = _freshlast_document_batches(
            split, rank, world_size, tokenizer_batch_size, shard_ids=shard_ids, frac=FRESHLAST_FRAC
        )
    else:
        batches = _protected_prepare._document_batches(
            split, rank, world_size, tokenizer_batch_size, shard_ids=shard_ids
        )
    bos = tokenizer.get_bos_token_id()
    doc_buffer: list[list[int]] = []
    buffer_min = 512
    epoch = 0
    carry: list[int] | None = None
    tail_splits = 0
    tail_tokens_saved = 0

    dev = torch.device(device)
    pin_memory = dev.type == "cuda"
    row_buffer = torch.empty((1, row_capacity), dtype=torch.long)
    cpu_inputs = torch.empty((1, source_seq_len), dtype=torch.int32, pin_memory=pin_memory)
    cpu_targets = torch.empty((1, source_seq_len), dtype=torch.long, pin_memory=pin_memory)
    inputs = torch.empty((1, source_seq_len), dtype=torch.int32, device=dev)
    targets = torch.empty((1, source_seq_len), dtype=torch.long, device=dev)

    def refill() -> None:
        nonlocal epoch
        docs, epoch = next(batches)
        token_lists = tokenizer.encode(docs, prepend=bos, num_threads=tokenizer_threads)
        doc_buffer.extend(token_lists)

    while True:
        pos = 0
        if carry is not None:
            n = min(len(carry), row_capacity)
            row_buffer[0, :n] = torch.tensor(carry[:n], dtype=torch.long)
            pos = n
            if n < len(carry):
                carry = carry[n - 1:]
            else:
                carry = None

        while pos < row_capacity:
            while len(doc_buffer) < buffer_min:
                refill()
            remaining = row_capacity - pos
            best_idx = -1
            best_len = 0
            for i, doc in enumerate(doc_buffer):
                n = len(doc)
                if n <= remaining and n > best_len:
                    best_idx, best_len = i, n
            if best_idx >= 0:
                doc = doc_buffer.pop(best_idx)
                n = len(doc)
                row_buffer[0, pos:pos + n] = torch.tensor(doc, dtype=torch.long)
                pos += n
                continue

            shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
            doc = doc_buffer.pop(shortest_idx)
            row_buffer[0, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
            carry = doc[remaining - 1:]
            tail_splits += 1
            tail_tokens_saved += len(doc) - remaining
            pos += remaining

        cpu_inputs.copy_(row_buffer[:, :-1].to(dtype=torch.int32))
        cpu_targets.copy_(row_buffer[:, 1:])
        if MASK_BOS:
            cpu_targets.masked_fill_(cpu_targets == bos, -1)
        if FIXED_CE:
            validate_cpu_targets(cpu_targets, TOKENIZER_VOCAB_SIZE)
        inputs.copy_(cpu_inputs, non_blocking=pin_memory)
        targets.copy_(cpu_targets, non_blocking=pin_memory)
        yield (
            inputs.reshape(batch_size, seq_len),
            targets.reshape(batch_size, seq_len),
            {
                "epoch": epoch,
                "tail_splits": tail_splits,
                "tail_tokens_saved": tail_tokens_saved,
            },
        )


def make_superrow_dataloader(tokenizer: Tokenizer, batch_size: int, sequence_len: int,
                             device: torch.device, multiple: int = 8):
    """Organizer-approved long-row repacking with a fixed model [B,1024] graph.

    The protected loader packs one long training row. We reshape that row into
    ordinary model rows without changing token IDs/targets. With default B8 the
    source row is exactly 8*1024. BOS targets have zero bytes in evaluate_bpb(),
    so training masks them to -1 while keeping BOS inputs/context intact.
    """
    if batch_size <= 0 or multiple <= 0 or multiple % batch_size:
        raise ValueError("superrow multiple must be a positive multiple of device batch size")
    bos = tokenizer.get_bos_token_id()
    source = make_dataloader(tokenizer, 1, multiple * sequence_len, "train", device)
    while True:
        sx, sy, state = next(source)
        xrows = sx.reshape(multiple, sequence_len)
        yrows = sy.reshape(multiple, sequence_len)
        for start in range(0, multiple, batch_size):
            x = xrows[start:start + batch_size]
            y = yrows[start:start + batch_size].masked_fill(
                yrows[start:start + batch_size] == bos, -1)
            yield x, y, {"epoch": state.get("epoch", 0), "superrow_multiple": multiple}


def normalize_supervised_gradients(model: nn.Module, local_valid: torch.Tensor,
                                   global_slots: int) -> torch.Tensor:
    """Exact global mean over the non-BOS training targets, without mean-of-means."""
    count = local_valid.to(dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    factor = global_slots / count.to(torch.float32).clamp_min(1.0)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if grads:
        torch._foreach_mul_(grads, factor)
    return count

def muon_momentum(step: int, schedule_progress: float = 0.0) -> float:
    """Warm 0.85->0.95, then shorten memory again in the terminal fitting tail."""
    frac = min(step / max(1, MOMENTUM_WARMUP_STEPS), 1.0)
    momentum = (1 - frac) * 0.85 + frac * MUON_MOMENTUM_PEAK
    if MUON_MOMENTUM_COOLDOWN_FRACTION <= 0:
        return momentum
    start = 1.0 - MUON_MOMENTUM_COOLDOWN_FRACTION
    if schedule_progress <= start:
        return momentum
    tail = min(1.0, max(0.0, (schedule_progress - start) / MUON_MOMENTUM_COOLDOWN_FRACTION))
    return (1 - tail) * momentum + tail * MUON_FINAL_MOMENTUM



def _prefetch_worker(q, batch_size: int, seq_len: int, threads: int, parent_pid: int) -> None:
    import queue as _queue
    try:
        try:
            os.nice(10)
        except OSError:
            pass
        torch.set_num_threads(1)
        tokenizer = ensure_tokenizer(build_if_missing=False)
        source = make_tailcarry4_dataloader(tokenizer, batch_size, seq_len, "train", "cpu",
                                            tokenizer_threads=threads)
        for x, y, state in source:
            item = (x.numpy().copy(), y.numpy().copy(), dict(state))
            while True:
                try:
                    q.put(item, timeout=5)
                    break
                except _queue.Full:
                    if os.getppid() != parent_pid:
                        return
    except BaseException as exc:
        q.put(("prefetch-error", repr(exc)))


class PrefetchedBatches:
    """Iterator over the child's batches, copied into rotating device buffers."""

    def __init__(self, batch_size: int, seq_len: int, threads: int, depth: int = 32, buffers: int = 3):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue(maxsize=depth)
        saved = os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        try:
            self.proc = ctx.Process(target=_prefetch_worker, daemon=True,
                                    args=(self.q, batch_size, seq_len, threads, os.getpid()))
            self.proc.start()
        finally:
            if saved is None:
                os.environ.pop("TORCH_DEVICE_BACKEND_AUTOLOAD", None)
            else:
                os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = saved
        self.shape, self.nbuf, self.device, self.bufs, self.count = (batch_size, seq_len), buffers, None, [], 0

    def attach(self, device):
        self.device = torch.device(device)
        self.bufs = [(torch.empty(self.shape, dtype=torch.int32, device=self.device),
                      torch.empty(self.shape, dtype=torch.long, device=self.device))
                     for _ in range(self.nbuf)]
        return self

    def __iter__(self):
        return self

    def __next__(self):
        item = self.q.get(timeout=900)
        if len(item) == 2 and item[0] == "prefetch-error":
            raise RuntimeError(f"data prefetch worker failed: {item[1]}")
        x, y, state = item
        bx, by = self.bufs[self.count % self.nbuf]
        self.count += 1
        if FIXED_CE:
            validate_cpu_targets(torch.from_numpy(y), TOKENIZER_VOCAB_SIZE)
        bx.copy_(torch.from_numpy(x))
        by.copy_(torch.from_numpy(y))
        return bx, by, state


def grad_check_fixed_ce(args, model, orig_model, x, y, device):
    global FIXED_CE, COMPUTE_DTYPE
    import hashlib
    torch.set_num_threads(2)
    rel = lambda a,b: float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-30))
    payload = torch_load_weights(args.grad_check_checkpoint, map_location='cpu')
    orig_model.load_state_dict(payload['model_state'], strict=True)
    del payload
    print0('CECHECK checkpoint '+args.grad_check_checkpoint)
    direct=[]
    for mode in ('normal','ignored','extreme'):
        gen=torch.Generator().manual_seed(174)
        logits=torch.randn(17,orig_model.config.vocab_size,generator=gen)*(30 if mode=='extreme' else 1)
        targets=torch.randint(orig_model.config.vocab_size,(17,),generator=gen)
        if mode=='ignored': targets[::2]=-1
        validate_cpu_targets(targets,orig_model.config.vocab_size)
        outputs=[]
        for on in (False,True):
            z=logits.to(device).detach().requires_grad_(True);t=targets.to(device)
            fn=(lambda zz,tt: FixedCE.apply(zz,tt,1,-1)) if on else (lambda zz,tt:F.cross_entropy(zz,tt,ignore_index=-1))
            loss=torch.compile(fn,backend='neuron',dynamic=False)(z,t)
            grad=torch.autograd.grad(loss*0.37,z)[0];synchronize(device)
            outputs.append((loss.detach().cpu(),grad.detach().cpu()))
        z=logits.clone().requires_grad_(True);truth=F.cross_entropy(z,targets,ignore_index=-1);g=torch.autograd.grad(truth*0.37,z)[0]
        ea,eb=rel(outputs[1][1],g),rel(outputs[0][1],g)
        record=dict(mode=mode,on_truth=ea,off_truth=eb,on_off=rel(outputs[1][1],outputs[0][1]),loss_gap=abs(float(outputs[1][0]-outputs[0][0])))
        record['passed']=bool(torch.isfinite(outputs[1][1]).all()) and ea<=1.25*eb+0.005 and record['on_off']<=0.025 and record['loss_gap']<=0.001
        direct.append(record);print0('CECHECK DIRECT '+json.dumps(record))
    res={}
    for flag in (False,True):
        FIXED_CE=flag
        orig_model.zero_grad(set_to_none=True)
        loss=model(x,y);(loss*0.5).backward();synchronize(device)
        res[flag]=(float(loss.detach().cpu()),{n:p.grad.detach().float().cpu()*2 for n,p in orig_model.named_parameters() if p.grad is not None})
        print0('CECHECK model flag='+str(flag)+' loss='+str(res[flag][0]))
    FIXED_CE=False
    if int(os.environ.get('RANK','0'))!=0:return
    os.nice(10)
    saved=COMPUTE_DTYPE;COMPUTE_DTYPE=torch.float32
    cpu=GPT(orig_model.config);cpu.load_state_dict({k:t.detach().float().cpu() for k,t in orig_model.state_dict().items()});cpu.float()
    tl=cpu(x.cpu(),y.cpu());tl.backward();COMPUTE_DTYPE=saved
    tg={n:p.grad.detach().float() for n,p in cpu.named_parameters() if p.grad is not None}
    assert res[True][1].keys()==res[False][1].keys()==tg.keys()
    metrics={};failures=[]
    for n,g in tg.items():
        a,b=res[True][1][n],res[False][1][n];ea,eb=rel(a,g),rel(b,g)
        passed=bool(torch.isfinite(a).all()) and ea<=1.25*eb+0.005
        metrics[n]=dict(kernel_fp32=ea,parent_fp32=eb,kernel_parent=rel(a,b),truth_norm=float(g.norm()),passed=passed)
        if g.numel()<=8:metrics[n].update(kernel=a.tolist(),parent=b.tolist(),truth=g.tolist())
        if not passed:failures.append(n)
        print0('CECHECK PARAM '+n+' '+json.dumps(metrics[n]))
    gap=abs(res[True][0]-res[False][0])
    result=dict(direct=direct,parameters=metrics,failures=failures,loss_kernel=res[True][0],loss_parent=res[False][0],loss_fp32=float(tl),loss_gap=gap)
    print('CEGRAD ' + json.dumps(result), flush=True)
    assert not failures and gap<=0.001 and all(v['passed'] for v in direct),result['failures']
    print0('CECHECK PARITY_PASS')


def main() -> None:
    parser = argparse.ArgumentParser(description="P4CS-S1: W1-ALPHA6B with optimizer constants as flags")
    parser.add_argument("--device-type", type=str, default="")
    parser.add_argument("--num-steps", type=int, default=int(os.environ.get("NEURON_COMPETITION_R1_NUM_STEPS", NUM_STEPS)))
    parser.add_argument("--max-train-seconds", type=int, default=int(os.environ.get("NEURON_COMPETITION_R1_MAX_TRAIN_SECONDS", MAX_TRAIN_SECONDS)))
    parser.add_argument("--out-dir", type=str, default=os.environ.get("NEURON_COMPETITION_R1_OUT_DIR", "out"))
    parser.add_argument("--eval-public", action=argparse.BooleanOptionalAction, default=os.environ.get("NEURON_COMPETITION_R1_EVAL_PUBLIC", "1") != "0")
    parser.add_argument("--eval-tokens", type=int, default=int(os.environ.get("NEURON_COMPETITION_R1_EVAL_TOKENS", str(4 * 524288))))
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                        help="enable torch.compile on the full model")
    parser.add_argument("--compile-only", action="store_true",
                        help="run one synthetic optimizer step to warm the compile cache, then exit")
    parser.add_argument("--nki-relu2", action="store_true", default=os.environ.get("NEURON_COMPETITION_R1_NKI_RELU2", "0") != "0",
                        help="use the example fused NKI relu(x)**2 kernel in the MLP (Neuron only; illustration)")
    parser.add_argument("--distributed-optimizer", choices=("replicated", "bucketed", "sharded", "hybrid"),
                        default="hybrid", help="hybrid: matrix-shard Muon and element-shard large Adam groups")
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--width", type=int, default=768, help="0 retains baseline depth-based width")
    parser.add_argument("--head-dim", type=int, default=HEAD_DIM)
    parser.add_argument("--local-kv-heads", type=int, default=3,
                        help="K/V heads in local layers only; global layers retain all heads")
    parser.add_argument("--mlp-ratio", type=int, default=2)
    parser.add_argument("--ffn-type", choices=("relu2", "swiglu"), default="swiglu")
    parser.add_argument("--swiglu-lr-match", action=argparse.BooleanOptionalAction, default=True,
                        help="compensate only fused gate/up Muon aspect-ratio scaling")
    parser.add_argument("--value-embedding", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--attention-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclusive-attention", action=argparse.BooleanOptionalAction, default=True,
                        help="project each attention output off its token's own value direction")
    parser.add_argument("--bf16-residual", action=argparse.BooleanOptionalAction, default=True,
                        help="keep residual activations in compute dtype; FP32 master weights are unchanged")
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--total-batch-size", type=int, default=TOTAL_BATCH_SIZE, help="global tokens per optimizer update")
    parser.add_argument("--lr-schedule", choices=("constant", "wsd"), default="wsd")
    parser.add_argument("--cooldown-fraction", type=float, default=0.4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--ngram-buckets", type=int, default=32768,
                        help="rows in each of four learned n-gram tables; 0 disables memory")
    parser.add_argument("--ngram-dim", type=int, default=128)
    parser.add_argument("--ngram-lr", type=float, default=0.10)
    parser.add_argument("--local-window", type=int, default=256,
                        help="exact sliding window on alternate layers; 0 keeps all layers full")
    parser.add_argument("--local-block", type=int, default=128)
    parser.add_argument("--norm-eps", type=float, default=1e-6,
                        help="explicit FP32 RMS reduction epsilon")
    parser.add_argument("--byte-head-rank", type=int, default=0,
                        help="rank of tokenizer-byte compositional logit residual; 0 disables")
    parser.add_argument("--data-policy", choices=("tailcarry4", "superrow", "legacy"), default="tailcarry4")
    parser.add_argument("--mask-bos-targets", action="store_true", default=False,
                        help="P4CS-S28: ignore BOS targets (zero bytes in evaluate_bpb); tailcarry4 only")
    parser.add_argument("--superrow-multiple", type=int, default=8)
    parser.add_argument("--matrix-lr", type=float, default=MATRIX_LR)
    parser.add_argument("--embedding-lr", type=float, default=EMBEDDING_LR)
    parser.add_argument("--unembedding-lr", type=float, default=UNEMBEDDING_LR)
    parser.add_argument("--scalar-lr", type=float, default=SCALAR_LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--momentum-warmup-steps", type=int, default=MOMENTUM_WARMUP_STEPS)
    parser.add_argument("--compile-optimizer", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--graph-split", type=int, default=0)
    parser.add_argument("--embed-grad", choices=("dense", "scatter"), default="dense")
    parser.add_argument("--lerp-lite", action="store_true", default=False)
    parser.add_argument("--relu2-lite", action="store_true", default=False)
    parser.add_argument("--softcap-mul", action="store_true", default=False)
    parser.add_argument("--mlp-save-r", action="store_true", default=False)
    parser.add_argument("--norm-save-bf16", action="store_true", default=False)
    parser.add_argument("--h2d-async", action="store_true", default=False)
    parser.add_argument("--progress-fold", action="store_true", default=False)
    parser.add_argument("--embed-dma", action="store_true", default=False)
    parser.add_argument("--embed-dma-split", action="store_true", default=False)
    parser.add_argument("--diag-embed-dma", action="store_true", default=False)
    parser.add_argument("--head-ce-nki", action="store_true", default=False)
    parser.add_argument("--diag-head-ce", action="store_true", default=False)
    parser.add_argument("--flat-optim", action="store_true", default=False)
    parser.add_argument("--nki-block-bwd2", action="store_true", default=False)
    parser.add_argument("--diag-bbw2", action="store_true", default=False)
    parser.add_argument("--nki-block-bwd3", action="store_true", default=False)
    parser.add_argument("--nki-bbw-sums", type=str, default="graph", choices=["graph", "nki"])
    parser.add_argument("--nki-bbw-train-mix0", action="store_true", default=False)
    parser.add_argument("--nki-bbw-dedup", action="store_true", default=False)
    parser.add_argument("--nki-bbw-fp8b", action="store_true", default=False)
    parser.add_argument("--diag-b1f8", action="store_true", default=False)
    parser.add_argument("--flat-chunks", type=int, default=0)
    parser.add_argument("--coef-early", action="store_true", default=False)
    parser.add_argument("--head-fused-nki", action="store_true", default=False)
    parser.add_argument("--diag-head-fused", action="store_true", default=False)
    parser.add_argument("--nki-attn-fwd", action="store_true", default=False)
    parser.add_argument("--diag-attn-fwd", action="store_true", default=False)
    parser.add_argument("--nki-attn-fix", action="store_true", default=False)
    parser.add_argument("--nki-bbw-b3b7", action="store_true", default=False)
    parser.add_argument("--diag-bbw-b3b7", action="store_true", default=False)
    parser.add_argument("--nki-bbw-f8e", action="store_true", default=False)
    parser.add_argument("--diag-bbw-f8e", action="store_true", default=False)
    parser.add_argument("--nki-bbw-f8x", action="store_true", default=False)
    parser.add_argument("--diag-bbw-f8x", action="store_true", default=False)
    parser.add_argument("--nki-dma-coalesce", action="store_true", default=False)
    parser.add_argument("--diag-dma-coalesce", action="store_true", default=False)
    parser.add_argument("--flat-pack-rep", action="store_true", default=False)
    parser.add_argument("--diag-coal-each", action="store_true", default=False)
    parser.add_argument("--nki-dma-coal-attn", type=str, default="c", choices=["c", "w", "o", "v4"])
    parser.add_argument("--nki-dma-coal-b3a", type=str, default="c", choices=["c", "v3"])
    parser.add_argument("--nki-dma-coal-b2", type=str, default="c", choices=["c", "d", "e", "v3"])
    parser.add_argument("--nki-mlp-fwd", type=str, default="", choices=["", "bf16", "f8"])
    parser.add_argument("--diag-mlp-fwd", action="store_true", default=False)
    parser.add_argument("--diag-coal-race", type=int, default=0)
    parser.add_argument("--embed-dma6", action="store_true", default=False)
    parser.add_argument("--diag-embed-dma6", action="store_true", default=False)
    parser.add_argument("--flat-ag16", action="store_true", default=False)
    parser.add_argument("--flat-pack-nki", action="store_true", default=False)
    parser.add_argument("--diag-cast16", action="store_true", default=False)
    parser.add_argument("--flat-ag-views", choices=("off", "fp32", "bf16"), default="off")
    parser.add_argument("--diag-optim", type=int, default=0)
    parser.add_argument("--grad-hub", action="store_true", default=False)
    parser.add_argument("--diag-cc", action="store_true", default=False)
    parser.add_argument("--flat-ag-views-split", choices=("run", "group"), default="run")
    parser.add_argument("--nki-bbw-save-raw", action="store_true", default=False)
    parser.add_argument("--nki-muon", action="store_true", default=False)
    parser.add_argument("--nki-bbw-b3b9", action="store_true", default=False)
    parser.add_argument("--nki-bbw-b2s", action="store_true", default=False)
    parser.add_argument("--nki-attn-v", action="store_true", default=False)
    parser.add_argument("--nki-glue", action="store_true", default=False)
    parser.add_argument("--diag-glue", action="store_true", default=False)
    parser.add_argument("--nki-glue-attn", action="store_true", default=False)
    parser.add_argument("--nki-glue-dma", choices=("base", "st", "all", "stv"), default="base")
    parser.add_argument("--diag-glue-dma", action="store_true", default=False)
    parser.add_argument("--doc-mask", action="store_true", default=False)
    parser.add_argument("--diag-doc-mask", action="store_true", default=False)
    parser.add_argument("--muon-momentum-peak", type=float, default=0.95)
    parser.add_argument("--adam-beta2-embed", type=float, default=0.995)
    parser.add_argument("--adam-beta2-head", type=float, default=0.96)
    parser.add_argument("--diag-glue-real", type=str, default="")
    parser.add_argument("--nki-doc-b3a", choices=("f", "g"), default="f")
    parser.add_argument("--diag-doc-b3a", action="store_true", default=False)
    parser.add_argument("--nki-b3a-g", action="store_true", default=False)
    parser.add_argument("--cooldown-shape", choices=("cos", "linear", "1-sqrt"), default="cos")
    parser.add_argument("--ema-halflives", type=str, default="")
    parser.add_argument("--ema-start", type=float, default=0.75)
    parser.add_argument("--ema-sweep", action="store_true", default=False)
    parser.add_argument("--ema-final", type=int, default=0)
    parser.add_argument("--ema-sweep-reserve", type=float, default=15.0)
    parser.add_argument("--flat-rs16", action="store_true", default=False)
    parser.add_argument("--nki-glue-exact", action="store_true", default=False)
    parser.add_argument("--diag-glue-exact", action="store_true", default=False)
    parser.add_argument("--nki-glue-fused", action="store_true", default=False)
    parser.add_argument("--seed-cache", action="store_true", default=False)
    parser.add_argument("--div-cache", action="store_true", default=False)
    parser.add_argument("--batch-upfront", action="store_true", default=False)
    parser.add_argument("--xsa-lite", action="store_true", default=False)
    parser.add_argument("--muon-lite", action="store_true", default=False)
    parser.add_argument("--xsa-fast", action="store_true", default=False)
    parser.add_argument("--muon-norm-mm", action="store_true", default=False)
    parser.add_argument("--fused-pack", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cc-opt", choices=("O1", "O2", "O3"), default="O1")
    parser.add_argument("--fused-qkv", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--unet-skips", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--smear", action="store_true", default=False, help="P4CS-S29 gated previous-token mix")
    parser.add_argument("--backout-layer", type=int, default=0, help="P4CS-S29 backout after block N (0=off)")
    parser.add_argument("--muon-cooldown-fraction", type=float, default=_S30_DEFAULT_MUON_COOLDOWN_FRACTION,
                        help="P4CS-S30 Muon WSD cosine-decay share of the run (default = S29)")
    parser.add_argument("--seed", type=int, default=42, help="P4CS-S31 torch seed (default 42 = S30)")
    parser.add_argument("--ngram-wd", type=float, default=0.001, help="P4CS-S34 n-gram table AdamW weight decay (default = S31)")
    parser.add_argument("--full-schedule-probe", action="store_true", default=False,
                        help="P4CS-S31: LR schedule as in a FULL (time-based, 1800 s), whatever --num-steps is")
    parser.add_argument("--data-order", choices=("replay", "freshlast"), default="replay",
                        help="P4CS-S30 train row-group order; freshlast = A,A,B (unseen data last)")
    parser.add_argument("--freshlast-frac", type=float, default=_S30_DEFAULT_FRESHLAST_FRAC,
                        help="P4CS-S30 share of each rank's row groups replayed mid-run (A)")
    parser.add_argument("--memgate-early", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--parallel-block", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fused-pad", type=int, default=0)
    parser.add_argument("--norm-mode", choices=("fp32", "stat32", "native"), default="fp32")
    parser.add_argument("--qk-norm", choices=("rms", "none"), default="rms")
    parser.add_argument("--rotary", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rotary-impl", choices=("cat", "fold", "flip"), default="cat")
    parser.add_argument("--attn-epilogue", choices=("bhtd", "bthd"), default="bhtd")
    parser.add_argument("--lean-optim", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lean-sync", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--data-prefetch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--data-threads", type=int, default=4)
    parser.add_argument("--batch-warmup-steps", type=int, default=0)
    parser.add_argument("--attn-scale", type=float, default=0.0)
    parser.add_argument("--logit-softcap", type=float, default=15.0)
    parser.add_argument("--fused-ce", type=int, default=0)
    parser.add_argument("--rope-base", type=float, default=100000.0)
    parser.add_argument("--rope-frac", type=float, default=1.0)
    parser.add_argument("--rt-env", type=str, default="")
    parser.add_argument("--ngram-orders", type=str, default="2,2,3,3")
    parser.add_argument("--cc-extra", type=str, default="")
    parser.add_argument("--fixed-ce", action="store_true", help="training-only backend CE math with CPU target bounds checks")
    parser.add_argument("--grad-check-fixed-ce", action="store_true")
    parser.add_argument("--grad-check-checkpoint", default="")
    args = parser.parse_args()
    _k131_off = [f for f, on in (("--diag-coal-each", args.diag_coal_each), ("--diag-coal-race", args.diag_coal_race),
                                 ("--nki-dma-coal-attn o", args.nki_dma_coal_attn == "o"),
                                 ("--nki-dma-coal-b2 d/e", args.nki_dma_coal_b2 in ("d", "e")),
                                 ("--diag-cast16", args.diag_cast16), ("--diag-optim", bool(args.diag_optim)),
                                 ("--diag-cc", args.diag_cc)) if on]
    if _k131_off:
        parser.error("not in the official-safe build (K131): " + ", ".join(_k131_off))
    if args.grad_check_fixed_ce and (not args.fixed_ce or not args.grad_check_checkpoint):
        parser.error("CE diagnostic needs --fixed-ce and --grad-check-checkpoint")
    if args.fixed_ce and (args.data_policy != "tailcarry4" or args.fused_ce):
        parser.error("--fixed-ce requires tailcarry4 and --fused-ce 0")
    global FIXED_CE, MASK_BOS, MUON_COOLDOWN_FRACTION, DATA_ORDER, FRESHLAST_FRAC, NGRAM_WD
    if not 0.0 <= args.ngram_wd < 1.0:
        parser.error("--ngram-wd must be in [0, 1)")
    NGRAM_WD = args.ngram_wd
    if not 0.0 < args.muon_cooldown_fraction <= 1.0 or not 0.0 < args.freshlast_frac < 1.0:
        parser.error("--muon-cooldown-fraction must be in (0,1], --freshlast-frac in (0,1)")
    if args.data_order != "replay" and (args.data_policy != "tailcarry4" or args.data_prefetch):
        parser.error("--data-order freshlast requires --data-policy tailcarry4 without --data-prefetch")
    MUON_COOLDOWN_FRACTION = args.muon_cooldown_fraction
    DATA_ORDER = args.data_order
    FRESHLAST_FRAC = args.freshlast_frac
    FIXED_CE = args.fixed_ce
    MASK_BOS = args.mask_bos_targets
    if MASK_BOS and (args.data_policy != "tailcarry4" or args.data_prefetch):
        parser.error("--mask-bos-targets requires --data-policy tailcarry4 without --data-prefetch")
    if min(args.matrix_lr, args.embedding_lr, args.unembedding_lr, args.scalar_lr) <= 0 or args.weight_decay < 0:
        parser.error("learning rates must be positive and weight decay non-negative")
    if args.warmup_steps < 0 or args.momentum_warmup_steps < 0:
        parser.error("warmup steps must be non-negative")
    globals().update(MATRIX_LR=args.matrix_lr, EMBEDDING_LR=args.embedding_lr, UNEMBEDDING_LR=args.unembedding_lr,
                     SCALAR_LR=args.scalar_lr, WEIGHT_DECAY=args.weight_decay, WARMUP_STEPS=args.warmup_steps,
                     MOMENTUM_WARMUP_STEPS=args.momentum_warmup_steps)
    if min(args.device_batch_size, args.total_batch_size, args.num_steps, args.max_train_seconds) <= 0:
        parser.error("batch sizes, num-steps, and max-train-seconds must be positive")
    if args.data_policy == "superrow" and args.superrow_multiple % args.device_batch_size:
        parser.error("superrow-multiple must be divisible by device-batch-size")
    if not 0.0 < args.cooldown_fraction <= 1.0 or not 0.0 <= args.min_lr_ratio <= 1.0:
        parser.error("cooldown-fraction must be in (0,1], min-lr-ratio in [0,1]")
    if (args.lean_optim or args.lean_sync) and (args.data_policy == "superrow" or GRAD_CLIP > 0):
        parser.error("--lean-optim/--lean-sync need a mean-loss data policy and no gradient clipping")
    if args.batch_warmup_steps < 0 or (args.batch_warmup_steps and args.data_policy == "superrow"):
        parser.error("--batch-warmup-steps must be >= 0 and needs a mean-loss data policy")
    if args.fused_ce < 0 or (args.fused_ce and args.data_policy == "superrow"):
        parser.error("--fused-ce must be >= 0 and needs a mean-loss data policy")
    if args.data_threads <= 0 or (args.data_prefetch and args.data_policy != "tailcarry4"):
        parser.error("--data-threads must be positive; --data-prefetch needs --data-policy tailcarry4")

    global USE_NKI_RELU2
    USE_NKI_RELU2 = args.nki_relu2

    device_type = detect_device_type(args.device_type)
    ddp, rank, _local_rank, world_size, device = init_runtime(device_type, args.seed)
    global COMPUTE_DTYPE
    COMPUTE_DTYPE = compute_dtype_for(device)

    print0(f"device={device} dtype={COMPUTE_DTYPE} world_size={world_size}")
    print0(f"training target={args.num_steps} steps max_seconds={args.max_train_seconds} official_budget={TRAIN_TIME_BUDGET_SECONDS}s")

    tokenizer = ensure_tokenizer(build_if_missing=False)
    prefetcher = (PrefetchedBatches(args.device_batch_size, SEQ_LEN, args.data_threads)
                  if args.data_prefetch else None)
    config = build_config(args.depth, args.width, args.mlp_ratio, args.head_dim,
                          args.value_embedding, args.attention_gate, args.exclusive_attention,
                          args.bf16_residual,
                          args.ngram_buckets, args.ngram_dim, args.ngram_lr,
                          args.local_window, args.local_block, args.norm_eps,
                          local_kv_heads=args.local_kv_heads,
                          byte_head_rank=args.byte_head_rank)
    config.ffn_type = args.ffn_type
    config.swiglu_lr_match = args.swiglu_lr_match
    config.unet_skips = args.unet_skips
    config.smear = args.smear
    config.backout_layer = args.backout_layer
    if not 0 <= args.backout_layer < config.n_layer:
        parser.error("--backout-layer must be in [0, depth)")
    config.memgate_early = args.memgate_early
    config.parallel_block = args.parallel_block
    config.norm_mode = args.norm_mode
    config.qk_norm = args.qk_norm
    config.rotary = args.rotary
    config.rotary_impl = args.rotary_impl
    config.attn_epilogue = args.attn_epilogue
    config.ngram_orders = args.ngram_orders
    config.attn_scale = args.attn_scale
    config.logit_softcap = args.logit_softcap
    config.rope_base = args.rope_base
    config.rope_frac = args.rope_frac
    config.doc_bos = tokenizer.get_bos_token_id() if args.doc_mask else -1
    config.__post_init__()
    print0(f"model_config={json.dumps(asdict(config), indent=2)}")
    model = GPT(config)
    model.init_weights()
    model.set_token_byte_descriptors(tokenizer)
    model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    flops_per_token = model.estimate_flops()
    print0(f"num_params={num_params:,} flops_per_token={flops_per_token:e}")

    orig_model = model
    if args.compile_optimizer:
        enable_compiled_optimizer("neuron" if device_type == "neuron" else "inductor")
        print0("optimizer math compiled (P4CS-S2)")
    if args.graph_split < 0:
        raise ValueError("--graph-split must be >= 0")
    global EMBED_GRAD, FUSED_PACK, FUSED_QKV, FUSED_PAD, LEAN_OPTIM, LEAN_SYNC, FUSED_CE
    LEAN_OPTIM, LEAN_SYNC = args.lean_optim, args.lean_sync
    FUSED_CE = args.fused_ce
    EMBED_GRAD = args.embed_grad
    if args.xsa_lite and args.xsa_fast:
        parser.error("--xsa-lite and --xsa-fast both replace the XSA path; pick one")
    k8_install(args.xsa_lite, args.muon_lite,
               ("neuron" if device_type == "neuron" else "inductor") if args.compile_optimizer else None)
    k7_install(args.xsa_fast, args.muon_norm_mm)
    if args.lerp_lite and not args.muon_lite:
        parser.error("--lerp-lite's Muon copy keeps F144's lite norm; use it with --muon-lite")
    k5_install(args.lerp_lite, args.relu2_lite, args.softcap_mul,
               ("neuron" if device_type == "neuron" else "inductor") if args.compile_optimizer else None)
    if args.mlp_save_r and (args.nki_relu2 or args.parallel_block or args.ffn_type != "relu2"):
        parser.error("--mlp-save-r replaces the relu^2 MLP tail of the sequential block only")
    k9_install(args.mlp_save_r, args.norm_save_bf16)
    if args.progress_fold and args.lr_schedule != "wsd":
        parser.error("--progress-fold folds the WSD schedule progress; it needs --lr-schedule wsd")
    k10_install(args.h2d_async, args.progress_fold)
    if (args.embed_dma or args.embed_dma_split) and args.embed_grad != "scatter":
        parser.error("--embed-dma replaces the --embed-grad scatter backward; it needs --embed-grad scatter")
    if args.embed_dma_split and not args.embed_dma:
        parser.error("--embed-dma-split only modifies --embed-dma")
    q2_install(args.embed_dma, args.embed_dma_split, args.diag_embed_dma)
    if args.head_ce_nki and (not args.fixed_ce or args.softcap_mul or False or args.fused_ce
                             or 1 > 1 or False or False):
        parser.error("--head-ce-nki replaces the base head's softcap + FixedCE; it needs --fixed-ce and no other head/CE flag")
    qh_install(args.head_ce_nki, args.diag_head_ce)
    if args.flat_optim and (not args.lean_optim or args.distributed_optimizer != "hybrid" or False):
        parser.error("--flat-optim replaces the lean hybrid optimizer's sync and step; it needs --lean-optim, "
                     "--distributed-optimizer hybrid and no --cc-stream")
    k39_install(args.flat_optim, ("neuron" if device_type == "neuron" else "inductor") if args.compile_optimizer else None)
    k51_install(args.nki_block_bwd2, args.diag_bbw2)
    k54_install(args.nki_block_bwd3, args.nki_bbw_sums, args.nki_bbw_train_mix0)
    k59_install(args.nki_bbw_dedup)
    k60_install(args.nki_bbw_fp8b, args.diag_b1f8)
    if args.flat_chunks and (args.flat_chunks < 0 or not args.flat_optim or False or False
                             or 0 or 0):
        parser.error("--flat-chunks N (N > 0) re-cuts --flat-optim's buffers; it needs --flat-optim, no "
                     "--flat-ag-bf16/--flat-rs-bf16 and no --diag-pack/--diag-stash")
    if args.coef_early and (not args.progress_fold or args.lr_schedule != "wsd"):
        parser.error("--coef-early reads the folded schedule progress; it needs --progress-fold and the wsd schedule")
    k74_install(args.flat_chunks, args.coef_early)
    if args.head_fused_nki and not args.head_ce_nki:
        parser.error("--head-fused-nki extends --head-ce-nki's head (and falls back to it); it needs --head-ce-nki")
    k75_install(args.head_fused_nki, args.diag_head_fused)
    if (args.nki_attn_fwd or args.diag_attn_fwd) and not args.nki_block_bwd3:
        parser.error("--nki-attn-fwd/--diag-attn-fwd change the NKI block path's forward; they need --nki-block-bwd3")
    k80_install(args.nki_attn_fwd, args.diag_attn_fwd)
    if args.nki_attn_fix and not (args.nki_attn_fwd or args.diag_attn_fwd or False or False):
        parser.error("--nki-attn-fix replaces K80's attention program; it needs --nki-attn-fwd or one of its diags")
    k84_install(args.nki_attn_fix)
    if (args.nki_bbw_b3b7 or args.diag_bbw_b3b7) and not args.nki_block_bwd3:
        parser.error("--nki-bbw-b3b7/--diag-bbw-b3b7 replace the q/k/v stage; they need --nki-block-bwd3")
    k85_install(args.nki_bbw_b3b7, args.diag_bbw_b3b7)
    if (args.nki_bbw_f8e or args.diag_bbw_f8e) and not (args.nki_block_bwd3 and args.nki_bbw_fp8b):
        parser.error("--nki-bbw-f8e/--diag-bbw-f8e replace the FP8 B1 program; they need --nki-block-bwd3 and --nki-bbw-fp8b")
    k86_install(args.nki_bbw_f8e, args.diag_bbw_f8e)
    if (args.nki_bbw_f8x or args.diag_bbw_f8x) and not (args.nki_block_bwd3 and args.nki_bbw_fp8b):
        parser.error("--nki-bbw-f8x/--diag-bbw-f8x replace the FP8 B1 program; they need --nki-block-bwd3 and --nki-bbw-fp8b")
    k101_install(args.nki_bbw_f8x, args.diag_bbw_f8x)
    if (args.nki_dma_coalesce or args.diag_dma_coalesce) and not args.nki_block_bwd3:
        parser.error("--nki-dma-coalesce/--diag-dma-coalesce replace NKI block programs; they need --nki-block-bwd3")
    k89_install(args.nki_dma_coalesce, args.diag_dma_coalesce)
    if args.flat_pack_rep and not (args.flat_optim and args.flat_chunks):
        parser.error("--flat-pack-rep re-cuts --flat-chunks' pack; it needs --flat-optim and --flat-chunks N")
    k93_install(args.flat_pack_rep)
    if args.diag_coal_each and not args.nki_block_bwd3:
        parser.error("--diag-coal-each runs the NKI block programs; it needs --nki-block-bwd3")
    _k97_pick = (args.nki_dma_coal_attn, args.nki_dma_coal_b3a, args.nki_dma_coal_b2) != ("c", "c", "c")
    if _k97_pick and not args.nki_dma_coalesce:
        parser.error("--nki-dma-coal-attn/-b3a/-b2 pick --nki-dma-coalesce's programs; they need --nki-dma-coalesce")
    k97_install(args.nki_dma_coal_attn, args.nki_dma_coal_b3a, args.nki_dma_coal_b2, args.diag_coal_each)
    if args.nki_mlp_fwd and not (args.nki_attn_fwd and args.nki_block_bwd3):
        parser.error("--nki-mlp-fwd changes K80's forward (the NKI path's); it needs --nki-attn-fwd and --nki-block-bwd3")
    if args.diag_mlp_fwd and not args.nki_block_bwd3:
        parser.error("--diag-mlp-fwd needs --nki-block-bwd3 (the NKI programs' grid)")
    k98_install(args.nki_mlp_fwd, args.diag_mlp_fwd)
    if args.diag_coal_race and not args.nki_block_bwd3:
        parser.error("--diag-coal-race runs the NKI block programs; it needs --nki-block-bwd3")
    if args.diag_coal_race < 0:
        parser.error("--diag-coal-race takes a repeat count >= 0")
    k99_install(args.diag_coal_race)
    if args.embed_dma6 and not (args.embed_dma and args.embed_grad == "scatter" and args.compile and args.graph_split):
        parser.error("--embed-dma6 merges --embed-dma's six calls inside the chunked model's embedding; it needs "
                     "--embed-dma, --embed-grad scatter and --graph-split N")
    k106_install(args.embed_dma6, args.diag_embed_dma6)
    if args.flat_ag16 and not (args.flat_optim and args.flat_chunks):
        parser.error("--flat-ag16 changes --flat-chunks' all-gather; it needs --flat-optim and --flat-chunks N")
    if args.flat_ag16 and args.flat_pack_rep:
        parser.error("--flat-ag16 does not combine with --flat-pack-rep")
    k108_install(args.flat_ag16)
    if args.flat_pack_nki and not (args.flat_optim and args.flat_chunks):
        parser.error("--flat-pack-nki replaces --flat-chunks' pack; it needs --flat-optim and --flat-chunks N")
    if args.flat_pack_nki and args.flat_pack_rep:
        parser.error("--flat-pack-nki does not combine with --flat-pack-rep")
    k109_install(args.flat_pack_nki)
    k114_install(args.diag_cast16)
    if args.flat_ag_views != "off" and not (args.flat_optim and args.flat_chunks):
        parser.error("--flat-ag-views replaces --flat-chunks' all-gather and unpack; it needs --flat-optim and --flat-chunks N")
    if args.flat_ag_views != "off" and (args.flat_ag16 or args.flat_pack_rep):
        parser.error("--flat-ag-views does not combine with --flat-ag16 or --flat-pack-rep")
    k117_install(args.flat_ag_views)
    if args.diag_optim < 0 or (args.diag_optim and not (args.flat_optim and args.flat_chunks)):
        parser.error("--diag-optim N times the flat optimizer's pieces; it needs N >= 0, --flat-optim and --flat-chunks N")
    k118_install(args.diag_optim)
    if args.grad_hub and not (args.compile and args.graph_split > 0) or args.grad_hub and (args.unet_skips or args.backout_layer):
        parser.error("--grad-hub works on --graph-split K's chunks; it needs --compile and --graph-split K, without --unet-skips or --backout-layer")
    k119_install(args.grad_hub)
    k122_install(args.diag_cc)
    if args.flat_ag_views_split != "run" and args.flat_ag_views == "off":
        parser.error("--flat-ag-views-split changes --flat-ag-views' all-gathers; it needs --flat-ag-views fp32|bf16")
    k123_install(args.flat_ag_views_split)
    if args.nki_bbw_save_raw and not args.nki_block_bwd3:
        parser.error("--nki-bbw-save-raw changes the NKI block Function: it needs --nki-block-bwd3")
    k129_install(args.nki_bbw_save_raw)
    if args.nki_muon and not (args.flat_optim and args.muon_lite and args.lerp_lite and args.muon_norm_mm):
        parser.error("--nki-muon replaces the flat optimizer's Muon math: it needs --flat-optim --muon-lite --lerp-lite "
                     "--muon-norm-mm")
    k135_install(args.nki_muon)
    if args.nki_bbw_b3b9 and not args.nki_bbw_b3b7:
        parser.error("--nki-bbw-b3b9 replaces B3b v7: it needs --nki-bbw-b3b7")
    k136_install(args.nki_bbw_b3b9)
    if args.nki_bbw_b2s and not (args.nki_dma_coalesce and args.nki_dma_coal_b2 == "c"):
        parser.error("--nki-bbw-b2s replaces the coalesced B2 v3c: it needs --nki-dma-coalesce --nki-dma-coal-b2 c")
    k137_install(args.nki_bbw_b2s)
    if args.nki_attn_v and not (args.nki_dma_coalesce and args.nki_dma_coal_attn == "w"):
        parser.error("--nki-attn-v replaces the attention v4c_w: it needs --nki-dma-coalesce --nki-dma-coal-attn w")
    k139_install(args.nki_attn_v)
    if (args.nki_glue or args.diag_glue) and not args.nki_attn_fwd:
        parser.error("--nki-glue/--diag-glue use K80's forward (the NKI path's); they need --nki-attn-fwd")
    k140_install(args.nki_glue, args.diag_glue)
    if args.nki_glue_attn and not args.nki_glue:
        parser.error("--nki-glue-attn replaces --nki-glue's program and the attention; it needs --nki-glue")
    k141_install(args.nki_glue_attn)
    if args.nki_glue_dma != "base" and not args.nki_glue:
        parser.error("--nki-glue-dma picks --nki-glue's program; it needs --nki-glue")
    if args.diag_glue_dma and not args.nki_attn_fwd:
        parser.error("--diag-glue-dma uses K80's forward setup; it needs --nki-attn-fwd")
    k143_install(args.nki_glue_dma, args.diag_glue_dma)
    if args.doc_mask and args.nki_block_bwd3 and not args.nki_attn_fwd:
        parser.error("--doc-mask on the NKI block path needs --nki-attn-fwd (K145's masked programs replace its attention)")
    if args.doc_mask and (args.nki_glue_attn or args.nki_attn_v):
        parser.error("--doc-mask replaces the attention forward and B3a: drop --nki-glue-attn and --nki-attn-v")
    if args.diag_doc_mask and not args.nki_attn_fwd:
        parser.error("--diag-doc-mask uses K80's forward setup; it needs --nki-attn-fwd")
    for name in ("muon_momentum_peak", "adam_beta2_embed", "adam_beta2_head"):
        if not 0.0 < getattr(args, name) < 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1)")
    global MUON_MOMENTUM_PEAK, ADAM_BETA2_EMBED, ADAM_BETA2_HEAD
    MUON_MOMENTUM_PEAK, ADAM_BETA2_EMBED, ADAM_BETA2_HEAD = args.muon_momentum_peak, args.adam_beta2_embed, args.adam_beta2_head
    k145_install(args.doc_mask, args.diag_doc_mask)
    if args.diag_glue_real and not args.nki_attn_fwd:
        parser.error("--diag-glue-real uses K80's forward setup; it needs --nki-attn-fwd")
    global DIAG_GLUE_REAL
    DIAG_GLUE_REAL = args.diag_glue_real
    if DIAG_GLUE_REAL and "grid" in _K80_CALL and not _BFGLUE_HAS_NKI:
        raise RuntimeError("--diag-glue-real: the glue program failed to import")
    if args.nki_doc_b3a != "f" and not args.doc_mask:
        parser.error("--nki-doc-b3a picks --doc-mask's B3a; it needs --doc-mask")
    if args.diag_doc_b3a and not args.nki_attn_fwd:
        parser.error("--diag-doc-b3a uses K80's forward setup; it needs --nki-attn-fwd")
    k147_install(args.nki_doc_b3a, args.diag_doc_b3a)
    if args.nki_b3a_g and (args.doc_mask or not (args.nki_block_bwd3 and args.nki_attn_fwd)):
        parser.error("--nki-b3a-g is the no-doc-mask B3a swap on the NKI block path (with --doc-mask use --nki-doc-b3a g)")
    global COOLDOWN_SHAPE
    COOLDOWN_SHAPE = args.cooldown_shape
    k149_install(args.nki_b3a_g)
    if args.ema_halflives or args.ema_sweep or args.ema_final:
        hls = [x for x in args.ema_halflives.split(",") if x.strip()]
        if not hls or not all(x.strip().isdigit() and int(x) > 0 for x in hls):
            parser.error("--ema-halflives must be positive integers (steps), e.g. 25,75,200")
        if not (args.flat_optim and args.flat_ag_views == "bf16"):
            parser.error("--ema-*: needs --flat-optim --flat-ag-views bf16 (the production optimizer)")
        if not 0.0 < args.ema_start < 1.0:
            parser.error("--ema-start must be in (0, 1)")
        if args.ema_sweep == bool(args.ema_final):
            parser.error("--ema-halflives needs exactly one of --ema-sweep (extra checkpoints) or --ema-final H")
        if args.ema_final and args.ema_final not in [int(x) for x in hls]:
            parser.error("--ema-final H must be one of --ema-halflives")
        if args.lr_schedule != "wsd":
            parser.error("--ema-*: the EMA start is a schedule progress, so it needs --lr-schedule wsd")
    k156_install(args.ema_halflives, args.ema_start, args.ema_sweep, args.ema_final, args.ema_sweep_reserve)
    if args.flat_rs16 and not (args.flat_pack_nki and args.flat_ag_views == "bf16"):
        parser.error("--flat-rs16 converts inside --flat-pack-nki's copies; it needs --flat-pack-nki --flat-ag-views bf16")
    k163_install(args.flat_rs16)
    if args.nki_glue_exact and not args.nki_glue:
        parser.error("--nki-glue-exact picks --nki-glue's program; it needs --nki-glue")
    if args.nki_glue_exact and (args.nki_glue_attn or args.nki_glue_dma != "base"):
        parser.error("--nki-glue-exact replaces K142's program; it does not combine with --nki-glue-attn or --nki-glue-dma")
    if args.diag_glue_exact and not args.nki_attn_fwd:
        parser.error("--diag-glue-exact uses K80's forward setup; it needs --nki-attn-fwd")
    k164_install(args.nki_glue_exact, args.diag_glue_exact)
    if args.nki_glue_fused and not args.nki_glue:
        parser.error("--nki-glue-fused changes --nki-glue's QKV matmul; it needs --nki-glue")
    global NKI_GLUE_FUSED
    NKI_GLUE_FUSED = bool(args.nki_glue_fused)
    if args.batch_upfront and (args.data_policy != "tailcarry4" or args.data_prefetch or args.grad_check_fixed_ce):
        parser.error("--batch-upfront wraps the tailcarry4 loader (no --data-prefetch, no --grad-check-fixed-ce)")
    k17_install(args.seed_cache, args.div_cache, args.batch_upfront)
    FUSED_PACK = args.fused_pack
    FUSED_QKV = args.fused_qkv
    FUSED_PAD = args.fused_pad
    if FUSED_PAD < 0:
        raise ValueError("--fused-pad must be >= 0")
    if FUSED_QKV:
        print0("attention projections: fused q/k/v/gate matmul (P4CS-S11)")
    if FUSED_PACK:
        print0("optimizer packing: fused per group (P4CS-S9)")
    if EMBED_GRAD != "dense":
        print0(f"embedding backward: {EMBED_GRAD} (P4CS-S8)")
    if args.compile and args.graph_split:
        compile_backend = "neuron" if device_type == "neuron" else "inductor"
        model = SplitCompiledGPT(model, args.graph_split, compile_backend)
        print0(f"torch.compile enabled (backend={compile_backend}), split into embed + "
               f"{len(model.chunks)} chunks of <= {args.graph_split} blocks + head (P4CS-S5)")
    elif args.compile:
        compile_backend = "neuron" if device_type == "neuron" else "inductor"
        model = torch.compile(model, backend=compile_backend, dynamic=False)
        print0(f"torch.compile enabled (backend={compile_backend})")

    world_tokens_per_micro = args.device_batch_size * SEQ_LEN * world_size
    if args.total_batch_size % world_tokens_per_micro != 0:
        raise ValueError(f"global tokens {args.total_batch_size} must be divisible by micro tokens {world_tokens_per_micro}")
    grad_accum_steps = args.total_batch_size // world_tokens_per_micro
    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")

    if args.compile_only:
        synthetic_x = torch.zeros((args.device_batch_size, SEQ_LEN), dtype=torch.int32).to(device)
        synthetic_y_cpu = torch.zeros((args.device_batch_size, SEQ_LEN), dtype=torch.long)
        if FIXED_CE:
            validate_cpu_targets(synthetic_y_cpu, TOKENIZER_VOCAB_SIZE)
        synthetic_y = synthetic_y_cpu.to(device)
        optimizer = orig_model.setup_optimizer(args.distributed_optimizer)
        model.zero_grad(set_to_none=True)
        for _ in range(grad_accum_steps):
            loss = model(synthetic_x, synthetic_y)
            (loss / grad_accum_steps).backward()
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        sync_gradients(orig_model, optimizer)
        optimizer.step()
        synchronize(device)
        print0("compile-only synthetic training step completed")
        cleanup_runtime()
        return

    if prefetcher is not None:
        train_loader = prefetcher.attach(device)
        print0(f"data: prefetch process, tokenizer threads {args.data_threads} (P4CS-S19)")
    elif args.data_policy == "tailcarry4":
        train_loader = make_tailcarry4_dataloader(
            tokenizer, args.device_batch_size, SEQ_LEN, "train", device,
            tokenizer_threads=args.data_threads,
        )
    elif args.data_policy == "superrow":
        train_loader = make_superrow_dataloader(
            tokenizer, args.device_batch_size, SEQ_LEN, device, args.superrow_multiple
        )
    else:
        train_loader = make_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, "train", device)
    if BATCH_UPFRONT:
        train_loader = _K17UpfrontLoader(make_tailcarry4_dataloader(
            tokenizer, args.device_batch_size, SEQ_LEN, "train", "cpu",
            tokenizer_threads=args.data_threads,
        ), device)
    x, y, loader_state = next(train_loader)
    if args.grad_check_fixed_ce:
        grad_check_fixed_ce(args, model, orig_model, x, y, device)
        cleanup_runtime()
        return
    if Q2_DIAG:
        q2_diag(device, rank)
        cleanup_runtime()
        return
    if QH_DIAG:
        qh_diag(device, rank)
        cleanup_runtime()
        return
    if DIAG_BBW2:
        k51_diag_bbw2(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_B1F8:
        k60_diag_b1f8(device, rank)
        cleanup_runtime()
        return
    if DIAG_HEAD_FUSED:
        k75_diag_head(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_DMA_COALESCE:
        k89_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_COAL_EACH:
        k97_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_MLP_FWD:
        k98_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_GLUE:
        k140_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_GLUE_EXACT:
        k164_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_GLUE_DMA:
        k143_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_DOC_MASK:
        k145_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_GLUE_REAL:
        k146_diag(device, rank, DIAG_GLUE_REAL)
        cleanup_runtime()
        return
    if DIAG_DOC_B3A:
        k147_diag(device, rank)
        cleanup_runtime()
        return
    if DIAG_COAL_RACE:
        k99_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_EMBED_DMA6:
        k106_diag(device, rank)
        cleanup_runtime()
        return
    if DIAG_CAST16:
        k114_diag(device, rank)
        cleanup_runtime()
        return
    if DIAG_BBW_F8E:
        k86_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_BBW_F8X:
        k101_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_BBW_B3B7:
        k85_diag(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_ATTN_FWD:
        k80_diag_attn(device, rank, orig_model.config)
        cleanup_runtime()
        return
    if DIAG_OPTIM:
        k118_diag(lambda: orig_model.setup_optimizer(args.distributed_optimizer), device, rank, world_size)
        cleanup_runtime()
        return
    if DIAG_CC:
        k122_diag(device, rank, world_size)
        cleanup_runtime()
        return
    optimizer = orig_model.setup_optimizer(args.distributed_optimizer)
    loop_started = time.monotonic()
    budget_started = loop_started

    smooth_loss = 0.0
    total_train_tokens = 0
    total_supervised_tokens = 0
    step = 0
    recent_step_times: list[float] = []
    startup_allowance_est = 0.0
    schedule_progress = 0.0
    k156_state = {}

    while step < args.num_steps:
        synchronize(device)
        t0 = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        local_valid = 0 if LEAN_SYNC else torch.zeros((), dtype=torch.int32, device=device)
        accum = grad_accum_steps
        if args.batch_warmup_steps and 1 <= step <= args.batch_warmup_steps:
            accum = max(1, grad_accum_steps // 2)
        if BATCH_UPFRONT:
            x, y = train_loader.begin_update(x, y, loader_state, accum)
        for micro in range(accum):
            if args.data_policy == "superrow":
                valid = (y >= 0).sum().to(torch.int32)
                loss_sum = model(x, y, loss_reduction="sum")
                last_loss = loss_sum.detach() / valid.to(loss_sum.dtype).clamp_min(1)
                (loss_sum / (args.total_batch_size / world_size)).backward()
                local_valid = local_valid + valid
            else:
                loss = model(x, y)
                last_loss = loss.detach()
                if SEED_CACHE:
                    loss = _K17SeededLoss(loss)
                (loss / accum).backward()
                local_valid = local_valid + y.numel()
            if LEAN_OPTIM and micro + 1 < accum and isinstance(optimizer, DistributedMuonAdamW):
                optimizer.stash_microbatch_grads()
            x, y, loader_state = next(train_loader)
            if COEF_EARLY and micro == 0:
                k74_coef_early(optimizer, step, args)

        if args.data_policy == "superrow":
            global_valid = normalize_supervised_gradients(orig_model, local_valid, args.total_batch_size)
        else:
            global_valid = local_valid * world_size
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        sync_gradients(orig_model, optimizer)

        aux_lrm = lr_multiplier(step)
        muon_lrm = aux_lrm
        if args.lr_schedule == "wsd":
            charged_elapsed = time.monotonic() - budget_started if step >= TRAIN_STARTUP_STEPS_EXCLUDED else 0.0
            predicted_step = max(recent_step_times[-20:], default=0.0) if step >= TRAIN_STARTUP_STEPS_EXCLUDED else 0.0
            if args.full_schedule_probe:
                local_progress = cooldown_progress(step, 1000000000, charged_elapsed,
                                                   _protected_prepare.TRAIN_TIME_BUDGET_SECONDS, predicted_step)
            else:
                local_progress = cooldown_progress(step, args.num_steps, charged_elapsed,
                                                   args.max_train_seconds, predicted_step)
            schedule_progress = synchronize_progress(max(schedule_progress, local_progress), device)
            aux_lrm = cooldown_multiplier(
                step, schedule_progress, args.cooldown_fraction, args.min_lr_ratio
            )
            muon_lrm = cooldown_multiplier(
                step, schedule_progress, MUON_COOLDOWN_FRACTION, args.min_lr_ratio
            )
        for group in optimizer.param_groups:
            group_lrm = muon_lrm if group["kind"] == "muon" else aux_lrm
            group["lr"] = group["initial_lr"] * group_lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum(step, schedule_progress)
                group["weight_decay"] = WEIGHT_DECAY
        optimizer.step()
        if EMA_HALFLIVES:
            k156_step(optimizer, k156_state, schedule_progress)

        synchronize(device)
        record_step_boundary(step)
        dt = time.monotonic() - t0
        recent_step_times.append(dt)
        train_loss = float(last_loss.item())
        if step + 1 == TRAIN_STARTUP_STEPS_EXCLUDED:
            now = time.monotonic()
            observed_startup = now - _PROCESS_STARTED
            startup_allowance_est = min(observed_startup, TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS)
            excess = max(
                0.0,
                observed_startup + STARTUP_LAUNCH_MARGIN_SECONDS - TRAIN_STARTUP_ALLOWANCE_CAP_SECONDS,
            )
            budget_started = now - excess
        elapsed_after_step = time.monotonic() - budget_started
        reached_min_steps = step + 1 >= TRAIN_STARTUP_STEPS_EXCLUDED
        stop_after_step = (
            step + 1 >= args.num_steps
            or (
                reached_min_steps
                and (
                    elapsed_after_step >= args.max_train_seconds
                    or elapsed_after_step
                    + max(recent_step_times[-20:])
                    + CHECKPOINT_RESERVE_SECONDS
                    + (EMA_SWEEP_RESERVE if EMA_SWEEP else 0.0)
                    >= args.max_train_seconds
                )
            )
        )
        _k10_next = None
        if PROGRESS_FOLD and args.lr_schedule == "wsd":
            _k10_step = step + 1
            _k10_ce = time.monotonic() - budget_started if _k10_step >= TRAIN_STARTUP_STEPS_EXCLUDED else 0.0
            _k10_ps = max(recent_step_times[-20:], default=0.0) if _k10_step >= TRAIN_STARTUP_STEPS_EXCLUDED else 0.0
            if args.full_schedule_probe:
                _k10_lp = cooldown_progress(_k10_step, 1000000000, _k10_ce,
                                            _protected_prepare.TRAIN_TIME_BUDGET_SECONDS, _k10_ps)
            else:
                _k10_lp = cooldown_progress(_k10_step, args.num_steps, _k10_ce, args.max_train_seconds, _k10_ps)
            _k10_next = round(min(1.0, max(0.0, max(schedule_progress, _k10_lp))) * 1000000)
        control = torch.tensor(
            [
                1 if (math.isnan(train_loss) or train_loss > 100) else 0,
                1 if stop_after_step else 0,
            ],
            device=device,
            dtype=torch.int32,
        )
        if _k10_next is not None:
            control = torch.tensor(
                [1 if (math.isnan(train_loss) or train_loss > 100) else 0, 1 if stop_after_step else 0, _k10_next],
                device=device, dtype=torch.int32)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(control, op=dist.ReduceOp.MAX)
        if _k10_next is not None:
            k10_fold_progress(int(control[2].item()) / 1000000.0)
        if int(control[0].item()) != 0:
            raise RuntimeError(f"bad loss detected: {train_loss}")

        total_train_tokens += world_tokens_per_micro * accum
        total_supervised_tokens += int(global_valid) if LEAN_SYNC else int(global_valid.item())
        smooth_loss = 0.9 * smooth_loss + 0.1 * train_loss
        debiased = smooth_loss / (1 - 0.9 ** (step + 1))
        tok_per_sec = world_tokens_per_micro * accum / max(dt, 1e-6)
        if rank == 0 and (step < 5 or step % 10 == 0):
            remaining_steps = args.num_steps - step - 1
            remaining_time = max(0.0, args.max_train_seconds - (time.monotonic() - budget_started))
            print(
                f"step {step:05d} | loss {debiased:.4f} | aux_lrm {aux_lrm:.3f} | muon_lrm {muon_lrm:.3f} | "
                f"dt {dt:.2f}s | tok/s {tok_per_sec:,.0f} | remaining_steps {remaining_steps} | "
                f"remaining_time {remaining_time:.0f}s | "
                f"epoch {loader_state['epoch']}",
                flush=True,
            )

        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        step += 1
        if int(control[1].item()) != 0:
            break

    if FLAT_AG16:
        k108_restore(optimizer)
    if EMA_FINAL:
        k156_load(optimizer, k156_state, EMA_FINAL)
    if FLAT_AG_VIEWS == "bf16":
        k117_restore(optimizer)
    checkpoint_path = Path(args.out_dir) / "final.pt"
    budget_elapsed_before_save = time.monotonic() - budget_started
    if rank == 0:
        save_checkpoint(checkpoint_path, orig_model, {
            "step": step,
            "total_train_tokens": total_train_tokens,
            "total_supervised_tokens": total_supervised_tokens,
            "data_policy": args.data_policy,
            "byte_head_rank": args.byte_head_rank,
            "budget_elapsed_before_save": budget_elapsed_before_save,
            "world_size": world_size,
            "compiled": args.compile,
            "compile_optimizer": args.compile_optimizer,
            "graph_split": args.graph_split,
            "embed_grad": args.embed_grad,
            "fused_pack": args.fused_pack,
            "cc_opt": args.cc_opt,
            "fused_qkv": args.fused_qkv,
            "unet_skips": args.unet_skips,
            "smear": args.smear,
            "backout_layer": args.backout_layer,
            "data_order": DATA_ORDER,
            "seed": args.seed,
            "ngram_wd": NGRAM_WD,
            "full_schedule_probe": args.full_schedule_probe,
            "freshlast_frac": FRESHLAST_FRAC,
            "memgate_early": args.memgate_early,
            "parallel_block": args.parallel_block,
            "fused_pad": args.fused_pad,
            "norm_mode": args.norm_mode,
            "qk_norm": args.qk_norm,
            "rotary": args.rotary,
            "rotary_impl": args.rotary_impl,
            "attn_epilogue": args.attn_epilogue,
            "lean_optim": args.lean_optim,
            "lean_sync": args.lean_sync,
            "data_prefetch": args.data_prefetch,
            "data_threads": args.data_threads,
            "batch_warmup_steps": args.batch_warmup_steps,
            "attn_scale": args.attn_scale,
            "logit_softcap": args.logit_softcap,
            "fused_ce": args.fused_ce,
            "rope_base": args.rope_base,
            "rope_frac": args.rope_frac,
            "rt_env": args.rt_env,
            "ngram_orders": args.ngram_orders,
            "cc_extra": args.cc_extra,
            "distributed_optimizer": args.distributed_optimizer,
            "device_batch_size": args.device_batch_size,
            "total_batch_size": args.total_batch_size,
            "lr_schedule": args.lr_schedule,
            "cooldown_fraction": args.cooldown_fraction,
            "min_lr_ratio": args.min_lr_ratio,
            "final_schedule_progress": schedule_progress,
            "candidate": "P4CS-S1",
            "optimizer_overrides": {"matrix_lr": MATRIX_LR, "embedding_lr": EMBEDDING_LR, "unembedding_lr": UNEMBEDDING_LR, "scalar_lr": SCALAR_LR, "weight_decay": WEIGHT_DECAY, "warmup_steps": WARMUP_STEPS, "momentum_warmup_steps": MOMENTUM_WARMUP_STEPS},
            "polar_express_steps": 4,
            "muon_cooldown_fraction": MUON_COOLDOWN_FRACTION,
            "muon_momentum_cooldown_fraction": MUON_MOMENTUM_COOLDOWN_FRACTION,
            "muon_final_momentum": MUON_FINAL_MOMENTUM,
            "performance_parent": "P3W2-GAMMA2-V2",
            "row_update_floor": True,
            "row_floor_rho": ROW_FLOOR_RHO,
            "row_floor_preserve_matrix_frobenius": True,
        })
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if EMA_SWEEP:
        for h in EMA_HALFLIVES:
            k156_load(optimizer, k156_state, h)
            k117_restore(optimizer)
            if rank == 0:
                save_checkpoint(Path(args.out_dir) / f"final-ema-hl{h}.pt", orig_model,
                                {"step": step, "ema_halflife_steps": h, "ema_start_progress": EMA_START,
                                 "final_schedule_progress": schedule_progress, "seed": args.seed,
                                 "candidate": "P4CS-S1", "ema_of": "final.pt"})
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
    budget_elapsed_after_save = time.monotonic() - budget_started

    public_eval = None
    causal = None
    if args.eval_public:
        causal = causality_check(orig_model, tokenizer, args.device_batch_size, SEQ_LEN, device)
        public_eval = evaluate_bpb(
            orig_model,
            tokenizer,
            args.device_batch_size,
            SEQ_LEN,
            device,
            split="public_val",
            max_tokens=args.eval_tokens,
            timeout_seconds=EVAL_TIMEOUT_SECONDS,
        )

    if rank == 0:
        print("---")
        print(f"checkpoint_path:    {checkpoint_path}")
        print(f"training_seconds:  {budget_elapsed_before_save:.1f}")
        print(f"budget_seconds:    {TRAIN_TIME_BUDGET_SECONDS}")
        print(f"target_steps:      {args.num_steps}")
        print(f"max_train_seconds: {args.max_train_seconds}")
        print(f"startup_allowance_est: {startup_allowance_est:.1f}")
        print(f"charged_seconds_est:   {budget_elapsed_after_save:.1f}")
        print(f"over_budget:       {budget_elapsed_after_save > TRAIN_TIME_BUDGET_SECONDS}")
        print(f"total_seconds:     {time.monotonic() - loop_started:.1f}")
        print(f"compiled:          {args.compile}")
        print(f"compile_optimizer: {args.compile_optimizer}")
        print(f"graph_split:       {args.graph_split}")
        print(f"embed_grad:        {args.embed_grad}")
        print(f"fused_pack:        {args.fused_pack}")
        print(f"cc_opt:            {args.cc_opt} NEURON_CC_FLAGS={os.environ.get('NEURON_CC_FLAGS', '')!r}")
        print(f"nki_relu2:         {args.nki_relu2}")
        print(f"distributed_optimizer: {args.distributed_optimizer}")
        print(f"num_steps:         {step}")
        print(f"total_tokens_M:    {total_train_tokens / 1e6:.1f}")
        print(f"supervised_tokens: {total_supervised_tokens}")
        print(f"data_policy:       {args.data_policy}")
        print(f"byte_head_rank:    {args.byte_head_rank}")
        print(f"world_size:        {world_size}")
        print(f"lnc:               {os.environ.get('NEURON_LOGICAL_NC_CONFIG', '')}")
        print(f"seq_len:           {SEQ_LEN}")
        print(f"num_params_M:      {num_params / 1e6:.1f}")
        print(f"device_batch_size: {args.device_batch_size}")
        print(f"total_batch_size:  {args.total_batch_size}")
        print(f"lr_schedule:       {args.lr_schedule}")
        print(f"schedule_progress: {schedule_progress:.6f}")
        print("candidate:         P4CS-S1")
        print(f"optimizer_consts:  matrix_lr={MATRIX_LR} embedding_lr={EMBEDDING_LR} unembedding_lr={UNEMBEDDING_LR} scalar_lr={SCALAR_LR} weight_decay={WEIGHT_DECAY} warmup_steps={WARMUP_STEPS} momentum_warmup_steps={MOMENTUM_WARMUP_STEPS}")
        print(f"polar_express_steps: 4")
        print(f"muon_cooldown_fraction: {MUON_COOLDOWN_FRACTION}")
        print(f"muon_momentum_cooldown_fraction: {MUON_MOMENTUM_COOLDOWN_FRACTION}")
        print(f"muon_final_momentum: {MUON_FINAL_MOMENTUM}")
        print(f"row_update_floor:  True")
        print(f"row_floor_rho:     {ROW_FLOOR_RHO}")
        print(f"row_floor_preserve_matrix_frobenius: True")
        if causal is not None:
            print(f"causality_passed:  {causal['passed']}")
            print(f"causality_max_abs: {causal['max_abs_diff']:.6f}")
        if public_eval is not None:
            print(f"public_val_bpb:    {public_eval['val_bpb']:.6f}")
            print(f"eval_seconds:      {public_eval['eval_seconds']:.1f}")
            print(f"eval_timeout:      {public_eval['eval_timeout']}")
            print(f"eval_over_timeout: {public_eval['eval_over_timeout']}")

    cleanup_runtime()


if __name__ == "__main__":
    main()
