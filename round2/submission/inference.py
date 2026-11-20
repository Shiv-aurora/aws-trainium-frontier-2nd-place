"""
Round 2 inference wrapper for the R2 sources (phase2/build/make_r2_002.py writes it next to train.py).

The trusted scorer owns prompts, batching, the tokenizer and the metric; this file only loads the trained model and
returns its causal logits. Differences from the kit's wrapper, none of which changes a logit:

* WEIGHTS_BF16: on a bf16 device every weight is read through a cast to bf16 anyway (Linear casts its weight to the
  activation dtype, the embedding output is cast to bf16, the residual scalars likewise), so the weights are cast once
  at load instead of at every use. Same values (round-to-nearest-even either way), half the device memory, and half the
  bytes the scorer hashes three times inside its charged window.
* ROTARY_FLIP: rotary computed as x*[cos,cos] + swap(x)*[sin,-sin]; bit-identical to the split/concatenate form.
* COMPILE_MODE "blocks": one compiled program per block plus embedding and head (as in training with
  --compile-blocks), so no single forward graph approaches the compiler's instruction cap at batch x 2,048 tokens.
  "model" is the kit's whole-model compile.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

import prepare
import train

COMPILE_MODE = "blocks"
WEIGHTS_BF16 = True
ROTARY_FLIP = True


class ModelWrapper(torch.nn.Module):
    """Minimal interface consumed by the trusted CORE evaluator."""

    def __init__(self, model: torch.nn.Module, max_seq_len: int):
        super().__init__()
        self.model = model
        self.max_seq_len = max_seq_len

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)

    def get_eval_worker(self) -> dict[str, int | bool]:
        """Every rank holds a full replica and is its own evaluation worker."""
        if dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1
        return {
            "worker_id": rank,
            "worker_count": world_size,
            "is_leader": True,
        }


def load_for_eval(checkpoint_path: str, device: torch.device) -> ModelWrapper:
    """Load the submitted checkpoint as a replicated eval model on one rank."""
    prepare.ensure_tokenizer(build_if_missing=False)
    model = train.load_for_eval(checkpoint_path, device)
    max_seq_len = model.config.sequence_len
    train.ROTARY_FLIP = ROTARY_FLIP
    if WEIGHTS_BF16 and train.COMPUTE_DTYPE == torch.bfloat16:
        model = model.to(torch.bfloat16)
    if device.type == "neuron":
        if COMPILE_MODE == "blocks":
            import torch._dynamo as _dynamo

            for name in ("recompile_limit", "cache_size_limit", "accumulated_recompile_limit",
                         "accumulated_cache_size_limit"):
                if hasattr(_dynamo.config, name):
                    setattr(_dynamo.config, name, max(getattr(_dynamo.config, name), 256))
            for block in model.transformer.h:
                block.compile(backend="neuron", dynamic=False)
            model._embed = torch.compile(model._embed, backend="neuron", dynamic=False)
            model._head = torch.compile(model._head, backend="neuron", dynamic=False)
        else:
            model = torch.compile(model, backend="neuron", dynamic=False)
    return ModelWrapper(model, max_seq_len)
