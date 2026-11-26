# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import re

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DEFAULT_HEAD_DIM = 128


def resolve_num_heads(cf):
    """
    Fill in attention head counts given as null from the corresponding head dim:
    num_heads = dim // head_dim, with head_dim from `<prefix>_head_dim` (default 128). With a fixed
    head dim the attention scale 1/sqrt(head_dim) does not change with width (muP-compatible).

        ae_local_num_heads        <- ae_local_dim_embed // ae_local_head_dim
        ae_global_num_heads       <- ae_global_dim_embed // ae_global_head_dim
        ae_aggregation_num_heads  <- ae_global_dim_embed // ae_aggregation_head_dim
        fe_num_heads              <- (diffusion.latent_dim or ae_global_dim_embed) // fe_head_dim
        ae_adapter_num_heads      <- ae_global_dim_embed // ae_adapter_embed
                                     (ae_adapter_embed already is the adapter's head dim)

    Returns cf unchanged if no head count is null, else an updated copy.
    """
    from omegaconf import OmegaConf

    fe_dim = cf.get("diffusion", {}).get("latent_dim", None) or cf.ae_global_dim_embed
    rules = {
        "ae_local_num_heads": (cf.ae_local_dim_embed, "ae_local_head_dim"),
        "ae_global_num_heads": (cf.ae_global_dim_embed, "ae_global_head_dim"),
        "ae_aggregation_num_heads": (cf.ae_global_dim_embed, "ae_aggregation_head_dim"),
        "fe_num_heads": (fe_dim, "fe_head_dim"),
        "ae_adapter_num_heads": (cf.ae_global_dim_embed, "ae_adapter_embed"),
    }
    updates = {}
    for key, (dim, head_dim_key) in rules.items():
        if key in cf and cf.get(key) is None:
            head_dim = cf.get(head_dim_key, None) or DEFAULT_HEAD_DIM
            assert dim % head_dim == 0, f"{key}: {dim} not divisible by {head_dim_key}={head_dim}"
            updates[key] = dim // head_dim
    if not updates:
        return cf
    return OmegaConf.merge(cf, updates)


def get_num_parameters(block):
    nps = filter(lambda p: p.requires_grad, block.parameters())
    return sum([torch.prod(torch.tensor(p.size())) for p in nps])


def freeze_weights(block):
    if hasattr(block, "name"):
        logger.info(f"Freeze block {block.name}")
    for p in block.parameters():
        p.requires_grad = False


@torch.no_grad()
def uniform_div_(tensor: torch.Tensor, divisor: float) -> torch.Tensor:
    """
    In-place U[0, 1) / divisor, bit-identical to torch.rand(...) / divisor (which uniform_(0,
    1/divisor) is not unless 1/divisor is exact). The muP init recorder treats it as an init call
    (InitRecorder), so call it through this module (model_utils.uniform_div_).
    """
    torch.nn.init.uniform_(tensor, 0.0, 1.0)
    return tensor.div_(divisor)


def reset_all_parameters(module: torch.nn.Module) -> None:
    """
    Re-initialise every parameter of module and its submodules as at construction: calls each
    module's own reset_parameters() in post-order (children before parents), so that a parent's
    override of its children's init (e.g. xavier, zero-init of AdaLN modulation) is applied last.
    """
    seen = set()

    def visit(m):
        if id(m) in seen:
            return
        seen.add(id(m))
        for child in m.children():
            visit(child)
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()

    visit(module)


def reset_weights(block):
    block_name = getattr(block, "name", type(block).__name__)
    logger.info(f"Reset weights of block {block_name}")
    reset_all_parameters(block)


def set_to_eval(block):
    if hasattr(block, "name"):
        logger.info(f"Set block {block.name} to eval mode")
    block.eval()


def apply_fct_to_blocks(model, blocks, fct):
    """
    Apply a function to specific blocks of a model.
    Args:
        model : model instance with attribute named_modules
        blocks : regex pattern to match block names
        fct : function to apply to matching blocks
    """

    for name, module in model.named_modules():
        name = module.name if hasattr(module, "name") else name
        # avoid the whole model element which has name ''
        if (re.fullmatch(blocks, name) is not None) and (name != ""):
            fct(module)
            logger.debug(f"Applied function {fct.__name__} to block {name}")
        else:
            logger.debug(f"Did not apply function {fct.__name__} to block {name}")


def broadcast_matching_params(model, blocks, src=0):
    """
    Broadcast parameters and buffers of blocks matching the regex from rank src to
    all ranks. Needed after reset_parameters() under DDP: the reset draws from each
    rank's own RNG, and DDP only syncs parameters at wrap time, so without a
    broadcast the ranks train permanently diverged weights.
    Args:
        model : model instance with attribute named_modules
        blocks : regex pattern to match block names
        src : rank whose values are broadcast
    """

    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    seen = set()
    tensors = []
    for name, module in model.named_modules():
        name = module.name if hasattr(module, "name") else name
        if (re.fullmatch(blocks, name) is not None) and (name != ""):
            for t in list(module.parameters()) + list(module.buffers()):
                if id(t) not in seen:
                    seen.add(id(t))
                    tensors.append(t)
    for t in tensors:
        torch.distributed.broadcast(t.data, src=src)
    logger.info(f"Broadcast {len(tensors)} reset tensors from rank {src}")


def check_reset_not_frozen(model, reset_blocks):
    """
    Verify that no parameter about to be reset is frozen. A parameter that is reset
    to random values but has requires_grad=False can never train, leaving random
    dead weights in the model (almost never intended).
    Args:
        model : model instance with attribute named_modules
        reset_blocks : regex pattern of block names that will be reset
    Raises:
        ValueError listing the frozen parameters that match the reset pattern.
    """

    frozen = []
    for name, module in model.named_modules():
        name = module.name if hasattr(module, "name") else name
        if (re.fullmatch(reset_blocks, name) is not None) and (name != ""):
            frozen += [f"{name}.{pn}" for pn, p in module.named_parameters() if not p.requires_grad]
    if frozen:
        frozen = sorted(set(frozen))
        raise ValueError(
            "reset_modules overlaps with frozen parameters; these would be reset to random "
            "values but never trained. Remove them from freeze_modules or reset_modules: "
            + ", ".join(frozen[:16])
            + (" ..." if len(frozen) > 16 else "")
        )


def log_trainable_summary(model):
    """
    Log per-top-level-block parameter counts and trainable fractions.
    """

    # unwrap DDP for readable block names
    block = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    logger.info("Trainable parameter summary:")
    for name, child in block.named_children():
        n_total = sum(p.numel() for p in child.parameters())
        if n_total == 0:
            continue
        n_train = sum(p.numel() for p in child.parameters() if p.requires_grad)
        logger.info(
            f"  {name}: {n_train:,} / {n_total:,} trainable ({100 * n_train / n_total:.1f}%)"
        )
    n_total = sum(p.numel() for p in block.parameters())
    n_train = sum(p.numel() for p in block.parameters() if p.requires_grad)
    if n_total > 0:
        logger.info(
            f"  total: {n_train:,} / {n_total:,} trainable ({100 * n_train / n_total:.1f}%)"
        )


class ActivationFactory:
    _registry = {
        "identity": nn.Identity,
        "tanh": nn.Tanh,
        "softmax": nn.Softmax,
        "sigmoid": nn.Sigmoid,
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "leakyrelu": nn.LeakyReLU,
        "elu": nn.ELU,
        "selu": nn.SELU,
        "prelu": nn.PReLU,
        "softplus": nn.Softplus,
        "linear": nn.Linear,
        "logsoftmax": nn.LogSoftmax,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
    }

    @classmethod
    def get(cls, name: str, **kwargs):
        name = name.lower()
        if name not in cls._registry:
            raise ValueError(f"Unsupported activation type: '{name}'")
        fn = cls._registry[name]
        return fn(**kwargs) if callable(fn) else fn
