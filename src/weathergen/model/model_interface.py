# ruff: noqa: B006

# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import itertools
import logging

import torch
from torch.distributed.fsdp import (
    MixedPrecisionPolicy,
    fully_shard,
)
from torch.distributed.tensor import distribute_tensor

from weathergen.common.config import Config, get_path_model, merge_configs
from weathergen.model.attention import (
    MultiCrossAttentionHeadVarlen,
    MultiCrossAttentionHeadVarlenSlicedQ,
    MultiSelfAttentionHead,
    MultiSelfAttentionHeadLocal,
    MultiSelfAttentionHeadVarlen,
)
from weathergen.model.layers import MLP
from weathergen.model.model import Model, ModelParams
from weathergen.model.utils import (
    apply_fct_to_blocks,
    broadcast_matching_params,
    check_reset_not_frozen,
    freeze_weights,
    log_trainable_summary,
    reset_weights,
)
from weathergen.utils.distributed import is_root
from weathergen.utils.performance import register_nvtx_hooks
from weathergen.utils.utils import get_dtype

logger = logging.getLogger(__name__)


# same as in config: student_teacher, forecasting, masking
type TrainingMode = str


def _has_trainable_params(module: torch.nn.Module) -> bool:
    """True if the module has at least one parameter with requires_grad=True.

    FSDP2 raises "RuntimeError: _chunk_cat expects non-empty tensor" in the
    backward reduce-scatter (foreach_reduce) when a fully_shard group contains
    only frozen parameters, since there are no gradients to reduce. This happens
    during fine-tuning (e.g. forecast fine-tuning freezes the encoder and
    latent_heads). Skipping fully_shard for fully-frozen modules leaves their
    parameters in the root FSDP group, which still has trainable parameters, so
    they remain sharded without triggering the empty-gradient reduce.
    """
    return any(p.requires_grad for p in module.parameters())


def init_model_and_shard(
    cf,
    dataset,
    run_id_contd,
    mini_epoch_contd,
    training_mode,
    device,
    with_ddp,
    with_fsdp,
    overrides={},
):
    """Create the model, shard it and load weights.

    Weights come from ``run_id_contd`` when continuing a run (or for inference), and/or from
    the enabled entries of ``load_chkpt`` (see CheckpointSources).
    """
    model_creation_device = "meta" if with_ddp and with_fsdp else "cuda"
    with torch.device(model_creation_device):
        model = get_model(cf, training_mode, dataset, overrides)

    if cf.get("profiling", {}).get("nvtx_annotate", False):
        logger.info("Registering NVTX hooks for model.")
        register_nvtx_hooks(model)

    # freeze request model part
    apply_fct_to_blocks(model, cf.freeze_modules, freeze_weights)

    # TODO: this should be handled in the encoder to be close where q_cells is defined
    if "q_cells" in cf.freeze_modules:
        model.encoder.q_cells.requires_grad = False
    if "q_aux" in cf.freeze_modules:
        if model.encoder.q_aux is not None:
            model.encoder.q_aux.requires_grad = False

    if with_ddp and not with_fsdp:
        # create DDP model if running without FSDP
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            broadcast_buffers=True,
            find_unused_parameters=cf.get("ddp_find_unused_parameters", True),
            gradient_as_bucket_view=True,
            bucket_cap_mb=512,
            static_graph=cf.get("ddp_static_graph", False),
        )

    elif with_ddp and with_fsdp:
        # with DDP *and() FSDP
        fsdp_kwargs = {
            "mp_policy": (
                MixedPrecisionPolicy(
                    param_dtype=get_dtype(cf.mixed_precision_dtype),
                    reduce_dtype=torch.float32,
                )
                if cf.with_mixed_precision
                else None
            ),
        }
        modules_to_shard = (
            MLP,
            MultiSelfAttentionHeadLocal,
            MultiSelfAttentionHead,
            MultiCrossAttentionHeadVarlen,
            MultiCrossAttentionHeadVarlenSlicedQ,
            MultiSelfAttentionHeadVarlen,
        )

        for module in model.encoder.ae_local_engine.ae_local_blocks.modules():
            if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                fully_shard(module, **fsdp_kwargs)

        for module in model.encoder.ae_local_global_engine.ae_adapter.modules():
            if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                fully_shard(module, **fsdp_kwargs)

        for module in model.encoder.ae_global_engine.ae_global_blocks.modules():
            if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                fully_shard(module, **fsdp_kwargs)

        if cf.get("diffusion", {}).get("enabled", False):
            model_fe_blocks = model.forecast_engine.net.fe_blocks
        else:
            model_fe_blocks = model.forecast_engine.fe_blocks
        for module in model_fe_blocks.modules():
            if isinstance(module, modules_to_shard):
                fully_shard(module, **fsdp_kwargs)

        for module in model.latent_heads.modules():
            if isinstance(module, modules_to_shard):
                # reshard_after_forward=False keeps FE parameters unsharded
                # during the multi-step rollout loop.
                # Needed for pushforward trick.
                fully_shard(module, reshard_after_forward=False, **fsdp_kwargs)

        for module in model.latent_heads.modules():
            if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                fully_shard(module, **fsdp_kwargs)

        if model.deep_ssl_fusion is not None:
            for module in model.deep_ssl_fusion.modules():
                if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                    fully_shard(module, **fsdp_kwargs)

        if model.deep_ssl_level_projections is not None:
            for module in model.deep_ssl_level_projections.modules():
                if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                    fully_shard(module, **fsdp_kwargs)

        full_precision_fsdp_kwargs = {
            "mp_policy": (
                MixedPrecisionPolicy(
                    param_dtype=torch.float32,
                    reduce_dtype=torch.float32,
                )
                if cf.with_mixed_precision
                else None
            ),
        }

        for module in model.target_token_engines.modules():
            if isinstance(module, modules_to_shard) and _has_trainable_params(module):
                fully_shard(module, **full_precision_fsdp_kwargs)

    if with_ddp and with_fsdp:
        fully_shard(model)
        for tensor in itertools.chain(model.parameters(), model.buffers()):
            assert tensor.device == torch.device("meta")

        # For reasons we do not yet fully understand, when using train continue in some
        # instances, FSDP2 does not register the forward_channels and forward_columns
        # functions in the embedding engine as forward functions. Thus, yielding a crash
        # because the input tensors are not converted to DTensors. This seems to primarily
        # occur during validation.
        for embed in model.encoder.embed_engine.embeds.values():
            torch.distributed.fsdp.register_fsdp_forward_method(embed, "forward")

    # complete initalization and load model if inference/continuing a run
    loaded_from_run_id = None
    chkpt_sources = CheckpointSources(cf)
    base = chkpt_sources.enabled.get("base", None)
    disabled = [name for name in chkpt_sources.entries if name not in chkpt_sources.enabled]
    if disabled and is_root():
        logger.info(f"load_chkpt: not loading disabled entries {disabled}.")
    if run_id_contd is not None and base is not None:
        raise ValueError(
            f"load_chkpt.base cannot be combined with loading run {run_id_contd}: it would replace "
            "all of that run's weights. Use the encoder/decoder/forecast_engine parts instead."
        )

    if run_id_contd is not None:
        if is_root():
            logger.info(f"Continuing run with id={run_id_contd} at mini_epoch {mini_epoch_contd}.")
        model = load_model(cf, model, device, run_id_contd, with_ddp, with_fsdp, mini_epoch_contd)
        loaded_from_run_id = run_id_contd

    if base is not None:
        run_id, mini_epoch = base["run_id"], base["mini_epoch"]
        if is_root():
            logger.info(f"Loading checkpoint from id={run_id} at mini_epoch {mini_epoch}.")
        model = load_model(cf, model, device, run_id, with_ddp, with_fsdp, mini_epoch)
        loaded_from_run_id = run_id
    elif loaded_from_run_id is None:
        if with_ddp and with_fsdp:
            model.to_empty(device="cuda")
            if with_fsdp:
                model.reset_parameters()

    # Reset specified modules when starting a new stage (e.g. pretrain -> finetune);
    # skip when resuming the same run.
    current_run_id = cf.general.run_id
    if loaded_from_run_id is not None and loaded_from_run_id != current_run_id:
        reset_modules = cf.get("reset_modules", "")
        if reset_modules:
            assert not with_fsdp, "reset_modules with FSDP-sharded parameters is not supported"
            # a parameter that is both reset and frozen would stay random forever
            check_reset_not_frozen(model, reset_modules)
            if is_root():
                logger.info(f"Resetting weights for modules matching: {reset_modules}")
            apply_fct_to_blocks(model, reset_modules, reset_weights)
            # each rank resets with its own RNG; sync to rank 0 like DDP does at wrap time
            broadcast_matching_params(model, reset_modules, src=0)

    if is_root():
        log_trainable_summary(model)

    # Overlay individual model parts from separate checkpoints.
    # This runs after the base load so it takes precedence for these weights.
    for part, prefixes in CheckpointSources.PART_PREFIXES.items():
        entry = chkpt_sources.enabled.get(part, None)
        if entry is not None:
            model = load_part_from_checkpoint(
                cf,
                model,
                device,
                entry["run_id"],
                with_ddp,
                with_fsdp,
                entry["mini_epoch"],
                prefixes=prefixes,
                part=part,
                cfg_key=f"load_chkpt.{part}",
            )

    # model params
    model_params = ModelParams(cf).create(cf)
    model_params.reset_parameters(cf)
    model_params = model_params.to(f"cuda:{cf.local_rank}")

    return model, model_params


def _strip_module_prefix(key: str) -> str:
    """Drop a single leading ``module.`` from a state_dict key, if present.

    Deliberately not ``key.replace("module.", "")``: that strips the substring anywhere in the
    path, so a genuine submodule named ``module`` would be corrupted.
    """
    return key[len("module.") :] if key.startswith("module.") else key


def _align_module_prefix(params: dict, model_sd) -> dict:
    """Match a checkpoint's ``module.`` key convention to the model's.

    A DDP-wrapped save carries a ``module.`` prefix that a bare model's state_dict lacks (and
    vice versa). Both load paths resolve parameters by exact name, so a mismatch means every
    lookup misses -- silently, in the sharded path, which skips non-matching names one by one
    and can end up loading nothing at all.
    """
    if not params:
        return params
    model_has_prefix = next(iter(model_sd)).split(".")[0] == "module"
    params_has_prefix = next(iter(params)).split(".")[0] == "module"
    if model_has_prefix and not params_has_prefix:
        return {"module." + k: v for k, v in params.items()}
    if not model_has_prefix and params_has_prefix:
        return {_strip_module_prefix(k): v for k, v in params.items()}
    return params


def load_model(cf, model, device, run_id: str, with_ddp: bool, with_fsdp: bool, mini_epoch: int):
    """Loads model state from checkpoint and checks for missing and unused keys.
    Args:
        run_id : model_id of the trained model
        mini_epoch : The mini_epoch to load.
    """

    path_run = get_path_model(cf, run_id=run_id)
    mini_epoch_id = (
        f"chkpt{mini_epoch:05d}" if mini_epoch != -1 and mini_epoch is not None else "latest"
    )
    filename = f"{run_id}_{mini_epoch_id}.chkpt"

    params = torch.load(
        path_run / filename, map_location=torch.device("cpu"), mmap=True, weights_only=True
    )

    is_model_sharded = with_ddp and with_fsdp
    if is_model_sharded:
        meta_sharded_sd = model.state_dict()
        params = _align_module_prefix(params, meta_sharded_sd)

        maybe_sharded_sd = {}
        for param_name, full_tensor in params.items():
            sharded_meta_param = meta_sharded_sd.get(param_name)
            if (
                sharded_meta_param is None
                or type(sharded_meta_param) is not torch.distributed.tensor.DTensor
            ):
                logger.warning(f"Parameter {param_name} from checkpoint not found in model.")
                continue
            sharded_tensor = distribute_tensor(
                full_tensor,
                sharded_meta_param.device_mesh,
                sharded_meta_param.placements,
            )
            # maybe_sharded_sd[param_name.replace("module.", "")] = nn.Parameter(sharded_tensor)
            maybe_sharded_sd[param_name] = torch.nn.Parameter(sharded_tensor)
        # choose `assign=True` for sharded model since we cannot call `copy_` on meta tensor
        mkeys, ukeys = model.load_state_dict(maybe_sharded_sd, strict=False, assign=True)

        # new network parts (e.g. for fine-tuning)
        if mkeys:
            # Get the unique parent modules for the missing parameters
            new_modules_to_init = {key.rsplit(".", 1)[0] for key in mkeys}

            # Find the highest-level "root" new modules to avoid redundant initializations
            root_new_modules = set()
            for path in sorted(list(new_modules_to_init)):
                if not any(path.startswith(root + ".") for root in root_new_modules):
                    root_new_modules.add(path)

            # Get all modules for quick lookup and initialize the new ones
            all_modules = dict(model.named_modules())
            for path in root_new_modules:
                if is_root():
                    logger.info(f"Initializing new module not found in checkpoint: {path}")
                module_to_init = all_modules[path]
                module_to_init.to_empty(device="cuda")
                module_to_init.reset_parameters()

    else:
        # fix mismatch between state_dict keys that can occur between interactive/non-interactive
        params = _align_module_prefix(params, model.state_dict())
        # load checkpoint
        mkeys, ukeys = model.load_state_dict(params, strict=False)
        model = model.to(device)

    # warn about difference in checkpoint and model
    if len(mkeys) == 0 and len(ukeys) == 0:
        logger.info(f"Checkpoint {filename} loaded successfully with all weights matching.")
    if len(mkeys) > 0:
        logger.warning(f"Missing keys when loading model: {mkeys}")
    if len(ukeys) > 0:
        logger.warning(f"Unused keys when loading model: {ukeys}")

    return model


class CheckpointSources:
    """The ``load_chkpt`` config block: where to load model weights from at the start of a run.

    ``base`` loads the full model; the parts ``encoder``, ``decoder`` and ``forecast_engine`` then
    overlay just their weights, so a model can be combined from different runs::

        load_chkpt:
          base: {run_id: abcd1234, mini_epoch: -1}  # mini_epoch -1 (default): latest
          encoder: {run_id: efgh5678, enabled: True}

    An entry is only loaded if ``enabled`` (default True), as for other config entries (e.g.
    losses). For runs started from an existing run (``train_continue``, ``inference``),
    ``load_merge_configs`` sets ``enabled: False`` for all inherited entries. To re-enable an
    entry, a job has to explicitly add ``enabled: True`` to its entry config.
    """

    # the parts, in loading order, with the top-level model modules they consist of
    PART_PREFIXES = {
        # stream embedders + ae_* engines + queries
        "encoder": ("encoder",),
        # physical decoder
        "decoder": ("embed_target_coords", "target_token_engines", "pred_heads"),
        # forecast engine
        "forecast_engine": ("forecast_engine",),
    }
    NAMES = ("base", *PART_PREFIXES)

    def __init__(self, cf):
        cfg = cf.get("load_chkpt", None) or {}

        # TODO: remove the legacy flat layout `load_chkpt: {run_id, mini_epoch, enabled}`
        flat_keys = ("run_id", "mini_epoch", "enabled")

        # catch misspelled names (e.g. `decoders`), which would otherwise silently be ignored
        unknown = [k for k in cfg if k not in (*self.NAMES, *flat_keys)]
        if unknown:
            raise ValueError(f"Unknown load_chkpt keys {unknown}; expected {list(self.NAMES)}.")
        if cfg.get("run_id", None) is not None:
            if cfg.get("base", None):
                raise ValueError("load_chkpt: give either `base` or `run_id`, not both.")
            cfg = {**cfg, "base": cfg}

        # the set entries by name, each as {run_id, mini_epoch, enabled} with defaults filled in
        self.entries = {}
        for name in self.NAMES:
            entry = cfg.get(name, None) or {}
            if entry.get("run_id", None) is not None:
                mini_epoch = entry.get("mini_epoch", None)
                self.entries[name] = {
                    "run_id": entry["run_id"],
                    "mini_epoch": -1 if mini_epoch is None else mini_epoch,
                    "enabled": bool(entry.get("enabled", True)),
                }
        # the entries to load
        self.enabled = {name: entry for name, entry in self.entries.items() if entry["enabled"]}


def load_part_from_checkpoint(
    cf,
    model,
    device,
    run_id: str,
    with_ddp: bool,
    with_fsdp: bool,
    mini_epoch,
    *,
    prefixes: tuple[str, ...],
    part: str,
    cfg_key: str,
    strict_missing: bool = False,
):
    """Overlay one named part of a model (``prefixes``) from another run's checkpoint.

    Filters the checkpoint to keys matching ``prefixes`` and loads them into ``model`` with
    ``strict=False`` (all other weights are left untouched); e.g. reusing a pretrained
    decoder/encoder together with a forecast engine that was trained separately (see
    load_model for the primary load). Shapes must already agree -- this overlays weights,
    it does not reshape anything.

    Args:
        run_id : run_id of the model providing the ``part`` weights
        mini_epoch : The mini_epoch to load. Default (-1) is the latest mini_epoch
        strict_missing : if True, raise instead of warn if the checkpoint lacks some of the 
            parameters of the ``part``. Use it for frozen parts, where these would stay random.
    """
    if is_root():
        logger.info(f"Loading {part} weights from id={run_id} at mini_epoch {mini_epoch}.")

    path_run = get_path_model(run_id=run_id)
    mini_epoch_id = (
        f"chkpt{mini_epoch:05d}" if mini_epoch != -1 and mini_epoch is not None else "latest"
    )
    filename = f"{run_id}_{mini_epoch_id}.chkpt"

    params = torch.load(
        path_run / filename, map_location=torch.device("cpu"), mmap=True, weights_only=True
    )

    part_params = {k: v for k, v in params.items() if _strip_module_prefix(k).startswith(prefixes)}

    if not part_params:
        msg = (
            f"{cfg_key}: no {part} weights (matching {prefixes}) found in "
            f"checkpoint {filename} (run_id={run_id}). Asking for a {part} overlay from a "
            f"checkpoint that has no {part} is always a misconfiguration."
        )
        raise RuntimeError(msg)

    # Align the "module." convention *before* either load path.
    model_sd = model.state_dict()
    num_matched = len(part_params)
    part_params = _align_module_prefix(part_params, model_sd)

    # Part parameters not in the checkpoint keep their random initialisation: fine for trainable
    # parts (e.g. a stream added in fine-tuning), an error with strict_missing.
    missing = [
        k for k in model_sd if _strip_module_prefix(k).startswith(prefixes) and k not in part_params
    ]
    if missing:
        msg = (
            f"{cfg_key}: {len(missing)} {part} parameters of the model are not in checkpoint "
            f"{filename} (run_id={run_id}) and keep their initialisation, e.g. {missing[:3]}."
        )
        if strict_missing:
            raise RuntimeError(msg)
        if is_root():
            logger.warning(msg)

    is_model_sharded = with_ddp and with_fsdp
    if is_model_sharded:
        meta_sharded_sd = model_sd
        maybe_sharded_sd = {}
        skipped = []
        for param_name, full_tensor in part_params.items():
            sharded_meta_param = meta_sharded_sd.get(param_name)
            if (
                sharded_meta_param is None
                or type(sharded_meta_param) is not torch.distributed.tensor.DTensor
            ):
                skipped.append(param_name)
                continue
            sharded_tensor = distribute_tensor(
                full_tensor,
                sharded_meta_param.device_mesh,
                sharded_meta_param.placements,
            )
            maybe_sharded_sd[param_name] = torch.nn.Parameter(sharded_tensor)
        if skipped and is_root():
            # one summary line, not one per parameter per rank -- the old per-param warning
            # produced thousands of lines and buried the "Loaded 0" that mattered.
            logger.warning(
                f"{cfg_key}: skipped {len(skipped)}/{num_matched} {part} parameters "
                f"(not found in model or not sharded), e.g. {skipped[:3]}."
            )
        _, ukeys = model.load_state_dict(maybe_sharded_sd, strict=False, assign=True)
        loaded = maybe_sharded_sd
    else:
        _, ukeys = model.load_state_dict(part_params, strict=False)
        model = model.to(device)
        loaded = part_params

    if not loaded:
        msg = (
            f"{cfg_key} matched {num_matched} {part} tensors in {filename} "
            f"(run_id={run_id}) but loaded none into the model -- this would silently train a "
            f"randomly initialised {part}. Checkpoint key: {next(iter(part_params))!r}; "
            f"model key: {next(iter(model_sd))!r}."
        )
        raise RuntimeError(msg)

    logger.info(
        f"Loaded {len(loaded)}/{num_matched} {part} tensors from checkpoint {filename} "
        f"(run_id={run_id})."
    )
    # ukeys = checkpoint keys absent in the model (missing ones are reported above)
    if len(ukeys) > 0:
        logger.warning(f"{part.capitalize()} keys from checkpoint not present in model: {ukeys}")

    return model


def get_model(cf: Config, training_mode: TrainingMode, dataset, overrides):
    """
    Create model

    cf :
    training_mode :
    dataset :
    """

    # TODO: how to avoid the dependence on dataset
    sources_size = dataset.get_sources_size()
    targets_num_channels = dataset.get_targets_num_channels()
    targets_coords_size = dataset.get_targets_coords_size()

    cf_with_overrides = merge_configs(cf, overrides)
    return Model(
        cf_with_overrides, sources_size, targets_num_channels, targets_coords_size
    ).create()
