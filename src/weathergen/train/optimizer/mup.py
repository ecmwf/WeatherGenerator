# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""
Maximal update parametrization (muP) for Adam: classification of parameters by width scaling.

Rules (Tensor Programs V, Yang et al. 2022, Table 3, Adam column), with width factor s and
base_fan_in = the fan_in at s = 1:

    class    fan_in  fan_out   lr multiplier             init (apply_mup_init, fresh runs)
    hidden   inf     inf       base_fan_in / fan_in      N(0, init_std^2 / fan_in)
    input    fin     inf       1                         N(0, init_std^2 / fan_in)
    output   inf     fin       base_fan_in / fan_in      std init_std sqrt(base_fan_in) / fan_in
                                                         (output_init "scaled") or zero
    vector   (biases, norm gains, learned tokens/pe)     1 N(0, vector_init_std^2), biases zero
    finite   fin     fin       1                         the model's own init

Parameters that are all zero in the model's init (e.g. AdaLN zero-init modulation) and norm
parameters keep their init.

The width keys are exactly the keys of mup.base_dims (their values at s = 1); the width factor is
s = value / base value, which must agree for all width keys (derive_width_scale); all multipliers
are 1 at s = 1.

Which dimensions are "infinite" (scale with width) is decided by shape comparison, like the `mup`
package's set_base_shapes: the model is built twice on the meta device, once from the current
config and once with all width keys multiplied by 2, and every dimension whose size changed is
infinite. Sizes are affine in s, so the size at the base width is extrapolated from the two builds
(exact also for e.g. concatenations of a width and a fixed dimension).

A config key that changes parameter shapes but is not a width key would silently make its
dimension "finite" (lr multiplier 1) although a fan_in scales with it. check_fixed_dims prevents
this at startup: every such integer key (found by doubling each key in a meta build) must be in
mup.base_dims or be declared, with its value, in mup.fixed_dims.

A parameter is a matrix if it is the `weight` of a module that maps fan_in -> fan_out with torch's
[fan_out, fan_in, ...] layout (Linear, Conv, Bilinear, EfficientBilinear; Embedding is
[fan_in, fan_out]). Everything else that is not a norm parameter or a bias (e.g. q_cells, pos_embed,
register tokens) is an embedding-like learned tensor and treated as a vector.

setup_mup is the entry point used by the trainer for parametrization "mup": classification, a log
summary and, on fresh runs, the muP init.
"""

import copy
import dataclasses
import logging
import math
import time
from collections import Counter

import torch
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

MUP_CLASSES = ("hidden", "input", "output", "vector", "finite")

_NORM_TYPES: tuple[type, ...] = (
    torch.nn.LayerNorm,
    torch.nn.GroupNorm,
    torch.nn.modules.batchnorm._NormBase,
)
if hasattr(torch.nn, "RMSNorm"):
    _NORM_TYPES = (*_NORM_TYPES, torch.nn.RMSNorm)

# Leading name components added by wrappers of the trained model. Only DDP (adds "module.") is used
# in this repo: FSDP2 (fully_shard) keeps parameter names, torch.compile is only applied to the
# flex attention functions and activation checkpointing uses torch.utils.checkpoint (no wrapper
# module). A name that still does not match raises in lookup_infos.
_WRAPPER_COMPONENTS = ("module",)


def norm_types() -> tuple[type, ...]:
    # local import: weathergen.model imports flash_attn, keep this module importable without it
    from weathergen.model.norms import RMSNorm

    return (*_NORM_TYPES, RMSNorm)


def canonical_param_name(name: str) -> str:
    """Strip leading wrapper components so names of the trained model match the meta builds."""
    parts = name.split(".")
    while len(parts) > 1 and parts[0] in _WRAPPER_COMPONENTS:
        parts = parts[1:]
    return ".".join(parts)


@dataclasses.dataclass
class ParamInfo:
    name: str
    shape: tuple[int, ...]
    cls: str  # one of MUP_CLASSES
    inf_dims: tuple[int, ...]  # dims that scale with width
    fan_in: int | None  # None for non-matrices
    base_fan_in: float | None
    lr_mult: float
    is_norm: bool
    is_bias: bool

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def _fan_dims(module: torch.nn.Module, pname: str, ndim: int):
    """(fan_in dims, fan_out dims) if the parameter is a matrix, else None."""
    if pname != "weight" or ndim < 2:
        return None
    if isinstance(module, torch.nn.Embedding):
        return (0,), (1,)
    # local import, see norm_types
    from weathergen.model.engines import EfficientBilinear

    if isinstance(
        module,
        torch.nn.Linear | torch.nn.Bilinear | torch.nn.modules.conv._ConvNd | EfficientBilinear,
    ):
        # torch layout [out, in, ...]; conv kernel dims are finite and do not change
        return tuple(range(1, ndim)), (0,)
    return None


def _width_key_paths(cf, key: str) -> list[str]:
    """Concrete config paths of a width key ("streams.*.<path>" applies to every stream)."""
    if key.startswith("streams.*."):
        sub = key.removeprefix("streams.*.")
        return [f"streams.{name}.{sub}" for name in cf.streams.keys()]
    return [key]


def width_keys(mup_cfg) -> dict[str, float]:
    """
    {dotted key: base value} of the width keys: the keys of mup.base_dims, which is nested like
    the config (e.g. {ae_global_dim_embed: 2048, diffusion: {latent_dim: 1024}}; stream keys as
    streams: {"*": {embed: {dim_embed: 256}}}).
    """

    def flatten(d, prefix=""):
        for key, val in d.items():
            if isinstance(val, dict) or OmegaConf.is_dict(val):
                yield from flatten(val, f"{prefix}{key}.")
            else:
                yield f"{prefix}{key}", val

    return dict(flatten(mup_cfg.get("base_dims", None) or {}))


def scale_width_config(cf, factor: float, keys):
    """Copy of cf with every width key multiplied by factor (null/missing keys unchanged)."""
    cf = copy.deepcopy(cf)
    for key in keys:
        for path in _width_key_paths(cf, key):
            val = OmegaConf.select(cf, path, default=None)
            if val is None:
                continue
            new = val * factor
            assert float(new).is_integer(), f"{path}={val} * {factor} is not an integer"
            OmegaConf.update(cf, path, int(new), merge=False)
    return cf


def derive_width_scale(cf, mup_cfg) -> float:
    """
    Width factor s of cf: value / base value for every (non-null) width key (see width_keys).
    All ratios must agree. Without base_dims s = 1 (the config is the base).
    """
    base_dims = width_keys(mup_cfg)
    if not base_dims:
        return 1.0

    ratios = {}
    for key, base in base_dims.items():
        for path in _width_key_paths(cf, key):
            val = OmegaConf.select(cf, path, default=None)
            if val is not None:
                ratios[path] = val / base
    if not ratios:
        raise ValueError(f"None of the width keys {list(base_dims)} is set in the config.")
    scale = next(iter(ratios.values()))
    if any(not math.isclose(r, scale, rel_tol=1e-9) for r in ratios.values()):
        raise ValueError(
            "Width keys are not scaled by a common factor relative to mup.base_dims: "
            + ", ".join(f"{k}: x{v:.6g}" for k, v in ratios.items())
        )
    return scale


def _build_meta(cf, dataset_sizes):
    # local import, see norm_types
    from weathergen.model.model import Model

    sources_size, targets_num_channels, targets_coords_size = dataset_sizes
    with torch.device("meta"):
        return Model(cf, sources_size, targets_num_channels, targets_coords_size).create()


# top-level config sections that do not configure the model
_NON_MODEL_SECTIONS = (
    "training_config",
    "validation_config",
    "test_config",
    "data_loading",
    "train_logging",
    "general",
)


def _int_config_keys(cf) -> dict[str, int]:
    """{dotted path: value} of all integer (not bool) config values outside _NON_MODEL_SECTIONS."""

    def walk(node, prefix):
        for key in node.keys():
            if OmegaConf.is_missing(node, key):
                continue
            val = node[key]
            path = f"{prefix}{key}"
            if OmegaConf.is_dict(val):
                yield from walk(val, f"{path}.")
            elif isinstance(val, int) and not isinstance(val, bool):
                yield path, val

    return {k: v for k, v in walk(cf, "") if k.split(".")[0] not in _NON_MODEL_SECTIONS}


def shape_affecting_keys(cf, dataset_sizes, exclude=()) -> dict[str, int]:
    """
    {dotted path: value} of the integer config keys (not in exclude) whose doubling changes the
    shape of a parameter that exists in both models, probed with one meta build per key. Keys that
    only add or remove parameters (numbers of blocks, layers, tokens, ensemble members) are not
    reported: they change no fan_in or fan_out. A key whose doubled build fails is reported.
    """
    with torch.random.fork_rng(devices=[]):
        ref = {n: tuple(p.shape) for n, p in _build_meta(cf, dataset_sizes).named_parameters()}
        found = {}
        for path, value in _int_config_keys(cf).items():
            if path in exclude:
                continue
            probe = copy.deepcopy(cf)
            OmegaConf.update(probe, path, 2 * value if value > 0 else 1, merge=False)
            try:
                model = _build_meta(probe, dataset_sizes)
            except Exception:
                found[path] = value
                continue
            shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
            if any(n in shapes and shapes[n] != shape for n, shape in ref.items()):
                found[path] = value
    return found


def check_fixed_dims(cf, dataset_sizes, mup_cfg) -> dict[str, int]:
    """
    Raise unless every shape-affecting integer config key (see shape_affecting_keys) is either a
    width key (in mup.base_dims, scaled with s) or declared in mup.fixed_dims ({concrete dotted
    path: value}, e.g. "streams.ERA5.embed.dim_embed": 256) with the value of this run. Returns
    the probed keys.
    """
    scaled = {path for key in width_keys(mup_cfg) for path in _width_key_paths(cf, key)}
    found = shape_affecting_keys(cf, dataset_sizes, exclude=scaled)
    fixed = OmegaConf.to_container(OmegaConf.create(mup_cfg.get("fixed_dims", None) or {}))
    problems = []
    for path, value in found.items():
        if path not in fixed:
            problems.append(
                f"{path}={value} changes parameter shapes but is neither a width key (add it to "
                "mup.base_dims) nor declared in mup.fixed_dims"
            )
        elif fixed[path] != value:
            problems.append(f"{path}={value} but mup.fixed_dims declares {fixed[path]}")
    if problems:
        raise ValueError(
            "muP needs every dimension to be either scaled with the width or fixed:\n  "
            + "\n  ".join(problems)
        )
    return found


def classify_model_params(cf, dataset_sizes, mup_cfg) -> dict[str, ParamInfo]:
    """
    Classify every parameter of the model built from cf into MUP_CLASSES and compute its muP lr
    multiplier. Keyed by canonical parameter name (see canonical_param_name).

    dataset_sizes: (sources_size, targets_num_channels, targets_coords_size), as given to Model.
    mup_cfg: training_config.optimizer.mup (base_dims).
    """
    keys = tuple(width_keys(mup_cfg))
    assert keys, "mup.base_dims is empty: no width keys to classify the parameters by"
    # position of the base width (s = 1) relative to the current one, in units of the current width
    r = 1.0 / derive_width_scale(cf, mup_cfg)

    # the meta builds must not advance the CPU RNG (keeps sp runs bit-identical)
    with torch.random.fork_rng(devices=[]):
        model = _build_meta(cf, dataset_sizes)
        model_2x = _build_meta(scale_width_config(cf, 2, keys), dataset_sizes)
    shapes_2x = {n: tuple(p.shape) for n, p in model_2x.named_parameters()}
    norm_types_ = norm_types()

    infos: dict[str, ParamInfo] = {}
    for name, p in model.named_parameters():
        shape = tuple(p.shape)
        assert name in shapes_2x and len(shapes_2x[name]) == len(shape), (
            f"Parameter {name} differs in structure between width builds; "
            "only dims (not the set of parameters) may change with width."
        )
        shape_2x = shapes_2x[name]
        inf_dims = tuple(i for i, (a, b) in enumerate(zip(shape, shape_2x, strict=True)) if a != b)

        mod_name, _, pname = name.rpartition(".")
        module = model.get_submodule(mod_name)
        is_norm = isinstance(module, norm_types_)
        is_bias = pname == "bias"
        fan = None if is_norm else _fan_dims(module, pname, len(shape))

        fan_in = base_fan_in = None
        lr_mult = 1.0
        if fan is None:
            if len(inf_dims) > 1:
                raise ValueError(
                    f"Parameter {name} {shape} has {len(inf_dims)} width dims but is not a "
                    f"weight of a known matrix module ({type(module).__name__}); add it to "
                    "_fan_dims so its fan_in is known."
                )
            cls = "vector"
        else:
            in_dims, out_dims = fan
            inf_in = any(i in inf_dims for i in in_dims)
            inf_out = any(i in inf_dims for i in out_dims)
            cls = {
                (True, True): "hidden",
                (False, True): "input",
                (True, False): "output",
                (False, False): "finite",
            }[(inf_in, inf_out)]
            fan_in = math.prod(shape[i] for i in in_dims)
            # sizes are affine in s: d(s) = d1 + (d2 - d1) * (s / s1 - 1)
            base_fan_in = math.prod(
                shape[i] + (shape_2x[i] - shape[i]) * (r - 1.0) for i in in_dims
            )
            assert base_fan_in > 0, f"{name}: non-positive base fan_in {base_fan_in}"
            if cls in ("hidden", "output"):
                lr_mult = base_fan_in / fan_in

        infos[name] = ParamInfo(
            name, shape, cls, inf_dims, fan_in, base_fan_in, lr_mult, is_norm, is_bias
        )
    return infos


def lookup_infos(model: torch.nn.Module, infos: dict[str, ParamInfo]):
    """[(canonical name, param, ParamInfo)] for every parameter of the (possibly wrapped) model."""
    out = []
    missing = []
    for name, p in model.named_parameters():
        name_c = canonical_param_name(name)
        info = infos.get(name_c)
        if info is None:
            missing.append(name)
            continue
        assert tuple(p.shape) == info.shape, (name, tuple(p.shape), info.shape)
        out.append((name_c, p, info))
    if missing:
        raise KeyError(f"No muP classification for parameters {missing[:10]} ...")
    return out


def summarize_classes(infos: dict[str, ParamInfo], num_examples: int = 3) -> str:
    """Counts (tensors, numel) and example names per class, for logging."""
    tensors, numel, examples = Counter(), Counter(), {c: [] for c in MUP_CLASSES}
    for info in infos.values():
        tensors[info.cls] += 1
        numel[info.cls] += info.numel
        if len(examples[info.cls]) < num_examples:
            examples[info.cls].append(f"{info.name}{list(info.shape)}")
    lines = []
    for c in MUP_CLASSES:
        lines.append(
            f"  {c:7s}: {tensors[c]:5d} tensors, {numel[c]:>12,d} params, e.g. "
            + ", ".join(examples[c])
        )
    n_norm = sum(i.is_norm for i in infos.values())
    n_bias = sum(i.is_bias for i in infos.values())
    lines.append(f"  (norm params: {n_norm} tensors, biases: {n_bias} tensors)")
    return "\n".join(lines)


OUTPUT_INITS = ("scaled", "zero")


def _shared_seed() -> int:
    """A random seed drawn on rank 0 and broadcast, so all ranks draw the same init."""
    seed = torch.randint(0, 2**62, (1,), dtype=torch.int64)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        backend = torch.distributed.get_backend()
        device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else "cpu"
        seed = seed.to(device)
        torch.distributed.broadcast(seed, src=0)
    return int(seed.item())


def mup_init_std(info: ParamInfo, init_std: float, vector_init_std: float, output_init: str):
    """std of the muP init of a parameter (0 for zero init), None to keep the model's init."""
    if info.is_norm or info.cls == "finite":
        return None
    if info.is_bias:
        return 0.0
    if info.cls in ("hidden", "input"):
        return init_std / math.sqrt(info.fan_in)
    if info.cls == "output":
        if output_init == "zero":
            return 0.0
        return init_std * math.sqrt(info.base_fan_in) / info.fan_in
    return vector_init_std


@torch.no_grad()
def apply_mup_init(
    model: torch.nn.Module,
    infos: dict[str, ParamInfo],
    init_std: float = 1.0,
    vector_init_std: float = 0.02,
    output_init: str = "scaled",
) -> tuple[Counter, dict[str, tuple[str, str]]]:
    """
    Re-initialise the parameters of a fresh muP run (see the module docstring). Kept with the
    model's own init are: finite-class and norm parameters, parameters that are all zero in that
    init (AdaLN-zero modulation, zero-initialised position embeddings, padding) and parameters
    that are not trainable (structural values, not learned; buffers are not touched at all).

    Every tensor is drawn in full on CPU from a generator seeded with a seed shared by all ranks
    (and the parameter's index), then copied into the parameter (its local shard for FSDP
    DTensors), so all ranks hold the same weights without further communication.
    Returns counts keyed by (class, action) and {canonical name: (class, action)}, action one of
    "normal", "zero", "kept_zero", "kept_frozen", "kept".
    """
    from torch.distributed.tensor import DTensor, distribute_tensor

    assert output_init in OUTPUT_INITS, f"unknown mup.output_init {output_init}"
    seed = _shared_seed()
    counts, actions = Counter(), {}

    def record(name, info, action):
        counts[(info.cls, action)] += 1
        actions[name] = (info.cls, action)

    for index, (name, p, info) in enumerate(lookup_infos(model, infos)):
        std = mup_init_std(info, init_std, vector_init_std, output_init)
        if std is None:
            record(name, info, "kept")
            continue
        if not p.requires_grad:
            record(name, info, "kept_frozen")
            continue
        full = p.full_tensor() if isinstance(p, DTensor) else p
        if bool((full == 0).all()):
            record(name, info, "kept_zero")
            continue
        if std == 0.0:
            value = torch.zeros(info.shape)
        else:
            generator = torch.Generator().manual_seed(seed + index)
            value = torch.randn(info.shape, generator=generator) * std
        value = value.to(device=p.device, dtype=p.dtype)
        if isinstance(p, DTensor):
            value = distribute_tensor(value, p.device_mesh, p.placements, src_data_rank=None)
            p.to_local().copy_(value.to_local())
        else:
            p.copy_(value)
        record(name, info, "zero" if std == 0.0 else "normal")
    return counts, actions


def _log_init_actions(actions: dict[str, tuple[str, str]]):
    """Audit trail of apply_mup_init: all tensors of the vector class with their action, and the
    names of all kept (not re-drawn) tensors of the other classes."""
    vector = {n: a for n, (c, a) in actions.items() if c == "vector"}
    biases = [n for n, a in vector.items() if a == "zero" and n.endswith("bias")]
    logger.info(f"muP init, vector class ({len(vector)} tensors, {len(biases)} biases zeroed):")
    for name, action in vector.items():
        if name not in biases:
            logger.info(f"  {name}: {action}")
    for action in ("kept_frozen", "kept_zero"):
        names = [n for n, (c, a) in actions.items() if a == action and c != "vector"]
        logger.info(f"muP init, class != vector, {action}: {names}")


def setup_mup(model, cf, dataset_sizes, is_fresh: bool) -> dict[str, ParamInfo]:
    """
    muP setup of a run with parametrization "mup": check that every shape-affecting dimension is
    scaled or declared fixed, classify the parameters (meta builds from cf), log the class summary
    and, on a fresh run, apply the muP init to the (wrapped) model. Call it on every rank, after
    the DDP/FSDP wrap and before EMA / teacher copies are made. Returns the classification (keyed
    by canonical parameter name) for the optimizer.
    """
    from weathergen.utils.distributed import is_root

    mup_cfg = cf.training_config.optimizer.get("mup", {}) or {}
    if not mup_cfg.get("base_dims", None):
        raise ValueError(
            "parametrization mup needs training_config.optimizer.mup.base_dims (the width "
            "keys' values at width factor 1) to derive the width factor."
        )
    t0 = time.time()
    probed = check_fixed_dims(cf, dataset_sizes, mup_cfg)
    if is_root():
        logger.info(
            f"muP width check passed ({time.time() - t0:.1f} s): width keys "
            f"{list(width_keys(mup_cfg))}, fixed shape-affecting keys {probed}"
        )
    infos = classify_model_params(cf, dataset_sizes, mup_cfg)
    if is_root():
        logger.info(
            "Parameter classification by width scaling "
            f"(width factor s={derive_width_scale(cf, mup_cfg):.6g}):\n" + summarize_classes(infos)
        )

    if is_fresh:
        if cf.ae_local_queries_per_cell:
            raise NotImplementedError(
                "muP init with ae_local_queries_per_cell would overwrite the cell metadata "
                "stored in q_cells"
            )
        init_args = {
            "init_std": float(mup_cfg.get("init_std", 1.0)),
            "vector_init_std": float(mup_cfg.get("vector_init_std", 0.02)),
            "output_init": mup_cfg.get("output_init", "scaled"),
        }
        counts, actions = apply_mup_init(model, infos, **init_args)
        if is_root():
            logger.info(f"muP init {init_args} (tensors):")
            for (cls, action), n in sorted(counts.items()):
                logger.info(f"  {cls:7s} {action:10s} {n}")
            _log_init_actions(actions)
    return infos
