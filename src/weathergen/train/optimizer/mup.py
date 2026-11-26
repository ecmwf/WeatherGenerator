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

The width factor s is derived from mup.base_dims (the width keys' values at s = 1):
s = value / base value, which must agree for all width keys (derive_width_scale); all multipliers
are 1 at s = 1.

Which dimensions are "infinite" (scale with width) is decided by shape comparison, like the `mup`
package's set_base_shapes: the model is built twice on the meta device, once from the current
config and once with all width keys (WIDTH_KEYS) multiplied by 2, and every dimension whose size
changed is infinite. Sizes are affine in s, so the size at the base width is extrapolated from the
two builds (exact also for e.g. concatenations of a width and a fixed dimension).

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
from collections import Counter

import torch
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

# Config keys that are scaled together by the width factor s. "streams.*.<path>" applies to every
# stream. Keys that are unset or null are skipped. Must match what a width sweep actually scales,
# otherwise dims are misclassified (see config/scaling_laws/).
DEFAULT_WIDTH_KEYS = (
    "ae_global_dim_embed",
    "ae_local_dim_embed",
    "diffusion.latent_dim",
)

MUP_CLASSES = ("hidden", "input", "output", "vector", "finite")

_NORM_TYPES: tuple[type, ...] = (
    torch.nn.LayerNorm,
    torch.nn.GroupNorm,
    torch.nn.modules.batchnorm._NormBase,
)
if hasattr(torch.nn, "RMSNorm"):
    _NORM_TYPES = (*_NORM_TYPES, torch.nn.RMSNorm)

# prefixes/infixes added by wrappers (DDP, torch.compile, activation checkpointing, FSDP1)
_WRAPPER_INFIXES = (
    "module.",
    "_orig_mod.",
    "_checkpoint_wrapped_module.",
    "_fsdp_wrapped_module.",
)


def norm_types() -> tuple[type, ...]:
    # local import: weathergen.model imports flash_attn, keep this module importable without it
    from weathergen.model.norms import RMSNorm

    return (*_NORM_TYPES, RMSNorm)


def canonical_param_name(name: str) -> str:
    """Strip wrapper prefixes so names of the trained (wrapped) model match the meta builds."""
    for infix in _WRAPPER_INFIXES:
        name = name.replace(infix, "")
    return name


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


def scale_width_config(cf, factor: float, width_keys=DEFAULT_WIDTH_KEYS):
    """Copy of cf with every width key multiplied by factor (null/missing keys unchanged)."""
    cf = copy.deepcopy(cf)
    for key in width_keys:
        if key.startswith("streams.*."):
            sub = key.removeprefix("streams.*.")
            paths = [f"streams.{name}.{sub}" for name in cf.streams.keys()]
        else:
            paths = [key]
        for path in paths:
            val = OmegaConf.select(cf, path, default=None)
            if val is None:
                continue
            new = val * factor
            assert float(new).is_integer(), f"{path}={val} * {factor} is not an integer"
            OmegaConf.update(cf, path, int(new), merge=False)
    return cf


def _width_key_paths(cf, key: str) -> list[str]:
    if key.startswith("streams.*."):
        sub = key.removeprefix("streams.*.")
        return [f"streams.{name}.{sub}" for name in cf.streams.keys()]
    return [key]


def derive_width_scale(cf, mup_cfg, width_keys=None) -> float:
    """
    Width factor s of cf: value / base value for every (non-null) width key, with base values
    from mup_cfg.base_dims (nested like the config, e.g. {ae_global_dim_embed: 2048,
    diffusion: {latent_dim: 1024}}; stream keys as streams: {"*": {embed: {dim_embed: 256}}}).
    All ratios must agree. Without base_dims s = 1 (the config is the base).
    """
    width_keys = tuple(width_keys or mup_cfg.get("width_keys", None) or DEFAULT_WIDTH_KEYS)
    base_dims = mup_cfg.get("base_dims", None)
    if not base_dims:
        return 1.0

    ratios = {}
    for key in width_keys:
        base = OmegaConf.select(OmegaConf.create(base_dims), key, default=None)
        for path in _width_key_paths(cf, key):
            val = OmegaConf.select(cf, path, default=None)
            if val is None:
                continue
            if base is None:
                raise ValueError(
                    f"Width key {path}={val} has no base value in mup.base_dims; add {key}."
                )
            ratios[path] = val / base
    if not ratios:
        raise ValueError(f"None of the width keys {width_keys} is set in the config.")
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


def classify_model_params(cf, dataset_sizes, mup_cfg=None, width_keys=None) -> dict[str, ParamInfo]:
    """
    Classify every parameter of the model built from cf into MUP_CLASSES and compute its muP lr
    multiplier. Keyed by canonical parameter name (see canonical_param_name).

    dataset_sizes: (sources_size, targets_num_channels, targets_coords_size), as given to Model.
    mup_cfg: training_config.optimizer.mup (base_dims, width_keys).
    """
    mup_cfg = mup_cfg if mup_cfg is not None else {}
    width_keys = tuple(width_keys or mup_cfg.get("width_keys", None) or DEFAULT_WIDTH_KEYS)
    # position of the base width (s = 1) relative to the current one, in units of the current width
    r = 1.0 / derive_width_scale(cf, mup_cfg, width_keys)

    # the meta builds must not advance the CPU RNG (keeps sp runs bit-identical)
    with torch.random.fork_rng(devices=[]):
        model = _build_meta(cf, dataset_sizes)
        model_2x = _build_meta(scale_width_config(cf, 2, width_keys), dataset_sizes)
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
    """[(param, ParamInfo)] for every parameter of the (possibly wrapped) trained model."""
    out = []
    missing = []
    for name, p in model.named_parameters():
        info = infos.get(canonical_param_name(name))
        if info is None:
            missing.append(name)
            continue
        assert tuple(p.shape) == info.shape, (name, tuple(p.shape), info.shape)
        out.append((p, info))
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
) -> Counter:
    """
    Re-initialise the parameters of a fresh muP run (see the module docstring); finite-class
    and norm parameters, and parameters that are all zero in the model's init, are kept.

    Every tensor is drawn in full on CPU from a generator seeded with a seed shared by all ranks
    (and the parameter's index), then copied into the parameter (its local shard for FSDP
    DTensors), so all ranks hold the same weights without further communication.
    Returns counts keyed by (class, action), action one of "normal", "zero", "kept_zero", "kept".
    """
    from torch.distributed.tensor import DTensor, distribute_tensor

    assert output_init in OUTPUT_INITS, f"unknown mup.output_init {output_init}"
    seed = _shared_seed()
    counts = Counter()
    for index, (p, info) in enumerate(lookup_infos(model, infos)):
        std = mup_init_std(info, init_std, vector_init_std, output_init)
        if std is None:
            counts[(info.cls, "kept")] += 1
            continue
        full = p.full_tensor() if isinstance(p, DTensor) else p
        if bool((full == 0).all()):
            counts[(info.cls, "kept_zero")] += 1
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
        counts[(info.cls, "zero" if std == 0.0 else "normal")] += 1
    return counts


def setup_mup(model, cf, dataset_sizes, is_fresh: bool) -> dict[str, ParamInfo]:
    """
    muP setup of a run with parametrization "mup": classify the parameters (meta builds from cf),
    log the class summary and, on a fresh run, apply the muP init to the (wrapped) model. Call it
    on every rank, after the DDP/FSDP wrap and before EMA / teacher copies are made. Returns the
    classification (keyed by canonical parameter name) for the optimizer.
    """
    from weathergen.utils.distributed import is_root

    mup_cfg = cf.training_config.optimizer.get("mup", {}) or {}
    if not mup_cfg.get("base_dims", None):
        raise ValueError(
            "parametrization mup needs training_config.optimizer.mup.base_dims (the width "
            "keys' values at width factor 1) to derive the width factor."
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
        counts = apply_mup_init(model, infos, **init_args)
        if is_root():
            logger.info(f"muP init {init_args} (tensors):")
            for (cls, action), n in sorted(counts.items()):
                logger.info(f"  {cls:7s} {action:10s} {n}")
    return infos
