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
base_fan_in = the fan_in at s = base_width_scale:

    class    fan_in  fan_out   lr multiplier             init std (mup.init / readout_init "mup")
    hidden   inf     inf       base_fan_in / fan_in      ~ 1/sqrt(fan_in)
    input    fin     inf       1                         independent of width
    output   inf     fin       base_fan_in / fan_in      ~ 1/fan_in (var 1/fan_in^2)
    vector   (biases, norm gains, learned tokens/pe)     1 unchanged
    finite   fin     fin       1                         unchanged (does not scale with width)

Every init rule is normalised to equal the model's own init at the base width (see apply_mup_init).

The width factor s is derived from mup.base_dims (the width keys' values at s = 1):
s = value / base value, which must agree for all width keys (derive_width_scale).

Which dimensions are "infinite" (scale with width) is decided by shape comparison, like the `mup`
package's set_base_shapes: the model is built twice on the meta device, once from the current
config and once with all width keys (WIDTH_KEYS) multiplied by 2, and every dimension whose size
changed is infinite. Sizes are affine in s, so the size at the base width is extrapolated from the
two builds (exact also for e.g. concatenations of a width and a fixed dimension).

A parameter is a matrix if it is the `weight` of a module that maps fan_in -> fan_out with torch's
[fan_out, fan_in, ...] layout (Linear, Conv, Bilinear, EfficientBilinear; Embedding is
[fan_in, fan_out]). Everything else that is not a norm parameter or a bias (e.g. q_cells, pos_embed,
register tokens) is an embedding-like learned tensor and treated as a vector.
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


def _norm_types() -> tuple[type, ...]:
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
    fan_out: int | None = None
    base_fan_out: float | None = None
    # last torch.nn.init call on the tensor during model construction: (function name, mode),
    # None if it was not initialised through torch.nn.init (see InitRecorder)
    init_rule: tuple[str, str | None] | None = None

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def _fan_dims(module: torch.nn.Module, pname: str, ndim: int):
    """(fan_in dims, fan_out dims) if the parameter is a matrix, else None."""
    if pname != "weight" or ndim < 2:
        return None
    if isinstance(module, torch.nn.Embedding):
        return (0,), (1,)
    # local import, see _norm_types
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
    All ratios must agree. An explicit mup_cfg.width_scale must match the derived one; without
    base_dims it is used as is, without either s = 1 (the config is the base).
    """
    width_keys = tuple(width_keys or mup_cfg.get("width_keys", None) or DEFAULT_WIDTH_KEYS)
    explicit = mup_cfg.get("width_scale", None)
    base_dims = mup_cfg.get("base_dims", None)
    if not base_dims:
        return 1.0 if explicit is None else float(explicit)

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
    if explicit is not None and not math.isclose(float(explicit), scale, rel_tol=1e-9):
        raise ValueError(
            f"mup.width_scale={explicit} does not match the width derived from mup.base_dims "
            f"({scale:.6g})."
        )
    return scale


_INIT_FNS = (
    "kaiming_uniform_",
    "kaiming_normal_",
    "xavier_uniform_",
    "xavier_normal_",
    "normal_",
    "uniform_",
    "trunc_normal_",
    "zeros_",
    "ones_",
    "constant_",
    "eye_",
    "dirac_",
    "orthogonal_",
    "sparse_",
)


class InitRecorder:
    """
    Records, while active, the last torch.nn.init call on every tensor (outermost call only):
    rules[id(t)] = (t, (function name, mode)). mode is kaiming's mode ("fan_in" / "fan_out").
    The tensor is kept referenced so that ids are not reused.
    """

    def __init__(self):
        self.rules: dict[int, tuple[torch.Tensor, tuple[str, str | None]]] = {}
        self._orig = {}
        self._depth = 0

    def __enter__(self):
        init = torch.nn.init
        for fname in _INIT_FNS:
            fn = getattr(init, fname, None)
            if fn is None:
                continue
            self._orig[fname] = fn
            setattr(init, fname, self._wrap(fname, fn))
        return self

    def _wrap(self, fname, fn):
        def wrapped(tensor, *args, **kwargs):
            if self._depth == 0:
                mode = None
                if fname.startswith("kaiming"):
                    mode = kwargs.get("mode", args[1] if len(args) > 1 else "fan_in")
                self.rules[id(tensor)] = (tensor, (fname, mode))
            self._depth += 1
            try:
                return fn(tensor, *args, **kwargs)
            finally:
                self._depth -= 1

        return wrapped

    def __exit__(self, *exc):
        for fname, fn in self._orig.items():
            setattr(torch.nn.init, fname, fn)
        return False

    def rule_of(self, p: torch.Tensor):
        entry = self.rules.get(id(p))
        return entry[1] if entry is not None and entry[0] is p else None


def _build_meta(cf, dataset_sizes):
    # local import, see _norm_types
    from weathergen.model.model import Model

    sources_size, targets_num_channels, targets_coords_size = dataset_sizes
    with torch.device("meta"):
        return Model(cf, sources_size, targets_num_channels, targets_coords_size).create()


def classify_model_params(
    cf, dataset_sizes, mup_cfg=None, width_keys=None, fsdp_init=False
) -> dict[str, ParamInfo]:
    """
    Classify every parameter of the model built from cf into MUP_CLASSES and compute its muP lr
    multiplier and init rule. Keyed by canonical parameter name (see canonical_param_name).

    dataset_sizes: (sources_size, targets_num_channels, targets_coords_size), as given to Model.
    mup_cfg: training_config.optimizer.mup (base_dims / width_scale, base_width_scale, width_keys).
    fsdp_init: the trained model is initialised as in init_model_and_shard's FSDP path (built on
        meta, then model.reset_parameters()), which replaces the init of Linear layers.
    """
    mup_cfg = mup_cfg if mup_cfg is not None else {}
    width_keys = tuple(width_keys or mup_cfg.get("width_keys", None) or DEFAULT_WIDTH_KEYS)
    width_scale = derive_width_scale(cf, mup_cfg, width_keys)
    base_width_scale = float(mup_cfg.get("base_width_scale", 1.0))
    # position of the base width relative to the current one, in units of the current width
    r = base_width_scale / width_scale

    # the meta builds must not advance the CPU RNG (keeps sp runs bit-identical)
    with torch.random.fork_rng(devices=[]):
        with InitRecorder() as recorder:
            model = _build_meta(cf, dataset_sizes)
            if fsdp_init:
                model.reset_parameters()
        model_2x = _build_meta(scale_width_config(cf, 2, width_keys), dataset_sizes)
    shapes_2x = {n: tuple(p.shape) for n, p in model_2x.named_parameters()}
    norm_types = _norm_types()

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
        is_norm = isinstance(module, norm_types)
        is_bias = pname == "bias"
        fan = None if is_norm else _fan_dims(module, pname, len(shape))

        fan_in = base_fan_in = fan_out = base_fan_out = None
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
            fan_out = math.prod(shape[i] for i in out_dims)

            # sizes are affine in s: d(s) = d1 + (d2 - d1) * (s / s1 - 1)
            def base_size(dims, shape=shape, shape_2x=shape_2x):
                return math.prod(shape[i] + (shape_2x[i] - shape[i]) * (r - 1.0) for i in dims)

            base_fan_in, base_fan_out = base_size(in_dims), base_size(out_dims)
            assert base_fan_in > 0, f"{name}: non-positive base fan_in {base_fan_in}"
            if cls in ("hidden", "output"):
                lr_mult = base_fan_in / fan_in

        infos[name] = ParamInfo(
            name,
            shape,
            cls,
            inf_dims,
            fan_in,
            base_fan_in,
            lr_mult,
            is_norm,
            is_bias,
            fan_out,
            base_fan_out,
            recorder.rule_of(p),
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


def _init_std_scale(rule, fan_in: float, fan_out: float) -> float | None:
    """Width-dependent part of an init rule's std, None if the rule is not rescalable."""
    name, mode = rule
    if name in ("kaiming_uniform_", "kaiming_normal_"):
        return (fan_in if mode == "fan_in" else fan_out) ** -0.5
    if name in ("xavier_uniform_", "xavier_normal_"):
        return (fan_in + fan_out) ** -0.5
    if name in ("normal_", "uniform_", "trunc_normal_"):
        return 1.0  # fixed std
    return None  # zeros / ones / constant (stay as they are), orthogonal etc.


def mup_init_factor(info: ParamInfo) -> float | None:
    """
    Factor that turns the model's init of a matrix into the muP init, equal to the model's own
    init at the base width: target std = std_init(base) * {input: 1, hidden: sqrt(fan_in_b /
    fan_in), output: fan_in_b / fan_in}. None if the init rule is unknown or not rescalable.
    """
    if info.cls not in ("input", "hidden", "output") or info.init_rule is None:
        return None
    std_base = _init_std_scale(info.init_rule, info.base_fan_in, info.base_fan_out)
    std_cur = _init_std_scale(info.init_rule, info.fan_in, info.fan_out)
    if std_base is None:
        return None
    width = {
        "input": 1.0,
        "hidden": math.sqrt(info.base_fan_in / info.fan_in),
        "output": info.base_fan_in / info.fan_in,
    }[info.cls]
    return std_base * width / std_cur


@torch.no_grad()
def apply_mup_init(
    model: torch.nn.Module, infos: dict[str, ParamInfo], init: str = "mup", readout: str = "mup"
) -> Counter:
    """
    Rescale the init of a fresh muP run in place (zeros stay zeros; unchanged at the base width).

    init: "mup" | "sp" for the input and hidden classes; readout: "mup" | "sp" | "zero" for the
    output class. Returns counts keyed by (class, init function, action) with action one of
    "rescaled", "unchanged" (factor 1), "not_rescalable" (zeros/constant/unknown init), "zeroed".
    """
    assert init in ("sp", "mup"), f"unknown mup.init {init}"
    assert readout in ("sp", "mup", "zero"), f"unknown mup.readout_init {readout}"
    counts = Counter()
    for p, info in lookup_infos(model, infos):
        if info.cls not in ("input", "hidden", "output"):
            continue
        mode = readout if info.cls == "output" else init
        if mode == "sp":
            continue
        rule = info.init_rule[0] if info.init_rule is not None else "unknown"
        if mode == "zero":
            p.zero_()
            counts[(info.cls, rule, "zeroed")] += 1
            continue
        factor = mup_init_factor(info)
        if factor is None:
            counts[(info.cls, rule, "not_rescalable")] += 1
        elif math.isclose(factor, 1.0, rel_tol=1e-12):
            counts[(info.cls, rule, "unchanged")] += 1
        else:
            p.mul_(factor)
            counts[(info.cls, rule, "rescaled")] += 1
    return counts
