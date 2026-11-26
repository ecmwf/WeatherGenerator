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
    vector   (biases, norm gains, learned tokens/pe)     1 independent of width
    finite   fin     fin       1                         unchanged (does not scale with width)

Every init is normalised to equal the model's own init at the base width (see apply_mup_init).
Zero inits stay zero.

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
import inspect
import logging
import math
import re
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
    # last torch.nn.init function applied to the tensor at construction (None: not through
    # torch.nn.init), the scale (std, or |value| for constants) of that init at the current width,
    # and the scale extrapolated to the base width (None if it cannot be determined)
    init_fn: str | None = None
    init_scale: float | None = None
    init_scale_base: float | None = None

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


def _init_scale(fname: str, tensor: torch.Tensor, a: dict) -> float:
    """Scale (std, or |value| for constant inits) of a torch.nn.init call, from its arguments."""
    init = torch.nn.init
    if fname.startswith("kaiming"):
        fan = init._calculate_correct_fan(tensor, a["mode"])
        return init.calculate_gain(a["nonlinearity"], a["a"]) / math.sqrt(fan)
    if fname.startswith("xavier"):
        fan_in, fan_out = init._calculate_fan_in_and_fan_out(tensor)
        return a["gain"] * math.sqrt(2.0 / (fan_in + fan_out))
    if fname in ("normal_", "trunc_normal_", "sparse_"):
        return abs(a["std"])
    if fname == "uniform_":
        return abs(a["b"] - a["a"]) / math.sqrt(12.0)
    if fname == "uniform_div_":
        return 1.0 / (abs(a["divisor"]) * math.sqrt(12.0))
    if fname == "zeros_":
        return 0.0
    if fname == "constant_":
        return abs(a["val"])
    if fname == "orthogonal_":
        return abs(a["gain"])
    return 1.0  # ones_, eye_, dirac_


class InitRecorder:
    """
    Records, while active, the last torch.nn.init call (or weathergen.model.utils.uniform_div_)
    on every tensor, outermost call only: rules[id(t)] = (t, (function name, scale)), see
    _init_scale. The tensor is kept referenced so that ids are not reused. Works on meta tensors.
    """

    def __init__(self):
        self.rules: dict[int, tuple[torch.Tensor, tuple[str, float]]] = {}
        self._orig = {}
        self._depth = 0

    def __enter__(self):
        # local import, see _norm_types
        from weathergen.model import utils as model_utils

        targets = [(torch.nn.init, fname) for fname in _INIT_FNS]
        targets.append((model_utils, "uniform_div_"))
        for module, fname in targets:
            fn = getattr(module, fname, None)
            if fn is None:
                continue
            self._orig[(module, fname)] = fn
            setattr(module, fname, self._wrap(fname, fn))
        return self

    def _wrap(self, fname, fn):
        signature = inspect.signature(fn)

        def wrapped(tensor, *args, **kwargs):
            if self._depth == 0:
                bound = signature.bind(tensor, *args, **kwargs)
                bound.apply_defaults()
                scale = _init_scale(fname, tensor, bound.arguments)
                self.rules[id(tensor)] = (tensor, (fname, scale))
            self._depth += 1
            try:
                return fn(tensor, *args, **kwargs)
            finally:
                self._depth -= 1

        return wrapped

    def __exit__(self, *exc):
        for (module, fname), fn in self._orig.items():
            setattr(module, fname, fn)
        self._orig = {}
        return False

    def rule_of(self, p: torch.Tensor):
        entry = self.rules.get(id(p))
        return entry[1] if entry is not None and entry[0] is p else None


def _build_meta_recorded(cf, dataset_sizes, fsdp_init: bool):
    with InitRecorder() as recorder:
        model = _build_meta(cf, dataset_sizes)
        if fsdp_init:
            model.reset_parameters()
    return model, recorder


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
        meta, then model.reset_parameters()); the init is recorded from that path.

    The init scale at the base width is extrapolated from the two builds: scale(s) ~ s^q with
    q = log2(scale(2s) / scale(s)), which covers fan-dependent inits (kaiming, xavier, Linear
    bias bounds, uniform(0, 1/D) tokens) and fixed ones (q = 0).
    """
    mup_cfg = mup_cfg if mup_cfg is not None else {}
    width_keys = tuple(width_keys or mup_cfg.get("width_keys", None) or DEFAULT_WIDTH_KEYS)
    width_scale = derive_width_scale(cf, mup_cfg, width_keys)
    base_width_scale = float(mup_cfg.get("base_width_scale", 1.0))
    # position of the base width relative to the current one, in units of the current width
    r = base_width_scale / width_scale

    # the meta builds must not advance the CPU RNG (keeps sp runs bit-identical)
    with torch.random.fork_rng(devices=[]):
        model, recorder = _build_meta_recorded(cf, dataset_sizes, fsdp_init)
        model_2x, recorder_2x = _build_meta_recorded(
            scale_width_config(cf, 2, width_keys), dataset_sizes, fsdp_init
        )
    shapes_2x = {n: tuple(p.shape) for n, p in model_2x.named_parameters()}
    rules_2x = {n: recorder_2x.rule_of(p) for n, p in model_2x.named_parameters()}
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
            *_init_at_base(recorder.rule_of(p), rules_2x[name], r),
        )
    return infos


def _init_at_base(rule, rule_2x, r: float):
    """(init function, scale, scale at the base width) from the inits at width s and 2s."""
    if rule is None or rule_2x is None or rule[0] != rule_2x[0]:
        return None, None, None
    fname, scale = rule
    scale_2x = rule_2x[1]
    if scale == 0.0:
        return fname, 0.0, 0.0
    if scale_2x == 0.0:
        return fname, scale, None
    q = math.log2(scale_2x / scale)
    return fname, scale, scale * r**q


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


MUP_INIT_CLASSES = ("input", "hidden", "output", "vector")


def mup_init_factor(info: ParamInfo) -> float | None:
    """
    Factor that turns the model's init into the muP init, equal to the model's own init at the
    base width: target scale = scale(base) * {input, vector: 1, hidden: sqrt(fan_in_b / fan_in),
    output: fan_in_b / fan_in}. None if the init is unknown or its base scale undetermined.
    """
    if info.cls not in MUP_INIT_CLASSES or info.init_fn is None:
        return None
    if info.init_scale_base is None or not info.init_scale:
        return None
    width = 1.0
    if info.cls == "hidden":
        width = math.sqrt(info.base_fan_in / info.fan_in)
    elif info.cls == "output":
        width = info.base_fan_in / info.fan_in
    return info.init_scale_base * width / info.init_scale


@torch.no_grad()
def apply_mup_init(
    model: torch.nn.Module,
    infos: dict[str, ParamInfo],
    init: str = "mup",
    readout: str = "mup",
    allowlist: tuple[str, ...] = (),
) -> Counter:
    """
    Rescale the init of a fresh muP run in place (unchanged at the base width).

    init: "mup" | "sp" for input, hidden and vector parameters; readout: "mup" | "sp" | "zero" for
    the output class. Zero inits stay zero. Raises if a non-zero init cannot be rescaled (not
    initialised through torch.nn.init, or scale at the base width undetermined), unless its name
    matches a regex in allowlist. Returns counts keyed by (class, init function, action), action
    one of "rescaled", "unchanged" (factor 1), "zero", "zeroed", "allowlisted".
    """
    assert init in ("sp", "mup"), f"unknown mup.init {init}"
    assert readout in ("sp", "mup", "zero"), f"unknown mup.readout_init {readout}"
    counts = Counter()
    for p, info in lookup_infos(model, infos):
        if info.cls not in MUP_INIT_CLASSES:
            continue
        mode = readout if info.cls == "output" else init
        if mode == "sp":
            continue
        fname = info.init_fn or "unknown"
        if mode == "zero":
            p.zero_()
            counts[(info.cls, fname, "zeroed")] += 1
        elif info.init_fn is not None and info.init_scale == 0.0:
            counts[(info.cls, fname, "zero")] += 1
        elif (factor := mup_init_factor(info)) is None:
            if not any(re.search(pattern, info.name) for pattern in allowlist):
                raise ValueError(
                    f"muP init: cannot rescale {info.name} ({info.cls}, init {fname}); route its "
                    "init through torch.nn.init or add it to mup.init_allowlist if it is width "
                    "independent."
                )
            logger.info(f"muP init: {info.name} ({info.cls}, init {fname}) allowlisted")
            counts[(info.cls, fname, "allowlisted")] += 1
        elif math.isclose(factor, 1.0, rel_tol=1e-12):
            counts[(info.cls, fname, "unchanged")] += 1
        else:
            p.mul_(factor)
            counts[(info.cls, fname, "rescaled")] += 1
    return counts
