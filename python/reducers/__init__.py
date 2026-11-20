"""Rust-backed reductions for NumPy arrays (plain + NaN-aware).

``mean``/``median``/... follow numpy plain semantics (NaN/inf propagate).
``nanmean``/``nanmedian``/... follow ``np.nan*`` (skip NaN, keep inf), with an
``ignore_inf=True`` option to also drop ``+/-inf``.

Each function's docstring covers call-site behavior only. Kernel design,
parallelization, and benchmarks are documented in the project docs (the
"How It Gets Fast" page).
"""

import importlib
from types import ModuleType
from typing import TYPE_CHECKING

from . import lowlevel
from ._array import (
    average,
    count_finite,
    lmedian,
    max,
    mean,
    median,
    min,
    minmax,
    nanaverage,
    nanmax,
    nanmean,
    nanmedian,
    nanmin,
    nanminmax,
    nanpercentile,
    nanquantile,
    nanstd,
    nansum,
    nanvar,
    percentile,
    quantile,
    std,
    sum,
    var,
)
from ._config import (
    apply_parallel_grains_config,
    apply_saved_parallel_grains_on_import,
    clear_parallel_grains_config,
    load_parallel_grains_config,
    parallel_grains_config_path,
    save_parallel_grains_config,
    use_default_parallel_grains,
)
from ._core import (
    get_default_parallel_grains,
    get_num_threads,
    get_parallel_grains,
    set_axis_order_grain,
    set_axis_scan_grain,
    set_minmax_1d_grain,
    set_parallel_grain,
    set_parallel_grains,
)
from .sigma_clip import (
    SigClip,
    grow_mask,
    sigclip,
    sigclip_1d,
    sigclip_combine,
    sigclip_combine_1d,
    sigclip_mask,
    sigclip_mask_1d,
    sigclip_restored_flags,
)

if TYPE_CHECKING:
    from . import background, interpolate, ndfilters

_LAZY_SUBMODULES = ("background", "interpolate", "ndfilters")


def __getattr__(name: str) -> ModuleType:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_SUBMODULES})


apply_saved_parallel_grains_on_import()

try:
    from ._core import __version__
except ImportError:  # pragma: no cover - extension not yet built
    __version__ = "0.0.0+unbuilt"

__all__ = [
    "SigClip",
    "average",
    "background",
    "count_finite",
    "apply_parallel_grains_config",
    "clear_parallel_grains_config",
    "get_default_parallel_grains",
    "get_num_threads",
    "get_parallel_grains",
    "grow_mask",
    "interpolate",
    "lmedian",
    "load_parallel_grains_config",
    "lowlevel",
    "max",
    "mean",
    "median",
    "min",
    "minmax",
    "nanaverage",
    "nanmax",
    "nanmean",
    "nanmedian",
    "nanmin",
    "nanminmax",
    "nanpercentile",
    "nanquantile",
    "nanstd",
    "nansum",
    "nanvar",
    "ndfilters",
    "parallel_grains_config_path",
    "percentile",
    "quantile",
    "save_parallel_grains_config",
    "set_axis_order_grain",
    "set_axis_scan_grain",
    "set_minmax_1d_grain",
    "set_parallel_grain",
    "set_parallel_grains",
    "sigclip",
    "sigclip_1d",
    "sigclip_combine",
    "sigclip_combine_1d",
    "sigclip_mask",
    "sigclip_mask_1d",
    "sigclip_restored_flags",
    "std",
    "sum",
    "use_default_parallel_grains",
    "var",
]
