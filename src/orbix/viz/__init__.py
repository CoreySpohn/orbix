"""Plotting for orbix types, built on eyepiece primitives.

Requires the ``viz`` extra (``pip install 'orbix[viz]'``), which brings
eyepiece and, through it, matplotlib and hwostyle. The base install stays
free of all three: names are re-exported lazily (PEP 562), so importing
this package imports no plotting stack, and the eyepiece requirement is
checked only when a plot function is first touched.

``prepare_sky_track`` and ``prepare_sky_view`` build renderer-neutral
``eyepiece.prepared`` records and import neither Matplotlib nor a renderer;
``eyepiece.mpl`` draws what they return.
"""

from hwoutils.lazy import lazy_names

SKY_AXIS_LABELS = ("East offset [arcsec]", "North offset [arcsec]")

_LAZY = {
    "animate_orbit": "anim",
    "depth_scale": "anim",
    "depth_size": "anim",
    "plot_orbit": "orbit",
    "plot_sky_track": "orbit",
    "prepare_sky_track": "_prepare",
    "prepare_sky_view": "_prepare",
    "size_by_radius": "orbit",
}

__all__ = sorted([*_LAZY, "SKY_AXIS_LABELS"])
__getattr__, __dir__ = lazy_names(__name__, _LAZY, needs="eyepiece")
