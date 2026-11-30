"""Observatory geometry: observers, L2 halo orbit, keepout, planetary ephemerides."""

import warnings

from orbix.observatory.keepout import body_angle_deg, is_observable
from orbix.observatory.observer import (
    AbstractObserver,
    GeocentricObserver,
    PrecomputedObserver,
)
from orbix.observatory.orbit import L2HaloObserver
from orbix.observatory.pointing import ecliptic_pointing
from orbix.observatory.solar_system import (
    parallax_factor_AU,
    sun_ecliptic_longitude_deg,
    sun_position_barycentric_AU,
)
from orbix.observatory.spacecraft import Observability, Spacecraft

__all__ = [
    "AbstractObserver",
    "GeocentricObserver",
    "L2HaloObserver",
    "Observability",
    "PrecomputedObserver",
    "Spacecraft",
    "body_angle_deg",
    "ecliptic_pointing",
    "is_observable",
    "parallax_factor_AU",
    "sun_ecliptic_longitude_deg",
    "sun_position_barycentric_AU",
]


def __getattr__(name):
    """Serve the deprecated name of :class:`L2HaloObserver`.

    Args:
        name: Attribute looked up on the package.

    Returns:
        :class:`L2HaloObserver` for ``ObservatoryL2Halo``, with a warning.

    Raises:
        AttributeError: For any other missing name.
    """
    if name == "ObservatoryL2Halo":
        warnings.warn(
            "ObservatoryL2Halo is deprecated and will be removed in the next major "
            "release; use L2HaloObserver",
            DeprecationWarning,
            stacklevel=2,
        )
        return L2HaloObserver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
