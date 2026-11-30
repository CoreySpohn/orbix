"""Observer trajectories: where a telescope is, in the frame parallax needs.

An observer is a trajectory, not a position. :class:`AbstractObserver` answers
``position_AU(epoch, time_d)``: the observer's position relative to the solar
system barycentre, on the equatorial ICRS (J2000) axes, in AU. A position at one
time is derived from the trajectory and the time where they meet, and is never
stored, so it cannot go stale when the time changes.

Concrete observers:

- :class:`GeocentricObserver`: the Earth of the Vallado ephemeris, for
  ground-based or Earth-orbit data.
- :class:`orbix.observatory.L2HaloObserver`: a telescope on a Sun-Earth L2 halo
  orbit.
- :class:`PrecomputedObserver`: a tabulated mission ephemeris.
"""

import abc

import equinox as eqx
import interpax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, is_traced
from hwoutils.precision import like
from jaxtyping import Array, ArrayLike

from orbix.observatory.solar_system import (
    earth_position_equatorial,
    sun_position_barycentric,
)


class AbstractObserver(eqx.Module):
    """A trajectory that gives the observer's barycentric position at any time.

    The frame is fixed for every subclass: origin at the solar system barycentre
    (BCRS), axes of the ICRS (J2000 equator and equinox), lengths in AU. This is
    the position the annual parallax of a source is measured against
    (:func:`orbix.observatory.parallax_factor_AU`).
    """

    @abc.abstractmethod
    def position_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Barycentric equatorial position of the observer [AU].

        Args:
            epoch: Static day zero of ``time_d`` (close over it or mark it
                static under ``jax.jit``); the time scale is not converted.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, barycentric ICRS.
        """


class GeocentricObserver(AbstractObserver):
    """An observer at the Earth of the Vallado ephemeris.

    The explicit choice for ground-based or Earth-orbit data. The Vallado Earth is
    heliocentric; the barycentric offset of the Sun
    (:func:`orbix.observatory.sun_position_barycentric`) is added.

    Example:
        >>> from hwoutils.epoch import Epoch
        >>> pos = GeocentricObserver().position_AU(Epoch(2451545.0), 10.0)
    """

    def position_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Barycentric equatorial position of the Earth [AU].

        Args:
            epoch: Static day zero of ``time_d``.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, barycentric ICRS.
        """
        time = jnp.asarray(time_d)
        earth = jnp.vectorize(
            lambda d: earth_position_equatorial(epoch, d), signature="()->(3)"
        )(time)
        return earth + sun_position_barycentric(epoch, time)


class PrecomputedObserver(AbstractObserver):
    """An observer on a tabulated trajectory, for a mission ephemeris.

    The table holds barycentric equatorial positions at times in days from its
    own epoch, and is interpolated with a local cubic. Times outside the table
    return NaN (the convention of the halo table); a caller with concrete times
    checks them on the host with :meth:`covers`.

    Attributes:
        times_d: Table times [d] from ``epoch``, strictly increasing, shape ``(n,)``.
        positions_AU: Barycentric ICRS positions [AU] at the table times, shape
            ``(n, 3)``.
        epoch: Static day zero of ``times_d``.
    """

    times_d: Array
    positions_AU: Array
    epoch: Epoch = eqx.field(static=True)

    def __init__(self, time_d: ArrayLike, position_AU: ArrayLike, *, epoch: Epoch):
        """Store a trajectory table.

        Args:
            time_d: Table times [d] from ``epoch``, strictly increasing, shape
                ``(n,)`` with ``n >= 4``.
            position_AU: Barycentric equatorial (ICRS) positions [AU], shape
                ``(n, 3)``.
            epoch: Day zero of ``time_d``.

        Raises:
            ValueError: If the shapes disagree or concrete times do not increase.
        """
        self.times_d = as_float_leaf(time_d)
        self.positions_AU = as_float_leaf(position_AU)
        self.epoch = epoch

    def __check_init__(self):
        """Refuse a table whose axes disagree or whose times do not increase."""
        if self.times_d.ndim != 1 or self.times_d.shape[0] < 4:
            raise ValueError("time_d must be one-dimensional with at least 4 samples")
        if self.positions_AU.shape != (*self.times_d.shape, 3):
            raise ValueError(
                f"position_AU must have shape {(*self.times_d.shape, 3)}; "
                f"got {self.positions_AU.shape}"
            )
        if not is_traced(self.times_d) and not np.all(np.diff(self.times_d) > 0):
            raise ValueError("time_d must be strictly increasing")

    def _table_time(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Table time of ``time_d`` days from ``epoch``, the epoch shift on the host."""
        shift_d = epoch.days_between(self.epoch)
        time = jnp.asarray(time_d, dtype=jnp.result_type(time_d, self.times_d))
        return like(shift_d, time) + time

    def covers(self, epoch: Epoch, time_d: ArrayLike) -> bool:
        """Whether every concrete time lies inside the table, on the host.

        Args:
            epoch: Day zero of ``time_d``.
            time_d: Days from ``epoch``, concrete; any shape.

        Returns:
            True when all times lie within the first and last table times.
        """
        time = epoch.days_between(self.epoch) + np.asarray(time_d, dtype=np.float64)
        table = np.asarray(self.times_d, dtype=np.float64)
        return bool(np.all((time >= table[0]) & (time <= table[-1])))

    def position_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Interpolated barycentric equatorial position [AU].

        Args:
            epoch: Static day zero of ``time_d``.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, NaN outside the table.
        """
        time = self._table_time(epoch, time_d)
        flat = interpax.interp1d(
            time.ravel(),
            self.times_d,
            self.positions_AU,
            method="cubic",
            extrap=like(jnp.nan, self.positions_AU),
        )
        return flat.reshape((*time.shape, 3))
