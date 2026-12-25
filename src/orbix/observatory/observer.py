"""Observer trajectories: where a telescope is, in the frame parallax needs.

An observer is a trajectory, not a position. :class:`AbstractObserver` answers
``position_AU(epoch, time_d)``: the observer's position relative to the solar
system barycentre, on the equatorial ICRS (J2000) axes, in AU. A position at one
time is derived from the trajectory and the time where they meet, and is never
stored, so it cannot go stale when the time changes. The heliocentric ecliptic
position of the keepout geometry (:meth:`AbstractObserver.position_ecliptic_AU`)
and the solar elongation are derived from it.

Concrete observers:

- :class:`GeocentricObserver`: the Earth of the Vallado ephemeris, for
  ground-based or Earth-orbit data.
- :class:`orbix.observatory.L2HaloObserver`: a telescope on a Sun-Earth L2 halo
  orbit.
- :class:`PrecomputedObserver`: a tabulated mission ephemeris.
"""

import abc
import math

import equinox as eqx
import interpax
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, is_concrete, is_traced, require_range
from hwoutils.precision import like
from jaxtyping import Array, ArrayLike

from orbix.observatory.keepout import body_angle_deg
from orbix.observatory.solar_system import (
    earth_position_equatorial_AU,
    equat2eclip,
    sun_position_barycentric_AU,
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
        """Barycentric ICRS position of the observer [AU].

        Args:
            epoch: Static day zero of ``time_d`` (close over it or mark it
                static under ``jax.jit``); the time scale is not converted.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, barycentric ICRS.
        """

    def position_ecliptic_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Heliocentric ecliptic position of the observer [AU], the keepout frame.

        :meth:`position_AU` less the Sun's barycentric offset
        (:func:`orbix.observatory.sun_position_barycentric_AU`), rotated to the
        J2000 ecliptic. A subclass with a closed form in this frame may override
        it; the two agree to roundoff.

        Args:
            epoch: Static day zero of ``time_d``.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, heliocentric J2000
            ecliptic.
        """
        position = self.position_AU(epoch, time_d)
        time = jnp.asarray(time_d, dtype=jnp.result_type(time_d, position))
        return equat2eclip(position - sun_position_barycentric_AU(epoch, time))

    def solar_elongation_deg(
        self, ra_deg: ArrayLike, dec_deg: ArrayLike, epoch: Epoch, time_d: ArrayLike
    ) -> Array:
        """Solar elongation: Sun-target angle as seen from the observer.

        This is not the helioecliptic longitude that indexes the zodiacal-light
        tables; for that use :func:`orbix.observatory.ecliptic_pointing`.

        Args:
            ra_deg: Target right ascension [deg], J2000.
            dec_deg: Target declination [deg], J2000.
            epoch: Static day zero of ``time_d``.
            time_d: Days from ``epoch``. Scalar; vmap over arrays.

        Returns:
            Solar elongation in degrees, [0, 180].
        """
        position = self.position_ecliptic_AU(epoch, time_d)
        return body_angle_deg(position, jnp.zeros_like(position), ra_deg, dec_deg)

    def span_d(self, epoch: Epoch) -> tuple[float, float]:
        """First and last days from ``epoch`` that the trajectory covers, on the host.

        Unbounded unless a subclass holds a finite table.

        Args:
            epoch: Day zero of the returned days.

        Returns:
            ``(first, last)`` in days from ``epoch``.
        """
        return (-math.inf, math.inf)

    def covers(self, epoch: Epoch, time_d: ArrayLike) -> bool:
        """Whether every time lies inside the trajectory, on the host.

        A position outside the trajectory is NaN (see :class:`PrecomputedObserver`),
        and a NaN that a ``jnp.where`` drops still poisons gradients, so a caller with
        concrete times checks them here first. The check needs the observer on the
        host too: a caller skips it when either the times or the observer are traced
        (an observer passed into ``jax.jit`` or ``jax.grad``).

        Args:
            epoch: Day zero of ``time_d``.
            time_d: Days from ``epoch``, concrete; any shape.

        Returns:
            True when every time lies within :meth:`span_d`; for a table, at the
            precision of its lookup (see :class:`PrecomputedObserver`).

        Raises:
            TypeError: If ``time_d`` or a leaf of the observer is a traced value.
        """
        if is_traced(time_d):
            raise TypeError("covers is host-only: pass concrete times")
        if not is_concrete(self):
            raise TypeError("covers is host-only: pass a concrete observer")
        return self._covers_on_host(epoch, time_d)

    def _covers_on_host(self, epoch: Epoch, time_d: ArrayLike) -> bool:
        """Span test of concrete times against :meth:`span_d`, in float64."""
        first, last = self.span_d(epoch)
        time = np.asarray(time_d, dtype=np.float64)
        return bool(np.all((time >= first) & (time <= last)))

    def require_covers(self, epoch: Epoch, time_d: ArrayLike, what: str) -> None:
        """Refuse times the trajectory does not cover, naming its span.

        Args:
            epoch: Day zero of ``time_d``.
            time_d: Days from ``epoch``, concrete; any shape.
            what: The caller and quantity, for the message.

        Raises:
            TypeError: If ``time_d`` or a leaf of the observer is a traced value.
            ValueError: If a time lies outside :meth:`span_d`.
        """
        if not self.covers(epoch, time_d):
            first, last = self.span_d(epoch)
            times = np.atleast_1d(np.asarray(time_d, dtype=np.float64))
            raise ValueError(
                f"{what}: days {times.min():g} to {times.max():g} from the epoch lie "
                f"outside the observer's trajectory, which covers days {first:g} to "
                f"{last:g} from that epoch; extend the table or move the times"
            )


class GeocentricObserver(AbstractObserver):
    """An observer at the Earth of the Vallado ephemeris.

    The explicit choice for ground-based or Earth-orbit data. The Vallado elements
    describe the Earth-Moon barycentre, up to 4.7e-5 AU from the geocentre (about
    5 microarcsec of parallax at 10 pc). They are heliocentric; the barycentric
    offset of the Sun (:func:`orbix.observatory.sun_position_barycentric_AU`) is added.
    No time-scale conversion is made: a UTC time read as TDB is about 69 s off,
    about 1.4e-5 AU along the orbit.

    Example:
        >>> from hwoutils.epoch import Epoch
        >>> pos = GeocentricObserver().position_AU(Epoch(2451545.0), 10.0)
    """

    def position_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Barycentric ICRS position of the Earth [AU].

        Args:
            epoch: Static day zero of ``time_d``.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, barycentric ICRS.
        """
        time = jnp.asarray(time_d)
        earth = jnp.vectorize(
            lambda d: earth_position_equatorial_AU(epoch, d), signature="()->(3)"
        )(time)
        return earth + sun_position_barycentric_AU(epoch, time)


class PrecomputedObserver(AbstractObserver):
    """An observer on a tabulated trajectory, for a mission ephemeris.

    The table holds barycentric equatorial positions at times in days from its
    own epoch, and is interpolated with a local cubic. Times outside the table
    return NaN (the convention of the halo table); a caller with concrete times
    checks them on the host with :meth:`covers` or :meth:`require_covers`.

    Built as ``PrecomputedObserver(times_d, positions_AU, epoch=epoch)``.

    Attributes:
        times_d: Table times [d] from ``epoch``, strictly increasing, shape ``(n,)``
            with ``n >= 4``.
        positions_AU: Barycentric ICRS positions [AU] at the table times, shape
            ``(n, 3)``.
        epoch: Static day zero of ``times_d``, keyword-only.
    """

    times_d: Array = eqx.field(converter=as_float_leaf)
    positions_AU: Array = eqx.field(converter=as_float_leaf)
    epoch: Epoch = eqx.field(static=True, kw_only=True)

    def __check_init__(self):
        """Refuse a table whose axes disagree or whose times do not increase.

        Raises:
            ValueError: If ``times_d`` is not one-dimensional with at least 4
                samples, ``positions_AU`` is not ``(n, 3)`` and finite, or concrete
                times do not increase.
        """
        if self.times_d.ndim != 1 or self.times_d.shape[0] < 4:
            raise ValueError("times_d must be one-dimensional with at least 4 samples")
        if self.positions_AU.shape != (*self.times_d.shape, 3):
            raise ValueError(
                f"positions_AU must have shape {(*self.times_d.shape, 3)}; "
                f"got {self.positions_AU.shape}"
            )
        if not is_traced(self.times_d) and not np.all(np.diff(self.times_d) > 0):
            raise ValueError("times_d must be strictly increasing")
        require_range("positions_AU", self.positions_AU)

    def _table_time(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Table time of ``time_d`` days from ``epoch``, the epoch shift on the host."""
        shift_d = epoch.days_between(self.epoch)
        time = jnp.asarray(time_d, dtype=jnp.result_type(time_d, self.times_d))
        return like(shift_d, time) + time

    def span_d(self, epoch: Epoch) -> tuple[float, float]:
        """First and last table times in days from ``epoch``, on the host.

        Args:
            epoch: Day zero of the returned days.

        Returns:
            ``(first, last)`` in days from ``epoch``.

        Raises:
            TypeError: If the table times are traced.
        """
        if is_traced(self.times_d):
            raise TypeError("span_d is host-only: pass a concrete observer")
        shift_d = epoch.days_between(self.epoch)
        table = np.asarray(self.times_d, dtype=np.float64)
        return (float(table[0] - shift_d), float(table[-1] - shift_d))

    def _covers_on_host(self, epoch: Epoch, time_d: ArrayLike) -> bool:
        """Span test on the table times, as :meth:`position_AU` reads them.

        The epoch shift is added to each time at the lookup precision, which can
        land a time at the end of :meth:`span_d` one unit past the last table time,
        where the position is NaN; the test therefore compares the shifted times
        that the lookup uses with the table ends.
        """
        nodes = np.asarray(self.times_d)
        for time in jax.tree.leaves(time_d):
            table = np.asarray(self._table_time(epoch, time))
            if not np.all((table >= nodes[0]) & (table <= nodes[-1])):
                return False
        return True

    def position_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """Interpolated barycentric ICRS position [AU].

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
