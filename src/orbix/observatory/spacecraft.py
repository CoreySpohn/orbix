"""Spacecraft composition wrapper around an observer trajectory.

Bundles an observer (:class:`orbix.observatory.AbstractObserver`) with
platform-level operational scalars (settling time, keepout limits).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, is_concrete, is_traced, require_range
from hwoutils.precision import like, promoted_dtype
from jaxtyping import Array, ArrayLike

from orbix.observatory.keepout import is_observable
from orbix.observatory.observer import AbstractObserver

_BISECTION_STEPS = 8


class Observability(eqx.Module):
    """Sampled visibility and refined interval summaries for one target.

    ``time_d`` is the closed uniform grid in days from the supplied epoch;
    ``is_observable`` contains the boolean keepout decisions on that grid.
    Both have shape ``(n_samples,)``. ``fraction``
    integrates visible duration using refined transition midpoints. ``first_d``
    and ``last_d`` are the earliest/latest visible boundary estimates, or
    ``inf``/``-inf`` if no grid sample is visible. ``any`` and ``all`` describe
    the grid decisions. All summaries are scalar arrays.

    See :meth:`Spacecraft.observability` for resolution and missed-window
    limitations; boundary estimates need not themselves be observable.

    Attributes:
        time_d: Uniform sample times in days from the supplied epoch, shape
            (n_samples,), including both interval endpoints.
        is_observable: Boolean keepout decision at each sample time, shape (n_samples,).
        fraction: Visible fraction of the interval, dimensionless in [0, 1], from
            refined transition midpoints.
        first_d: Earliest visible boundary estimate in days from the epoch, or inf if no
            sample is visible.
        last_d: Latest visible boundary estimate in days from the epoch, or -inf if no
            sample is visible.
        any: True if any sample is visible.
        all: True if every sample is visible.
    """

    time_d: Array
    is_observable: Array
    fraction: Array
    first_d: Array
    last_d: Array
    any: Array
    all: Array


class Spacecraft(eqx.Module):
    """Space telescope platform.

    Composes an observer trajectory (for example
    :class:`orbix.observatory.L2HaloObserver`) with operational
    scalars (settling time, keepout limits). The default limits of the solar
    elongation, 0 and 180 degrees, keep nothing out: set those of your telescope.

    Attributes:
        orbit: Observer trajectory of the telescope.
        settling_time_d: Slew-settling time in days, at least 0, default 1.
            It is stored for the caller; no function in orbix reads it.
        sun_keepout_min_deg: Minimum allowed solar elongation in degrees.
        sun_keepout_max_deg: Maximum allowed solar elongation in degrees.
    """

    orbit: AbstractObserver
    settling_time_d: Array = eqx.field(default=1.0, converter=as_float_leaf)
    sun_keepout_min_deg: Array = eqx.field(default=0.0, converter=as_float_leaf)
    sun_keepout_max_deg: Array = eqx.field(default=180.0, converter=as_float_leaf)

    def __check_init__(self):
        """Refuse limits between which no star is ever visible.

        Raises:
            ValueError: If a limit lies outside of 0 to 180 degrees, the least
                exceeds the greatest, or the settling time is negative.
        """
        low, high = self.sun_keepout_min_deg, self.sun_keepout_max_deg
        require_range("sun_keepout_min_deg", low, 0.0, 180.0)
        require_range("sun_keepout_max_deg", high, 0.0, 180.0)
        require_range("settling_time_d", self.settling_time_d, 0.0)
        if is_concrete((low, high)) and np.any(np.greater(low, high)):
            raise ValueError("sun_keepout_min_deg exceeds sun_keepout_max_deg")

    def _orbit_leaves(self) -> list:
        """Floating leaves of the orbit, which set the working precision."""
        return jax.tree.leaves(eqx.filter(self.orbit, eqx.is_inexact_array))

    def _orbit_on_host(self) -> bool:
        """Whether the orbit is concrete, so its span can be read on the host."""
        return is_concrete(self.orbit)

    def _is_observable_rel(self, ra_deg, dec_deg, epoch, time_d) -> Array:
        """Broadcast inputs and map the scalar keepout geometry over them."""
        values = (ra_deg, dec_deg, time_d)
        dtype = promoted_dtype(*self._orbit_leaves(), values)
        ra, dec, time = jnp.broadcast_arrays(
            *(jnp.asarray(value, dtype=dtype) for value in values)
        )

        def evaluate(r, d, t):
            return is_observable(
                self.orbit.position_ecliptic_AU(epoch, t),
                r,
                d,
                epoch,
                t,
                ko_sun_min_deg=self.sun_keepout_min_deg,
                ko_sun_max_deg=self.sun_keepout_max_deg,
            )

        return jax.vmap(evaluate)(ra.ravel(), dec.ravel(), time.ravel()).reshape(
            time.shape
        )

    def is_observable_at(
        self, ra_deg: ArrayLike, dec_deg: ArrayLike, epoch: Epoch, time_d: ArrayLike
    ) -> Array:
        """Check keepout at day offsets from a static ``epoch``.

        RA, Dec (degrees, J2000), and ``time_d`` broadcast to one common output shape.
        Uses this spacecraft's orbit and solar keepout limits; Earth limits
        retain the keepout function's permissive defaults. No time-scale
        conversion is applied.
        Close over ``epoch`` or mark it static when using ``jax.jit``.

        Concrete times are checked on the host against the orbit's span
        (:meth:`orbix.observatory.AbstractObserver.require_covers`). A traced
        time or a traced orbit cannot be: outside a tabulated orbit the position
        is NaN and the decision there is False, a value that says nothing about
        the sky, so a caller that traces either checks the times on the host
        first.

        Args:
            ra_deg: Target right ascension in degrees, J2000.
            dec_deg: Target declination in degrees, J2000.
            epoch: Static day zero of time_d.
            time_d: Days from epoch. Broadcasts with ra_deg and dec_deg.

        Returns:
            Boolean array of the common broadcast shape, True where the target is
            outside the keepout zones. A decision is meaningful only where the
            orbit's position is finite.

        Raises:
            ValueError: If a concrete time lies outside the orbit's span.
        """
        if not is_traced(time_d) and self._orbit_on_host():
            self.orbit.require_covers(epoch, time_d, "Spacecraft.is_observable_at")
        return self._is_observable_rel(ra_deg, dec_deg, epoch, time_d)

    def observability(
        self,
        ra_deg: ArrayLike,
        dec_deg: ArrayLike,
        epoch: Epoch,
        start_d: ArrayLike,
        stop_d: ArrayLike,
        *,
        n_samples: int = 64,
    ) -> Observability:
        """Summarize one target over the closed interval in days from ``epoch``.

        Inputs are scalar, with ``stop_d >= start_d``. Use ``vmap`` over targets
        or intervals. ``epoch`` and ``n_samples >= 2`` must be static under JIT.
        The uniform grid includes both endpoints. A zero-duration interval
        has fraction 1 or 0 according to its single-time keepout decision.

        Boundary times are not differentiable with respect to target or
        orbit parameters. Boolean bisection passes derivatives only through
        the interval endpoints, including for the visible fraction.

        Each pair of opposite grid decisions brackets a transition. Eight
        bisections give a bracket width ``delta_d = (stop_d-start_d) /
        ((n_samples-1) * 256)``. The midpoint estimates ``first_d``, ``last_d``
        and each transition used for ``fraction`` to within ``delta_d/2``
        (plus floating-point roundoff), assuming one transition per bracket.
        Fraction integrates constant visible pieces and a trapezoidal step
        across each final bracket: its error is at most ``N * delta_d/2``
        divided by interval duration for N detected transitions.

        Windows or keepouts narrower than the grid spacing
        ``h_d = (stop_d-start_d)/(n_samples-1)`` can be missed, including pairs
        of transitions between equal decisions. Choose ``h_d`` smaller than
        the shortest window or keepout to resolve; for width ``w_d``, use
        ``n_samples > 1 + (stop_d-start_d)/w_d``. ``any`` and ``all`` describe
        sampled decisions and share this limitation.

        Concrete interval ends are checked on the host against the orbit's span
        (:meth:`orbix.observatory.AbstractObserver.require_covers`), so a
        tabulated orbit cannot turn the days past its table into keepout. Traced
        ends or a traced orbit are the caller's check, made on the host before
        the trace, including the order of the endpoints.

        Args:
            ra_deg: Target right ascension in degrees, J2000, scalar.
            dec_deg: Target declination in degrees, J2000, scalar.
            epoch: Static day zero of start_d and stop_d.
            start_d: Interval start in days from epoch, scalar.
            stop_d: Interval end in days from epoch, scalar, at least start_d.
            n_samples: Number of uniform grid samples including both endpoints, at least
                2; static under JIT.

        Returns:
            Observability summary for the interval.

        Raises:
            ValueError: If ``n_samples`` is below 2, concrete ends are reversed,
                or a concrete interval end lies outside the orbit's span.
        """
        if n_samples < 2:
            raise ValueError("n_samples must be at least 2")
        if is_concrete((start_d, stop_d)) and np.any(np.less(stop_d, start_d)):
            raise ValueError("stop_d must be at least start_d")
        if not (is_traced(start_d) or is_traced(stop_d)) and self._orbit_on_host():
            self.orbit.require_covers(
                epoch, [start_d, stop_d], "Spacecraft.observability"
            )
        dtype = jnp.result_type(
            *self._orbit_leaves(), ra_deg, dec_deg, start_d, stop_d, 0.0
        )
        start, stop = (jnp.asarray(t, dtype=dtype) for t in (start_d, stop_d))
        time = jnp.linspace(start, stop, n_samples)

        def evaluate(t):
            return self._is_observable_rel(ra_deg, dec_deg, epoch, t)

        visible = evaluate(time)
        left, right = time[:-1], time[1:]
        left_visible, right_visible = visible[:-1], visible[1:]
        transition = left_visible != right_visible

        def bisect(_, bracket):
            lo, hi = bracket
            mid = lo + (hi - lo) / 2
            same = evaluate(mid) == left_visible
            return jnp.where(same, mid, lo), jnp.where(same, hi, mid)

        lo, hi = jax.lax.fori_loop(0, _BISECTION_STEPS, bisect, (left, right))
        boundary = lo + (hi - lo) / 2
        duration = jnp.where(
            transition,
            jnp.where(left_visible, boundary - left, right - boundary),
            jnp.where(left_visible, right - left, jnp.zeros_like(left)),
        )
        span = time[-1] - time[0]
        one = jnp.ones_like(span)
        fraction = jnp.where(
            span == 0,
            visible[0].astype(time.dtype),
            jnp.sum(duration) / jnp.where(span == 0, one, span),
        )
        fraction = jnp.where(jnp.all(visible), one, fraction)
        inf = like(jnp.inf, time)
        first = jnp.minimum(
            jnp.min(jnp.where(visible, time, inf)),
            jnp.min(jnp.where(transition & right_visible, boundary, inf)),
        )
        last = jnp.maximum(
            jnp.max(jnp.where(visible, time, -inf)),
            jnp.max(jnp.where(transition & left_visible, boundary, -inf)),
        )
        return Observability(
            time_d=time,
            is_observable=visible,
            fraction=fraction,
            first_d=first,
            last_d=last,
            any=jnp.any(visible),
            all=jnp.all(visible),
        )
