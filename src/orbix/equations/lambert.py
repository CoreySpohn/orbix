"""Lambert boundary-value problem: elliptic, multi-revolution, differentiable.

Given two position vectors and the time of flight between them, solve for
the terminal velocities of the connecting Keplerian orbit. This is the
classical Lambert *boundary-value* problem (Lancaster & Blanchard 1969;
Battin 1999, ch. 7; Izzo 2015).

The transfer is parameterized by ``x = cos(alpha/2)`` on the open interval
``(-1, 1)``, where ``alpha`` is the Lagrange angle: the semi-major axis is
``a = s / (2 (1 - x^2))``, both classical alpha branches collapse into the
sign of ``x``, and the time of flight ``T(x)`` is strictly decreasing for
``N = 0`` and U-shaped (two roots per achievable TOF) for ``N >= 1``
revolutions. Roots are bracketed by a fixed-iteration ternary search for
the TOF minimum, then bisected, then polished with Newton steps.
The root and the interior minimum are differentiated implicitly, independent
of the number of Newton steps.

Every solution family is indexed by three discrete choices:

- ``N``: number of complete revolutions on the arc.
- ``long_way``: transfer angle above pi (opposite orbit normal).
- ``high_branch``: for ``N >= 1``, the larger-x (larger period) of the two
  roots; flagged invalid for ``N = 0``.

Units are any consistent set (orbix convention: AU, days, and
``mu = G * Ms_kg`` in AU^3/day^2). All functions are scalar-core: ``vmap``
over batches of positions, times, ``N``, or branch flags.

Degenerate geometries: transfer angles of exactly 0 or pi leave the orbit
plane undefined and the returned velocities blow up there; callers sample
past these measure-zero configurations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from hwoutils.constants import two_pi
from hwoutils.precision import like, promoted_dtype
from jaxtyping import Array

# Interior clip for the x domain: keeps arccos/arcsin gradients finite and
# bounds the semi-major axis at a ~ s / (4 * _X_EPS).
_X_EPS = 1e-9
# Sign-preserving floor for scalar solves (dT/dx -> 0 only at the
# multi-rev double root, where sensitivity is genuinely unbounded).
_DTOF_FLOOR = 1e-30


def _geometry(r1: Array, r2: Array, long_way) -> tuple:
    """Chord/semi-perimeter geometry shared by every Lambert routine.

    Args:
        r1: First position vector, shape ``(3,)``.
        r2: Second position vector, shape ``(3,)``.
        long_way: Whether the transfer angle exceeds pi.

    Returns:
        Tuple ``(r1n, r2n, c, s, (lam, gap))``: the two radii, chord length,
        semi-perimeter, and the signed Lambert parameter
        ``lam = +/- sqrt((s - c) / s)`` (negative on the long way).
        Keep ``gap = 1 - lam**2 = c/s`` separately for short chords.
    """
    if r1.shape != (3,) or r2.shape != (3,):
        raise ValueError(
            f"r1 and r2 must have shape (3,), got {r1.shape} and {r2.shape}: use "
            "jax.vmap for several transfers"
        )
    r1n = jnp.linalg.norm(r1)
    r2n = jnp.linalg.norm(r2)
    c = jnp.linalg.norm(r2 - r1)
    s = 0.5 * (r1n + r2n + c)
    # sqrt((s-c)/s) loses the small half-angle near antipodal endpoints.
    half_angle = jnp.linalg.norm(r1 / r1n + r2 / r2n) / 2
    lam_mag = jnp.minimum(jnp.sqrt(r1n * r2n) * half_angle / s, 1)
    lam = jnp.where(long_way, -lam_mag, lam_mag)
    return r1n, r2n, c, s, (lam, c / s)


def _tof_of_x(x, s, geometry, mu, N) -> Array:
    """Elliptic Lagrange time of flight at ``x = cos(alpha/2)``.

    ``alpha = 2 arccos(x)`` spans ``(0, 2 pi)`` as ``x`` spans ``(-1, 1)``,
    so both classical alpha branches are covered without a flag;
    ``beta = 2 arcsin(lam sqrt(1 - x^2))`` carries the transfer-way sign
    through ``lam``.
    """
    lam, gap = geometry
    z2 = (1 - x) * (1 + x)

    def near_parabolic():
        # asin(z) - z*sqrt(1-z**2) is the integral of 2*z**2/sqrt(1-z**2).
        # Divide its series by z**3 before subtracting the beta contribution.
        # At z**2 <= 1/64, the omitted tail is a few float64 epsilons relative.
        lam2 = lam * lam
        diff = _parabolic_factor(geometry)
        polynomial = (2 / 3) * diff
        power = z2
        for coefficient in (
            1 / 5,
            3 / 28,
            5 / 72,
            35 / 704,
            63 / 1664,
            77 / 2560,
            429 / 17408,
        ):
            diff = gap + lam2 * diff
            polynomial = polynomial + coefficient * diff * power
            power = power * z2
        return jnp.sqrt(s / (2 * mu)) * s * polynomial

    def elliptic():
        a = s / (2 * z2)
        # Use the difference of the half angles directly. Subtracting
        # two times loses the entire flight for a sufficiently short arc.
        z = jnp.sqrt(z2)
        y = jnp.sqrt(gap + (lam * x) ** 2)
        positive = lam * x > 0
        difference = gap / jnp.where(positive, y + lam * x, 1)
        sine = z * jnp.where(positive, difference, y - lam * x)
        angle = jnp.arctan2(sine, x * y + lam * z2)
        turns = two_pi * jnp.asarray(N, dtype=x.dtype)
        return jnp.sqrt(a**3 / mu) * (2 * (angle - sine * (x * y - lam * z2)) + turns)

    return jax.lax.cond((N == 0) & (x > 0) & (z2 <= 1 / 64), near_parabolic, elliptic)


def _parabolic_factor(geometry):
    """Evaluate 1 - lam**3 without losing the gap near lam=1."""
    lam, gap = geometry
    diff = gap / jnp.where(lam > 0, 1 + lam, 1)
    return jnp.where(lam > 0, diff, 1 - lam) * (1 + lam + lam * lam)


def _safe_slope(d):
    """Bound the reciprocal near coalescing roots."""
    floor = like(_DTOF_FLOOR, d)
    return jnp.where(d >= 0.0, jnp.maximum(d, floor), jnp.minimum(d, -floor))


def _tangent_solve(linear, rhs):
    """Solve the scalar linearized equation at a converged interior root."""
    return rhs / _safe_slope(linear(jnp.ones_like(rhs)))


def _minimum_tof(s, geometry, mu, N, edge, iters):
    """Return the minimum time and its corresponding elliptic bracket endpoint."""

    def multirev():
        # The optimum moves with the geometry. Its motion contributes to
        # the second derivative of the minimum even though T_x vanishes.
        x = jax.lax.custom_root(
            lambda x: jax.grad(_tof_of_x)(x, s, geometry, mu, N),
            jnp.zeros_like(edge),
            lambda _, __: _tof_argmin_x(s, geometry, mu, N, edge, iters),
            _tangent_solve,
        )
        return _tof_of_x(x, s, geometry, mu, N), x

    def zero_rev():
        return jnp.sqrt(2 * s / mu) * s * _parabolic_factor(geometry) / 3, edge

    return jax.lax.cond(N == 0, zero_rev, multirev)


def _x_edge(s):
    """Keep the bracket strictly inside (-1, 1) in either precision."""
    return like(1 - max(_X_EPS, jnp.finfo(s.dtype).eps / 2), s)


def _tof_argmin_x(s, geometry, mu, N, edge, iters: int) -> Array:
    """Locate the x minimizing ``T(x)`` via fixed-iteration ternary search.

    For ``N >= 1`` the minimum is the interior double-root point.
    """

    def body(_, bounds):
        lo, hi = bounds
        third = (hi - lo) / 3.0
        m1 = lo + third
        m2 = hi - third
        shrink_lo = _tof_of_x(m1, s, geometry, mu, N) > _tof_of_x(
            m2, s, geometry, mu, N
        )
        return (jnp.where(shrink_lo, m1, lo), jnp.where(shrink_lo, hi, m2))

    lo, hi = jax.lax.fori_loop(0, iters, body, (-edge, edge))
    return 0.5 * (lo + hi)


def _bisect_x(tof, s, geometry, mu, N, lo, hi, iters: int) -> Array:
    """Bisection root of ``T(x) = tof`` on a monotone bracket ``[lo, hi]``."""

    def body(_, bounds):
        lo_i, hi_i = bounds
        mid = 0.5 * (lo_i + hi_i)
        f_mid = _tof_of_x(mid, s, geometry, mu, N) - tof
        f_lo = _tof_of_x(lo_i, s, geometry, mu, N) - tof
        same = jnp.sign(f_mid) == jnp.sign(f_lo)
        return (jnp.where(same, mid, lo_i), jnp.where(same, hi_i, mid))

    lo_f, hi_f = jax.lax.fori_loop(0, iters, body, (lo, hi))
    return 0.5 * (lo_f + hi_f)


def _newton_polish(x, tof, s, geometry, mu, N, edge, steps: int) -> Array:
    """Refine the primal root before implicit differentiation."""
    dtof_dx = jax.grad(_tof_of_x, argnums=0)
    for _ in range(steps):
        f = _tof_of_x(x, s, geometry, mu, N) - tof
        d = dtof_dx(x, s, geometry, mu, N)
        x = jnp.clip(x - f / _safe_slope(d), -edge, edge)
    return x


def _terminal_velocities(r1, r2, x, s, geometry, mu, long_way, r1n, r2n, c) -> tuple:
    """Resolve radial and transverse speeds without dividing by sin(angle)."""
    lam, gap = geometry
    u1, u2 = r1 / r1n, r2 / r2n
    normal = jnp.cross(u1, u2)
    normal = jnp.where(long_way, -normal, normal) / jnp.linalg.norm(normal)
    gamma = jnp.sqrt(mu * (s / 2))
    rho = (r1n - r2n) / c
    sigma = jnp.sqrt(r1n * r2n) * jnp.linalg.norm(u1 - u2) / c
    y = jnp.sqrt(gap + (lam * x) ** 2)
    difference, total = lam * y - x, lam * y + x
    transverse = sigma * (y + lam * x)
    v1 = (
        gamma
        / r1n
        * ((difference - rho * total) * u1 + transverse * jnp.cross(normal, u1))
    )
    v2 = (
        gamma
        / r2n
        * (-(difference + rho * total) * u2 + transverse * jnp.cross(normal, u2))
    )
    return v1, v2


def lambert_solve(
    r1: Array,
    r2: Array,
    tof: Array,
    mu: Array,
    N=0,
    long_way=False,
    high_branch=False,
    *,
    bisect_iters: int = 64,
    ternary_iters: int = 104,
    polish_steps: int = 2,
) -> tuple[Array, Array, Array]:
    """Solve the elliptic Lambert problem for one ``(N, way, branch)`` family.

    Args:
        r1: Position at the first epoch, shape ``(3,)``.
        r2: Position at the second epoch, shape ``(3,)``.
        tof: Time of flight between the epochs, in the time unit of ``mu``
            (days for ``mu`` in AU^3/day^2).
        mu: Gravitational parameter ``G * M``.
        N: Complete revolutions on the arc (int, traceable).
        long_way: Transfer angle above pi (flips the orbit normal).
        high_branch: For ``N >= 1``, select the larger-x of the two roots.
            No high branch exists for ``N = 0`` (flagged invalid).
        bisect_iters: Fixed bisection iterations (static).
        ternary_iters: Fixed ternary-search iterations for the TOF
            minimum used to bracket and to test existence (static).
        polish_steps: Newton refinements (static). Even zero steps retains
            implicit derivatives. These assume a converged interior solution
            away from the double root, where sensitivity is unbounded.

    Returns:
        tuple[Array, Array, Array]: Terminal velocities and validity flag:

            - ``v1``: Velocity at ``r1``, shape ``(3,)``.
            - ``v2``: Velocity at ``r2``, shape ``(3,)``.
            - ``valid``: Boolean; False when no elliptic solution exists for
              this ``(N, long_way, high_branch)`` family (outputs are then
              meaningless and must be masked by the caller). A transfer angle of
              0 or pi leaves the plane of the orbit open. It is not flagged, and
              the velocities then mean nothing.
    """
    dtype = promoted_dtype(r1, r2, tof, mu)
    r1, r2, tof, mu = (jnp.asarray(value, dtype=dtype) for value in (r1, r2, tof, mu))
    r1n, r2n, c, s, geometry = _geometry(r1, r2, long_way)

    edge = _x_edge(s)
    tof_min, x_min = _minimum_tof(s, geometry, mu, N, edge, ternary_iters)

    def solve(_, __):
        lo = jnp.where(high_branch, x_min, -edge)
        hi = jnp.where(high_branch, edge, x_min)
        seed = _bisect_x(tof, s, geometry, mu, N, lo, hi, bisect_iters)
        return _newton_polish(seed, tof, s, geometry, mu, N, edge, polish_steps)

    x = jax.lax.custom_root(
        lambda x: _tof_of_x(x, s, geometry, mu, N) - tof,
        jnp.zeros_like(edge),
        solve,
        _tangent_solve,
    )

    v1, v2 = _terminal_velocities(r1, r2, x, s, geometry, mu, long_way, r1n, r2n, c)
    is_multirev = jnp.asarray(N) >= 1
    reaches_minimum = jnp.where(is_multirev, tof >= tof_min, tof > tof_min)
    valid = reaches_minimum & (is_multirev | ~jnp.asarray(high_branch))
    return v1, v2, valid


def lambert_tof_min(
    r1: Array,
    r2: Array,
    mu: Array,
    N=0,
    long_way=False,
    *,
    ternary_iters: int = 104,
) -> Array:
    """Minimum elliptic time of flight for an ``N``-revolution transfer.

    For ``N >= 1`` this is the TOF at the double-root point (solutions
    exist iff ``tof >= lambert_tof_min``); for ``N = 0`` it is the
    parabolic limit, which bounds the elliptic family from below. Interior
    minima are differentiated through the stationarity condition.

    Args:
        r1: Position at the first epoch, shape ``(3,)``.
        r2: Position at the second epoch, shape ``(3,)``.
        mu: Gravitational parameter ``G * M``.
        N: Complete revolutions on the arc (int, traceable).
        long_way: Transfer angle above pi.
        ternary_iters: Fixed ternary-search iterations (static).

    Returns:
        The minimum time of flight, in the time unit of ``mu`` (days for
        ``mu`` in AU^3/day^2).
    """
    dtype = promoted_dtype(r1, r2, mu)
    r1, r2, mu = (jnp.asarray(value, dtype=dtype) for value in (r1, r2, mu))
    _, _, _, s, geometry = _geometry(r1, r2, long_way)
    minimum, _ = _minimum_tof(s, geometry, mu, N, _x_edge(s), ternary_iters)
    return minimum
