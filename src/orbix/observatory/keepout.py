"""Sun/Earth keepout zone checks.

Determines whether a target star is observable based on angular separation
from bright solar system bodies.  Port of the keepout logic from
``EXOSIMS.Prototypes.Observatory.keepout``, simplified to Sun + Earth (the
Moon is dropped as negligible against the L2 geometry; see ``is_observable``).
"""

from __future__ import annotations

import jax.numpy as jnp
from hwoutils.epoch import Epoch
from hwoutils.numerics import safe_norm
from hwoutils.precision import like
from jaxtyping import Array, ArrayLike

from orbix.observatory.solar_system import (
    earth_position_ecliptic,
    equatorial_to_ecliptic_deg,
)


def _unit_vector(v: jnp.ndarray) -> jnp.ndarray:
    """Normalize vector to unit length."""
    return v / jnp.maximum(jnp.linalg.norm(v), like(1e-30, v))


def _angular_sep_deg(v1: jnp.ndarray, v2: jnp.ndarray) -> jnp.ndarray:
    """Angular separation between two direction vectors (degrees).

    Uses ``arctan2(|u1 x u2|, u1 . u2)``, which stays accurate and has a finite
    gradient at 0 and 180 degrees, where ``arccos`` is singular. Exactly at a
    pole the value and gradient are finite but not exactly the cone's: for
    identical vectors the cross product is a rounding residue (about 4e-16 degrees
    in float64, 9e-7 in float32) whose gradient has an arbitrary direction, while
    opposite vectors give exactly 180 degrees.
    """
    u1 = _unit_vector(v1)
    u2 = _unit_vector(v2)
    return jnp.degrees(jnp.arctan2(safe_norm(jnp.cross(u1, u2)), jnp.dot(u1, u2)))


def target_ecliptic_direction(ra_deg: float, dec_deg: float) -> jnp.ndarray:
    """Unit vector toward a J2000 target in the heliocentric ecliptic frame.

    Args:
        ra_deg: Target right ascension in degrees, J2000.
        dec_deg: Target declination in degrees, J2000.

    Returns:
        Unit vector of shape (3,) toward the target in the heliocentric ecliptic frame.
    """
    lon, lat = map(jnp.radians, equatorial_to_ecliptic_deg(ra_deg, dec_deg))
    return jnp.array(
        [jnp.cos(lat) * jnp.cos(lon), jnp.cos(lat) * jnp.sin(lon), jnp.sin(lat)]
    )


def body_angle_deg(
    obs_pos_eclip: jnp.ndarray,
    body_pos_eclip: jnp.ndarray,
    ra_deg: float,
    dec_deg: float,
) -> float:
    """Angle between a solar system body and a target as seen from the observatory.

    It is for one target and one time. Map it over more with ``jax.vmap``.

    Args:
        obs_pos_eclip: Spacecraft heliocentric ecliptic position (AU).
        body_pos_eclip: Body heliocentric ecliptic position (AU).
        ra_deg: Target right ascension [deg], J2000.
        dec_deg: Target declination [deg], J2000.

    Returns:
        Angular separation in degrees, [0, 180].
    """
    # Direction from observer to body, and to the target (at infinity)
    body_dir = body_pos_eclip - obs_pos_eclip
    dtype = jnp.result_type(body_dir, ra_deg, dec_deg, 0.0)
    target = target_ecliptic_direction(
        jnp.asarray(ra_deg, dtype=dtype), jnp.asarray(dec_deg, dtype=dtype)
    )
    # Three targets would else be taken for the three components of one direction.
    if body_dir.shape != (3,) or target.shape != (3,):
        raise ValueError(
            "an angle is that of one target at one time, with positions of shape (3,): "
            "use jax.vmap for more"
        )
    return _angular_sep_deg(body_dir, target)


def is_observable(
    obs_pos_eclip: jnp.ndarray,
    ra_deg: float,
    dec_deg: float,
    epoch: Epoch,
    time_d: ArrayLike,
    ko_sun_min_deg: float = 45.0,
    ko_sun_max_deg: float = 180.0,
    ko_earth_min_deg: float = 0.0,
    ko_earth_max_deg: float = 180.0,
) -> Array:
    """Check if a target is observable (outside all keepout zones).

    Args:
        obs_pos_eclip: Spacecraft heliocentric ecliptic position (AU), shape ``(3,)``.
        ra_deg: Target right ascension [deg], J2000.
        dec_deg: Target declination [deg], J2000.
        epoch: Static day zero of ``time_d``.
        time_d: Days from ``epoch``, scalar, used for Earth's position.
        ko_sun_min_deg: Minimum Sun keepout angle (degrees).
        ko_sun_max_deg: Maximum Sun keepout angle (degrees).
        ko_earth_min_deg: Minimum Earth keepout angle (degrees).
        ko_earth_max_deg: Maximum Earth keepout angle (degrees).

    Returns:
        True if the target is observable, False if it falls in a keepout zone.
    """
    # Sun is at origin in heliocentric frame
    sun_pos = jnp.zeros_like(obs_pos_eclip)
    sun_angle_deg = body_angle_deg(obs_pos_eclip, sun_pos, ra_deg, dec_deg)
    sun_ok = (sun_angle_deg >= ko_sun_min_deg) & (sun_angle_deg <= ko_sun_max_deg)

    # Earth
    time = jnp.asarray(time_d, dtype=jnp.result_type(time_d, obs_pos_eclip, 0.0))
    earth_pos = earth_position_ecliptic(epoch, time)
    earth_angle_deg = body_angle_deg(obs_pos_eclip, earth_pos, ra_deg, dec_deg)
    earth_ok = (earth_angle_deg >= ko_earth_min_deg) & (
        earth_angle_deg <= ko_earth_max_deg
    )

    # The Moon is ~0.0026 AU from Earth -- negligible against the L2
    # geometry, so the Earth check stands in for it. Add explicit lunar
    # keepout only with a lunar ephemeris and its own angle limits.
    return sun_ok & earth_ok
