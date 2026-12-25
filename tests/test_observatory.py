"""Tests for orbix.observatory module."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import J2000_JD, two_pi
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orbix.observatory import (
    L2HaloObserver,
    ecliptic_pointing,
    is_observable,
    sun_ecliptic_longitude_deg,
)
from orbix.observatory.solar_system import (
    OBLIQUITY_J2000_DEG,
    _rot1,
    earth_position_ecliptic,
    eclip2equat,
    equat2eclip,
    equatorial_to_ecliptic_deg,
    planet_position_ecliptic,
)

_J2000 = Epoch(J2000_JD, scale="tt")
# MJD 60575.25: the bundled halo-orbit equinox
_EQUINOX = Epoch(2400000.5, 60575.25, scale="tt")


@jax.jit
def _frame_round_trips(vectors, angle):
    """Keep scalar/batch transform shapes and matrix shapes constant."""
    forward = equat2eclip(vectors)
    backward = eclip2equat(vectors)
    return (
        eclip2equat(forward),
        equat2eclip(backward),
        eclip2equat(equat2eclip(vectors[0])),
        equat2eclip(jnp.eye(3)),
        eclip2equat(jnp.eye(3)),
        _rot1(angle),
        _rot1(-angle),
        forward,
    )


# ============================================================================
# Solar system ephemerides
# ============================================================================


class TestSolarSystemEphemerides:
    """Test Vallado ephemerides against expected values."""

    def test_obliquity_j2000(self):
        """The J2000 mean obliquity is 23.439 deg."""
        assert jnp.isclose(OBLIQUITY_J2000_DEG, 23.439279, atol=1e-4)

    @pytest.mark.parametrize(
        ("body", "expected", "atol"),
        [
            ("Mercury", (-0.068285, 0.303504, 0.031067), 2.5e-4),
            ("Venus", (-0.085839, 0.714011, 0.014770), 2.5e-4),
            ("Earth", (-0.173873, 0.967835, -0.000065), 2.5e-4),
            ("Mars", (1.278617, -0.521281, -0.042269), 2.5e-4),
            ("Jupiter", (-4.018025, -3.638732, 0.104937), 3e-3),
            ("Saturn", (5.502246, 7.269691, -0.345731), 4e-2),
        ],
    )
    def test_planets_stand_where_the_reference_ephemeris_has_them(
        self, body, expected, atol
    ):
        """A digit of an element that is wrong moves a planet by more than this.

        Truth: astropy get_body_barycentric (builtin ephemeris) on 1 January 2030,
        from the Sun, turned into the ecliptic of J2000; the Earth is its barycenter
        with the Moon. Tolerance [AU]: the elements leave out what the planets do to
        each other, 2e-4 AU for the inner ones, 2e-3 for Jupiter and 0.03 for Saturn.
        """
        found = planet_position_ecliptic(body, Epoch(2462502.5), 0.0)
        np.testing.assert_allclose(found, expected, rtol=0, atol=atol)

    @example(
        vectors=np.array([[1.0, 0.5, 0.3]] * 4),
        angle=np.pi,
    )
    @given(
        vectors=arrays(
            np.float64,
            (4, 3),
            elements=st.floats(-100.0, 100.0, allow_nan=False, allow_infinity=False),
        ),
        angle=st.floats(-two_pi, two_pi, allow_nan=False, allow_infinity=False),
    )
    def test_equat_eclip_roundtrip(self, vectors, angle):
        """Two inverse planar rotations recover the vector and its norm.

        Each rotation rounds its sine/cosine, two products and their sum.
        Twelve operations cover input casting, both rotations and the norm.
        Six unit-scale operations cover the orthogonality dot or the
        determinant of the embedded 2-by-2 rotation. Below the normal range
        the device can flush a vector component to zero.
        """
        first, second, scalar, forward, backward, turn, back, rotated = map(
            np.asarray,
            _frame_round_trips(jnp.asarray(vectors), jnp.asarray(angle)),
        )
        unit = np.ones((), dtype=first.dtype)
        ortho_tol = float(ulps(6, unit))
        vector_tol = float(ulps(12, unit)) * np.hypot.reduce(
            vectors, axis=1
        ).max() + 4 * float(np.finfo(first.dtype).tiny)
        np.testing.assert_allclose(first, vectors, rtol=0, atol=vector_tol)
        np.testing.assert_allclose(second, vectors, rtol=0, atol=vector_tol)
        np.testing.assert_allclose(scalar, vectors[0], rtol=0, atol=vector_tol)
        for matrix, inverse in ((forward, backward), (turn, back)):
            np.testing.assert_allclose(
                matrix @ inverse, np.eye(3), atol=ortho_tol, rtol=0
            )
            np.testing.assert_allclose(
                matrix.T @ matrix, np.eye(3), atol=ortho_tol, rtol=0
            )
            np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=ortho_tol, rtol=0)
        np.testing.assert_allclose(
            np.hypot.reduce(rotated.astype(np.float64), axis=1),
            np.hypot.reduce(vectors, axis=1),
            rtol=0,
            atol=vector_tol,
        )

    def test_jit_planet_position(self):
        """Planet position should be JIT-compilable."""
        f = jax.jit(lambda t: planet_position_ecliptic("Earth", _J2000, t))
        r = f(0.0)
        assert r.shape == (3,)
        assert jnp.isfinite(r).all()

    def test_planet_position_ecliptic_scalar_time_ok(self):
        """A scalar time_d works."""
        r = planet_position_ecliptic("Earth", _J2000, 0.0)
        assert r.shape == (3,)

    def test_planet_position_ecliptic_array_time_raises(self):
        """Array time_d should raise instead of silently returning wrong results."""
        with pytest.raises(ValueError):
            planet_position_ecliptic("Earth", _J2000, jnp.array([0.0, 1.0]))

    def test_equatorial_to_ecliptic_deg(self):
        """The ecliptic pole is at RA 270 deg, Dec 90 deg minus the obliquity."""
        pole_dec = 90.0 - OBLIQUITY_J2000_DEG
        _, beta = equatorial_to_ecliptic_deg(270.0, pole_dec)
        assert jnp.isclose(beta, 90.0, atol=1e-9)
        lon, beta = equatorial_to_ecliptic_deg(0.0, 0.0)
        assert jnp.isclose(lon, 0.0, atol=1e-9) and jnp.isclose(beta, 0.0, atol=1e-9)
        lon, beta = equatorial_to_ecliptic_deg(90.0, 0.0)
        assert jnp.isclose(lon, 90.0, atol=1e-9)
        assert jnp.isclose(beta, -OBLIQUITY_J2000_DEG, atol=1e-9)


# ============================================================================
# Observatory L2 halo orbit
# ============================================================================


class TestL2HaloObserver:
    """Test L2 halo orbit module."""

    @pytest.fixture
    def obs(self):
        """Default L2 halo observatory fixture."""
        return L2HaloObserver.from_default()

    def test_position_distance(self, obs):
        """Observatory should be ~1.01 AU from Sun (near L2)."""
        pos = obs.position_ecliptic_AU(_J2000, 0.0)
        dist = jnp.linalg.norm(pos)
        assert 0.98 < float(dist) < 1.05

    def test_position_3d(self, obs):
        """Position should be a 3-vector."""
        pos = obs.position_ecliptic_AU(_J2000, 0.0)
        assert pos.shape == (3,)

    def test_a_table_out_of_order_is_refused(self, tmp_path):
        """Fails if rows that are not in order of time are interpolated."""
        table = dict(period_yr=0.5, L2_dist_AU=1.01, mu=3e-6, r_earth_AU=np.eye(3))
        np.savez(tmp_path / "halo.npz", t_yr=[0.0, 0.5, 0.2], **table)
        with pytest.raises(ValueError, match="increasing"):
            L2HaloObserver.from_npz(tmp_path / "halo.npz")

    def test_period(self, obs):
        """Halo period should be ~0.49 years (~180 days)."""
        assert 0.4 < obs.period_yr < 0.6

    def test_solar_elongation_range(self, obs):
        """Solar elongation is in [0, 180] deg."""
        angle = obs.solar_elongation_deg(0.0, 30.0, _J2000, 0.0)
        assert 0.0 <= float(angle) <= 180.0

    def test_jit_position(self, obs):
        """Position should work with eqx.filter_jit."""
        f = eqx.filter_jit(obs.position_ecliptic_AU)
        pos = f(_J2000, 0.0)
        assert jnp.isfinite(pos).all()

    def test_vmap_over_time(self, obs):
        """Vmap over multiple times should work."""
        times = jnp.linspace(0.0, 365.0, 20)
        positions = jax.vmap(lambda t: obs.position_ecliptic_AU(_J2000, t))(times)
        assert positions.shape == (20, 3)
        assert jnp.isfinite(positions).all()

    def test_vmap_over_targets(self, obs):
        """Vmap over multiple targets for solar elongation."""
        ras = jnp.linspace(0, 360.0, 10)
        decs = jnp.ones(10) * 30.0

        def get_angle(ra, dec):
            return obs.solar_elongation_deg(ra, dec, _J2000, 0.0)

        angles = jax.vmap(get_angle)(ras, decs)
        assert angles.shape == (10,)
        assert jnp.isfinite(angles).all()

    def test_gradient_solar_elongation(self, obs):
        """Solar elongation is differentiable with respect to time."""
        grad_fn = jax.grad(lambda t: obs.solar_elongation_deg(57.0, 29.0, _J2000, t))
        assert jnp.isfinite(grad_fn(0.0))


# ============================================================================
# Year-long Sun-target geometry invariants
# ============================================================================


class TestObservatoryGeometryInvariants:
    """Invariants of the L2-halo + RA/Dec geometry over a full year.

    These tests guard against confusing the 3D solar elongation with the
    helioecliptic longitude that indexes the zodiacal-light tables.
    """

    @pytest.fixture
    def obs(self):
        """Default L2 halo observatory at the bundled equinox."""
        return L2HaloObserver.from_default()

    @pytest.fixture
    def time_d(self):
        """Year-long day sweep from the bundled equinox."""
        return jnp.linspace(0.0, 365.25, 73)

    def test_ecliptic_latitude_constant_for_fixed_target(self, time_d):
        """For a sky-fixed target the ecliptic latitude does not change in time."""
        lats, _ = ecliptic_pointing(0.0, 60.0, _EQUINOX, time_d)
        assert float(lats.max() - lats.min()) < 1e-9

    def test_ecliptic_plane_target_sweeps_full_longitude(self, time_d):
        """An ecliptic-plane target visits both anti-Sun and conjunction."""
        _, dlon = ecliptic_pointing(0.0, 0.0, _EQUINOX, time_d)
        assert float(jnp.abs(dlon).max()) > 175.0, "Did not reach anti-Sun."
        assert float(jnp.abs(dlon).min()) < 5.0, "Did not reach conjunction."

    def test_high_latitude_target_never_at_conjunction(self, obs, time_d):
        """A target at |ecliptic latitude| of 65 deg never nears the Sun.

        The minimum 3D elongation is bounded below by the ecliptic latitude.
        """
        elongs = jax.vmap(lambda t: obs.solar_elongation_deg(0.0, 80.0, _EQUINOX, t))(
            time_d
        )
        assert float(elongs.min()) > 50.0

    def test_solar_elongation_matches_helioecliptic_longitude_on_ecliptic(self, obs):
        """On the ecliptic the great-circle angle equals the longitude difference.

        The tolerance covers the halo-orbit shift of the Sun's direction,
        up to about 0.33 deg.
        """
        t = 91.0
        elong = float(obs.solar_elongation_deg(0.0, 0.0, _EQUINOX, t))
        _, dlon = ecliptic_pointing(0.0, 0.0, _EQUINOX, t)
        assert abs(elong - abs(float(dlon))) < 0.5

    def test_solar_elongation_diverges_from_helioecliptic_longitude_off_ecliptic(
        self, obs
    ):
        """At high latitude the elongation and the longitude difference differ.

        Feeding the elongation into a zodiacal-light table lookup in place of
        the helioecliptic longitude would be wrong; this pins the difference.
        """
        elong = float(obs.solar_elongation_deg(0.0, 60.0, _EQUINOX, 0.0))
        _, dlon = ecliptic_pointing(0.0, 60.0, _EQUINOX, 0.0)
        assert abs(elong - abs(float(dlon))) > 10.0

    def test_geocentric_sun_direction_close_to_halo_observer(self, obs, time_d):
        """The Sun's longitude from the telescope differs from the geocentric one.

        The halo orbit moves the telescope off the Sun-Earth line by up to
        about 0.01 AU, shifting the Sun's direction by at most about 0.35 deg.
        """
        position = jax.vmap(lambda t: obs.position_ecliptic_AU(_EQUINOX, t))(time_d)
        halo_lon = jnp.degrees(jnp.arctan2(-position[:, 1], -position[:, 0]))
        geo_lon = sun_ecliptic_longitude_deg(_EQUINOX, time_d)
        diff = (halo_lon - geo_lon + 180.0) % 360.0 - 180.0
        assert float(jnp.abs(diff).max()) < 0.35


# ============================================================================
# Keepout
# ============================================================================


class TestKeepout:
    """Test keepout zone checks."""

    def test_each_limit_blocks_its_own_side(self):
        """Four limits, and four targets of which each breaks one.

        The observer stands beside the Earth, so the Sun and the Earth are 90 deg
        apart. Fails if a limit is ignored, or belongs to the other body.
        """
        earth = earth_position_ecliptic(_J2000, 0.0)
        side = jnp.array([-earth[1], earth[0], 0.0])
        observer = earth + 0.01 * side
        # Toward the Sun, away from it, toward the Earth and away from it.
        x, y, z = eclip2equat(jnp.stack([-earth, earth, -side, side])).T
        ra_deg = jnp.degrees(jnp.arctan2(y, x))
        dec_deg = jnp.degrees(jnp.arctan2(z, jnp.hypot(x, y)))
        names = (
            "ko_sun_min_deg",
            "ko_sun_max_deg",
            "ko_earth_min_deg",
            "ko_earth_max_deg",
        )
        limits = jnp.tile(jnp.array([0.0, 180.0, 0.0, 180.0]), (4, 1))
        limits = jnp.where(jnp.eye(4), jnp.array([45.0, 135.0, 45.0, 135.0]), limits)

        def seen(ra, dec, row):
            given = dict(zip(names, row, strict=True))
            return is_observable(observer, ra, dec, _J2000, 0.0, **given)

        targets = jax.vmap(seen, in_axes=(0, 0, None))
        blocked = ~jax.jit(jax.vmap(targets, in_axes=(None, None, 0)))(
            ra_deg, dec_deg, limits
        )
        np.testing.assert_array_equal(blocked, np.eye(4))
        # 45 deg from the Sun is the limit where none is given.
        assert not is_observable(observer, ra_deg[0], dec_deg[0], _J2000, 0.0)
        assert is_observable(observer, ra_deg[1], dec_deg[1], _J2000, 0.0)


def _old_angular_sep_deg(v1, v2):
    """The arccos form that ``_angular_sep_deg`` replaced (kept as the mutant)."""
    from orbix.observatory.keepout import _unit_vector

    cos_a = jnp.clip(jnp.dot(_unit_vector(v1), _unit_vector(v2)), -1, 1)
    return jnp.degrees(jnp.arccos(cos_a))


def _pair_at(angle_deg):
    """A fixed vector and a second at ``angle_deg`` from it, in unequal lengths."""
    a = jnp.radians(jnp.asarray(angle_deg))
    v1 = jnp.array([1.0, 0.0, 0.0], dtype=a.dtype) * 2.0
    v2 = jnp.stack([jnp.cos(a), jnp.sin(a), jnp.zeros_like(a)]) * 0.5
    return v1, v2


def test_angular_sep_matches_arccos_form_away_from_poles():
    """Values agree with the old arccos form, and with the true angle, off the poles."""
    from orbix.observatory.keepout import _angular_sep_deg

    grid = jnp.linspace(20.0, 160.0, 29)
    new = jnp.stack([_angular_sep_deg(*_pair_at(g)) for g in grid])
    old = jnp.stack([_old_angular_sep_deg(*_pair_at(g)) for g in grid])
    assert jnp.all(jnp.abs(new - old) <= ulps(8, 160.0).astype(new.dtype))
    assert jnp.all(jnp.abs(new - grid) <= ulps(8, 160.0).astype(new.dtype))


def _sep_of_angle(angle_deg):
    from orbix.observatory.keepout import _angular_sep_deg

    return _angular_sep_deg(*_pair_at(angle_deg))


@pytest.mark.parametrize("pole", [0.0, 180.0])
def test_angular_sep_gradient_finite_at_poles(pole):
    """The gradient is finite at exactly 0 and 180 degrees."""
    from orbix.observatory.keepout import _angular_sep_deg

    v1 = jnp.array([0.3, -0.4, 0.5])
    v2 = v1 if pole == 0.0 else -v1
    for g in jax.grad(_angular_sep_deg, argnums=(0, 1))(v1, v2):
        assert jnp.all(jnp.isfinite(g))


def test_angular_sep_value_at_poles():
    """Identical vectors give a rounding-scale residue; opposite give exactly 180."""
    from orbix.observatory.keepout import _angular_sep_deg

    v1 = jnp.array([0.3, -0.4, 0.5])
    eps = float(jnp.finfo(v1.dtype).eps)
    assert abs(float(_angular_sep_deg(v1, v1))) <= float(np.degrees(2 * eps))
    assert float(_angular_sep_deg(v1, -v1)) == 180.0


_NEAR_POLE = [1e-3, 1e-2, 1e-1, 179.9, 179.99]


def _slope_error(sep_of_angle, angle):
    """Distance of d(separation)/d(angle) from the exact unit slope."""
    return abs(float(jax.grad(sep_of_angle)(jnp.asarray(angle))) - 1.0)


_SLOPE_TOL = 1e-9


@pytest.mark.parametrize(
    "angle", [1e-3, 1e-2, 1e-1, 1.0, 60.0, 120.0, 179.0, 179.9, 179.99]
)
def test_angular_sep_gradient_is_unit_slope_including_near_poles(angle):
    """Rotating v2 by d(angle) changes the separation by exactly d(angle)."""
    err = _slope_error(_sep_of_angle, angle)
    assert err < _SLOPE_TOL


def test_angular_sep_gradient_matches_central_difference():
    """The gradient agrees with a central difference."""
    from orbix.observatory.keepout import _angular_sep_deg

    v1 = jnp.array([1.0, 0.2, -0.3])
    v2 = jnp.array([-0.4, 0.9, 0.1])
    h = 1e-6
    tol = 1e-7
    g = jax.grad(_angular_sep_deg)(v1, v2)
    for k in range(3):
        e = jnp.zeros(3, v1.dtype).at[k].set(h)
        fd = (_angular_sep_deg(v1 + e, v2) - _angular_sep_deg(v1 - e, v2)) / (2 * h)
        assert abs(float(g[k] - fd)) < tol


def _old_sep_of_angle(angle_deg):
    return _old_angular_sep_deg(*_pair_at(angle_deg))


def test_old_arccos_form_fails_the_gradient_tests():
    """Mutant guard: the arccos form fails the same slope check by a wide margin.

    At 1e-3 degrees the old form misses the unit slope by more than ten times the
    tolerance, so the kill does not rest on a tolerance edge. The new form
    passes every near-pole angle.
    """
    tol = _SLOPE_TOL
    for angle in _NEAR_POLE:
        assert _slope_error(_sep_of_angle, angle) < tol
    old_err = _slope_error(_old_sep_of_angle, 1e-3)
    assert old_err > 10 * tol or not np.isfinite(old_err)
