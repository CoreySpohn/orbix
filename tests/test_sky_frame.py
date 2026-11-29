"""SkyFrame optional sky position."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from orbix.system.core import SkyFrame


def test_positional_construction_has_no_position():
    """Positional construction leaves the position unset."""
    frame = SkyFrame(10.0)
    assert frame.ra_deg is None
    assert frame.dec_deg is None


def test_position_is_made_into_arrays():
    """Given coordinates become arrays."""
    frame = SkyFrame(10.0, ra_deg=120.0, dec_deg=-30.0)
    assert float(frame.ra_deg) == 120.0
    assert float(frame.dec_deg) == -30.0


def test_both_or_neither():
    """One coordinate without the other is refused."""
    with pytest.raises(ValueError, match="together"):
        SkyFrame(10.0, ra_deg=1.0)
    with pytest.raises(ValueError, match="together"):
        SkyFrame(10.0, dec_deg=1.0)


def test_shape_must_match_dist_pc():
    """The position must have the shape of dist_pc."""
    with pytest.raises(ValueError, match="shape of dist_pc"):
        SkyFrame(jnp.ones(3), ra_deg=jnp.ones(2), dec_deg=jnp.ones(3))
    with pytest.raises(ValueError, match="shape of dist_pc"):
        SkyFrame(jnp.ones(3), ra_deg=1.0, dec_deg=1.0)
    frame = SkyFrame(jnp.ones(3), ra_deg=jnp.arange(3.0), dec_deg=jnp.zeros(3))
    assert frame.ra_deg.shape == (3,)


def test_pytree_leaves_with_and_without_position():
    """Unset coordinates add no pytree leaves."""
    assert len(jax.tree_util.tree_leaves(SkyFrame(10.0))) == 1
    assert len(jax.tree_util.tree_leaves(SkyFrame(10.0, ra_deg=1.0, dec_deg=2.0))) == 3


def test_vmap_with_and_without_position():
    """A batched frame maps with and without a position."""
    d = jnp.array([5.0, 10.0])
    plain = eqx.filter_vmap(lambda f: f.dist_pc * 2)(SkyFrame(d))
    assert plain.shape == (2,)

    placed = SkyFrame(d, ra_deg=jnp.array([10.0, 20.0]), dec_deg=jnp.array([1.0, 2.0]))
    out = eqx.filter_vmap(lambda f: f.ra_deg + f.dec_deg)(placed)
    assert jnp.allclose(out, jnp.array([11.0, 22.0]))


def test_proper_motion_pair_and_shape():
    """Proper motion is stored as float leaves, given as a pair, shaped like dist_pc."""
    frame = SkyFrame(10.0, pm_east_mas_per_yr=100.0, pm_north_mas_per_yr=-50.0)
    assert float(frame.pm_east_mas_per_yr) == 100.0
    assert float(frame.pm_north_mas_per_yr) == -50.0
    assert SkyFrame(10.0).pm_east_mas_per_yr is None
    with pytest.raises(ValueError, match="together"):
        SkyFrame(10.0, pm_east_mas_per_yr=1.0)
    with pytest.raises(ValueError, match="shape of dist_pc"):
        SkyFrame(
            jnp.ones(3), pm_east_mas_per_yr=jnp.ones(2), pm_north_mas_per_yr=jnp.ones(2)
        )


def test_parallax_mas_is_inverse_distance():
    """Parallax [mas] is 1000 / dist_pc by the definition of the parsec."""
    assert float(SkyFrame(10.0).parallax_mas) == pytest.approx(100.0)


def test_parallax_factor_explicit_observer():
    """At ra = dec = 0 the factor is (-Y, -Z) of the observer, from the formula.

    Truth source: the spec's tangent-plane formula evaluated by hand for an
    observer at (0, 0.917, 0.398) AU; tolerance is float round-off.
    """
    frame = SkyFrame(10.0, ra_deg=0.0, dec_deg=0.0)
    east, north = frame.parallax_factor(
        jnp.zeros(()), observer_AU=jnp.array([0.0, 0.917, 0.398])
    )
    assert float(east) == pytest.approx(-0.917, abs=1e-6)
    assert float(north) == pytest.approx(-0.398, abs=1e-6)


def test_parallax_factor_earth_december_solstice():
    """The default observer is the Earth: at the solstice (0, r cos(eps), r sin(eps)).

    Truth source: at the December solstice the Sun's ecliptic longitude is 270
    deg, so the Earth sits at heliocentric ecliptic longitude 90 deg at
    r = 0.9837 AU (almanac distance on 2000-12-21), and the obliquity
    eps = 23.4393 deg rotates (0, r, 0) to (0, r cos eps, r sin eps). Tolerance
    0.003 AU covers the ephemeris, the 0.0001 AU almanac rounding and the
    hour of the solstice.
    """
    from hwoutils.epoch import Epoch

    r_au, eps = 0.9837, math.radians(23.4393)
    epoch = Epoch(2451545.0)  # J2000, so the offset in days stays small
    frame = SkyFrame(10.0, epoch=epoch, ra_deg=0.0, dec_deg=0.0)
    days = float(epoch.days(jd=2451899.57))  # 2000-12-21 01:37 UT
    east, north = frame.parallax_factor(jnp.asarray(days))
    assert float(east) == pytest.approx(-r_au * math.cos(eps), abs=0.003)
    assert float(north) == pytest.approx(-r_au * math.sin(eps), abs=0.003)


def test_parallax_factor_needs_position():
    """An unplaced frame refuses the parallax factor."""
    with pytest.raises(ValueError, match="sky position"):
        SkyFrame(10.0).parallax_factor(jnp.zeros(()))
