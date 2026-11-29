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

    Truth source: the first-order tangent-plane formula evaluated by hand for an
    observer at (0, 0.917, 0.398) AU; tolerance is float round-off.
    """
    frame = SkyFrame(10.0, ra_deg=0.0, dec_deg=0.0)
    east, north = frame.parallax_factor(
        jnp.zeros(()), observer_AU=jnp.array([0.0, 0.917, 0.398])
    )
    assert float(east) == pytest.approx(-0.917, abs=1e-6)
    assert float(north) == pytest.approx(-0.398, abs=1e-6)


@pytest.mark.parametrize(
    ("ra", "dec", "east", "north"),
    [
        (100.0, 75.0, 0.15652378377011814, -0.9277889421964487),
        (90.0, 40.0, 0.3, -0.8589500871527715),
        (270.0, -60.0, -0.3, -0.917820323027551),
    ],
)
def test_parallax_factor_off_equator_explicit_observer(ra, dec, east, north):
    """Fails if the factor drops cos(dec), flips an axis sign or swaps sin and cos.

    Truth source: the observer (0.3, -0.8, 0.45) AU projected on the east and
    north unit vectors of the sightline, built from the 3D direction vectors
    e = (-sin ra, cos ra, 0) and n = (-sin dec cos ra, -sin dec sin ra, cos dec)
    as (-obs . e, -obs . n); the literals were computed once with those dot
    products, outside the function. Tolerance is float round-off at order 1 AU.
    """
    frame = SkyFrame(10.0, ra_deg=ra, dec_deg=dec)
    got_east, got_north = frame.parallax_factor(
        jnp.zeros(()), observer_AU=jnp.array([0.3, -0.8, 0.45])
    )
    tol = 1e-5 if jnp.zeros(()).dtype == jnp.float32 else 1e-12
    assert float(got_east) == pytest.approx(east, abs=tol)
    assert float(got_north) == pytest.approx(north, abs=tol)


@pytest.mark.float64_only(reason="astropy cross-check at 1e-6 arcsec")
@pytest.mark.parametrize("ra, dec", [(100.0, 75.0), (90.0, 40.0), (270.0, -60.0)])
def test_parallax_shift_matches_astropy_apparent_offsets(ra, dec):
    """Fails if the displacement of a source at infinity from its host is wrong.

    Truth source: astropy. A host at 10 pc and a source at infinity on the same
    barycentric sightline, both seen from the observer (0.3, -0.8, 0.45) AU, are
    differenced with SkyCoord.spherical_offsets_to. The tangent-plane first
    order omits terms of order (0.1 arcsec)^2 = 5e-8 arcsec; tolerance 1e-6
    arcsec.
    """
    import astropy.units as u
    import numpy as np
    from astropy.coordinates import SkyCoord

    observer = np.array([0.3, -0.8, 0.45])
    a, d = math.radians(ra), math.radians(dec)
    sight = np.array(
        [math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)]
    )
    au_per_pc = 206264.80624709636

    def apparent(distance_pc):
        vec = sight * distance_pc * au_per_pc - observer
        return SkyCoord(
            x=vec[0], y=vec[1], z=vec[2], representation_type="cartesian"
        ).represent_as("spherical")

    host = SkyCoord(apparent(10.0), frame="icrs")
    source = SkyCoord(apparent(1e9), frame="icrs")
    d_east, d_north = host.spherical_offsets_to(source)
    frame = SkyFrame(10.0, ra_deg=ra, dec_deg=dec)
    east, north = frame.parallax_factor(
        jnp.zeros(()), observer_AU=jnp.asarray(observer)
    )
    expected = -100.0 * 1e-3 * np.array([float(east), float(north)])
    got = np.array([d_east.to_value(u.arcsec), d_north.to_value(u.arcsec)])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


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


def test_default_observer_is_the_earth_ephemeris():
    """Fails if the default observer is derived apart from the Earth ephemeris.

    Truth: the factor with ``observer_AU`` set to ``earth_position_equatorial``
    at each time, the one Earth position the package exposes. Tolerance:
    exact, since both sides evaluate the same expression.
    """
    from hwoutils.epoch import Epoch

    from orbix.observatory import parallax_factor_AU
    from orbix.observatory.solar_system import earth_position_equatorial

    epoch = Epoch(2451545.0)
    days = jnp.asarray([0.0, 91.25, 200.0, 333.3])
    earth = jax.vmap(lambda d: earth_position_equatorial(epoch, d))(days)
    default = parallax_factor_AU(40.0, -20.0, epoch, days)
    explicit = parallax_factor_AU(40.0, -20.0, epoch, days, observer_AU=earth)
    for got, want in zip(default, explicit, strict=True):
        assert jnp.array_equal(got, want)


def test_sky_position_and_proper_motion_are_strong_float_leaves():
    """Fails if the distance, sky coordinates and proper motion take different leaves.

    Truth: the float-leaf contract (``hwoutils.leaves.as_float_leaf``): an
    integer or a Python number becomes a strong floating leaf of the
    construction dtype, the same for all five quantities. Tolerance: none,
    a dtype and weak-type check.
    """
    frame = SkyFrame(
        10, ra_deg=120, dec_deg=-30.0, pm_east_mas_per_yr=5, pm_north_mas_per_yr=1.0
    )
    leaves = (
        frame.dist_pc,
        frame.ra_deg,
        frame.dec_deg,
        frame.pm_east_mas_per_yr,
        frame.pm_north_mas_per_yr,
    )
    assert {leaf.dtype for leaf in leaves} == {frame.pm_east_mas_per_yr.dtype}
    assert jnp.issubdtype(frame.ra_deg.dtype, jnp.floating)
    assert not any(leaf.weak_type for leaf in leaves)
