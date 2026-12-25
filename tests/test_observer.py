"""Observer trajectories: barycentric ICRS positions for parallax."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps

import orbix.observatory as observatory
from orbix.observatory import (
    AbstractObserver,
    GeocentricObserver,
    L2HaloObserver,
    PrecomputedObserver,
    orbit,
    sun_position_barycentric_AU,
)
from orbix.observatory.solar_system import earth_position_ecliptic
from orbix.testing import FixedObserver

# Barycentric ICRS positions [AU] of the Sun and the Earth at three TDB Julian
# dates spanning one Jupiter period (2025-01-01, 2030-12-06, 2036-11-09), from
# astropy 7 get_body_barycentric with the builtin (ERFA epv00) ephemeris.
_REFERENCE_JD = (2460676.5, 2462843.0, 2465009.5)
_SUN_AU = (
    (-0.005729903374235817, -0.004576425232147963, -0.0017885561410974637),
    (-0.0008587429405109148, 0.0011188806735288326, 0.0005531400508750894),
    (-1.9460624287592765e-06, -0.00704417169139071, -0.003030715323694755),
)
_EARTH_AU = (
    (-0.18441334710005877, 0.8826332630491643, 0.3828082227910744),
    (0.254348709706235, 0.8741584146509307, 0.3789868206009621),
    (0.6405866890927018, 0.6853556203757951, 0.2970863584634553),
)
# Largest error of the giant-planet barycentre against the reference over
# 2000-2040 (400 dates) is 2.5e-5 AU: the Vallado elements plus the omitted
# terrestrial planets. The Sun moves by up to 0.01 AU about the barycentre.
_SUN_TOL_AU = 4e-5
# The Vallado Earth is the Earth-Moon barycentre (up to 3.3e-5 AU from the
# geocentre); its largest error against the reference over 2000-2040 is 1.7e-4 AU.
_EARTH_TOL_AU = 2.5e-4


@pytest.mark.parametrize("index", range(3))
def test_barycentre_and_earth_match_the_reference_ephemeris(index):
    """Fails if the barycentre offset is dropped, misrotated or misweighted.

    Truth source: stored astropy (ERFA epv00) barycentric vectors of the Sun and
    the Earth. Tolerance: physical, 4e-5 AU for the Sun and 2.5e-4 AU for the
    Earth, each above the measured ephemeris error (see the constants) and well
    below the 1.5e-3 to 7.7e-3 AU solar offset at these dates.
    """
    epoch = Epoch(_REFERENCE_JD[index])
    sun = np.asarray(sun_position_barycentric_AU(epoch, 0.0))
    np.testing.assert_allclose(sun, _SUN_AU[index], rtol=0, atol=_SUN_TOL_AU)
    earth = np.asarray(GeocentricObserver().position_AU(epoch, 0.0))
    np.testing.assert_allclose(earth, _EARTH_AU[index], rtol=0, atol=_EARTH_TOL_AU)


def test_halo_observer_sits_near_l2_on_the_anti_sun_line():
    """Fails if the halo observer returns the Earth or skips the equatorial rotation.

    Truth source: Sun-Earth L2 lies about 0.01 AU beyond the Earth on the
    anti-Sun line, and the bundled halo stays within its tabulated amplitude
    (the largest offset of the table from that line, 5.7e-3 AU) of it. At 12
    dates over a year the halo-minus-Earth vector has a norm between 0.008 and
    0.013 AU, points away from the Sun, and lies within the amplitude of the
    line. Tolerance: 1e-4 AU on the amplitude, the Earth's distance from the
    J2000 ecliptic (under 7e-5 AU before 2040), which the halo model places at
    zero.
    """
    epoch = Epoch(2462502.5)
    days = jnp.linspace(0.0, 365.25, 12, endpoint=False)
    halo = L2HaloObserver.from_default()
    earth = GeocentricObserver().position_AU(epoch, days)
    offset = np.asarray(halo.position_AU(epoch, days) - earth)
    heliocentric = np.asarray(earth - sun_position_barycentric_AU(epoch, days))
    anti_sun = heliocentric / np.linalg.norm(heliocentric, axis=-1, keepdims=True)
    along = np.sum(offset * anti_sun, axis=-1)
    across = np.linalg.norm(offset - along[:, None] * anti_sun, axis=-1)
    table = np.asarray(halo.r_earth_AU)
    amplitude = np.hypot(table[:, 1], table[:, 2]).max()
    norm = np.linalg.norm(offset, axis=-1)
    assert np.all((norm > 0.008) & (norm < 0.013)), norm
    assert np.all(along > 0), along
    assert np.all(across <= amplitude + 1e-4), across


def test_precomputed_observer_interpolates_across_epochs():
    """Fails if the table epoch shift has the wrong sign or the table is misread.

    Truth source: the geocentric trajectory, tabulated daily from one epoch and
    queried half a day off the nodes from an epoch 10.25 days later, against the
    trajectory itself. Tolerance: physical, 2e-6 AU (300 km), above the cubic
    interpolation error of a 1 AU orbit at daily spacing (1e-8 AU),
    below a 0.25 day error in the shift (4e-3 AU). Times off the
    table are NaN, ``span_d`` is the table shifted to the query epoch, ``covers``
    reports off-table times and ``require_covers`` names the span; an unbounded
    observer covers any time; bad tables are refused. The constructor takes the
    field names, so ``dataclasses.replace`` moves the table epoch (exact shift).
    """
    table_epoch, query_epoch = Epoch(2462502.5), Epoch(2462512.75)
    geocentric = GeocentricObserver()
    nodes = jnp.arange(0.0, 41.0)
    table = PrecomputedObserver(
        nodes, geocentric.position_AU(table_epoch, nodes), epoch=table_epoch
    )
    days = jnp.array([[0.25, 5.25], [12.25, 20.25]])
    got = np.asarray(table.position_AU(query_epoch, days))
    want = np.asarray(geocentric.position_AU(query_epoch, days))
    assert got.shape == (2, 2, 3)
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)
    assert table.span_d(query_epoch) == (-10.25, 29.75)
    assert table.covers(query_epoch, days)
    assert not table.covers(query_epoch, 40.0)
    with pytest.raises(ValueError, match=r"covers days -10\.25 to 29\.75"):
        table.require_covers(query_epoch, jnp.array([0.0, 40.0]), "probe")
    assert geocentric.covers(query_epoch, 1e6)
    assert np.all(np.isnan(np.asarray(table.position_AU(query_epoch, 40.0))))
    moved = dataclasses.replace(table, epoch=query_epoch)
    assert moved.span_d(query_epoch) == (0.0, 40.0)
    for times in (nodes[::-1], nodes.at[7].set(6.0)):
        with pytest.raises(ValueError, match="increasing"):
            PrecomputedObserver(times, table.positions_AU, epoch=table_epoch)
    with pytest.raises(ValueError, match="at least 4"):
        PrecomputedObserver(nodes[:3], table.positions_AU[:3], epoch=table_epoch)
    with pytest.raises(ValueError, match="shape"):
        PrecomputedObserver(nodes, table.positions_AU[:, :2], epoch=table_epoch)
    with pytest.raises(ValueError, match="positions_AU must be finite"):
        PrecomputedObserver(nodes, table.positions_AU * jnp.nan, epoch=table_epoch)


def test_modified_julian_date_is_not_a_julian_date():
    """Fails if an epoch 2300 years ago gives the Earth a place without a word."""
    with pytest.raises(ValueError, match="modified Julian date"):
        GeocentricObserver().position_AU(Epoch(60000.0), 0.0)
    assert np.isfinite(GeocentricObserver().position_AU(Epoch(2400000.5, 6e4), 0.0))[0]


class _TenDays(FixedObserver):
    """An observer that only states the ends of its trajectory."""

    def span_d(self, epoch):
        return (0.0, 10.0)


def test_a_stated_span_covers_only_times_that_all_lie_in_it():
    """Fails if one covered time is enough, or one end of the span is not read."""
    with pytest.raises(ValueError, match=r"must have shape \(3,\)"):
        _TenDays(jnp.zeros((2, 3)))
    observer = _TenDays(jnp.zeros(3))
    assert observer.covers(Epoch(2462502.5), jnp.array([0.0, 10.0]))
    for times in ([5.0, 10.5], [-0.5, 5.0]):
        assert not observer.covers(Epoch(2462502.5), jnp.array(times))


def test_precomputed_observer_covers_exactly_where_the_lookup_is_finite():
    """Fails if ``covers`` accepts a span end that the lookup rounds off the table.

    Truth: the lookup adds the epoch shift to the time at the table precision, so
    a span end computed in float64 can land one unit past the last table time,
    where the position is NaN. At both ends of the span, from 64 query epochs a
    fraction of a day apart, ``covers`` must be True exactly where the position
    is finite. Exact (Boolean).
    """
    table_epoch = Epoch(2462502.5)
    nodes = jnp.linspace(-3.3, 1000.7, 400)
    table = PrecomputedObserver(
        nodes, GeocentricObserver().position_AU(table_epoch, nodes), epoch=table_epoch
    )
    finite = []
    for k in range(64):
        query_epoch = Epoch(2462502.5 + 0.7371 * k - 23.29)
        for end in table.span_d(query_epoch):
            position = np.asarray(table.position_AU(query_epoch, end))
            finite.append(bool(np.all(np.isfinite(position))))
            assert table.covers(query_epoch, end) == finite[-1], (k, end)
    assert any(finite)


@pytest.mark.parametrize("which", ["halo", "geocentric"])
def test_ecliptic_position_is_the_barycentric_one_less_the_sun(which):
    """Fails if the keepout-frame position is not the parallax-frame one moved.

    Truth: exact algebra. The heliocentric ecliptic position is ``position_AU``
    less the Sun's barycentric offset, rotated to the J2000 ecliptic. The halo's
    closed-form override must equal that derivation, and the derivation for the
    Earth must equal the Vallado heliocentric ecliptic Earth, at 97 days over
    1200 d. Adding the Sun instead of subtracting it moves either by up to
    0.02 AU. Tolerance basis: floating-point, 8 roundings at 1 AU (two
    three-term rotations, the Sun added and taken away); measured at most 1 ULP.
    """
    epoch = Epoch(2462502.5)
    days = jnp.linspace(-400.0, 800.0, 97)
    if which == "halo":
        halo = L2HaloObserver.from_default()
        want = halo.position_ecliptic_AU(epoch, days)
        got = AbstractObserver.position_ecliptic_AU(halo, epoch, days)
    else:
        want = jnp.vectorize(
            lambda d: earth_position_ecliptic(epoch, d), signature="()->(3)"
        )(days)
        got = GeocentricObserver().position_ecliptic_AU(epoch, days)
    assert got.shape == (97, 3)
    unit = jnp.ones((), dtype=got.dtype)
    np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(8, unit)))


def test_old_halo_name_is_a_deprecated_alias():
    """Fails if the old public name is removed or stops warning.

    Truth source: the deprecation contract, one release with the old name bound
    to the new class and a DeprecationWarning on access, from the package and
    from the module it was defined in.
    """
    for module in (observatory, orbit):
        with pytest.warns(DeprecationWarning, match="L2HaloObserver"):
            alias = module.ObservatoryL2Halo
        assert alias is L2HaloObserver
