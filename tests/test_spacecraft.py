"""Tests for orbix.Spacecraft composition wrapper."""

import dataclasses
import importlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps

from orbix.observatory import (
    GeocentricObserver,
    L2HaloObserver,
    PrecomputedObserver,
    Spacecraft,
    is_observable,
)
from orbix.testing import FixedObserver

_EPOCH = Epoch(2460000.0, 575.75)
_compiled_interval = eqx.filter_jit(Spacecraft.observability)


def _interval(obs, ra, dec, epoch, start, stop, *, n_samples=64):
    """Keep numerical arguments dynamic so interval scenarios share a compile."""
    dtype = jnp.asarray(obs.sun_keepout_min_deg).dtype
    ra, dec, start, stop = (
        jnp.asarray(value, dtype=dtype) for value in (ra, dec, start, stop)
    )
    return _compiled_interval(obs, ra, dec, epoch, start, stop, n_samples=n_samples)


@pytest.fixture(scope="module")
def keepout_spacecraft():
    """Reuse one halo structure, with an explicit 45-degree solar keepout."""
    return Spacecraft(
        L2HaloObserver.from_default(),
        sun_keepout_min_deg=jnp.asarray(45.0),
    )


def test_spacecraft_defaults():
    """Bare Spacecraft(orbit=...) uses documented scalar defaults."""
    orbit = L2HaloObserver.from_default()
    obs = Spacecraft(orbit=orbit)

    assert obs.orbit is orbit
    assert obs.settling_time_d == 1.0
    assert obs.sun_keepout_min_deg == 0.0
    assert obs.sun_keepout_max_deg == 180.0


@pytest.mark.parametrize("old", ["keepout_min_deg", "keepout_max_deg"])
def test_spacecraft_unqualified_keepout_names_refused(old):
    """The limits are named for the Sun; the unqualified keywords are gone."""
    orbit = L2HaloObserver.from_default()
    sc = Spacecraft(orbit=orbit, sun_keepout_min_deg=45.0, sun_keepout_max_deg=150.0)
    assert (sc.sun_keepout_min_deg, sc.sun_keepout_max_deg) == (45.0, 150.0)
    with pytest.raises(TypeError):
        Spacecraft(orbit=orbit, **{old: 45.0})
    assert not hasattr(sc, old)


def test_impossible_keepouts_are_refused():
    """Fails if turned or undefined limits hide every star without a word."""
    orbit = L2HaloObserver.from_default()
    for low, high in ((150.0, 45.0), (float("nan"), 180.0), (0.0, 1800.0)):
        with pytest.raises(ValueError, match="sun_keepout"):
            Spacecraft(orbit, sun_keepout_min_deg=low, sun_keepout_max_deg=high)


def test_spacecraft_custom_fields():
    """Scalar fields accept overrides via keyword arguments."""
    orbit = L2HaloObserver.from_default()
    obs = Spacecraft(
        orbit=orbit,
        settling_time_d=2.0,
    )
    assert obs.settling_time_d == 2.0


def test_spacecraft_is_pytree():
    """Spacecraft flattens and unflattens cleanly as a JAX pytree."""
    orbit = L2HaloObserver.from_default()
    obs = Spacecraft(orbit=orbit, settling_time_d=2.0)

    leaves, treedef = jax.tree_util.tree_flatten(obs)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.settling_time_d == 2.0


def test_old_observatory_names_are_gone():
    """Fails if an alias of the old class name or the old module path survives.

    Truth: the rename contract (one class of that exact name in the stack);
    absence is exact.
    """
    import orbix.observatory as package

    assert not hasattr(package, "Observatory")
    assert "Observatory" not in package.__all__
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("orbix.observatory.observatory")


def test_observability_and_spacecraft_import_from_package():
    """Fails if the result class or the renamed class leaves the package namespace.

    Truth: the contract that both are imported from ``orbix.observatory``.
    """
    from orbix.observatory import Observability

    assert Observability.__name__ == "Observability"
    assert Spacecraft.__module__ == "orbix.observatory.spacecraft"


def test_spacecraft_field_table():
    """Fails if a field is renamed, reordered, retyped or given another default.

    Truth: a fixed table written here (field order, leaf shape, default), not
    read back from the class. The orbit has no default.
    """
    fields = dataclasses.fields(Spacecraft)
    assert [f.name for f in fields] == [
        "orbit",
        "settling_time_d",
        "sun_keepout_min_deg",
        "sun_keepout_max_deg",
    ]
    defaults = {f.name: f.default for f in fields}
    assert defaults["orbit"] is dataclasses.MISSING
    assert defaults["settling_time_d"] == 1.0
    assert defaults["sun_keepout_min_deg"] == 0.0
    assert defaults["sun_keepout_max_deg"] == 180.0

    sc = Spacecraft(orbit=L2HaloObserver.from_default())
    for name in ("settling_time_d", "sun_keepout_min_deg", "sun_keepout_max_deg"):
        assert np.shape(getattr(sc, name)) == ()
    orbit_leaves = jax.tree_util.tree_leaves(sc.orbit)
    leaves = jax.tree_util.tree_leaves(sc)
    scalar_leaves = leaves[len(orbit_leaves) :]
    assert len(leaves) == len(orbit_leaves) + 3
    assert [float(x) for x in scalar_leaves] == [1.0, 0.0, 180.0]


def test_is_observable_at_matches_scalar_calls(keepout_spacecraft):
    """Fails if epoch conversion, broadcasting, or configured keepouts drift.

    Truth: scalar per-element calls of the epoch-relative API; boolean equality
    is exact (no tolerance).
    The split epoch and nonzero/negative day offsets detect lost epoch parts.
    One target lies beyond the largest angle to the Sun.
    """
    wide = keepout_spacecraft
    obs = eqx.tree_at(lambda o: o.sun_keepout_max_deg, wide, jnp.asarray(110.0))
    ra = jnp.array([[0.0], [100.0]])
    dec = jnp.array([0.0, 17.0, 63.0])
    time = jnp.array([-30.25, 95.125, 400.75])
    expected = jnp.stack(
        [
            jnp.stack(
                [
                    is_observable(
                        obs.orbit.position_ecliptic_AU(_EPOCH, time[k]),
                        r,
                        dec[k],
                        _EPOCH,
                        time[k],
                        ko_sun_min_deg=obs.sun_keepout_min_deg,
                        ko_sun_max_deg=obs.sun_keepout_max_deg,
                    )
                    for k in range(3)
                ]
            )
            for r in ra[:, 0]
        ]
    )
    np.testing.assert_array_equal(obs.is_observable_at(ra, dec, _EPOCH, time), expected)
    assert np.any(wide.is_observable_at(ra, dec, _EPOCH, time) & ~expected)
    np.testing.assert_array_equal(
        jax.jit(
            lambda r, d, epoch, t: obs.is_observable_at(r, d, epoch, t),
            static_argnames="epoch",
        )(ra, dec, _EPOCH, time),
        expected,
    )
    assert obs.is_observable_at(0.0, 0.0, _EPOCH, 0.0).shape == ()
    np.testing.assert_array_equal(
        obs.is_observable_at(ra, dec, _EPOCH, time.reshape(1, 1, 3)),
        expected[None],
    )


def test_annual_observability_against_dense_grid(keepout_spacecraft):
    """Fails if duration uses sample counts or refined boundaries are misplaced.

    Truth: 10^4 direct per-time decisions over a year for an ecliptic target.
    With 16 coarse samples and 8 bisections, delta=365.25/(15*256) d.
    Each midpoint errs by delta/2. Dense first/last samples err by at most
    h=365.25/9999 d < delta/2, so delta bounds their disagreement.
    Fraction tolerance sums delta/2+h/2 per transition, divided by the span.
    The coarse grid divides its span and scales the sample index, giving
    two rounding operations at the scale of the year.
    """
    obs = keepout_spacecraft
    year = 365.25
    result = _interval(obs, 180.0, 0.0, _EPOCH, 0.0, year, n_samples=16)
    times = jnp.linspace(0.0, year, 10000)
    direct = jax.jit(
        jax.vmap(
            lambda t: is_observable(
                obs.orbit.position_ecliptic_AU(_EPOCH, t),
                180.0,
                0.0,
                _EPOCH,
                t,
                ko_sun_min_deg=45.0,
            )
        )
    )(times)
    dense = np.asarray(direct)
    times = np.asarray(times)
    transitions = np.count_nonzero(dense[1:] != dense[:-1])
    assert transitions == 2
    assert not dense[0] and not dense[-1]
    delta = year / (15 * 256)
    spacing = year / 9999
    dense_fraction = np.trapezoid(dense.astype(float), times) / year
    np.testing.assert_allclose(
        result.fraction,
        dense_fraction,
        rtol=0,
        atol=transitions * (delta + spacing) / (2 * year),
    )
    np.testing.assert_allclose(result.first_d, times[dense][0], rtol=0, atol=delta)
    np.testing.assert_allclose(result.last_d, times[dense][-1], rtol=0, atol=delta)
    np.testing.assert_allclose(
        result.time_d,
        np.linspace(0.0, year, 16),
        rtol=0,
        atol=float(ulps(2, result.time_d[-1])),
    )
    np.testing.assert_array_equal(
        result.is_observable,
        obs.is_observable_at(180.0, 0.0, _EPOCH, result.time_d),
    )


def test_full_and_empty_observability(keepout_spacecraft):
    """Fails if always/never visible intervals lose endpoint or sentinel semantics.

    Truth: the ecliptic pole stays outside a 45-degree solar keepout;
    RA=180 deg, Dec=0 is Sunward for the first ten days of this epoch.
    Constant decisions, fractions, endpoints, and sentinels are exact.
    """
    obs = keepout_spacecraft
    pole = _interval(obs, 270.0, 66.56, _EPOCH, 0.0, 365.25)
    assert pole.all and pole.any
    assert pole.fraction == 1.0
    assert pole.first_d == 0.0 and pole.last_d == 365.25
    blocked = _interval(obs, 180.0, 0.0, _EPOCH, 0.0, 10.0)
    assert not blocked.any and not blocked.all
    assert blocked.fraction == 0.0
    assert blocked.first_d == np.inf and blocked.last_d == -np.inf
    default = eqx.tree_at(lambda o: o.sun_keepout_min_deg, obs, jnp.asarray(0.0))
    unrestricted = _interval(default, 0.0, 0.0, _EPOCH, 0.0, 365.25)
    assert unrestricted.all and unrestricted.fraction == 1.0
    instant = _interval(obs, 180.0, 0.0, _EPOCH, 0.0, 0.0)
    assert instant.fraction == 0.0 and instant.first_d == np.inf
    with pytest.raises(ValueError, match="n_samples"):
        obs.observability(0.0, 0.0, _EPOCH, 0.0, 1.0, n_samples=1)


def test_observability_jit_and_vmap(keepout_spacecraft):
    """Fails if interval summaries change under tracing or target vectorization.

    Truth: an eager scalar call and a scalar loop, including a target with
    no transitions. Three structures cover 16/64-point grids and 3 targets.
    Grid decisions/sentinels are exact; finite times allow 4e-11 d for x64
    fusion at MJD ~60000 (a few MJD ULPs). Fraction allows that duration
    roundoff divided by 365.25 d. Boundary brackets must stay unchanged.
    """
    obs = keepout_spacecraft
    ras = jnp.array([0.0, 75.0, 270.0])
    decs = jnp.array([0.0, 11.5, 66.56])
    results = [
        _interval(obs, r, d, _EPOCH, 0.0, 365.25)
        for r, d in zip(ras, decs, strict=True)
    ]
    eager_first = obs.observability(ras[0], decs[0], _EPOCH, 0.0, 365.25)
    mapped = jax.vmap(lambda r, d: _interval(obs, r, d, _EPOCH, 0.0, 365.25))(ras, decs)
    for k, eager in enumerate(results):
        alternatives = [jax.tree.map(lambda x, k=k: x[k], mapped)]
        if k == 0:
            alternatives.append(eager_first)
        for actual in alternatives:
            for field in ("is_observable", "any", "all"):
                np.testing.assert_array_equal(
                    getattr(actual, field), getattr(eager, field)
                )
            for field in ("time_d", "first_d", "last_d", "fraction"):
                np.testing.assert_allclose(
                    getattr(actual, field),
                    getattr(eager, field),
                    rtol=0,
                    atol=4e-11 / 365.25 if field == "fraction" else 4e-11,
                )


def test_keepout_refuses_times_outside_a_tabulated_orbit():
    """Fails if keepout turns the NaN past an orbit table into "not observable".

    Truth: an orbit tabulated on days 0 to 40 (the Vallado Earth) has no position
    on day 100, so a keepout decision there says nothing about the sky. The
    concrete call at days 5 and 100, and the interval 0 to 200 d, are refused
    with the table's span; inside it the decisions stand. Exact (raise or not).
    """
    nodes = jnp.arange(0.0, 41.0)
    table = PrecomputedObserver(
        nodes, GeocentricObserver().position_AU(_EPOCH, nodes), epoch=_EPOCH
    )
    craft = Spacecraft(orbit=table, sun_keepout_min_deg=45.0)
    inside = craft.is_observable_at(10.0, 20.0, _EPOCH, jnp.array([5.0, 30.0]))
    assert inside.shape == (2,)
    with pytest.raises(ValueError, match="covers days 0 to 40"):
        craft.is_observable_at(10.0, 20.0, _EPOCH, jnp.array([5.0, 100.0]))
    with pytest.raises(ValueError, match="covers days 0 to 40"):
        craft.observability(10.0, 20.0, _EPOCH, 0.0, 200.0)


def test_keepout_traces_a_tabulated_orbit_with_concrete_times():
    """Fails if a traced orbit table reaches the host coverage check.

    Truth: under ``eqx.filter_jit`` with the spacecraft as an argument, the
    table times are tracers while the days stay concrete Python floats. The
    span cannot be read from a tracer, so the keepout calls skip the check (as
    they do for traced times) and return the eager decisions, while a direct
    ``require_covers`` on the traced observer refuses as host-only instead of
    failing on a tracer conversion. Exact (Boolean decisions and the raise),
    fraction to roundoff.
    """
    nodes = jnp.arange(0.0, 41.0)
    table = PrecomputedObserver(
        nodes, GeocentricObserver().position_AU(_EPOCH, nodes), epoch=_EPOCH
    )
    craft = Spacecraft(orbit=table, sun_keepout_min_deg=45.0)

    def at(c):
        return c.is_observable_at(10.0, 20.0, _EPOCH, 5.0)

    def over(c):
        return c.observability(10.0, 20.0, _EPOCH, 0.0, 30.0).fraction

    assert bool(eqx.filter_jit(at)(craft)) == bool(at(craft))
    fraction = eqx.filter_jit(over)(craft)
    assert np.abs(fraction - over(craft)) <= ulps(4, jnp.ones_like(fraction))
    with pytest.raises(TypeError, match="host-only"):
        eqx.filter_jit(lambda o: o.require_covers(_EPOCH, 5.0, "probe"))(table)


class _EclipticOverride(FixedObserver):
    """A fixed observer whose keepout-frame position is set apart on purpose."""

    def position_ecliptic_AU(self, epoch, time_d):
        """+1 AU on the ecliptic x axis, wherever ``at_AU`` puts the observer."""
        one = jnp.ones_like(jnp.asarray(time_d, dtype=self.at_AU.dtype))
        zero = jnp.zeros_like(one)
        return jnp.stack([one, zero, zero], axis=-1)


def test_keepout_reads_the_observer_ecliptic_position():
    """Fails if Spacecraft rebuilds the keepout position instead of asking the orbit.

    Truth: the observer owns its heliocentric ecliptic position, so an override
    of ``position_ecliptic_AU`` is what the keepout sees. Placed there at
    +1 AU on the ecliptic x axis, the telescope sees the target at RA = Dec = 0
    (ecliptic direction +x) at 180 deg from the Sun: observable outside a
    45 deg keepout. Rebuilt from ``position_AU`` (-1 AU on x) the telescope
    would see the target next to the Sun (elongation near 0): blocked. Booleans
    exact; the angle within 0.1 deg of 180, above the float32 resolution of an
    arccos near -1 (sqrt(2 eps), 0.03 deg) and far from 0.
    """
    observer = _EclipticOverride(jnp.array([-1.0, 0.0, 0.0]))
    craft = Spacecraft(orbit=observer, sun_keepout_min_deg=45.0)
    times = jnp.array([0.0, 10.0])
    np.testing.assert_array_equal(
        craft.is_observable_at(0.0, 0.0, _EPOCH, times), [True, True]
    )
    window = craft.observability(0.0, 0.0, _EPOCH, 0.0, 10.0, n_samples=2)
    assert bool(window.all)
    elongation = observer.solar_elongation_deg(0.0, 0.0, _EPOCH, 0.0)
    np.testing.assert_allclose(elongation, 180.0, rtol=0, atol=0.1)


def test_a_window_that_ends_before_it_starts_is_refused():
    """Fails if a reversed window is answered, even for a craft without keepout."""
    craft = Spacecraft(GeocentricObserver())
    with pytest.raises(ValueError, match="stop_d"):
        craft.observability(0.0, 0.0, _EPOCH, 2.0, 1.0, n_samples=2)
