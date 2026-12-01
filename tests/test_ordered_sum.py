"""The ordered mass and vector sums: bitwise order, and one compile per shape."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from orbix.system import barycentric_to_jacobi, core, enclosed_mu, jacobi_to_barycentric


def _old_ordered_sum(values):
    """The eager scan with a per-call closure, kept as the bitwise reference."""

    def add(total, value):
        total = total + value
        return total, total

    return jax.lax.scan(add, jnp.zeros(values.shape[1:], values.dtype), values)


def _sequential(values):
    """Host left-to-right accumulation in the input dtype."""
    values = np.asarray(values)
    total = np.zeros(values.shape[1:], values.dtype)
    out = []
    for row in values:
        total = (total + row).astype(values.dtype)
        out.append(total)
    return total, np.stack(out)


def _masses(dtype, shape, seed=0):
    rng = np.random.default_rng(seed)
    # Wide dynamic range makes the summation order visible in the low bits.
    return (10.0 ** rng.uniform(-9.0, -2.0, shape)).astype(dtype)


def _bits(x):
    x = np.asarray(x)
    return x.view(np.uint32 if x.dtype == np.float32 else np.uint64)


CASES = [
    pytest.param((1,), id="K1"),
    pytest.param((8,), id="K8"),
    pytest.param((5, 8), id="batch-K8"),
    pytest.param((3, 2, 4), id="batch2-K4"),
    # XLA CPU cumsum matches the sequential order below about 64 terms only.
    pytest.param((16, 128), id="batch-K128"),
]


@pytest.mark.parametrize("shape", CASES)
def test_ordered_sum_matches_old_and_sequential_bits(precision, shape):
    """Fails if the sum reorders: bit-equal to the old scan and to a host loop."""
    dtype = jnp.zeros(()).dtype
    values = jnp.moveaxis(jnp.asarray(_masses(dtype, shape)), -1, 0)
    total, prefixes = core._ordered_sum(values)
    old_total, old_prefixes = _old_ordered_sum(values)
    ref_total, ref_prefixes = _sequential(values)
    for new, ref in ((total, old_total), (prefixes, old_prefixes)):
        assert np.array_equal(_bits(new), _bits(ref))
    assert np.array_equal(_bits(total), _bits(ref_total))
    assert np.array_equal(_bits(prefixes), _bits(ref_prefixes))


def test_cumsum_would_fail_the_order_test(precision):
    """Mutant guard: jnp.cumsum differs in bits on a long chain, so the tests see it."""
    dtype = jnp.zeros(()).dtype
    values = jnp.moveaxis(jnp.asarray(_masses(dtype, (64, 128), seed=3)), -1, 0)
    _, ref_prefixes = _sequential(values)
    mutant = np.asarray(jnp.cumsum(values, axis=0))
    assert not np.array_equal(_bits(mutant), _bits(ref_prefixes))


def test_ordered_sum_is_the_sequential_one_under_a_mutant(precision, monkeypatch):
    """Fails if the public sums are built on a cumsum in place of the ordered scan."""
    dtype = jnp.zeros(()).dtype
    masses = jnp.asarray(_masses(dtype, (64, 128), seed=3))
    star = jnp.ones((64,), dtype)
    expected = enclosed_mu(star, masses)
    monkeypatch.setattr(
        core, "_ordered_sum", lambda v: (jnp.sum(v, axis=0), jnp.cumsum(v, axis=0))
    )
    assert not np.array_equal(_bits(enclosed_mu(star, masses)), _bits(expected))


@pytest.mark.parametrize("shape", CASES)
def test_public_sums_match_old_scan_bits(precision, shape, monkeypatch):
    """Fails if enclosed_mu or either Jacobi map changes bits against the old scan."""
    dtype = jnp.zeros(()).dtype
    masses = jnp.asarray(_masses(dtype, shape))
    k = shape[-1]
    star = jnp.asarray(_masses(dtype, shape[:-1], seed=1) * 1e4 + 1.0)
    rng = np.random.default_rng(2)
    relative = jnp.asarray(rng.normal(size=(*shape, 5, 3)).astype(dtype))
    bary_in = jnp.asarray(rng.normal(size=(*shape[:-1], k + 1, 5, 3)).astype(dtype))

    def run():
        return (
            enclosed_mu(star, masses),
            jacobi_to_barycentric(relative, star, masses),
            barycentric_to_jacobi(bary_in, star, masses),
        )

    new = run()
    monkeypatch.setattr(core, "_ordered_sum", _old_ordered_sum)
    old = run()
    for a, b in zip(new, old, strict=True):
        assert np.array_equal(_bits(a), _bits(b))


def test_appended_zero_mass_bodies_keep_bits(precision):
    """Fails if a trailing zero-mass body changes any preceding cumulative mass."""
    dtype = jnp.zeros(()).dtype
    masses = jnp.asarray(_masses(dtype, (4, 3)))
    padded = jnp.concatenate([masses, jnp.zeros((4, 2), dtype)], axis=-1)
    star = jnp.ones((4,), dtype)
    short = enclosed_mu(star, masses)
    long = enclosed_mu(star, padded)
    assert np.array_equal(_bits(short), _bits(long[..., :3]))


def test_second_system_of_same_shape_compiles_nothing(precision):
    """Fails if a call with a fresh array of known shape and dtype recompiles."""
    dtype = jnp.zeros(()).dtype
    first = jnp.asarray(_masses(dtype, (7, 3), seed=10))
    second = jnp.asarray(_masses(dtype, (7, 3), seed=11))
    star = jnp.ones((7,), dtype)
    enclosed_mu(star, first)  # warm every eager helper
    events = []

    def listener(event, duration, **kwargs):
        events.append(event)

    jax.monitoring.register_event_duration_secs_listener(listener)
    for _ in range(3):
        enclosed_mu(star, second)
    compiles = [e for e in events if e.endswith("backend_compile_duration")]
    assert compiles == []
