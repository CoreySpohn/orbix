---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Choose a Kepler solver

Propagation takes a `solver` argument. The default, `orbix.kepler.Markley`, is accurate to
rounding error at every eccentricity, and most code should leave it alone. This page shows
how to pass another solver and how to measure whether it earns its place in your job. The
accuracy of each is in {doc}`../explanation/kepler_solvers`.

```{code-cell} ipython3
import time

import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from orbix.kepler import Grid, Halley, Markley, kepler
from orbix.system import Body, SkyFrame, System

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

system = System.from_classical(
    Body(1.0),
    Body([3.0e-6]),
    SkyFrame(10.0),
    a_AU=[1.0],
    e=[0.0167],
    i_rad=[np.deg2rad(60.0)],
    W_rad=[0.0],
    w_rad=[0.0],
    M0_rad=[0.0],
)
time_d = jnp.linspace(0.0, 365.25, 1000)
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## Pass a solver to a propagation call

These calls accept `solver=`: `FrameOrbit.at`, `at_each`, `offsets_arcsec`,
`plane_coordinates` and `perifocal_coordinates`, `System.solve`, and `orbix.kepler.kepler`
itself. The `orbix.viz` functions that propagate an orbit take the same solver as
`trig_solver=`. Solvers are static, equal configurations share a compiled trace, and each has
the same call signature.

```{code-cell} ipython3
default = system.solve(time_d)
with_grid = system.solve(time_d, solver=Grid())
with_halley = system.solve(time_d, solver=Halley(steps=4))

for name, other in (("Grid()", with_grid), ("Halley(steps=4)", with_halley)):
    difference = jnp.abs(other.position_AU - default.position_AU).max()
    arcsec = float(difference) / 10.0  # 1 AU at 1 pc is 1 arcsec
    print(f"{name:16s} largest position difference: {float(difference):.2e} AU, {arcsec:.2e} arcsec at 10 pc")
```

Here is the same difference at every time of the year, in arcseconds at 10 pc. Differences
below $10^{-14}$ arcsec, which is rounding, are drawn at that level.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
for (name, other), color, style in (
    (("Grid()", with_grid), hwostyle.palette.green, "-"),
    (("Halley(steps=4)", with_halley), hwostyle.palette.pink, "--"),
):
    gap_arcsec = jnp.abs(other.position_AU - default.position_AU).max(axis=(0, 2)) / 10.0
    ax.semilogy(time_d, jnp.maximum(gap_arcsec, 1e-14), style, color=color, label=name)
ax.set_xlabel("Time [d]")
ax.set_ylabel("Difference from the\ndefault [arcsec]")
ax.legend(frameon=False, fontsize=8);
```

The difference to the default is the quantity to compare against what your job needs, for
instance a fraction of the astrometric error of the data.

## Measure the cost on your problem

A lookup or a short iteration is cheaper than the full algorithm only when the solve
dominates your run. Time it on the shape of array you will use, after a first call that
compiles.

```{code-cell} ipython3
lam = jnp.linspace(-3.0, 3.0, 200_000)


def per_call_ms(solver, repeats=10):
    """Mean time of one jitted solve of lam, in milliseconds."""
    solve = jax.jit(lambda x: kepler(x, 0.4, 0.0, solver=solver))
    jax.block_until_ready(solve(lam))
    start = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(solve(lam))
    return 1e3 * (time.perf_counter() - start) / repeats


for name, solver in (("Markley", Markley()), ("Halley", Halley()), ("Grid", Grid())):
    print(f"{name:8s} {per_call_ms(solver):7.2f} ms per call")
```

The timings depend on the machine and the backend, so read them as a measurement for
yours and not as a ranking.

## What to pick

- Leave `Markley` for any fit or study where a bias in position would matter. It does not
  ask you to know the eccentricity range.
- Use `Halley` when you want an explicit iteration count and you know the largest
  eccentricity. Its docstring says for which eccentricities the default count reaches
  rounding error. Raise `steps` for $e$ near one.
- Try `Grid` when the timing above shows it faster on your backend and its interpolation
  error is acceptable. It is built once per resolution and dtype, `n_e` and `n_M` set the
  table size and the error, and the error grows near $e = 1$. A lookup is not faster than
  `Markley` on every backend.
- The gradient is taken at the solver's value, so it is as accurate as that value. `Grid` has a
  gradient error as large as its value error, and the other solvers are accurate to rounding.

To write a different strategy, subclass `orbix.kepler.AbstractKeplerSolver` and implement
`solve(mean_anomaly, e)` returning $(\sin E, \cos E)$ with static fields only. `kepler`
supplies the derivative.
