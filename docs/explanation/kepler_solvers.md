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

# Kepler solvers: accuracy and gradients

Every position orbix computes passes through one equation that has no closed-form
solution. This page looks at the equation, at how closely each solver in `orbix.kepler`
solves it, and at how gradients get through it. Choosing a solver for a job is in
{doc}`../how-to/choose_kepler_solver`.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from orbix.kepler import Grid, Halley, Markley, kepler

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## The equation

A planet moves around its orbit at a steady angular rate in time, but not in angle. The
steady angle is the mean anomaly $M = n (t - t_0)$. The angle that places the planet
on its ellipse is the eccentric anomaly $E$, and the two are tied by Kepler's equation,

$$
M = E - e \sin E .
$$

Time gives $M$, and we need $E$. Here is $E$ against $M$ for several eccentricities.

```{code-cell} ipython3
mean = np.linspace(0.0, 2 * np.pi, 400)
fig, ax = plt.subplots(figsize=(5.2, 4.2), layout="constrained")
for e in (0.0, 0.5, 0.9, 0.99):
    sin_e, cos_e = kepler(mean, e, 0.0)
    ax.plot(mean, np.unwrap(np.arctan2(sin_e, cos_e)), label=f"$e = {e}$")
ax.set_xlabel("mean anomaly $M$ [rad]")
ax.set_ylabel("eccentric anomaly $E$ [rad]")
ax.legend(frameon=False);
```

At $e = 0$ the curve is a straight line. As $e$ grows it develops a near-vertical stretch at
$M = 0$: a small step in time moves the planet through a large angle near periapsis.
That steep stretch is why a root finder that is accurate for a gentle orbit can fail for
an eccentric one.

## The non-singular form

On a circular orbit the equation is trivial, $E = M$, but $M$ is measured from periapsis,
and a circle has no periapsis. orbix therefore does not take $M$ and $e$ directly.
`orbix.kepler.kepler` takes the mean longitude $\lambda$, an angle from a fixed direction
instead of from periapsis, and the eccentricity vector
$(e_x, e_y) = e(\cos\varpi, \sin\varpi)$, with $\varpi$ the longitude of periapsis. It
returns $\sin F$ and $\cos F$ of the eccentric longitude $F$, which solves
$\lambda = F - e_x \sin F + e_y \cos F$. At $e = 0$ the vector is $(0, 0)$ and $F = \lambda$,
so the solver and its derivatives stay regular on circular orbits. The solvers themselves
work on $M$ and $e$ and return $(\sin E, \cos E)$, and `kepler` converts at the boundary.

## How closely each solver solves it

All three solvers are strategies for the value of the root, with one interface:
`AbstractKeplerSolver.solve(mean_anomaly, e)`.

- `Markley` is a table-free cubic starter with a fifth-order correction.
- `Halley` runs a fixed number of Halley iterations, `steps=6` by default.
- `Grid` interpolates a precomputed table in $(M, e)$ with `n_e` by `n_M` nodes.

We run in double precision, enabled at the top of the page with
`jax.config.update("jax_enable_x64", True)`, because the residuals below are far under the
single-precision rounding step. We measure the error as the residual of the equation: how far $\lambda - (F - e\sin F)$ is
from a whole number of turns, over a fine grid of $\lambda$, for each $e$.

```{code-cell} ipython3
lam = jnp.linspace(-3.1, 3.1, 2001)
ecc = np.array([0.0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99])
solvers = {
    "Markley": Markley(),
    "Halley (6 steps)": Halley(),
    "Halley (3 steps)": Halley(steps=3),
    "Grid": Grid(),
}


def residual(solver, e):
    """Largest residual of Kepler's equation over lam, in radians."""
    sin_f, cos_f = kepler(lam, e, 0.0, solver=solver)
    F = jnp.arctan2(sin_f, cos_f)
    r = lam - (F - e * sin_f)
    return float(jnp.abs(jnp.arctan2(jnp.sin(r), jnp.cos(r))).max())


fig, ax = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
for name, solver in solvers.items():
    errors = [max(residual(solver, e), 1e-17) for e in ecc]
    ax.semilogy(ecc, errors, "o-", label=name)
ax.set_xlabel("eccentricity $e$")
ax.set_ylabel("largest residual [rad]")
ax.legend(frameon=False, fontsize=8);
```

`Markley` and the six-step `Halley` sit at rounding error for every eccentricity, so
their curves overlap, on the plotted grid of eccentricities. A three-step `Halley` is as good
until the orbit gets eccentric and then degrades, which is what a fixed iteration count
means: it is exact for the orbits it was sized for and silently worse past them.
`Grid` is a lookup, so its error is set by the table spacing and does not reach rounding
error at any eccentricity. It is not monotonic in $e$, because how the table nodes line up
with the sampled $e$ changes the interpolation error. `Halley`'s docstring gives the limit of its default step
count.

## Gradients do not differentiate the solver

Fitting needs $\partial F / \partial e$ and $\partial F/\partial\lambda$. Differentiating
through an iteration would give the derivative of the iteration, and through a table the
derivative of the interpolant, neither of which is the derivative of the root. `kepler`
instead attaches a custom derivative rule that differentiates the equation itself,

$$
\mathrm{d}F = \frac{\mathrm{d}\lambda + \sin F\,\mathrm{d}e_x - \cos F\,\mathrm{d}e_y}
{1 - e_x\cos F - e_y\sin F},
$$

evaluated at the solver's own value of $F$. The solver is closed over and never
differentiated. The rule holds at circular orbits and to higher orders. We check it
against a finite difference of the exact solution.

```{code-cell} ipython3
def sin_f(e, solver):
    return kepler(1.3, e, 0.0, solver=solver)[0]


e0, h = 0.6, 1e-6
reference = (sin_f(e0 + h, Markley()) - sin_f(e0 - h, Markley())) / (2 * h)
print(f"finite difference of the Markley value: {float(reference):.12f}")
for name, solver in solvers.items():
    grad = jax.grad(sin_f)(e0, solver)
    print(f"{name:18s} d sin(F)/de = {float(grad):.12f}")
```

The gradients agree with the finite difference to the same degree that the values agree
with the exact root. A solver whose value is accurate has an accurate gradient, and the
coarse `Grid` has a gradient with the error of its value and no extra noise from
differentiating the table.

## Precision

Under JAX's default single precision the residual is limited by the rounding of the
inputs and outputs, whichever solver runs. The cell below solves the same equation at
`float32` with each solver and measures the residual in double precision.

```{code-cell} ipython3
lam32 = lam.astype(jnp.float32)
for name, solver in solvers.items():
    sin_32, cos_32 = kepler(lam32, jnp.float32(0.5), jnp.float32(0.0), solver=solver)
    sin_64, cos_64 = sin_32.astype(jnp.float64), cos_32.astype(jnp.float64)
    F_32 = jnp.arctan2(sin_64, cos_64)
    r = lam32.astype(jnp.float64) - (F_32 - 0.5 * sin_64)
    print(f"{name:18s} largest float32 residual [rad]: {float(jnp.abs(r).max()):.1e}")
```

For a phase far from the epoch, supply a reduced longitude. A float32 holds a mean
longitude of a few thousand radians only to a rounding step of the size printed below,
which is an error of that many radians in the planet's angle.

```{code-cell} ipython3
print("float32 step at 4000 rad:", float(np.spacing(np.float32(4000.0))))
```

Host arrays that are wider than the working dtype are reduced to a signed angle before
they are narrowed.
