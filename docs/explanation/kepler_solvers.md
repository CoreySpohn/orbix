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

A planet moves around its orbit at a steady rate in time, but not in angle: it hurries near
periapsis and dawdles near apoapsis. Time therefore gives a steady angle that is not the planet's
real angle. That steady angle is the mean anomaly $M = n (t - t_0)$, where $n$ is the mean motion
(`n_rad_per_d` of the stored orbit) and $t_0$ is the time at which $M = 0$.

To place the planet we need its real position, and the route goes through a helper angle. Draw a
circle of radius $a$ around the center of the ellipse, the **auxiliary circle**. Drop a line from
the planet, perpendicular to the major axis, up to the circle. The angle at the center to that point on the
circle is the **eccentric anomaly** $E$. It is not the angle the planet makes at the star, which is the
true anomaly $\nu$. The figure shows both for an orbit with $e = 0.6$.

```{code-cell} ipython3
e_pic, E_pic = 0.6, 1.1
a_pic = 1.0
b_pic = a_pic * np.sqrt(1.0 - e_pic**2)
theta = np.linspace(0.0, 2 * np.pi, 400)
planet_xy = np.array([a_pic * np.cos(E_pic), b_pic * np.sin(E_pic)])
circle_xy = np.array([a_pic * np.cos(E_pic), a_pic * np.sin(E_pic)])
focus_x = a_pic * e_pic
f_pic = np.arctan2(planet_xy[1], planet_xy[0] - focus_x)
fig, ax = plt.subplots(figsize=(5.4, 4.4), layout="constrained")
ax.plot(a_pic * np.cos(theta), a_pic * np.sin(theta), color="0.6", lw=1.0)
ax.plot(a_pic * np.cos(theta), b_pic * np.sin(theta), color="C0", lw=1.6)
ax.plot([planet_xy[0], circle_xy[0]], [planet_xy[1], circle_xy[1]], color="0.4", ls=":")
ax.plot([0.0, circle_xy[0]], [0.0, circle_xy[1]], color="C1", lw=1.4)
ax.plot([focus_x, planet_xy[0]], [0.0, planet_xy[1]], color="C2", lw=1.4)
ax.plot([-a_pic, a_pic], [0.0, 0.0], color="0.6", lw=0.8)
ax.plot([focus_x], [0.0], marker="*", color="goldenrod", ms=12, ls="none")
ax.plot([0.0], [0.0], marker="+", color="0.3", ls="none")
ax.plot(*planet_xy, "o", color="C0")
ax.plot(*circle_xy, "o", color="0.5", ms=4)
arc = np.linspace(0.0, E_pic, 40)
ax.plot(0.3 * np.cos(arc), 0.3 * np.sin(arc), color="C1")
ax.text(0.34 * np.cos(E_pic / 2), 0.34 * np.sin(E_pic / 2) - 0.03, "$E$", color="C1")
arc_f = np.linspace(0.0, f_pic, 40)
ax.plot(focus_x + 0.5 * np.cos(arc_f), 0.5 * np.sin(arc_f), color="C2")
ax.text(focus_x + 0.56 * np.cos(f_pic / 2), 0.56 * np.sin(f_pic / 2), r"$\nu$", color="C2")
ax.text(-0.08, -0.12, "center", ha="right", color="0.3")
ax.text(focus_x + 0.03, -0.12, "star", color="0.3")
ax.text(planet_xy[0] - 0.05, planet_xy[1] - 0.04, "planet", color="C0", ha="right")
ax.set_aspect("equal")
ax.set_xlabel("along the major axis [$a$]")
ax.set_ylabel("across the major axis [$a$]");
```

The grey circle is the auxiliary circle and the blue curve is the orbit. At $e = 0$ the two are the
same circle and $E = f = M$. Kepler's equation ties the steady angle to the helper angle,

$$
M = E - e \sin E ,
$$

and the geometry then gives the planet's position from $E$. Time gives $M$, and we need $E$.

Before plotting $E$ against $M$, we need what the function takes. `orbix.kepler.kepler` is written
for the form of the equation used by the rest of orbix, which the sections below derive. For now, the
call `kepler(mean, e, 0.0)` means a mean anomaly array, an eccentricity $e$ along the $x$ axis of
the eccentricity vector, and zero along the $y$ axis, so that periapsis sits at the reference
axis and the returned angle is $E$ itself. It returns $(\sin E, \cos E)$, and we recover the angle with
`arctan2`. Here is $E$ against $M$ for several eccentricities.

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

## A circle has no periapsis

The mean anomaly $M$ is measured from periapsis. On a circular orbit there is no periapsis,
and the zero of $M$ is whatever we choose. Here is one planet on a circle, at a fixed angle
of 2 radians from a reference axis. Two people who place periapsis at different points on
the circle write down different mean anomalies for it.

```{code-cell} ipython3
planet_angle = 2.0
for periapsis_angle in (0.0, 1.0):
    print(f"periapsis placed at {periapsis_angle} rad: M = {planet_angle - periapsis_angle} rad")
```

Here is that planet on its circle, with each choice of periapsis and the angle it makes the
planet's $M$.

```{code-cell} ipython3
around_circle = np.linspace(0.0, 2 * np.pi, 200)
fig, ax = plt.subplots(figsize=(4.8, 4.0), layout="constrained")
ax.plot(np.cos(around_circle), np.sin(around_circle), color="0.6", lw=1.0)
ax.plot([0.0, np.cos(planet_angle)], [0.0, np.sin(planet_angle)], color="0.4", lw=1.0)
for periapsis_angle, color, radius in ((0.0, hwostyle.palette.cyan, 0.35),
                                       (1.0, hwostyle.palette.pink, 0.55)):
    ax.plot([0.0, 1.2 * np.cos(periapsis_angle)], [0.0, 1.2 * np.sin(periapsis_angle)],
            color=color, lw=1.4)
    arc = np.linspace(periapsis_angle, planet_angle, 40)
    ax.plot(radius * np.cos(arc), radius * np.sin(arc), color=color, lw=1.4)
    middle = (periapsis_angle + planet_angle) / 2
    ax.text(1.25 * np.cos(periapsis_angle), 1.25 * np.sin(periapsis_angle),
            f"periapsis\n$M$ = {planet_angle - periapsis_angle:.0f} rad", color=color, va="center")
ax.plot(np.cos(planet_angle), np.sin(planet_angle), "o", color="black", ms=7)
ax.plot(0.0, 0.0, "*", color="goldenrod", ms=12, mec="black", mew=0.5)
ax.set_aspect("equal")
ax.set_xlim(-1.3, 2.0)
ax.set_xlabel("along the reference axis [$a$]")
ax.set_ylabel("across the reference axis [$a$]");
```

The planet has not moved and $M$ has changed by a radian, so a solver that takes $M$ and $e$ is
fed a number that depends on a choice that does not matter. It also needs the direction of
periapsis separately, which is undefined at $e = 0$.

## Mean and eccentric longitude

orbix therefore measures angles from a fixed axis. The **mean longitude** $\lambda = M + \varpi$
is the mean anomaly shifted by the longitude of periapsis $\varpi$, and the **eccentric
longitude** $F = E + \varpi$ is the eccentric anomaly shifted the same way. In terms of the
eccentricity vector $(e_x, e_y) = e(\cos\varpi, \sin\varpi)$, Kepler's equation becomes

$$
\lambda = F - e_x \sin F + e_y \cos F .
$$

At $e = 0$ the vector is $(0, 0)$ and the equation reads $F = \lambda$, so the solver and its
derivatives stay regular on circular orbits.

```{admonition} The substitution
:class: dropdown

Write $M = \lambda - \varpi$ and $E = F - \varpi$ in $M = E - e\sin E$. Then
$\lambda - \varpi = F - \varpi - e\sin(F - \varpi)$. The $\varpi$ cancels on both sides, and
$\sin(F - \varpi) = \sin F\cos\varpi - \cos F\sin\varpi$ gives
$\lambda = F - e\cos\varpi\,\sin F + e\sin\varpi\,\cos F$, which is the equation above.
```

`orbix.kepler.kepler` takes $\lambda$, $e_x$ and $e_y$ and returns $\sin F$ and $\cos F$.
The solvers themselves work on $M$ and $e$ and return $(\sin E, \cos E)$, and `kepler`
converts at the boundary. Returning a sine and a cosine, and not an angle, avoids a jump
at $\pm\pi$ in the value and in its derivative. We check that its answer satisfies the new form of the equation, for
an eccentric orbit whose periapsis is at 0.8 rad.

```{code-cell} ipython3
e_demo, varpi = 0.3, 0.8
ex_demo, ey_demo = e_demo * np.cos(varpi), e_demo * np.sin(varpi)
sin_f, cos_f = kepler(2.0, ex_demo, ey_demo)
F_demo = jnp.arctan2(sin_f, cos_f)
residual_demo = 2.0 - (F_demo - ex_demo * sin_f + ey_demo * cos_f)
print(f"F = {float(F_demo):.6f} rad, residual of the equation = {float(residual_demo):.1e}")
```

## How closely each solver solves it

All three solvers are strategies for the value of the root, with one interface:
`AbstractKeplerSolver.solve(mean_anomaly, e)`.

- `Markley` is a closed-form starting guess followed by one high-order correction, with no
  lookup table and no loop.
- `Halley` runs a fixed number of Halley iterations, `steps=6` by default.
- `Grid` interpolates a precomputed table in $(M, e)$, with `n_M` nodes in a turn and `n_e`
  in eccentricity.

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

On the plotted grid of eccentricities, `Markley` and the six-step `Halley` sit at rounding
error, so their curves overlap. A three-step `Halley` is as good
until the orbit gets eccentric and then degrades, which is what a fixed iteration count
means: it is exact for the orbits it was sized for and silently worse past them.

Here is how the Halley iteration gets there, at $e = 0.9$. Each curve is the residual after
that many steps, across the mean longitude.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 3.6), layout="constrained")
for steps, color in zip((1, 2, 3, 4), (hwostyle.palette.pink, hwostyle.palette.yellow,
                                       hwostyle.palette.cyan, "black")):
    sin_f, cos_f = kepler(lam, 0.9, 0.0, solver=Halley(steps=steps))
    r = lam - (jnp.arctan2(sin_f, cos_f) - 0.9 * sin_f)
    r = jnp.arctan2(jnp.sin(r), jnp.cos(r))
    ax.semilogy(lam, np.maximum(np.abs(np.asarray(r)), 1e-17), color=color, lw=1.0,
                label=f"{steps} step{'s' if steps > 1 else ''}")
ax.set_xlabel(r"mean longitude $\lambda$ [rad]")
ax.set_ylabel("residual [rad]")
ax.set_ylim(top=1e2)
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center");
```

Each step removes many orders of magnitude, and by the fourth only rounding is left. The
last residual to go is at periapsis, $\lambda = 0$, where the curve of $E$ against $M$ is steepest.

`Grid` is a lookup, so its error is set by the table spacing and does not reach rounding
error at any eccentricity above zero. It is not monotonic in $e$, because how the table nodes line up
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
differentiated. The denominator is $1 - e\cos E$. It is never below $1 - e$, which is positive for every
bound orbit, so the rule is regular everywhere, at circular orbits as well.

```{admonition} Where the rule comes from
:class: dropdown

Differentiate $\lambda = F - e_x\sin F + e_y\cos F$ with every symbol free. The terms in
$F$ give $\mathrm{d}F\,(1 - e_x\cos F - e_y\sin F)$, and the others give
$-\sin F\,\mathrm{d}e_x + \cos F\,\mathrm{d}e_y$. Setting the total equal to
$\mathrm{d}\lambda$ and solving for $\mathrm{d}F$ gives the rule above.
```

We check it against a finite difference of the exact solution.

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

Here is the same derivative as $e$ changes, with the exact value of the rule on the left and
each solver's departure from it on the right.

```{code-cell} ipython3
e_scan = np.linspace(0.0, 0.95, 40)
F_exact = np.full_like(e_scan, 1.3)
for _ in range(60):  # Newton iteration on F - e sin F = 1.3, in double precision
    F_exact -= (F_exact - e_scan * np.sin(F_exact) - 1.3) / (1 - e_scan * np.cos(F_exact))
exact_grad = np.cos(F_exact) * np.sin(F_exact) / (1 - e_scan * np.cos(F_exact))

fig, (ax_grad, ax_err) = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")
ax_grad.plot(e_scan, exact_grad, color="black", lw=1.2)
for k, (name, solver) in enumerate(solvers.items()):
    grads = np.asarray(jax.vmap(jax.grad(lambda e: sin_f(e, solver)))(jnp.asarray(e_scan)))
    ax_grad.plot(e_scan[::4], grads[::4], "o", color=f"C{k}", ms=10 - 2.5 * k, mfc="none")
    ax_err.semilogy(e_scan, np.maximum(np.abs(grads - exact_grad), 1e-17), "o-", ms=3, color=f"C{k}", label=name)
ax_grad.set_xlabel("eccentricity $e$")
ax_grad.set_ylabel(r"$\mathrm{d}\,\sin F\, /\, \mathrm{d}e$")
ax_err.set_xlabel("eccentricity $e$")
ax_err.set_ylabel("gradient error")
ax_err.legend(frameon=False, fontsize=8);
```

The gradients agree with the finite difference to the same degree that the values agree
with the exact root. A solver whose value is accurate has an accurate gradient, and the
coarse `Grid` has a gradient with the error of its value and no extra noise from
differentiating the table.

## Single-precision inputs

For single-precision inputs the residual is limited by the rounding of the
inputs and outputs. `Grid` is the exception at high eccentricity: at $e = 0.95$ its residual is
about 3e-6 rad, against 4e-7 rad for the other two solvers. That is the error of its table, and
double precision does not lower it. The cell below solves the equation at `float32` for
$e = 0.5$ with each solver and measures the residual in double precision.

```{code-cell} ipython3
lam32 = lam.astype(jnp.float32)
for name, solver in solvers.items():
    sin_32, cos_32 = kepler(lam32, jnp.float32(0.5), jnp.float32(0.0), solver=solver)
    sin_64, cos_64 = sin_32.astype(jnp.float64), cos_32.astype(jnp.float64)
    F_32 = jnp.arctan2(sin_64, cos_64)
    r = lam32.astype(jnp.float64) - (F_32 - 0.5 * sin_64)
    print(f"{name:18s} largest float32 residual [rad]: {float(jnp.abs(r).max()):.1e}")
```

Here is the residual of each solver across $\lambda$, for the same cell.

```{code-cell} ipython3
fig, axes = plt.subplots(2, 2, figsize=(8.0, 4.6), layout="constrained", sharex=True, sharey=True)
for k, (ax, (name, solver)) in enumerate(zip(axes.ravel(), solvers.items())):
    sin_32, cos_32 = kepler(lam32, jnp.float32(0.5), jnp.float32(0.0), solver=solver)
    sin_64, cos_64 = sin_32.astype(jnp.float64), cos_32.astype(jnp.float64)
    r = lam32.astype(jnp.float64) - (jnp.arctan2(sin_64, cos_64) - 0.5 * sin_64)
    ax.plot(lam, 1e7 * r, color=f"C{k}", lw=0.6)
    ax.set_title(name)
for ax in axes[-1]:
    ax.set_xlabel(r"mean longitude $\lambda$ [rad]")
for ax in axes[:, 0]:
    ax.set_ylabel("residual [$10^{-7}$ rad]")
```

## Phases far from the epoch

A planet with a short period has a mean longitude of thousands of radians a few years after
the epoch. The mean longitude grows by $2\pi$ in each period, so it passes 1000 rad after about
160 periods: about 16 months for a period of three days, and about 160 years for a period of
one year. A `float32` holds a number of that size only to a rounding step, and the rounding is an
error in the planet's angle. We store one such longitude in `float32` as it is, and again
after reducing it to a signed angle first.

```{code-cell} ipython3
longitude = 4000.123456789
as_given = float(np.float32(longitude)) - longitude
reduced = float(np.float32(np.arctan2(np.sin(longitude), np.cos(longitude)))) - float(
    np.arctan2(np.sin(longitude), np.cos(longitude))
)
print(f"float32 step at 4000 rad: {float(np.spacing(np.float32(4000.0))):.1e} rad")
print(f"error storing the longitude directly: {abs(as_given):.1e} rad")
print(f"error storing the reduced angle:      {abs(reduced):.1e} rad")
```

Here is the `float32` step against the size of the number, with the longitude above and the
largest reduced angle, $\pi$, marked.

```{code-cell} ipython3
magnitude = np.logspace(0, 5, 300)
step = np.spacing(magnitude.astype(np.float32)).astype(float)
fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
ax.loglog(magnitude, step, color=hwostyle.palette.cyan)
ax.plot(4000.0, float(np.spacing(np.float32(4000.0))), "o", color=hwostyle.palette.pink, ms=7)
ax.plot(np.pi, float(np.spacing(np.float32(np.pi))), "o", color="black", ms=7)
ax.text(5000.0, float(np.spacing(np.float32(4000.0))) * 0.4, "4000 rad", color=hwostyle.palette.pink)
ax.text(0.9 * np.pi, float(np.spacing(np.float32(np.pi))) * 4.0, r"$\pi$ rad", color="black", ha="right")
ax.set_xlabel("size of the stored angle [rad]")
ax.set_ylabel("float32 step [rad]");
```

The reduced angle is stored far more accurately, so for a phase far from the epoch, supply a
reduced longitude. A Python or NumPy longitude in double precision is reduced to a signed angle
on the host before it is narrowed to single precision, so a long-baseline phase given that way
loses nothing to the narrowing. A JAX array, or any value traced under `jax.jit`, is not reduced,
so there supply a reduced longitude.

## Where this leads

Every position in the library is one of these solves. Which solver to choose for a given job is
the question of {doc}`../how-to/choose_kepler_solver`.
