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

# How an orbit is stored

The {doc}`conventions` page fixed the frame an orbit lives in and described it by six
classical numbers: $a$, $e$, $i$, $\Omega$, $\omega$ and $M_0$. Those are the numbers
people publish, and they have places where they stop making sense. A circular orbit has no
periapsis, so $\omega$ and $M_0$ mean nothing separately. A face-on orbit has no line of
nodes, so $\Omega$ and $\omega$ mean nothing separately. Code that fits orbits runs into
those places, because a sampler visits near-circular and near-face-on orbits all the time.

`orbix.system.FrameOrbit` therefore stores an orbit in a form with no such places. This
page looks at what it stores, one field at a time, and shows how to move between that and
the six classical numbers. The page after it, {doc}`charts`, turns the stored form into
coordinates for a fit.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import G, Msun2kg

from orbix.system import FrameChart, FrameOrbit

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
mu = G * Msun2kg


def orbit_from(W_rad, w_rad, i_rad=np.deg2rad(60.0), e=0.0167, M0_rad=0.0, epoch_d=0.0):
    """The Earth analog with chosen node, periapsis, inclination and phase."""
    return FrameOrbit.from_classical(
        a_AU=1.0, e=e, i_rad=i_rad, W_rad=W_rad, w_rad=w_rad, M0_rad=M0_rad,
        mu_AU3_per_d2=mu, epoch_d=epoch_d,
    )
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## What the printout shows

We build the Earth analog of the {doc}`../tutorials/first_orbit` and print it.

```{code-cell} ipython3
orbit = orbit_from(0.5, 0.7, M0_rad=0.7)
print(orbit)
```

An orbit holds six fields: a size, a rate, two numbers for the shape and the direction of
the ellipse, an orientation and a time. The printout shows their types and shapes, all
scalars here except the four-component `quat`. The next sections read the fields in turn.

### The size and the rate

`a_AU` is the semi-major axis and `n_rad_per_d` is the mean motion, the angle the planet
sweeps per day on average. Both are stored, tied by Kepler's third law for the mass the
orbit was built with, $n^2 a^3 = \mu$. An orbit therefore carries its own mass and needs no
$\mu$ to be propagated.

```{code-cell} ipython3
print(f"n^2 a^3 = {float(orbit.n_rad_per_d**2 * orbit.a_AU**3):.6e} AU^3/d^2")
print(f"mu      = {mu:.6e} AU^3/d^2")
print(f"period  = {float(orbit.period_d):.2f} d")
```

### Why a vector for the eccentricity

`ex` and `ey` are the two components of the eccentricity vector, which points from the
star toward periapsis and has length $e$. Let's see why a vector is better than the pair
$(e, \omega)$. On a circular orbit, $e = 0$, and every $\omega$ gives the same orbit, because
a circle has no periapsis to point at.

```{code-cell} ipython3
for w in (0.5, 2.0):
    circle = orbit_from(0.5, w, e=0.0)
    print(f"omega = {w}: (ex, ey) = ({float(circle.ex) + 0.0:.1f}, {float(circle.ey) + 0.0:.1f})")
```

Two different values of $\omega$ give the same stored vector, the single point $(0, 0)$, and
the point is a regular place to be: moving the vector slightly away from it changes the
orbit smoothly. The pair $(e, \omega)$ is not smooth there, because the direction is
undefined at the origin of a polar plane. This is the same reason the polar coordinates of the
origin of a map have no angle.

The vector's direction is an angle, $\varpi$, the **longitude of periapsis**: the angle from a
reference axis $f$ in the orbit plane to the direction of periapsis. The next section says what $f$
is, and `ex`, `ey` are $e\cos\varpi$ and $e\sin\varpi$.

### Where did $M_0$ go?

The stored fields have no mean anomaly, and the reason needs one picture. The mean anomaly $M$
is a steady angle: imagine a point, the **mean position**, that circles the center of the
orbit at the constant rate $n$ and passes periapsis when $M = 0$. $M$ is the angle of that point
measured from periapsis. This is the angle that grows steadily with time, as the
{doc}`kepler_solvers` page explains.

Measured from periapsis, the angle depends on where periapsis is, and on a circle that is
nowhere in particular. orbix measures it from a fixed axis instead. Choose the axis $f$ in the orbit
plane as the direction of the mean position at the moment `epoch_d`. The angle of the mean position
from $f$ is the **mean longitude** $\lambda$. It equals $M + \varpi$, since $M$ runs from periapsis
and periapsis sits $\varpi$ from $f$. At `epoch_d` the mean position lies along $f$, so
$\lambda = 0$ there, and $M = M_0$ there by definition of $M_0$. Putting these together,

$$
0 = M_0 + \varpi \quad\Rightarrow\quad \varpi = -M_0 .
$$

Periapsis lies $M_0$ behind $f$, and the planet's phase is the position of periapsis. The
figure shows it for $M_0 = 0.7$.

```{code-cell} ipython3
m0_pic = 0.7
theta = np.linspace(0.0, 2 * np.pi, 300)
fig, ax = plt.subplots(figsize=(4.4, 4.4), layout="constrained")
ax.plot(np.cos(theta), np.sin(theta), color="0.7", lw=1.0)
ax.annotate("", xy=(1.25, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", color="0.3"))
ax.text(1.28, 0.02, "$f$", va="bottom")
ax.plot([0.0, np.cos(-m0_pic)], [0.0, np.sin(-m0_pic)], color="C3", lw=1.4)
ax.plot(np.cos(-m0_pic), np.sin(-m0_pic), "o", color="C3")
ax.text(1.05 * np.cos(-m0_pic), 1.05 * np.sin(-m0_pic) - 0.08, "periapsis", color="C3", ha="center")
ax.plot(1.0, 0.0, "o", color="C0")
ax.text(1.05, -0.12, "mean position\nat the epoch", color="C0", va="top")
arc = np.linspace(-m0_pic, 0.0, 40)
ax.plot(0.45 * np.cos(arc), 0.45 * np.sin(arc), color="C1")
ax.text(0.52, -0.16, "$M_0$", color="C1")
ax.plot([0.0], [0.0], marker="*", color="goldenrod", ms=12, ls="none")
ax.set_xlim(-1.3, 1.9)
ax.set_ylim(-1.35, 1.1)
ax.set_aspect("equal")
ax.axis("off");
```

We built the orbit above with $M_0 = 0.7$, so the stored vector should be $e(\cos M_0, -\sin M_0)$.

```{code-cell} ipython3
e = float(orbit.e)
print(f"stored (ex, ey):         ({float(orbit.ex):+.5f}, {float(orbit.ey):+.5f})")
print(f"(e cos M0, -e sin M0):   ({e * np.cos(0.7):+.5f}, {-e * np.sin(0.7):+.5f})")
print(f"stored epoch_d: {float(orbit.epoch_d)}")
```

The two lines agree, so $M_0$ is in the vector. The stored `epoch_d` is the epoch we
passed in. It is the time at which the mean longitude is zero, which is the time at which
the planet is at mean anomaly $M_0$ and the reference axis $f$ points at its mean position.
Changing `epoch_d` slides the motion in time and nothing else.

### Why a quaternion instead of three angles

`quat` is the orientation of the orbit plane, a unit quaternion. It rotates the orbit's own
axes, $f$ along the mean position, $g$ a quarter turn ahead of it in the direction of
motion, and the normal to the plane, into (east, north, away). The columns of
`FrameOrbit.plane_basis`, in AU, are $f$ and $g$ in that frame.

```{code-cell} ipython3
basis = np.asarray(orbit.plane_basis())
print("f axis (east, north, away):", basis[:, 0].round(4))
print("g axis (east, north, away):", basis[:, 1].round(4))
print(f"dot product f . g: {abs(float(basis[:, 0] @ basis[:, 1])):.1f}")
```

The two axes are perpendicular unit vectors, scaled by $a = 1$ AU, and the plane they span
is the orbit plane. A rotation stored as one quaternion names that plane and the angle
within it once, where three angles can name it in several ways. The failure is easiest to see
for a face-on orbit. Here are two orbits that differ in both $\Omega$ and $\omega$ and
not in the plane.

```{code-cell} ipython3
first = orbit_from(0.2, 0.5, i_rad=0.0)
second = orbit_from(0.5, 0.2, i_rad=0.0)
print(first.quat)
print(second.quat)
```

The two quaternions are the same, and so is every position the two orbits give. For a
face-on orbit only $\Omega + \omega$ enters, so a description that keeps $\Omega$ and $\omega$
separate has a direction in which nothing changes. The figure shows the east offset of the
planet at day 100 over a grid of $\Omega$ and $\omega$, face-on on the left and tilted by 60
degrees on the right.

```{code-cell} ipython3
def east_at_100_days(W_rad, w_rad, i_rad):
    return orbit_from(W_rad, w_rad, i_rad=i_rad).offsets_arcsec(jnp.array(100.0), 10.0)[0]


angles = jnp.linspace(0.0, 2 * jnp.pi, 41)
grid = jax.vmap(jax.vmap(east_at_100_days, in_axes=(None, 0, None)), in_axes=(0, None, None))
fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), layout="constrained", sharey=True)
for ax, i_deg in zip(axes, (0.0, 60.0)):
    values = grid(angles, angles, np.deg2rad(i_deg))
    image = ax.contourf(angles, angles, values.T, levels=14, cmap=hwostyle.cmaps.residual)
    ax.set_title(f"$i = {i_deg:.0f}^\\circ$")
    ax.set_xlabel(r"$\Omega$ [rad]")
    ax.set_aspect("equal")
axes[0].set_ylabel(r"$\omega$ [rad]")
fig.colorbar(image, ax=axes, label="East offset at day 100 [arcsec]");
```

On the left the contours are straight diagonals, lines of constant $\Omega + \omega$. A fit
that moves along a diagonal changes nothing and sees a ridge in its posterior, which a sampler
crawls along. On the right the tilt breaks the symmetry and the contours bend.

The ridge is a property of the three angles, and we can count it. The orientation of the plane
is three numbers, and a good set of coordinates lets each of the three move it in its own
direction. The Jacobian of the plane's two axes with respect to $(\Omega, i, \omega)$ has three
singular values, which are the strengths of the three independent directions. At $i = 1$ rad all
three are nonzero. At $i = 0$ one is zero.

```{code-cell} ipython3
def axes_from_angles(x):
    return orbit_from(x[0], x[2], i_rad=x[1]).plane_basis().ravel()


for i_value in (1.0, 0.0):
    jac = jax.jacobian(axes_from_angles)(jnp.array([0.3, i_value, 0.5]))
    strengths = np.linalg.svd(np.asarray(jac), compute_uv=False)
    print(f"i = {i_value}: strengths {strengths.round(3)}")
```

At $i = 0$ the third strength is zero, so the angles have lost a direction. The quaternion keeps
all three, wherever the orbit points. We take the same Jacobian with respect to the four
numbers of the quaternion chart of the {doc}`charts` page, at a face-on orientation and at a generic one.

```{code-cell} ipython3
chart = FrameChart()


def axes_from_quaternion(v):
    x = jnp.concatenate([jnp.array([0.0, 0.1, 0.1]), v])[None]
    return chart.to_orbit(x, mu_AU3_per_d2=mu).plane_basis().reshape(-1)


for label, v in (("face-on", [1.0, 0.0, 0.0, 0.0]), ("generic", [0.3, 0.5, -0.4, 0.8])):
    jac = jax.jacobian(axes_from_quaternion)(jnp.array(v))
    strengths = np.linalg.svd(np.asarray(jac), compute_uv=False)
    print(f"{label}: strengths {strengths.round(3)}")
```

Both cases have three nonzero strengths. The fourth is zero in both and is not a loss: it is the
overall length of the four numbers, which changes nothing about the orientation and which the
chart handles with a gauge. The quaternion has no flat direction among the three that matter, at
any orientation, and `FrameOrbit` stays differentiable through it.

## Going back to classical elements

`FrameOrbit.from_classical` builds an orbit from the six numbers, and `to_classical` reads
them back. The angles come back as one representative modulo a turn, and for a degenerate
orbit as one of the many equivalent splits. The round trip of the orbit above is exact up to
that choice.

```{code-cell} ipython3
back = orbit.to_classical()
for name, given in (("W_rad", 0.5), ("w_rad", 0.7), ("M0_rad", 0.7), ("e", 0.0167)):
    print(f"{name:7s} given {given:7.4f}   read back {float(back[name]):7.4f}")
```

An angle of zero may come back as $2\pi$ or $-0$, since the angles are only defined modulo
a turn.

`from_cartesian` and `to_cartesian` do the same for a position and velocity at the epoch,
which is a third description of the same orbit. `FrameOrbit.period_d` and `FrameOrbit.e`
read derived quantities.

```{code-cell} ipython3
position_AU, velocity_AU_per_d = orbit.to_cartesian()
print("position [AU]:  ", np.asarray(position_AU).round(5))
print("velocity [AU/d]:", np.asarray(velocity_AU_per_d).round(5))
rebuilt = FrameOrbit.from_cartesian(position_AU, velocity_AU_per_d, mu_AU3_per_d2=mu)
print(f"period from the state: {float(rebuilt.period_d):.2f} d")
```

The period recovered from a single position and velocity is the period of the orbit we
started with, so the stored orbit is a faithful summary of the state.

## What you can now do

You can read what each field of a `FrameOrbit` holds, build one from classical elements or
from a position and velocity, and convert back. You also know where the classical numbers
break and what the stored form does in their place. The next page, {doc}`charts`, builds on
one more fact: an orbit has many names, and each name has places where it fails. A fit
needs one of them as its coordinates.
