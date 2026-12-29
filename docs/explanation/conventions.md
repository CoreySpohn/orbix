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

# Frames and angle conventions

Two papers can quote the same six orbital elements and describe two different orbits. One
may call the other crossing of the sky plane the ascending node, and one may measure the
line-of-sight coordinate toward the observer where the other measures it away. A published
set of elements means nothing until the frame behind it is fixed. This page fixes the one
frame orbix uses, builds it a piece at a time, and shows what each choice would change if it
were made the other way.

The page follows one orbit, the Earth-like planet at 1 AU around a Sun-like star at 10 pc
that appears throughout these docs. Libraries that consume orbix orbits, such as skyscapes,
use the frame without restating it, so this is the one place it is defined. The next page,
{doc}`orbit_representation`, says how an orbit is stored in this frame.

```{code-cell} ipython3
import equinox as eqx
import hwostyle
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.epoch import Epoch
from matplotlib.patches import Arc, Circle, Wedge

from orbix import viz
from orbix.observatory import L2HaloObserver
from orbix.system import Body, SkyFrame, System, reflect_line_of_sight

hwostyle.use("light")
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## Three axes and an observer

Put the star at the origin and the observer far away along one line. That line is the
line of sight, and it is the third axis. The other two axes lie in the plane of the sky,
the plane through the star at right angles to the line of sight. Every position and every
velocity of an orbit, a system or an ephemeris in orbix is a triple in the order
**(east, north, away)**, with positions in AU and velocities in AU per day. The observatory
functions are the exception: they use the equatorial and ecliptic frames named in the
section on observatory frames below.

```{code-cell} ipython3
:tags: [hide-input]

def to_view(p):
    """Map (east, north, away) onto the 3D plotting axes (away, east, north)."""
    p = np.asarray(p, dtype=float)
    return p[..., 2], p[..., 0], p[..., 1]


def observer_view(ax, lim=1.3, zoom=1.35):
    """A 3D view from the observer's side: north up, away into the page.

    The plotting axes are (away, east, north). That order is a cyclic permutation of
    (east, north, away), so the set stays right-handed, and a camera on the
    negative-away side sees east on its left.
    """
    ax.view_init(elev=20.0, azim=150.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.set_axis_off()


def draw_frame(ax, length=1.2):
    """Draw the three axes, the sky plane and the observer."""
    grid = np.array([-length, length])
    east_grid, north_grid = np.meshgrid(grid, grid)
    ax.plot_surface(
        np.zeros_like(east_grid), east_grid, north_grid, color="gray", alpha=0.12, shade=False
    )
    for vector, name in (((1, 0, 0), "east"), ((0, 1, 0), "north"), ((0, 0, 1), "away")):
        tip = to_view(np.array(vector) * length)
        ax.quiver(0, 0, 0, *tip, color="black", arrow_length_ratio=0.08, lw=1.2)
        ax.text(*(1.12 * np.array(tip)), name, ha="center", va="center")
    ax.plot(*to_view(np.array([[0.0, 0.0, -1.2], [0.0, 0.0, 0.0]])), ":", color="gray")
    ax.plot(*to_view(np.array([0.0, 0.0, -1.2])), "o", color=hwostyle.palette.pink, ms=7)
    ax.text(*to_view(np.array([0.0, -0.18, -1.2])), "observer", ha="center", va="top")
    ax.plot(0, 0, 0, "*", color=hwostyle.palette.yellow, ms=14)
    ax.text(*to_view(np.array([0.0, -0.14, 0.0])), "star", ha="center", va="top")
    ax.text(*to_view(np.array([-1.0, 0.0, 0.0])), "sky plane", color="gray", ha="right")


fig = plt.figure(figsize=(4.0, 3.4), layout="constrained")
ax = fig.add_subplot(projection="3d")
observer_view(ax)
draw_frame(ax)
```

The shaded plane is the sky. The observer is drawn nearer to us than the plane, and the dotted line
shows that it lies off the plane, on the near side of the star. The observer sits on the negative side of the third axis, so
a positive away coordinate means farther from the observer than the star is. A
velocity along that axis is a radial velocity in its usual sign: positive when a body
recedes.

### Why east is on the left

The three axes in the order (east, north, away) form a right-handed set, which we can
check by taking a cross product.

```{code-cell} ipython3
east, north, away = jnp.eye(3)
print("east x north =", np.asarray(jnp.cross(east, north)))
print("away         =", np.asarray(away))
```

The cross product of east and north is away. Now stand where the observer is and look
along the away axis with north up. A right-handed set pointing away from you has its first
axis on your left when its second axis points up, which is the view of the figure above
and of every sky panel below.

```{code-cell} ipython3
:tags: [hide-input]

def sky_axes(ax, lim):
    """Sky-plane axes: east to the left, north up, equal scale, with the star."""
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("East offset [arcsec]")
    ax.set_ylabel("North offset [arcsec]")
    ax.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)


fig, ax = plt.subplots(figsize=(3.6, 3.6), layout="constrained")
sky_axes(ax, 0.12)
for tip, name in (((0.08, 0.0), "east"), ((0.0, 0.08), "north")):
    ax.annotate(
        "", xy=tip, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "black"}
    )
ax.text(0.04, 0.006, "east", ha="center", va="bottom")
ax.text(-0.004, 0.04, "north", ha="left", va="center");
```

The same orientation is the one on a printed star map. A road map is the odd one out: it is
drawn looking down at the ground, and the sky is seen looking up from inside, so the same
compass is mirrored.

## One orbit to read the rest from

We reuse the Earth analog, tilted 60 degrees to the sky plane, and set its ascending node
to 40 degrees. A node of 0 or 90 degrees would put features of the figures on an axis, and
we want every angle below to be one we can tell apart.

```{code-cell} ipython3
node_deg = 40.0
system = System.from_classical(
    Body(1.0),
    Body([3.0e-6]),
    SkyFrame(10.0),
    a_AU=[1.0],
    e=[0.0167],
    i_rad=[np.deg2rad(60.0)],
    W_rad=[np.deg2rad(node_deg)],
    w_rad=[0.0],
    M0_rad=[0.0],
    epoch_d=0.0,
)
period_d = float(system.orbits.period_d[0])
time_d = jnp.linspace(0.0, period_d, 100)
ephemeris = system.solve(time_d)
east_arcsec, north_arcsec = ephemeris.offset_arcsec(1)
print(f"period: {period_d:.1f} d")
```

`Ephemeris.offset_arcsec` returns the east and north offsets of a body from the star, in
arcseconds. The orbit in space, drawn from the observer's side, is solid where the
planet is nearer to us than the star and dashed where it is farther.

```{code-cell} ipython3
:tags: [hide-input]

def draw_orbit(ax, system, node_marks=True, lim=1.2, zoom=1.9):
    """Draw the planet's orbit and, optionally, its two nodes, in the observer's view."""
    period = float(system.orbits.period_d[0])
    t = jnp.linspace(0.0, period, 400)
    eph = system.solve(t)
    rel = np.asarray(eph.position_AU[1] - eph.position_AU[0])
    near = rel[:, 2] < 0
    color = hwostyle.palette.cyan
    for mask, style in ((near, "-"), (~near, "--")):
        part = np.where(mask[:, None], rel, np.nan)
        ax.plot(*to_view(part), style, color=color, lw=1.6)
    observer_view(ax, lim, zoom)
    ax.plot(0, 0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
    if node_marks:
        ends = system.solve(jnp.array([0.0, period / 2]))
        crossing = np.asarray(ends.position_AU[1] - ends.position_AU[0])
        receding = np.asarray(ends.velocity_AU_per_d[1] - ends.velocity_AU_per_d[0])[:, 2] > 0
        up, down = crossing if receding[0] else crossing[::-1]
        ax.plot(*to_view(up), "^", color="black", ms=9)
        ax.plot(*to_view(down), "v", color="black", ms=9)
        ax.plot(*to_view(np.array([up, down])), ":", color="gray")
    return rel
```

### The ascending node

The planet crosses the sky plane twice per orbit. At one crossing its away coordinate goes
from negative to positive: it moves from the near side to the far side, receding. That
crossing is the **ascending node**, drawn with an upward triangle below, and the other is
the descending node, drawn with a downward one. The dotted line through the star that joins
them is the line of nodes.

```{code-cell} ipython3
fig = plt.figure(figsize=(4.0, 3.4), layout="constrained")
ax = fig.add_subplot(projection="3d")
draw_orbit(ax, system)
```

We started the planet at its ascending node, so the first sample of the ephemeris is the
crossing itself. We read its star-relative position and velocity there.

```{code-cell} ipython3
position = ephemeris.position_AU[1, 0] - ephemeris.position_AU[0, 0]
velocity = ephemeris.velocity_AU_per_d[1, 0] - ephemeris.velocity_AU_per_d[0, 0]
print("position [AU]   (east, north, away):", np.asarray(position).round(4))
print("velocity [AU/d] (east, north, away):", np.asarray(velocity).round(4))
```

The away component of the position is zero, because the planet is in the sky plane, and
the away component of the velocity is positive, because it is about to cross to the far
side. That positive component is the radial velocity of the planet relative to its star.

### The line of nodes on the sky

On the sky panel, the same two crossings are the two points where the track meets the line
of nodes.

```{code-cell} ipython3
:tags: [hide-input]

def sky_track(ax, system, lim=0.12, **kwargs):
    """One planet's sky track from `viz.plot_sky_track`, with east to the left."""
    period = float(system.orbits.period_d[0])
    t = jnp.linspace(0.0, period, 200)
    viz.plot_sky_track(system, time_d=t, ax=ax, source_ids=["Earth analog"], **kwargs)
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
```

```{code-cell} ipython3
ends = system.solve(jnp.array([0.0, period_d / 2]))
node_east, node_north = (np.asarray(v) for v in ends.offset_arcsec(1))

fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
sky_track(ax, system)
ax.plot(node_east, node_north, ":", color="gray")
ax.plot(node_east[0], node_north[0], "^", color="black", ms=8)
ax.plot(node_east[1], node_north[1], "v", color="black", ms=8)
```

The star sits at the origin and the nodes lie on opposite sides of it. The orbit is a
circle in space and an ellipse on the sky, with its long axis along the line of nodes. Its
shape is the topic of the {doc}`../tutorials/first_orbit`.

### Position angle

The angle that places a point on the sky is the **position angle**, measured from north
through east. It is the angle between the upward direction and the offset, and because
east is on the left it sweeps counterclockwise on the panel.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
sky_track(ax, system)
ax.plot([0.0, node_east[0]], [0.0, node_north[0]], "--", lw=1.0, color="black")
ax.plot([0.0, 0.0], [0.0, 0.1], "--", lw=1.0, color="gray")
ax.add_patch(Arc((0, 0), 0.07, 0.07, theta1=90 - node_deg, theta2=90, color="black", lw=1.4))
ax.text(0.014, 0.046, "PA", ha="center", va="center")
ax.plot(node_east[0], node_north[0], "^", color="black", ms=8)
```

`Ephemeris.position_angle_deg` and `Ephemeris.separation_arcsec` return the polar form of
the same offset. The arc is the angle whose tangent is the east offset over the north offset.

```{code-cell} ipython3
polar_angle = float(ephemeris.position_angle_deg(1)[0])
by_hand = float(jnp.rad2deg(jnp.arctan2(east_arcsec[0], north_arcsec[0])))
print(f"position angle: {polar_angle:.2f} deg, arctan(east / north): {by_hand:.2f} deg")
print(f"separation: {float(ephemeris.separation_arcsec(1)[0]):.4f} arcsec")
```

The longitude of the ascending node $\Omega$, the `W_rad` of every constructor, is the
position angle of the ascending node. We built the orbit with a 40 degree node and started
the planet there, so the position angle printed above is 40 degrees to rounding.

Here is the ascending node, the upward triangle, for four values of $\Omega$, with the node's
position angle drawn as in the figure above.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.8), layout="constrained", sharex=True, sharey=True)
for ax, node in zip(axes, (0.0, 90.0, 180.0, 270.0)):
    turned = System.from_classical(
        Body(1.0), Body([3.0e-6]), SkyFrame(10.0),
        a_AU=[1.0], e=[0.0167], i_rad=[np.deg2rad(60.0)], W_rad=[np.deg2rad(node)],
        w_rad=[0.0], M0_rad=[0.0], epoch_d=0.0,
    )
    sky_track(ax, turned)
    at_node = (float(v[0]) for v in turned.solve(jnp.array([0.0])).offset_arcsec(1))
    node_x, node_y = at_node
    ax.plot([0.0, node_x], [0.0, node_y], "--", lw=1.0, color="black")
    ax.plot(node_x, node_y, "^", color="black", ms=8)
    ax.set_title(rf"$\Omega = {node:.0f}^\circ$")
    ax.set_xlabel("")
    ax.set_ylabel("")
for ax in axes:
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
```

The node starts at north for $\Omega = 0^\circ$ and turns through east, then south and west, as
$\Omega$ grows.

The east and north offsets are the two sky axes at the system's distance. The east offset
is $\Delta\alpha\cos\delta$ and the north offset is $\Delta\delta$, both in arcseconds, and
the first already includes $\cos\delta$, so it is a distance on the sky and not a
difference of right ascensions. A planet 1 AU from its star, seen from 10 pc, is one tenth of
an arcsecond away, and `offset_arcsec` returns exactly the position in AU divided by the
distance in parsecs.

```{code-cell} ipython3
print("offset [arcsec]:        ", np.asarray([east_arcsec[0], north_arcsec[0]]).round(5))
print("position / distance [pc]:", np.asarray(position[:2] / 10.0).round(5))
```

### Which way the planet moves

For an inclination below 90 degrees the position angle increases with time, so the planet
moves counterclockwise on the panel, from north through east. The arrows mark the
direction on the track.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
sky_track(ax, system)
for k in (10, 35, 60, 85):
    ax.annotate(
        "",
        xy=(float(east_arcsec[k + 4]), float(north_arcsec[k + 4])),
        xytext=(float(east_arcsec[k]), float(north_arcsec[k])),
        arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": "black", "mutation_scale": 20},
    )
ax.plot(node_east[0], node_north[0], "^", color="black", ms=8)
```

The planet leaves the ascending node heading toward the far side, and on the sky it sweeps
away from the node through east. The two statements, receding at the node and
counterclockwise on the sky, hold for every orbit with $i < 90^\circ$.

## What the other choices would change

The frame is a choice, and the figures above show what the choice buys. It is worth
seeing what would change if it were made differently.

Suppose we measured the line-of-sight coordinate toward the observer instead of away from
it. Every east and north coordinate stays the same, and every away coordinate changes
sign. The ellipse on the sky does not move at all, which is why astrometry cannot tell the
two apart, but the planet that was on the far side is now on the near side. The same orbit
would then need different elements. The pair $(\Omega + \pi, \omega + \pi)$ describes the
mirror image of the pair $(\Omega, \omega)$ at the same inclination, so the two
conventions label one physical ellipse with elements that differ by half a turn.

```{code-cell} ipython3
mirror = eqx.tree_at(lambda s: s.orbits, system, reflect_line_of_sight(system.orbits, 0))
shifted = System.from_classical(
    Body(1.0),
    Body([3.0e-6]),
    SkyFrame(10.0),
    a_AU=[1.0],
    e=[0.0167],
    i_rad=[np.deg2rad(60.0)],
    W_rad=[np.deg2rad(node_deg + 180.0)],
    w_rad=[np.pi],
    M0_rad=[0.0],
)
fig = plt.figure(figsize=(8.8, 2.8), layout="constrained")
for k, (title, other) in enumerate(((r"$\Omega = 40^\circ,\ \omega = 0^\circ$", system),
                                    (r"$\Omega = 220^\circ,\ \omega = 180^\circ$", shifted))):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    draw_orbit(ax, other)
    ax.set_title(title)
ax = fig.add_subplot(1, 3, 3)
sky_track(ax, system)
shifted_east, shifted_north = (np.asarray(v) for v in shifted.solve(time_d).offset_arcsec(1))
ax.plot(shifted_east, shifted_north, "--", color="black", lw=1.0)
ax.set_aspect("equal")
ax.set_title("both, on the sky")
```

The dashed half, the far half, and the pair of nodes have traded places, while the right panel
shows the two sky tracks lying on top of each other. The upward
triangle that marked the ascending node on the left is now at the opposite end of the line of
nodes, and the planet that approached at that end now recedes at the other. The two element
sets give one sky track.

```{code-cell} ipython3
first = system.solve(time_d)
second = shifted.solve(time_d)
same_sky = jnp.abs(first.offset_arcsec(1)[0] - second.offset_arcsec(1)[0]).max()
print(f"largest east difference on the sky [arcsec]: {float(same_sky):.1e}")
for name, other, node in (("first ", first, 40.0), ("second", second, 220.0)):
    away_rv = float(other.radial_velocity_m_per_s(1, reference=0)[0])
    pa = float(other.position_angle_deg(1)[0])
    print(f"{name}: Omega = {node:5.1f} deg; at position angle {pa:.1f} deg the radial velocity is {away_rv / 1e3:+.1f} km/s")
```

Here are the two radial velocities through the year. The sky track does not change, and the
velocity changes sign.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
for other, style, color, label in (
    (first, "-", hwostyle.palette.cyan, r"$\Omega = 40^\circ$"),
    (second, "--", "black", r"$\Omega = 220^\circ$"),
):
    rv_km_per_s = other.radial_velocity_m_per_s(1, reference=0) / 1e3
    ax.plot(time_d, rv_km_per_s, style, color=color, lw=1.4, label=label)
ax.axhline(0.0, color="gray", lw=0.8)
ax.set_xlabel("Time [d]")
ax.set_ylabel("Radial velocity [km/s]")
ax.legend(frameon=False, loc="upper right");
```

Both orbits trace the same ellipse on the sky and pass through the same point on it, with
a node angle half a turn apart and radial velocities of opposite sign there. `orbix.system.reflect_line_of_sight`
builds the mirror image directly from an orbit, and the `mirror` system defined above is
the same orbit as `shifted`. A set of published elements is therefore meaningful only
together with its convention, and orbix states one: the ascending node is the crossing at
which the planet moves away, and the away axis points from the observer to the star. The frame
follows Perryman (2018), *The Exoplanet Handbook*, Fig. 2.2.

## The argument of periapsis and the mean anomaly

Two more angles complete the six classical elements. They need an orbit with a visible
periapsis, and the Earth analog is too round to show one. Let's use a different orbit for
this section only: eccentricity 0.6, seen face-on so that the orbit plane is the sky plane.
Face-on, the sky shows the orbit's true shape, and the node direction is whatever
$\Omega$ says, which here is north.

```{code-cell} ipython3
shape = dict(a_AU=[1.0], e=[0.6], i_rad=[0.0], W_rad=[0.0], w_rad=[np.deg2rad(50.0)])
peri_system = System.from_classical(
    Body(1.0), Body([3.0e-6]), SkyFrame(10.0), M0_rad=[0.0], **shape
)
period = float(peri_system.orbits.period_d[0])
track = peri_system.solve(jnp.linspace(0.0, period, 300))
track_east, track_north = (np.asarray(v) for v in track.offset_arcsec(1))
at_periapsis = (track_east[0], track_north[0])
print(f"separation at periapsis: {float(track.separation_arcsec(1)[0]):.4f} arcsec")
print(f"largest separation:      {float(track.separation_arcsec(1).max()):.4f} arcsec")
```

With $M_0 = 0$ at the epoch, the first sample is periapsis, the closest point. The argument
of periapsis $\omega$ (`w_rad`) is the angle from the ascending node to periapsis, measured
in the direction of motion. On this panel the node direction is north, so the arc runs from
north to the periapsis point, counterclockwise.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
ax.plot(track_east, track_north, color=hwostyle.palette.cyan, lw=1.6)
sky_axes(ax, 0.17)
ax.plot([0.0, 0.0], [0.0, 0.16], "--", color="gray", lw=1.0)
ax.plot([0.0, at_periapsis[0]], [0.0, at_periapsis[1]], "--", color="black", lw=1.0)
ax.plot(*at_periapsis, "o", color="black", ms=6)
ax.text(at_periapsis[0] + 0.008, at_periapsis[1], "periapsis", ha="right", va="center")
ax.add_patch(Arc((0, 0), 0.05, 0.05, theta1=90 - 50, theta2=90, color="black", lw=1.4))
ax.text(0.0145, 0.034, r"$\omega$", ha="center", va="center")
```

The mean anomaly $M_0$ (`M0_rad`) says where the planet is on the ellipse at `epoch_d`.
It is an angle only in the sense of a clock: it grows uniformly with time, by a full turn
per period, and it is zero at periapsis. A planet with $M_0 = 1$ radian at the epoch has
travelled one radian's worth of its period past periapsis.

```{code-cell} ipython3
m0 = 1.0
t_epoch = m0 / float(peri_system.orbits.n_rad_per_d[0])
epoch_state = peri_system.solve(jnp.array([t_epoch]))
epoch_east, epoch_north = (float(v[0]) for v in epoch_state.offset_arcsec(1))
swept = np.rad2deg(np.arccos(
    (at_periapsis[0] * epoch_east + at_periapsis[1] * epoch_north)
    / (np.hypot(*at_periapsis) * np.hypot(epoch_east, epoch_north))
))
print(f"time past periapsis: {t_epoch:.1f} d, a fraction {m0 / (2 * np.pi):.3f} of the period")
print(f"angle swept around the star: {swept:.0f} deg, against M0 = {np.rad2deg(m0):.0f} deg")
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
ax.plot(track_east, track_north, color=hwostyle.palette.cyan, lw=1.6)
sky_axes(ax, 0.17)
ax.plot(*at_periapsis, "o", color="black", ms=6)
ax.text(at_periapsis[0] + 0.008, at_periapsis[1], "periapsis", ha="right", va="center")
ax.plot(epoch_east, epoch_north, "o", color=hwostyle.palette.pink, ms=8)
ax.annotate(
    "planet at the epoch",
    xy=(epoch_east, epoch_north),
    xytext=(0.09, -0.145),
    ha="center",
    arrowprops={"arrowstyle": "-", "color": "gray"},
)
angle_periapsis = np.rad2deg(np.arctan2(at_periapsis[1], at_periapsis[0]))
angle_epoch = np.rad2deg(np.arctan2(epoch_north, epoch_east))
ax.add_patch(
    Arc((0, 0), 0.07, 0.07, theta1=min(angle_periapsis, angle_epoch),
        theta2=max(angle_periapsis, angle_epoch), color=hwostyle.palette.pink, lw=1.6)
)
ax.text(0.025, -0.045, f"swept {swept:.0f}$^\\circ$", color=hwostyle.palette.pink, ha="center")
```

The planet has swept around the star by more than $M_0$, because it moves fastest near
periapsis: the mean anomaly counts time, and the angle on the sky does not. Building the
orbit with `M0_rad=1.0` starts the planet at this point.

```{code-cell} ipython3
with_m0 = System.from_classical(
    Body(1.0), Body([3.0e-6]), SkyFrame(10.0), M0_rad=[m0], **shape
)
start = with_m0.solve(jnp.array([0.0]))
print("starts at:", np.asarray(start.offset_arcsec(1)).ravel().round(4))
print("expected: ", np.round([epoch_east, epoch_north], 4))
```

Here is the angle swept around the star against the mean anomaly, over one period of this
orbit. A planet on a circle would follow the dashed line.

```{code-cell} ipython3
around = np.arctan2(track_north, track_east)
swept_deg = np.abs(np.rad2deg(np.unwrap(around - around[0])))
mean_deg = np.linspace(0.0, 360.0, 300)
fig, ax = plt.subplots(figsize=(4.6, 4.0), layout="constrained")
ax.plot(mean_deg, mean_deg, "--", color="gray", lw=1.0)
ax.plot(mean_deg, swept_deg, color=hwostyle.palette.cyan, lw=1.6)
ax.plot(np.rad2deg(m0), swept, "o", color=hwostyle.palette.pink, ms=7)
ax.text(np.rad2deg(m0) + 8, swept - 12, rf"$M_0 = 1$ rad", color=hwostyle.palette.pink)
ax.set_xlim(0.0, 360.0)
ax.set_ylim(0.0, 360.0)
ax.set_aspect("equal")
ax.set_xlabel("Mean anomaly [deg]")
ax.set_ylabel("Angle swept around the star [deg]");
```

The three angles that orient and place the orbit, $\Omega$, $\omega$ and $M_0$, together
with $a$, $e$ and $i$, are the six classical elements.

## The time origin

Orbit times are floating-point days. The origin of that clock is the **epoch**, and it
appears in two places that do different jobs.

The `orbix.system.SkyFrame` carries one `epoch`: the date that day zero of the clock
means. Every time passed to `System.solve` is days from it. `SkyFrame.time_d` converts a
calendar date, given as a Julian date or a modified Julian date, to that clock.

```{code-cell} ipython3
frame = SkyFrame(10.0, epoch=Epoch(jd1=2461041.0, jd2=0.5))
print("epoch:", frame.epoch)
print("a date 100 d after the epoch is day:", frame.time_d(jd=2461041.5 + 100.0))
```

The orbit carries a second origin, `epoch_d`: the time, on the same clock, at which the
mean anomaly equals `M0_rad`. Shifting `epoch_d` slides the whole motion in time
without changing its shape. A planet at mean anomaly $M_0$ at day 50 is at the same place
at day 50 as a planet at $M_0$ at day zero is at day zero.

```{code-cell} ipython3
def start_position(epoch_d, t):
    s = System.from_classical(
        Body(1.0), Body([3.0e-6]), SkyFrame(10.0), epoch_d=epoch_d, M0_rad=[0.7], **shape
    )
    return np.asarray(s.solve(jnp.array([t])).offset_arcsec(1)).ravel()


print("epoch_d = 0,  at day 0: ", start_position(0.0, 0.0).round(5))
print("epoch_d = 50, at day 50:", start_position(50.0, 50.0).round(5))
```

Here is the east offset of the two orbits through time, with a dot at the day each one is at
$M_0$.

```{code-cell} ipython3
t_axis = jnp.linspace(0.0, 450.0, 300)
fig, ax = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
for epoch_d, style, color in ((0.0, "-", hwostyle.palette.cyan), (50.0, "--", hwostyle.palette.pink)):
    moved = System.from_classical(
        Body(1.0), Body([3.0e-6]), SkyFrame(10.0), epoch_d=epoch_d, M0_rad=[0.7], **shape
    )
    east_t = moved.solve(t_axis).offset_arcsec(1)[0]
    ax.plot(t_axis, east_t, style, color=color, lw=1.4, label=f"epoch_d = {epoch_d:.0f}")
    at_epoch = float(moved.solve(jnp.array([epoch_d])).offset_arcsec(1)[0][0])
    ax.plot(epoch_d, at_epoch, "o", color=color, mec="black", ms=7)
ax.set_ylim(-0.17, 0.1)
ax.legend(frameon=False, loc="upper center", ncol=2)
ax.set_xlabel("Time [d]")
ax.set_ylabel("East offset [arcsec]");
```

Both lines print one point, the same planet at the same phase. The frame epoch fixes what a
day number means, and `epoch_d` fixes when the planet is at $M_0$.

### Observatory frames

The observatory functions take an epoch and a time in days from it, and name the frame in the
function: `position_ecliptic_AU` is heliocentric, in the ecliptic frame whose plane is the
plane of the Earth's orbit, and `position_AU` is barycentric on the ICRS axes, the
equatorial frame of right ascension and declination.

```{code-cell} ipython3
observer = L2HaloObserver.from_default()
print("distance from the Sun [AU]:", float(jnp.linalg.norm(observer.position_ecliptic_AU(frame.epoch, time_d=91.0))))
```

The distance is slightly more than one AU, because the second Lagrange point is 0.01 AU
farther from the Sun than the Earth is. {doc}`../how-to/observatory` uses both frames.

## Phase angle and separation

The brightness of a planet depends on how much of its lit face the observer sees, and that
depends on the angle at the planet between the star and the observer. Let's draw that angle
at four points of an orbit. To reach the extremes we need an orbit seen edge-on, so
we use a circular orbit with inclination 90 degrees, and start the planet behind its star.

```{code-cell} ipython3
edge = System.from_classical(
    Body(1.0), Body([3.0e-6]), SkyFrame(10.0),
    a_AU=[1.0], e=[0.0], i_rad=[np.pi / 2], W_rad=[0.0], w_rad=[0.0], M0_rad=[np.pi / 2],
)
edge_period = float(edge.orbits.period_d[0])
edge_times = edge_period * jnp.array([0.0, 1 / 6, 1 / 3, 1 / 2])
edge_eph = edge.solve(edge_times)
edge_rel = np.asarray(edge_eph.position_AU[1] - edge_eph.position_AU[0])
edge_beta = np.rad2deg(np.asarray(edge_eph.phase_angle_rad(1)))
```

```{code-cell} ipython3
:tags: [hide-input]

def draw_triangle(ax, north, away, beta_deg):
    """Star at the origin, planet at (north, away), observer far below, beta at the planet."""
    star = np.array([0.0, 0.0])
    planet = np.array([north, away])
    ax.plot([-1.3, 1.3], [0, 0], color="gray", lw=0.6)
    ax.add_patch(Circle(star, 0.1, color=hwostyle.palette.yellow, ec="black", lw=0.5, zorder=3))
    to_star = star - planet
    to_star_angle = np.rad2deg(np.arctan2(to_star[1], to_star[0]))
    ax.add_patch(Circle(planet, 0.1, fc="white", ec="black", lw=1.0, zorder=3))
    ax.add_patch(
        Wedge(planet, 0.1, to_star_angle - 90, to_star_angle + 90, fc=hwostyle.palette.cyan,
              ec="black", lw=1.0, zorder=4)
    )
    ax.plot([planet[0], 0.0], [planet[1], 0.0], color="black", lw=1.0)
    ax.annotate("", xy=(planet[0], planet[1] - 0.7), xytext=planet,
                arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": hwostyle.palette.pink})
    ax.add_patch(Arc(planet, 0.8, 0.8, theta1=-90, theta2=to_star_angle + 360 * (to_star_angle < -90),
                     color="black", lw=1.2))
    mid = np.deg2rad((-90.0 + to_star_angle) / 2)
    label = planet + 0.85 * np.array([np.cos(mid), np.sin(mid)])
    if beta_deg < 10:
        label = planet + np.array([0.4, -0.3])
    ax.text(*label, rf"$\beta = {beta_deg:.0f}^\circ$", ha="center", va="center")
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.7, 1.5)
    ax.set_aspect("equal")
    ax.set_axis_off()


fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.3), layout="constrained")
for ax, rel, beta in zip(axes, edge_rel, edge_beta):
    draw_triangle(ax, rel[1], rel[2], beta)
axes[0].text(-1.3, 1.3, "away", ha="left")
axes[0].text(-1.3, -1.6, "toward the observer", ha="left", color=hwostyle.palette.pink)
```

In each panel the star is at the origin, the observer is far below, the planet's lit
half faces the star, and the angle at the planet between the line to the star and the line to
the observer is the **phase angle** $\beta$. It is zero when the planet is behind the star,
because the two lines then coincide: the observer sees the whole lit face, which is full
phase. It is $\pi$ when the planet is between us and its star, and we see the dark side.

The angle follows from the away coordinate $z$ and the star-planet distance $r$: the triangle
has the planet-observer line along the away axis, so $\cos\beta = z/r$.

```{code-cell} ipython3
z = edge_rel[:, 2]
r = np.linalg.norm(edge_rel, axis=-1)
for ratio, angle in zip(z / r, edge_beta):
    print(f"z / r = {ratio:+.2f}   beta = {angle:6.1f} deg   arccos(z / r) = {np.rad2deg(np.arccos(ratio)):6.1f} deg")
```

The tutorial {doc}`../tutorials/first_orbit` follows this angle through a tilted orbit and
shows the limits that the tilt puts on it. The separation is the projected distance
of the planet from its star, in arcseconds, which `Ephemeris.separation_arcsec` returns.

## What you can now read

The frame is fixed: (east, north, away), right-handed, in AU and AU per day, with the
observer on the negative away side. With it you can read off a position, a position angle, a
node, a radial velocity sign and a phase angle from an orbit, and say which half-turn of
ambiguity a published set of elements would hide. What a fit moves through is not
the frame but a **chart**: a set of coordinates for an orbit in this frame, chosen to
suit a sampler.

The next page, {doc}`orbit_representation`, shows why orbix stores an orbit as a
quaternion and an eccentricity vector instead of the six classical numbers. The
hand-off to a library that consumes these orbits, skyscapes, is on
{doc}`with_skyscapes`.
