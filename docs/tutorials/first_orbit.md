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

# Your first orbit

A planet around another star is, to begin with, a handful of numbers: how big its orbit
is, how elongated, how it is tilted. A telescope sees none of that. It sees a point of light
at some position next to the star, at some distance from it, and lit to some degree. This
tutorial turns the numbers into what the telescope sees. We describe a star with an
Earth-like planet, ask where the planet is over one year, and read off its position,
its separation from the star and how much of its lit face we can see.

The plotting calls need the `viz` extra, `pip install 'orbix[viz]'`.

```{code-cell} ipython3
import hwostyle
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc
from matplotlib.ticker import MaxNLocator

from orbix import viz
from orbix.system import Body, SkyFrame, System

hwostyle.use("light")  # the light style, for figures that read on a white page
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## A star and one planet

An `orbix.system.System` holds everything the orbits depend on: the star's mass, each
planet's mass, one orbit per planet, and the `orbix.system.SkyFrame` that says how far
away the system is. Let's build the system we will use throughout these docs: a
Sun-like star 10 parsecs away with an Earth-like planet at 1 AU.

- `Body(1.0)` is the star, with a mass in solar masses.
- `Body([3.0e-6])` is a list of planet masses in solar masses, one entry per planet. Here
  the list holds one planet, with the mass of the Earth.
- `SkyFrame(10.0)` is the distance in parsecs. The frame also holds the epoch, the date
  that day zero of every orbit time means. Here it keeps its default, Julian date 0, which
  stands for no real date. Pass `epoch=` as soon as the date of an observation matters.
- The orbital elements are one value per planet. `a_AU` is the semi-major axis and `e` the
  eccentricity, here the Earth's. `i_rad` is the inclination, the tilt of the orbit against
  the sky plane. The remaining three, `W_rad`, `w_rad` and `M0_rad`, orient the ellipse and
  place the planet on it at `epoch_d`.
- `epoch_d` is the day, counted from the frame's epoch, at which the mean anomaly equals
  `M0_rad`. Here it is day zero. The {doc}`../explanation/conventions` page explains the
  two time origins.

```{code-cell} ipython3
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
    epoch_d=0.0,
)
print(system)
```

The printout is the structure: a `Body` per kind of mass, a `FrameOrbit` with one entry
per planet, and the frame. The orbit is not stored as the six numbers we passed in. The
{doc}`../explanation/orbit_representation` page says why. The orbit knows its own period,
which we will use as the unit of time.

```{code-cell} ipython3
period_d = float(system.orbits.period_d[0])
print(f"period: {period_d:.2f} d")
```

## What the six numbers mean

The Earth's orbit is almost a circle, so most of the elements cannot be seen on it. For one
picture only, let's draw a different orbit whose elements show: the same size and tilt, but
an eccentricity of 0.5 and a node and periapsis away from zero.

```{code-cell} ipython3
showcase = System.from_classical(
    Body(1.0),
    Body([3.0e-6]),
    SkyFrame(10.0),
    a_AU=[1.0],
    e=[0.5],
    i_rad=[np.deg2rad(60.0)],
    W_rad=[np.deg2rad(40.0)],
    w_rad=[np.deg2rad(70.0)],
    M0_rad=[0.0],
)
showcase_period = float(showcase.orbits.period_d[0])
fig = plt.figure(figsize=(4.4, 3.6), layout="constrained")
ax = fig.add_subplot(projection="3d")
ax.view_init(elev=15.0, azim=-60.0)
viz.plot_orbit(
    showcase, time_d=jnp.linspace(0.0, showcase_period, 200), ax=ax, marks={"periapsis", "nodes"}
)
ax.set_box_aspect((1, 1, 1), zoom=1.1);
```

The star is at one focus of the ellipse. The diamond is periapsis, the closest point, and
the two triangles are the nodes, where the orbit crosses the sky plane. Each element is one
property of this picture.

- $a$ (`a_AU`) is the semi-major axis, the size of the ellipse.
- $e$ (`e`) is how elongated it is, from 0 for a circle toward 1.
- $i$ (`i_rad`) is the tilt of the orbit plane against the sky plane.
- $\Omega$ (`W_rad`) says which way the line joining the nodes points on the sky.
- $\omega$ (`w_rad`) is the angle from the ascending node to periapsis, along the orbit.
- $M_0$ (`M0_rad`) says where the planet is on the ellipse at `epoch_d`.

Here is each element changed alone. Every panel draws the orbit above in gray and the same
orbit with one element changed in color. The gray dot is where the planet is at `epoch_d` on
the gray orbit, the colored dot is where it is on the changed orbit, and the black dot at the
center is the star.

```{code-cell} ipython3
base = dict(a_AU=1.0, e=0.5, i_deg=60.0, W_deg=40.0, w_deg=70.0, M0_rad=0.0)
variants = [
    ("a_AU", 1.5, r"$a$ from 1 to 1.5 AU"),
    ("e", 0.15, r"$e$ from 0.5 to 0.15"),
    ("i_deg", 25.0, r"$i$ from $60^\circ$ to $25^\circ$"),
    ("W_deg", 110.0, r"$\Omega$ from $40^\circ$ to $110^\circ$"),
    ("w_deg", 160.0, r"$\omega$ from $70^\circ$ to $160^\circ$"),
    ("M0_rad", 2.0, r"$M_0$ from 0 to 2 rad"),
]


def orbit_with(**changes):
    p = {**base, **changes}
    return System.from_classical(
        Body(1.0), Body([3.0e-6]), SkyFrame(10.0),
        a_AU=[p["a_AU"]], e=[p["e"]], i_rad=[np.deg2rad(p["i_deg"])],
        W_rad=[np.deg2rad(p["W_deg"])], w_rad=[np.deg2rad(p["w_deg"])], M0_rad=[p["M0_rad"]],
    )


def epoch_position(orbit):
    east, north = orbit.solve(jnp.array([0.0])).offset_arcsec(1)
    return float(east[0]), float(north[0])


def gray_track(ax, orbit):
    t = jnp.linspace(0.0, float(orbit.orbits.period_d[0]), 200)
    east, north = orbit.solve(t).offset_arcsec(1)
    ax.plot(east, north, color="0.6", lw=1.2)
    ax.plot(*epoch_position(orbit), "o", color="0.45", ms=5)


fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.8), layout="constrained", sharex=True, sharey=True)
reference = orbit_with()
for ax, (name, value, title) in zip(axes.ravel(), variants):
    changed = orbit_with(**{name: value})
    gray_track(ax, reference)
    t = jnp.linspace(0.0, float(changed.orbits.period_d[0]), 200)
    result = viz.plot_sky_track(changed, time_d=t, ax=ax, source_ids=["Earth analog"])
    ax.plot(*epoch_position(changed), "o", color=result.parts["path/0"].get_color(), ms=6, mec="black")
    ax.set_xlim(0.2, -0.2)
    ax.set_ylim(-0.2, 0.2)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
for ax in axes[-1]:
    ax.set_xlabel("East offset [arcsec]")
for ax in axes[:, 0]:
    ax.set_ylabel("North offset [arcsec]")
```

The {doc}`../explanation/conventions` page draws each angle and defines the sign of each. In
this tutorial we use the first three, $a$, $e$ and $i$. We set $\Omega$ and $\omega$ to
zero, which only turns the orbit, and $M_0$ to zero, which starts the planet at
periapsis. With $e = 0.0167$, periapsis is too slight to see.

## Where is the planet over a year?

`System.solve` takes an array of times, in days from the frame's epoch, and returns an
`orbix.system.Ephemeris`: the position and velocity of every body at every time. One period
is a natural span, and a hundred times across it give a track smooth enough to draw.

```{code-cell} ipython3
time_d = jnp.linspace(0.0, period_d, 100)
ephemeris = system.solve(time_d)
print(ephemeris)
```

The arrays read `(bodies, times, 3)`. Body 0 is the star and body 1 the planet, and the
last axis is the (east, north, away) triple in AU, where away is the direction away from the observer, that {doc}`../explanation/conventions`
defines. These are barycentric positions, measured from the center of mass of the system.

The track on the sky is one thing and the pace along it is another. Here is the eccentric orbit
from the figure above, with a dot at each of twelve equal steps in time.

```{code-cell} ipython3
steps_d = jnp.linspace(0.0, showcase_period, 13)[:-1]
track = showcase.solve(jnp.linspace(0.0, showcase_period, 400)).offset_arcsec(1)
marks = showcase.solve(steps_d).offset_arcsec(1)
fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
ax.plot(*track, color=hwostyle.palette.cyan, lw=1.4)
ax.plot(*marks, "o", color=hwostyle.palette.cyan, mec="black", ms=6)
ax.plot(0.0, 0.0, "*", color="goldenrod", ms=12, mec="black", mew=0.5)
ax.set_xlim(*ax.get_xlim()[::-1])
ax.set_aspect("equal")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]");
```

The dots are crowded where the planet is far from the star and spread out near periapsis, where it
moves fastest. On the Earth's nearly round orbit the same dots would be almost evenly spaced.

### The star moves too

Both bodies orbit their common center of mass, so the star is not at rest. We can measure how
far it wanders from the center of mass, beside how far the planet does.

```{code-cell} ipython3
dist_pc = 10.0  # the distance to the system, in parsecs
star_swing_AU = float(jnp.linalg.norm(ephemeris.position_AU[0], axis=-1).max())
planet_swing_AU = float(jnp.linalg.norm(ephemeris.position_AU[1], axis=-1).max())
print(f"planet: {planet_swing_AU:.3f} AU from the center of mass")
print(f"star:   {star_swing_AU:.1e} AU, which is {star_swing_AU / dist_pc * 1e6:.2f} microarcsec at 10 pc")
```

The star's wobble is the planet's scaled by the mass ratio, a few millionths of an AU and
below a microarcsecond at 10 pc. That is why the observables below take the star as their
reference by default: they report the planet relative to the star, which is what a telescope
measures. The wobble would matter for a heavy planet, and for astrometry of the star itself.

## The orbit in space

Here is the orbit in three dimensions. The solid half is the half nearer to the camera of
this picture and the dashed half is behind it. The camera is a choice made for the picture, and
the telescope's observer sits on the negative-away side, as the {doc}`../explanation/conventions`
page draws it. The triangles mark the nodes.

```{code-cell} ipython3
fig = plt.figure(figsize=(4.4, 3.6), layout="constrained")
ax_3d = fig.add_subplot(projection="3d")
ax_3d.view_init(elev=15.0, azim=-60.0)
viz.plot_orbit(system, time_d=time_d, ax=ax_3d, marks={"nodes"})
ax_3d.set_box_aspect((1, 1, 1), zoom=1.1)
for axis in (ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis):
    axis.set_major_locator(MaxNLocator(3))
```

The orbit is a circle, tilted 60 degrees to the plane of the sky, which is the plane
containing the east and north axes. Because we set `W_rad` to zero, the nodes lie along the
north-south direction, and the dashed line joining them is the line of nodes.

## Drop the line of sight

A telescope cannot see the away coordinate. It sees only east and north. Dropping the third
axis turns the circle into a curve on the sky. `plot_sky_track` converts AU to arcsec with the
distance held in the system's `SkyFrame`.

```{code-cell} ipython3
fig, ax_sky = plt.subplots(figsize=(4.8, 4.8), layout="constrained")
viz.plot_sky_track(system, time_d=time_d, ax=ax_sky, source_ids=["Earth analog"])
```

The circle projects to an ellipse. It keeps its full size along the line of nodes, which is
why the ellipse is long in the north-south direction, and it is squeezed across the line of
nodes by $\cos i$, because the tilt shortens that direction by the projection. We can check the claim
against the track: the ratio of the shortest star-planet separation on the sky to the longest
should be $\cos 60^\circ$.

```{code-cell} ipython3
separation_arcsec = ephemeris.separation_arcsec(1)
print(f"shortest / longest separation: {float(separation_arcsec.min() / separation_arcsec.max()):.3f}")
print(f"cos(60 deg):                   {float(jnp.cos(jnp.deg2rad(60.0))):.3f}")
```

The two agree to the accuracy of the small eccentricity. The star sits at the origin. East
points left and north up, as on a sky chart, a convention explained on the
{doc}`../explanation/conventions` page.

## What the telescope measures

The `Ephemeris` turns those positions into the observables, each for one target body.

- `offset_arcsec(1)` is the east and north offset of the planet from the star in
  arcseconds. These are the two axes of the figure above.
- `separation_arcsec(1)` is the angular distance from the star, the length of that offset.
- `phase_angle_rad(1)` is the angle at the planet between the star and the observer, the
  phase angle $\beta$ defined in {doc}`../explanation/conventions`.

Here are the two offsets through the year. Together they are the sky track, with time
running along the horizontal axis and no longer along the curve.

```{code-cell} ipython3
east_arcsec, north_arcsec = ephemeris.offset_arcsec(1)
fig, ax_off = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
ax_off.plot(time_d, east_arcsec, color=hwostyle.palette.purple)
ax_off.plot(time_d, north_arcsec, color=hwostyle.palette.green)
ax_off.text(period_d * 0.5, -0.12, "north", color=hwostyle.palette.green, ha="center")
ax_off.text(period_d * 0.25, 0.058, "east", color=hwostyle.palette.purple, ha="center")
ax_off.set_ylim(-0.14, 0.12)
ax_off.set_xlabel("Time [d]")
ax_off.set_ylabel("Offset from the star [arcsec]");
```

### Separation

Before computing the separation, let's estimate it. One AU seen from 10 parsecs is one
tenth of an arcsecond, because the angle in arcseconds is the distance in AU over the distance
in parsecs. The tilt shortens the distance across the line of nodes by $\cos 60^\circ$.

```{code-cell} ipython3
print(f"largest separation, estimate: {1.0 / 10.0:.3f} arcsec")
print(f"smallest separation, estimate: {1.0 / 10.0 * np.cos(np.deg2rad(60.0)):.3f} arcsec")
print(f"simulated range: {float(separation_arcsec.min()):.3f} to {float(separation_arcsec.max()):.3f} arcsec")
```

The simulated range matches the estimate, to the small eccentricity. Here is the separation
through the year, with the two estimates as dashed lines.

```{code-cell} ipython3
fig, ax_sep = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
ax_sep.plot(time_d, separation_arcsec, color=hwostyle.palette.cyan)
for estimate in (1.0 / 10.0, 1.0 / 10.0 * np.cos(np.deg2rad(60.0))):
    ax_sep.axhline(estimate, color="gray", lw=0.8, ls="--")
ax_sep.set_ylabel("Separation [arcsec]")
ax_sep.set_xlabel("Time [d]");
```

The separation swings twice per orbit. It is largest where the planet crosses the sky plane
and smallest a quarter orbit later, when the planet is highest above or below it and the tilt
foreshortens its distance from the star.

### The phase angle is a triangle

The phase angle $\beta$ is an angle in the triangle formed by the star, the planet and the
observer, taken at the planet. That triangle lies in the plane that holds the line of sight and
the star-planet line, so let's draw each point of the orbit in its own such plane: the
horizontal axis is the planet's separation from the star on the sky, in AU, and the vertical axis
is the away coordinate. The observer is far below the figure. Seen this way the whole orbit is a
half circle, to the accuracy of the small eccentricity, and we draw the triangle at three points of it.

```{code-cell} ipython3
quarter = period_d * jnp.array([0.0, 0.25, 0.75])
quarter_eph = system.solve(quarter)
relative = np.asarray(quarter_eph.position_AU[1] - quarter_eph.position_AU[0])
beta_deg = np.rad2deg(np.asarray(quarter_eph.phase_angle_rad(1)))
sky_AU = np.hypot(relative[:, 0], relative[:, 1])
half_circle = np.linspace(-np.pi / 2, np.pi / 2, 100)

fig, ax = plt.subplots(figsize=(6.2, 5.0), layout="constrained")
ax.plot(np.cos(half_circle), np.sin(half_circle), color=hwostyle.palette.cyan)
ax.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
for x, z, beta in zip(sky_AU, relative[:, 2], beta_deg):
    ax.plot([x, 0.0], [z, 0.0], color="black", lw=0.9)
    ax.annotate("", xy=(x, z - 0.4), xytext=(x, z),
                arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": hwostyle.palette.pink})
    ax.plot(x, z, "o", color=hwostyle.palette.cyan, mec="black", ms=7)
    to_star = np.rad2deg(np.arctan2(-z, -x)) % 360
    ax.add_patch(Arc((x, z), 0.5, 0.5, theta1=to_star, theta2=270, color="black", lw=1.2))
    middle = np.deg2rad((to_star + 270) / 2)
    ax.text(x + 0.5 * np.cos(middle), z + 0.5 * np.sin(middle), rf"$\beta = {beta:.0f}^\circ$",
            ha="center", va="center")
ax.set_aspect("equal")
ax.set_xlim(-0.55, 1.45)
ax.set_ylim(-1.4, 1.2)
ax.set_xlabel("Separation from the star on the sky [AU]")
ax.set_ylabel("Away [AU]")
ax.text(0.5, 0.02, "toward the observer", transform=ax.transAxes, ha="center", color=hwostyle.palette.pink);
```

At each point the line to the star and the arrow toward the observer enclose the phase
angle. Away is the vertical axis here, so the planet is behind the star where its height is
positive. The numbers behind the three angles are the away coordinate $z$ of the planet and
its distance $r$ from the star.

```{code-cell} ipython3
r = np.linalg.norm(relative, axis=-1)
for point, name in enumerate(("node", "farthest from the observer", "nearest to the observer")):
    z = relative[point, 2]
    print(f"{name:28s} z = {z:+.3f} AU, r = {r[point]:.3f} AU, z/r = {z / r[point]:+.3f}, beta = {beta_deg[point]:5.1f} deg")
```

The phase angle satisfies $\cos\beta = z/r$, which is the geometry of the triangle: the side
along the line of sight has length $z$ and the hypotenuse from the star to the planet has
length $r$.

### The phase angle through the year

On a circular orbit of inclination $i$, the ratio $z/r$ reaches at most $\sin i$, so
$\beta$ stays between $90^\circ - i$ and $90^\circ + i$. Here is the angle through the year with
the bounds drawn.

```{code-cell} ipython3
phase_deg = jnp.rad2deg(ephemeris.phase_angle_rad(1))
fig, ax_phase = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
ax_phase.plot(time_d, phase_deg, color=hwostyle.palette.pink)
for bound in (90 - 60, 90 + 60):
    ax_phase.axhline(bound, color="gray", lw=0.8, ls="--")
ax_phase.set_ylabel("Phase angle [deg]")
ax_phase.set_xlabel("Time [d]");
```

```{code-cell} ipython3
print(f"phase angle range: {float(phase_deg.min()):.1f} to {float(phase_deg.max()):.1f} deg")
print(f"bound for i = 60 deg: {90 - 60} to {90 + 60} deg")
```

The phase angle swings once per orbit and touches both bounds. An orbit that is not edge-on
therefore never shows the planet at full phase, $\beta = 0^\circ$, or at new phase,
$\beta = 180^\circ$, which matters when we predict how bright the planet looks. Only an
edge-on orbit, $i = 90^\circ$, reaches both.

## Change the tilt

The tilt sets the bounds on the phase
angle. We hold the other elements fixed and compare the tracks at three inclinations.

```{code-cell} ipython3
def at_inclination(i_deg):
    return System.from_classical(
        Body(1.0), Body([3.0e-6]), SkyFrame(10.0),
        a_AU=[1.0], e=[0.0167], i_rad=[np.deg2rad(i_deg)],
        W_rad=[0.0], w_rad=[0.0], M0_rad=[0.0],
    )


fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), layout="constrained", sharey=True)
for ax, i_deg in zip(axes, (0.0, 60.0, 90.0)):
    tilted = at_inclination(i_deg)
    viz.plot_sky_track(tilted, time_d=time_d, ax=ax, source_ids=["Earth analog"])
    ax.set_xlim(0.12, -0.12)
    ax.set_ylim(-0.12, 0.12)
    ax.set_title(f"$i = {i_deg:.0f}^\\circ$")
    if i_deg > 0.0:
        ax.set_ylabel("")
for i_deg in (0.0, 60.0, 90.0):
    beta = jnp.rad2deg(at_inclination(i_deg).solve(time_d).phase_angle_rad(1))
    print(f"i = {i_deg:4.0f} deg: phase angle from {float(beta.min()):5.1f} to {float(beta.max()):5.1f} deg, "
          f"bound {90 - i_deg:.0f} to {90 + i_deg:.0f} deg")
```

Here is the phase angle through the year at each tilt, the numbers just printed.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
for i_deg, style in ((0.0, ":"), (60.0, "-"), (90.0, "--")):
    beta = jnp.rad2deg(at_inclination(i_deg).solve(time_d).phase_angle_rad(1))
    ax.plot(time_d, beta, style, color=hwostyle.palette.pink)
label_at = {0.0: (period_d * 0.12, 94.0), 60.0: (period_d * 0.75, 126.0), 90.0: (period_d * 0.31, 4.0)}
for i_deg, (x_label, y_label) in label_at.items():
    ax.text(x_label, y_label, rf"$i = {i_deg:.0f}^\circ$", ha="left" if i_deg == 90.0 else "center")
ax.set_ylim(-10.0, 200.0)
ax.set_xlabel("Time [d]")
ax.set_ylabel("Phase angle [deg]");
```

At 0 degrees the orbit is seen face-on, a nearly circular ellipse, and the phase angle stays at 90 degrees
throughout. At 90 degrees it is seen edge-on, a line, and the phase angle sweeps its whole range from
full phase to new phase. The 60 degree orbit of this tutorial sits between them.

## What you can now do

You can describe a star with a planet as a `System`, solve it into an `Ephemeris`, and read
the planet's position, separation and phase angle from it. You can check the numbers with an
estimate, and you know how the tilt of the orbit sets the shape of the track and the range of
phases. The next page you need is {doc}`../explanation/conventions`, which defines the frame, the
angles and the signs used above.

## Where to go next

- {doc}`../explanation/conventions` defines the frame, the angles and the signs used above.
- {doc}`../how-to/plot_orbits` draws orbits in three dimensions, as posterior fans and as
  movies.
- [Make an orbit a parameter of a fit](https://photomancy.readthedocs.io/en/latest/how-to/fit_ready_orbits.html) turns the same orbit into free
  parameters.
- {doc}`../how-to/observatory` asks when a target can be observed from L2.
- {doc}`../explanation/with_skyscapes` adds the star's light and the planet's brightness.
