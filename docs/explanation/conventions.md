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

Every position orbix returns, and every angle it accepts, follows one convention. Other
libraries in the stack, such as skyscapes, use it without restating it. This page
defines it by looking at one orbit and reading each convention off it.

```{code-cell} ipython3
import hwostyle
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from orbix import viz
from orbix.system import Body, SkyFrame, System

hwostyle.use("light")

```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## One orbit to read the conventions from

We use the Earth-like planet at 1 AU around a Sun-like star at 10 pc that appears
throughout the documentation, tilted 60 degrees to the sky plane. Its ascending node is
set to 40 degrees, so that no angle in the figures is zero or a right angle by accident.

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
time_d = jnp.linspace(0.0, 365.25, 100)
ephemeris = system.solve(time_d)
east_arcsec, north_arcsec = ephemeris.offset_arcsec(1)

fig = plt.figure(figsize=(10.0, 4.6), layout="constrained")
ax3d = fig.add_subplot(1, 2, 1, projection="3d")
ax3d.view_init(elev=15.0, azim=-60.0)
viz.plot_orbit(system, time_d=time_d, ax=ax3d, marks={"nodes"})
ax_sky = fig.add_subplot(1, 2, 2)
viz.plot_sky_track(
    system, time_d=time_d, dist_pc=10.0, ax=ax_sky, source_ids=["Earth analog"]
)
# The ascending node is the first sample, a line from the star through it shows its
# position angle, and the arrow shows which way the planet moves.
node = (float(east_arcsec[0]), float(north_arcsec[0]))
ax_sky.plot([0.0, 1.4 * node[0]], [0.0, 1.4 * node[1]], "--", lw=0.8, color="gray")
ax_sky.plot(*node, "^", color="black", ms=6)
ax_sky.annotate(
    f"ascending node, PA = {node_deg:.0f} deg",
    xy=node,
    xytext=(0.62, 0.9),
    textcoords="axes fraction",
    ha="center",
    arrowprops={"arrowstyle": "-", "lw": 0.6},
)
k = 14
ax_sky.annotate(
    "",
    xy=(float(east_arcsec[k + 3]), float(north_arcsec[k + 3])),
    xytext=(float(east_arcsec[k]), float(north_arcsec[k])),
    arrowprops={"arrowstyle": "-|>", "lw": 1.4},
)
ax_sky.set_xlabel("east offset [arcsec]")
ax_sky.set_ylabel("north offset [arcsec]");
```

Both panels show the same orbit. The left panel is the orbit in AU in three dimensions,
seen at an oblique angle so that all three axes show. The half of the orbit nearer to the
observer is solid and the far half dashed. Matplotlib's three-dimensional axes put east to
the right from this camera, while the right panel is the observer's view: the projection
onto the sky in arcseconds, with east to the left and north up, as on a sky chart. The
plotting guide, {doc}`../how-to/plot_orbits`, shows a camera that makes the two agree.

## The (east, north, away) frame

Every vector is a triple in the order **(east, north, away)**, and the three axes form a
right-handed set.

- Index 0 is east, index 1 is north, both in the plane of the sky.
- Index 2 points away from the observer, along the line of sight.
- Positions are in AU and velocities in AU per day, in the same order.

Because the frame is right-handed with away as its third axis, an observer looking at the
sky with north up sees east on the left. That is the orientation of the sky panel.

The velocity along the line of sight is the radial velocity. A positive away component of
the velocity means the planet is receding from us. The `Ephemeris` arrays are
barycentric, so the planet relative to the star is the difference of two bodies. We read
the star-relative position and velocity of the planet at the first time.

```{code-cell} ipython3
position = ephemeris.position_AU[1, 0] - ephemeris.position_AU[0, 0]
velocity = ephemeris.velocity_AU_per_d[1, 0] - ephemeris.velocity_AU_per_d[0, 0]
print("position [AU] (east, north, away):", np.asarray(position))
print("velocity [AU/d] (east, north, away):", np.asarray(velocity))
```

## Why this convention

East comes first because astrometry reports a position as
$(\Delta\alpha\cos\delta, \Delta\delta)$, east and then north, so the first two
components of a vector are the two numbers a measurement gives. Away is positive because
then the component of the velocity along the third axis is the radial velocity in its usual
sign, positive when the body recedes. The three axes in that order are right-handed.

Orbit descriptions in the literature do not all agree on which node is called ascending,
which is a difference of 180 degrees in $\Omega$, or on the sign of the line-of-sight
coordinate. A published set of elements is therefore only meaningful together with its
convention. orbix states one convention and checks it on an example: the next section reads
the node and the sign of the radial velocity off a computed orbit. The frame follows
Perryman (2018), *The Exoplanet Handbook*, Fig. 2.2.

## From the frame to the sky

The two sky axes become angles at the system's distance. The east offset is
$\Delta\alpha\cos\delta$ and the north offset is $\Delta\delta$, both in arcseconds, and
`Ephemeris.offset_arcsec` returns them in that order. The first component already
includes $\cos\delta$, so it is a distance on the sky and not the difference of right
ascensions. The axes of the sky panels in these docs are labeled east and north offset for
that reason, where the plotting functions label them with right ascension and declination.

The position angle is the direction of the offset on the sky, measured from north
through east. `Ephemeris.position_angle_deg` and `Ephemeris.separation_arcsec`
give the polar form of the same offset.

## The ascending node

The planet crosses the sky plane twice per orbit. At one crossing its away coordinate
goes from negative to positive, so it moves from the near side to the far side while
receding. That is the **ascending node**, and the figure marks it with an upward
triangle on the left and on the sky panel. The other crossing is the descending node,
and the dashed line through the star joins them: the line of nodes.

The longitude of the ascending node $\Omega$ (`W_rad`) is the position angle of the
ascending node, measured north through east. We built the orbit with a 40 degree node
and started the planet there, so at the first time the position angle must read 40
degrees and the away coordinate must be crossing zero upward.

```{code-cell} ipython3
position_angle_deg = float(ephemeris.position_angle_deg(1)[0])
away_AU = float(position[2])
radial_velocity = float(ephemeris.radial_velocity_m_per_s(1, reference=0)[0])
print(f"position angle at the node: {position_angle_deg:.2f} deg")
print(f"away coordinate there: {away_AU:.1e} AU, radial velocity {radial_velocity / 1e3:+.1f} km/s")
```

For an inclination below 90 degrees, the position angle then increases with time: the
planet moves counterclockwise on the sky panel from north through east, as the arrow
shows. The argument of periapsis $\omega$ (`w_rad`) is measured from the ascending node,
in the direction of motion. The mean anomaly $M_0$ (`M0_rad`) places the planet on the
ellipse at `epoch_d`.

The classical Thiele-Innes constants keep their standard letters: $A$ and $F$ are the
north components and $B$ and $G$ the east components, and the letters do not set the order
of the vector. The constants of `orbix.system.ThieleInnesChart` sit on the axes of the
epoch mean longitude and not on periapsis axes, and `FrameOrbit.plane_basis` gives the
rotation to the classical ones. The scalar notation follows Green (1985), *Spherical
Astronomy*, ch. 17.

## Phase angle and separation

The phase angle $\beta$ is the angle at the planet between the star and the observer, with
$\cos\beta = z/r$ for the away coordinate $z$ and the distance $r$ from the star. Zero is
full phase: the planet lies behind its star as seen from the observer, so we see its lit
face. The angle is $\pi$ when the planet lies between us and its star. The tutorial plots
$\beta$ for this orbit in {doc}`../tutorials/first_orbit`.

The separation is the projected distance from the star, in arcseconds.

## Times and observatory frames

Orbit times are float days from the epoch of the orbit or the `SkyFrame`. The
observatory functions take the sky position in degrees and name their frames in their
functions: `position_ecliptic_AU` is heliocentric ecliptic and `position_AU` is
barycentric on the ICRS axes. {doc}`../how-to/observatory` uses both.

## What this means for other libraries

A library that consumes orbix orbits, as skyscapes does when it composes them into a
scene, reads positions in this frame and phase angles with this sign. The
{doc}`with_skyscapes` page shows the hand-off.
