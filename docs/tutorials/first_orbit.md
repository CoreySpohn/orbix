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

This tutorial takes one planet from nothing to a figure on the sky. We will describe a
star with an Earth-like planet, ask where the planet is over one year, and read off what a
telescope would measure: where it appears relative to the star, how far away it looks, and
how much of its lit face we see.

The plotting calls need the `viz` extra, `pip install 'orbix[viz]'`.

```{code-cell} ipython3
import hwostyle
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from orbix import viz
from orbix.system import Body, SkyFrame, System

hwostyle.use("dark")

# Docs-builder setting, not a line to copy: a fallback face for builders without the
# style's fonts, and a sharper figure.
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
  the list holds one planet.
- `SkyFrame(10.0)` is the distance in parsecs.
- The orbital elements are one value per planet. `a_AU` is the semi-major axis and `e` the
  eccentricity. `i_rad` is the inclination, the tilt of the orbit against the sky plane.
  The remaining three, `W_rad`, `w_rad` and `M0_rad`, orient the ellipse and place the
  planet on it at `epoch_d`.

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
{doc}`../explanation/orbit_representation` page says why.

## Where is the planet over a year?

`System.solve` takes an array of times, in days from the frame's epoch, and returns an
`orbix.system.Ephemeris`: the position and velocity of every body at every time. We ask
for 100 times across one year.

```{code-cell} ipython3
time_d = jnp.linspace(0.0, 365.25, 100)
ephemeris = system.solve(time_d)
print(ephemeris)
```

The arrays read `(bodies, times, 3)`. Body 0 is the star and body 1 the planet, and the
last axis is the (east, north, away) triple in AU that {doc}`../explanation/conventions`
defines. Here is what those positions look like to the telescope.

```{code-cell} ipython3
result = viz.plot_sky_track(
    system, time_d=time_d, dist_pc=10.0, source_ids=["Earth analog"]
)
```

The planet circles the star in a year. The orbit is tilted 60 degrees to the sky plane,
so the circle projects to an ellipse: full size along the line of nodes, where the orbit
crosses the sky plane, and squeezed by $\cos i$ across it. The star sits at the origin.
East points left and north up, as on a sky chart.

## What the telescope measures

The `Ephemeris` turns those positions into the observables, each for one target body.

- `offset_arcsec(1)` is the east and north offset of the planet from the star in
  arcseconds. These are the two axes of the figure above.
- `separation_arcsec(1)` is the angular distance from the star, the length of that offset.
- `phase_angle_rad(1)` is the angle at the planet between the star and the observer. At
  zero we see the planet fully lit, and at 180 degrees we see only its dark side.

```{code-cell} ipython3
east_arcsec, north_arcsec = ephemeris.offset_arcsec(1)
separation_arcsec = ephemeris.separation_arcsec(1)
phase_deg = jnp.rad2deg(ephemeris.phase_angle_rad(1))

fig, (ax_sep, ax_phase) = plt.subplots(
    2, 1, sharex=True, figsize=(6.0, 4.4), layout="constrained"
)
ax_sep.plot(time_d, separation_arcsec)
ax_sep.set_ylabel("separation [arcsec]")
ax_phase.plot(time_d, phase_deg, color=hwostyle.palette.pink)
ax_phase.set_ylabel("phase angle [deg]")
ax_phase.set_xlabel("time from epoch [d]")
```

The separation swings twice per orbit. It is largest where the planet crosses the sky
plane and smallest a quarter orbit later, when the planet is highest above or below it
and the tilt foreshortens its distance from the star. The phase angle swings once, and
only between two limits. The phase angle $\beta$ obeys $\cos\beta = z/r$, with $z$ the
away coordinate and $r$ the distance from the star. On a circular orbit of inclination
$i$, $z/r$ reaches at most $\sin i$, so $\beta$ stays between $90^\circ - i$ and
$90^\circ + i$. Let's check the simulated range against that bound.

```{code-cell} ipython3
print(f"phase angle range: {float(phase_deg.min()):.1f} to {float(phase_deg.max()):.1f} deg")
print(f"bound for i = 60 deg: {90 - 60} to {90 + 60} deg")
```

A tilted orbit therefore never shows the planet at full phase or at new phase, which
matters when we predict how bright the planet looks.

## Where to go next

- {doc}`../explanation/conventions` defines the frame, the angles and the signs used above.
- {doc}`../how-to/plot_orbits` draws orbits in three dimensions, as posterior fans and as
  movies.
- {doc}`../how-to/fit_ready_orbits` turns the same orbit into free parameters of a fit.
- {doc}`../how-to/observatory` asks when a target can be observed from L2.
- {doc}`../explanation/with_skyscapes` adds the star's light and the planet's brightness.
