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

# Build a system of several planets

A `orbix.system.System` is a chain of orbits around one star: the star's mass, one mass and
one orbit per planet, and the sky frame. This page builds one from orbital elements, from
a Cartesian snapshot, and with a calendar of observation dates.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import Mjup2kg, Msun2kg
from hwoutils.epoch import Epoch

from orbix import viz
from orbix.system import Body, SkyFrame, System, enclosed_mu

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## From orbital elements

Add a Jupiter analog at 5.2 AU to the Earth analog of the {doc}`../tutorials/first_orbit`.
The planets are ordered from the innermost to the outermost, one entry in each array per
planet. Masses are in solar masses.

```{code-cell} ipython3
jupiter_mass = Mjup2kg / Msun2kg  # in solar masses
system = System.from_classical(
    Body(1.0),
    Body([3.0e-6, jupiter_mass]),
    SkyFrame(10.0),
    a_AU=[1.0, 5.2],
    e=[0.0167, 0.048],
    i_rad=np.deg2rad([60.0, 61.0]),
    W_rad=[0.0, 0.1],
    w_rad=[0.0, 0.3],
    M0_rad=[0.0, 1.0],
    epoch_d=0.0,
)
ephemeris = system.solve(jnp.linspace(0.0, 4000.0, 5))
print(ephemeris)
```

Here are the two planets on the sky over one orbit of Jupiter, about 4330 days.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 5.2), layout="constrained")
tracks = viz.plot_sky_track(
    system, time_d=jnp.linspace(0.0, 4330.0, 1500), ax=ax,
    source_ids=["Earth analog", "Jupiter analog"],
)
fig.legend([tracks.parts["path/0"], tracks.parts["path/1"]], ["Earth analog", "Jupiter analog"],
           frameon=False, loc="outside upper center", ncol=2);
```

The ephemeris has the star as body 0 and then the planets in the order given, so Jupiter
is body 2. Its position arrays are barycentric. Its position observables, such as
`offset_arcsec(2)`, take the star as the reference unless you name another body.
`radial_velocity_m_per_s` takes the barycenter as the reference unless you name a body.

## What an orbit is relative to

The orbit of planet $j$ is the Jacobi orbit: planet $j$ relative to the center of mass of
the star and every inner planet. Its gravitational parameter is
$G(M_\star + m_1 + \dots + m_j)$: the mass of those bodies and of planet $j$ itself.
The order of the planets therefore matters, and the chain must run inner to outer. The
observables of the `Ephemeris` still report a planet relative to the star (the radial
velocity relative to the barycenter), or to any body you name as `reference`, so the Jacobi
bookkeeping stays inside the system.

## From a Cartesian snapshot

Often the starting point is a state vector rather than elements. `System.from_cartesian`
takes the positions and velocities of the star and each planet in any common origin and
converts them to Jacobi orbits. A star-relative orbit installed as an outer Jacobi orbit
would otherwise be shifted by the inner planets' share of the barycenter. An omitted body
is absent from the dynamics. Solved at the snapshot epoch, the system returns the input
star-relative positions, to double precision.

```{code-cell} ipython3
planet_masses = jnp.array([3.0e-6, jupiter_mass])
radius_AU = jnp.array([1.0, 5.2])
origin_AU = jnp.array([2.0, -3.0, 0.7])
origin_velocity = jnp.array([0.01, -0.02, 0.03])
input_position = origin_AU + jnp.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 5.2, 0.0]]
)
# Circular speeds from each planet's Jacobi mu: the star, the inner planets and the planet.
mu_enclosed = enclosed_mu(jnp.array(1.0), planet_masses)
speeds = jnp.sqrt(mu_enclosed / radius_AU)
input_velocity = jnp.zeros((3, 3)).at[1:, 0].set(speeds) + origin_velocity
snapshot_epoch_d = 23.0
cartesian_system = System.from_cartesian(
    Body(1.0),
    Body(planet_masses),
    SkyFrame(10.0),
    position_AU=input_position,
    velocity_AU_per_d=input_velocity,
    epoch_d=snapshot_epoch_d,
)
snapshot = cartesian_system.solve(snapshot_epoch_d)
input_relative = input_position[1:] - input_position[0]
reproduced = snapshot.position_AU[1:] - snapshot.position_AU[0]
print("Input (east, north, away) AU | Reproduced (east, north, away) AU, one row per planet")
print(np.round(np.asarray(jnp.concatenate([input_relative, reproduced], axis=-1)), 5))
```

Here are the two circular orbits the snapshot starts, drawn in the sky plane in AU, with the
input positions as circles and the reproduced ones as crosses.

```{code-cell} ipython3
orbit_t = snapshot_epoch_d + jnp.linspace(0.0, 4400.0, 12000)
relative_path = cartesian_system.solve(orbit_t).position_AU
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
for body, color in ((1, hwostyle.palette.cyan), (2, hwostyle.palette.pink)):
    path = relative_path[body] - relative_path[0]
    ax.plot(path[:, 0], path[:, 1], color=color, lw=1.2)
    ax.plot(input_relative[body - 1, 0], input_relative[body - 1, 1], "o", mfc="none",
            mec="black", ms=10)
    ax.plot(reproduced[body - 1, 0], reproduced[body - 1, 1], "+", color="black", ms=10)
ax.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
ax.set_xlim(*ax.get_xlim()[::-1])
ax.set_aspect("equal")
ax.set_xlabel("East offset [AU]")
ax.set_ylabel("North offset [AU]");
```

## From calendar dates

Orbit times are float days from the epoch of the `SkyFrame`. A float32 number holds a
Julian date to no better than a fraction of a day, so the subtraction happens on the host
in double precision before the device sees the times. Give the frame an
`hwoutils.epoch.Epoch` and convert dates with `SkyFrame.time_d`.

`Epoch(jd)` takes a Julian date in days. `Epoch(jd1, jd2)` takes a Julian date in two parts,
whose sum is the date. A modified Julian date is `Epoch(2400000.5, mjd)`, and
`SkyFrame.time_d` takes `jd=` or `mjd=`. orbix applies no time-scale conversion: give the
epoch and every date in the same time scale.

```{code-cell} ipython3
frame = SkyFrame(10.0, epoch=Epoch(2462502.5))  # 2030-01-01
dates_jd = 2462502.5 + np.array([0.0, 91.31, 182.62])
dated = System.from_classical(
    Body(1.0), Body([3.0e-6]), frame,
    a_AU=[1.0], e=[0.0167], i_rad=[np.deg2rad(60.0)],
    W_rad=[0.0], w_rad=[0.0], M0_rad=[0.0],
)
days = frame.time_d(jd=dates_jd)
print("days from the epoch:", days)
east, north = dated.solve(days).offset_arcsec(1)
print("east [arcsec]:", np.asarray(east).round(4))
print("north [arcsec]:", np.asarray(north).round(4))
```

Here are the three dates on the planet's track, labeled by their days from the epoch.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
track = viz.plot_sky_track(
    dated, time_d=jnp.linspace(0.0, 365.25, 200), ax=ax, source_ids=["Earth analog"]
)
ax.plot(east, north, "o", color=track.parts["path/0"].get_color(), mec="black", ms=7)
for x, y, day in zip(np.asarray(east), np.asarray(north), days):
    ax.annotate(f"day {day:.0f}", (x, y), textcoords="offset points", xytext=(8, 6))
```

The frame can also hold the sky position of the system. `ra_deg` and `dec_deg` are its right
ascension and declination in degrees, ICRS (J2000), at the epoch. Give both or neither, each
with the shape of `dist_pc`. The frame refuses a declination outside -90 to 90 degrees.
`pm_east_mas_per_yr` and `pm_north_mas_per_yr` are the proper motion of the system barycentre
in mas per Julian year, the east one including the factor $\cos\delta$. Give both or neither,
each with the shape of `dist_pc`. A frame with only one of a pair, or with a shape other than
that of `dist_pc`, raises a ValueError.
`parallax_mas` is the parallax in mas, 1000 mas divided by `dist_pc`. `parallax_factor(time_d,
observer)` returns the east and north parallax factors in AU at `time_d` days from the epoch,
for an `orbix.observatory.AbstractObserver`. A source with a parallax of `plx` mas is displaced
by `plx` times each factor, in mas. It raises a TypeError for any other observer, and a
ValueError if the frame has no `ra_deg` and `dec_deg`.
