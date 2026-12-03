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
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import Mjup2kg, Msun2kg
from hwoutils.epoch import Epoch

from orbix.system import Body, SkyFrame, System, enclosed_mu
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

The ephemeris has the star as body 0 and then the planets in the order given, so Jupiter
is body 2. Its position arrays are barycentric, and its observable methods, such as
`offset_arcsec(2)`, take the star as the reference unless you name another body.

## What an orbit is relative to

The orbit of planet $j$ is the Jacobi orbit: planet $j$ relative to the center of mass of
the star and every inner planet, with the gravitational parameter of all of that mass.
The order of the planets therefore matters, and the chain must run inner to outer. The
observables of the `Ephemeris` still report a planet relative to the star, or to any body
you name as `reference`, so the Jacobi bookkeeping stays inside the system.

## From a Cartesian snapshot

Often the starting point is a state vector rather than elements. `System.from_cartesian`
takes the positions and velocities of the star and each planet in any common origin and
converts them to Jacobi orbits. A star-relative orbit installed as an outer Jacobi orbit
would otherwise be shifted by the inner planets' share of the barycenter. An omitted body
is absent from the dynamics. Solved at the snapshot epoch, the system returns the input
star-relative positions, here to float32 rounding.

```{code-cell} ipython3
planet_masses = jnp.array([3.0e-6, jupiter_mass])
radius_AU = jnp.array([1.0, 5.2])
origin_AU = jnp.array([2.0, -3.0, 0.7])
origin_velocity = jnp.array([0.01, -0.02, 0.03])
input_position = origin_AU + jnp.array(
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 5.2, 0.0]]
)
# Circular speeds around the mass each planet orbits: the star and the inner planets.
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


## From calendar dates

Orbit times are float days from the epoch of the `SkyFrame`. A float32 number holds a
Julian date to no better than a fraction of a day, so the subtraction happens on the host
in double precision before the device sees the times. Give the frame an
`hwoutils.epoch.Epoch` and convert dates with `SkyFrame.time_d`.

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
