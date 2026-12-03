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

# orbix

> Orbits, differentiably.

orbix is a JAX library for where things are on the sky. It turns orbital elements into
positions with Kepler solvers that JAX can differentiate, projects the orbits onto the
sky plane, and holds the geometry of the observatory that looks at them: an L2 halo orbit
and its keepout zones. It also makes an orbit a parameter of a fit, with coordinate
charts, priors and blocks. Everything is an Equinox module or a pure function, so
propagation composes with `jit`, `vmap` and `grad`.

A star at 10 pc with an Earth-like planet at 1 AU, and where the planet appears over a
year:

```{code-cell} ipython3
import jax.numpy as jnp
import numpy as np

from orbix.system import Body, SkyFrame, System

system = System.from_classical(
    Body(1.0), Body([3.0e-6]), SkyFrame(10.0),
    a_AU=[1.0], e=[0.0167], i_rad=[np.deg2rad(60.0)],
    W_rad=[0.0], w_rad=[0.0], M0_rad=[0.0],
)
ephemeris = system.solve(jnp.linspace(0.0, 365.25, 5))  # days from the epoch
east_arcsec, north_arcsec = ephemeris.offset_arcsec(1)  # body 0 is the star
print("east [arcsec]: ", np.asarray(east_arcsec).round(3))
print("north [arcsec]:", np.asarray(north_arcsec).round(3))
print("separation [arcsec]:", np.asarray(ephemeris.separation_arcsec(1)).round(3))
```

The five times are a quarter year apart. The planet starts north of the star, swings east a
quarter orbit later, is south of it at half an orbit, then west, and is back north after a
year. One AU seen from 10 pc is 0.1 arcsec, which the separation reaches where the orbit is
not foreshortened. The east offset is smaller than the north one because the orbit is tilted
by 60 degrees with its line of nodes pointing north.

Install it with `pip install orbix`, or `pip install 'orbix[viz]'` for the plotting
functions in `orbix.viz`, which are built on [eyepiece](https://eyepiece.readthedocs.io).

## Where to go next

- New to orbix: {doc}`tutorials/first_orbit` takes this system from its elements to a figure
  on the sky.
- To do one thing: the how-to guides {doc}`build a system <how-to/build_a_system>`,
  {doc}`plot orbits <how-to/plot_orbits>`,
  {doc}`prepare sky tracks <how-to/prepared_sky_tracks>`,
  {doc}`fit-ready orbits <how-to/fit_ready_orbits>`,
  {doc}`observatory geometry <how-to/observatory>` and
  {doc}`choose a Kepler solver <how-to/choose_kepler_solver>`.
- To understand it: {doc}`explanation/conventions` (the frame every position is in),
  {doc}`explanation/orbit_representation`, {doc}`explanation/charts` and
  {doc}`explanation/kepler_solvers`.
- To put light on the orbits: {doc}`explanation/with_skyscapes`.
- For every function and class: the {doc}`API reference <autoapi/index>`, and
  {doc}`reference/viz_gallery` for the plotting functions.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tutorials

tutorials/first_orbit
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: How-to guides

how-to/build_a_system
how-to/plot_orbits
how-to/prepared_sky_tracks
how-to/fit_ready_orbits
how-to/observatory
how-to/choose_kepler_solver
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Explanation

explanation/conventions
explanation/orbit_representation
explanation/charts
explanation/kepler_solvers
explanation/with_skyscapes
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

reference/viz_gallery
migration
```
