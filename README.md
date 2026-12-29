# orbix

<p align="center">
  <a href="https://pypi.org/project/orbix/"><img src="https://img.shields.io/pypi/v/orbix.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://orbix.readthedocs.io"><img src="https://readthedocs.org/projects/orbix/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/orbix/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/orbix/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/orbix/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/orbix/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.20819376"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20819376-blue?style=flat-square" alt="DOI"/></a>
</p>

A JAX library of functions for exoplanet simulations: differentiable Keplerian
orbit propagation and Kepler-equation solvers, plus solar-system geometry
(observatory position, keepout) for the Habitable Worlds Observatory direct
imaging simulation suite. Scene composition (planet catalogs, EXOSIMS
integration, zodiacal photometry) lives in other libraries; see below.

## Install

```
pip install orbix
```

## Quickstart

```python
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import G, Msun2kg
from orbix.system import FrameOrbit, offset_arcsec, phase_angle_rad, distance_AU

orbit = FrameOrbit.from_classical(
    a_AU=1.0,
    e=0.0167,
    W_rad=0.0,
    i_rad=np.deg2rad(60.0),
    w_rad=0.0,
    M0_rad=0.0,
    epoch_d=0.0,
    mu_AU3_per_d2=G * Msun2kg,  # G is in AU^3 kg^-1 d^-2, so mu is in AU^3/d^2
)
time_d = jnp.linspace(0.0, 365.25, 5)
r_AU, v_AU_per_d = orbit.at(time_d)
beta_rad = phase_angle_rad(r_AU)
radius_AU = distance_AU(r_AU)
east_arcsec, north_arcsec = offset_arcsec(r_AU, 10.0)
print(r_AU.shape)  # (5, 3): five times, then (east, north, away)
```

`FrameOrbit` stores a non-singular orbit frame and propagates through
`at(time_d)`. Times are days on the same origin as `epoch_d`; positions and
velocities have shape `(*batch, T, 3)`. `System` constructs Jacobi orbits for
multiple bodies and returns a solve-once `Ephemeris` through `solve(time_d)`.
For a Julian-date schedule, set the reference date on `SkyFrame.epoch` and
pass `frame.time_d(jd=dates)` to propagation and animation. Supply host dates
so the subtraction keeps sub-day offsets before the device cast.
The package root exports only `__version__`; import orbit, system, chart and
observable names from `orbix.system`, solver names from `orbix.kepler`, and the closed-form two-body
equations (period, mean motion, Thiele-Innes constants, state vector to
elements, Lambert solver) from `orbix.equations`.

Raw orbit rows and `offset_arcsec` follow the frame defined on the documentation's
[frames and angle conventions](https://orbix.readthedocs.io/en/latest/explanation/conventions.html)
page, which also fixes the sign of the radial velocity and the phase angle.

The default solver is the table-free `Markley()` strategy. Pass `solver=Halley()` or
`solver=Grid()` to `at`, `solve`, or the non-singular `kepler` function from
`orbix.kepler`. Derivatives come from the implicit Kepler equation for every strategy,
including circular orbits. Enable `jax.config.update("jax_enable_x64", True)` for
double-precision accuracy.

## Orbits as fit parameters

`orbix.system` has the charts that map an orbit to real coordinates, with the exact volume
of the map. The density of an orbit is in skyscapes (`skyscapes.population.OrbitLaw`), and
the blocks that free orbits in a fit are in photomancy (`photomancy.orbit`). The
[fitting how-to](https://photomancy.readthedocs.io/en/latest/how-to/fit_ready_orbits.html) builds them step by step.
If you have measured places of a planet and want its orbit, or the dates to look again, start with
[From ten measured offsets to a list of dates](https://photomancy.readthedocs.io/en/latest/examples/offsets_to_dates.html).

## Observatory geometry

`orbix.observatory` places the telescope on its L2 halo orbit and answers whether a target
is outside the keepout zones at a given time (`Spacecraft.is_observable_at`) or for what
fraction of an interval (`Spacecraft.observability`). `ecliptic_pointing` returns the
ecliptic latitude and helioecliptic longitude that the local zodiacal light models need.

The [documentation](https://orbix.readthedocs.io) starts with a tutorial from an orbit to a sky figure and carries how-to guides and explanations of the conventions, charts and solvers.

## Scope

orbix provides Keplerian orbit geometry, Kepler-equation solvers, and the charts of an
orbit. Scene composition and the laws of orbits live in skyscapes, and inference lives in
photomancy.

## Citation

If you use orbix, please cite it as described in
[CITATION.cff](CITATION.cff).
