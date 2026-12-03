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
from hwoutils.constants import G, Msun2kg
from orbix.system import FrameOrbit, offset_arcsec, phase_angle_rad, distance_AU

orbit = FrameOrbit.from_classical(
    a_AU=1.0,
    e=0.0167,
    W_rad=0.0,
    i_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    epoch_d=0.0,
    mu_AU3_per_d2=G * Msun2kg,
)
time_d = jnp.linspace(0.0, 365.25, 5)
r_AU, v_AU_per_d = orbit.at(time_d)
beta_rad = phase_angle_rad(r_AU)
radius_AU = distance_AU(r_AU)
raoff, decoff = offset_arcsec(r_AU, 10.0)
print(r_AU.shape)  # (5, 3): (T times, xyz)
```

`FrameOrbit` stores a non-singular orbit frame and propagates through
`at(time_d)`. Times are days on the same origin as `epoch_d`; positions and
velocities have shape `(*batch, T, 3)`. `System` constructs Jacobi orbits for
multiple bodies and returns a solve-once `Ephemeris` through `solve(time_d)`.
For a Julian-date schedule, set the reference date on `SkyFrame.epoch` and
pass `frame.time_d(jd=dates)` to propagation and animation. Supply host dates
so the subtraction keeps sub-day offsets before the device cast.
The package root exports only `__version__`; import engine names from
`orbix.system` and solver names from `orbix.kepler`.

Raw orbit rows are **(east, north, away)** in AU, a right-handed frame.
Velocities share this order in AU/day; dz/dt is the body's radial velocity
relative to the star, positive receding. `state_vector_to_keplerian` takes
position and velocity in that frame. `offset_arcsec` returns `(raoff,
decoff)` = (Delta alpha cos delta, Delta delta), east and north offsets in
arcsec. Omega is the ascending (receding) node's PA measured north through
east; i < 90 deg gives increasing PA, and omega is measured from that node
in the direction of motion. Phase angle is beta, with cos(beta) = z/r;
alpha denotes angular separation. See the documentation's
[frames and angle conventions](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).

The default solver is the table-free `Markley()` strategy. Pass `solver=Halley()` or
`solver=Grid()` to `at`, `solve`, or the non-singular `kepler` function from
`orbix.kepler`. Derivatives come from the implicit Kepler equation for every strategy,
including circular orbits. Enable `jax.config.update("jax_enable_x64", True)` for
double-precision accuracy.

## Orbits as fit parameters

`orbix.system` also describes an orbit as the free parameter of a fit: charts map an
orbit to real coordinates with the exact volume of the map, an `OrbitLaw` is the prior on
an orbit independent of the chart, and blocks (`OrbitBlock`, `ThieleInnesBlock`,
`SkyPositionBlock`) combine a chart, a law and the rows of a `System` that a fit frees, as
`hwoutils.blocks.AbstractBlock`. The [fitting how-to](https://orbix.readthedocs.io/en/latest/how-to/fit_ready_orbits.html)
builds them step by step.

## Observatory geometry

`orbix.observatory` places the telescope on its L2 halo orbit and answers whether a target
is outside the keepout zones at a given time (`Spacecraft.is_observable_at`) or for what
fraction of an interval (`Spacecraft.observability`). `ecliptic_pointing` returns the
ecliptic latitude and helioecliptic longitude that the local zodiacal light models need.

The [documentation](https://orbix.readthedocs.io) starts with a tutorial from an orbit to a sky figure and carries how-to guides and explanations of the conventions, charts and solvers.

Upgrading from orbix 6.x: see the [migration guide](docs/migration.md).

## Scope

orbix provides Keplerian orbit geometry, Kepler-equation solvers, and the charts, laws
and blocks that make an orbit a fit parameter. Scene composition lives in skyscapes, and
inference lives in photomancy.

## Citation

If you use orbix, please cite it as described in
[CITATION.cff](CITATION.cff).
