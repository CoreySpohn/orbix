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

# Make an orbit a parameter of a fit

A fit needs three things from an orbit: a vector of real numbers to move, a prior on
the orbit those numbers describe, and a gradient through the orbit to the data. This page
builds all three for one planet, from the chart that maps an orbit to coordinates to the
block that a fitting code frees. The page stops at a differentiable log density: the
samplers and optimizers that consume it are in
[photomancy](https://photomancy.readthedocs.io). The {doc}`../explanation/charts` page explains why the
library offers several charts. This page reads coordinates with `ClassicalChart` and frees the
orbit through `EccentricityVectorChart`, the default chart for sampling.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import G, Msun2kg
from priorities import LogUniform, Uniform

from orbix.system import (
    Body,
    ClassicalChart,
    EccentricityVectorChart,
    OrbitBlock,
    OrbitLaw,
    SkyFrame,
    System,
    line_of_sight_sheet,
    reflect_line_of_sight,
)

jax.config.update("jax_enable_x64", True)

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
)
mu = G * Msun2kg  # AU^3 / d^2 for one solar mass
```

## Turn an orbit into coordinates and back

A chart maps an `orbix.system.FrameOrbit` to a vector of real numbers, and back. Each
coordinate takes any real value, so an optimizer or a sampler never meets a boundary.
`ClassicalChart` uses the familiar elements, each mapped to the real line.

```{code-cell} ipython3
chart = ClassicalChart()
x = chart.from_orbit(system.orbits)
print(dict(zip(chart.coordinate_names, np.asarray(x[0]).round(3))))
```

The angles are only defined modulo a turn, so an angle of zero may print as $2\pi$ or
$-0$. The semi-major axis is stored as its logarithm, the eccentricity through a logit, and
the inclination as $\mathrm{atanh}(\cos i)$. The inverse needs a gravitational parameter,
because an orbit also carries its rate. `mu` in the setup cell is that of one solar mass,
which differs from the mass the system's own orbit was rated with by the planet's
$3 \times 10^{-6}$ solar masses, a difference far below what matters here.

```{code-cell} ipython3
orbit = chart.to_orbit(x, mu_AU3_per_d2=mu)
print(orbit.to_classical())
```

Angles come back as one representative modulo a turn, which is why a coordinate with a
period carries it in `block.periods`.

`chart.log_volume(x)` is the exact log of the volume that the map adds to a density. It is
what turns a prior on orbits into a density on the coordinates.

## Say what orbits are plausible

An `orbix.system.OrbitLaw` is the prior on an orbit, independent of the chart. It takes a
law on the size, either `a_AU` or `period_d`, and a law on the eccentricity. Orientation
is isotropic and the phase uniform. The scalar laws come from the `priorities` package, a dependency of orbix.

```{code-cell} ipython3
law = OrbitLaw(period_d=LogUniform(100.0, 10_000.0), eccentricity=Uniform(0.0, 0.9))
draw = law.sample(jax.random.key(0), mu_AU3_per_d2=mu)
print(f"a = {float(draw.a_AU):.2f} AU, e = {float(draw.e):.2f}")
print("log density:", float(law.log_prob(draw)))
```

The law is on the period, so the semi-major axis that a draw gets follows Kepler's third
law for the mass it is drawn at.

## Put chart, law and rows together in a block

An `orbix.system.OrbitBlock` frees rows of a `System` through a chart and a law. The
block reads the masses from the system, so the orbits it writes always have the right
rates. The inputs are:

- the chart that supplies the coordinates, here `EccentricityVectorChart`,
- the law that prices them,
- `rows`, the planets to free, as indices into the system,
- `system`, the path of the `System` in your model. The empty string means the system
  is the model.

```{code-cell} ipython3
block = OrbitBlock(EccentricityVectorChart(), law, rows=(0,), system="")
coordinates = block.sample(jax.random.key(1), system)
print({name: np.asarray(value).round(2) for name, value in coordinates.items()})
print("log density of the coordinates:", float(block.log_prob(coordinates, system)))
```

The names starting with `mapped_` are coordinates that the law bounds. The block maps them
onto the real line, and the density includes the derivative of that map. The coordinates
`W_rad` and `M0_plus_w_rad` are angles, and `block.periods` marks them as such: the orbit
depends on them only modulo a turn, and their density is that of one turn.

`block.forward(coordinates, system)` writes the orbits the coordinates describe.

```{code-cell} ipython3
orbits = block.forward(coordinates, system)["orbits"]
print(orbits)
```

## Differentiate through the orbit

Everything above is a pure function of the coordinates, so JAX differentiates through the
Kepler solve. As a worked case, take three noisy sky positions of the planet at the
epochs below and ask for the gradient of the log posterior with respect to the
coordinates of a draw.

```{code-cell} ipython3
# Errors of 5 mas, and three epochs spread over most of a period so that the data
# constrain the whole orbit.
SIGMA_ARCSEC = 0.005
t_obs = jnp.array([40.0, 140.0, 260.0])
truth_east, truth_north = system.orbits.offsets_arcsec(t_obs, 10.0)
rng = np.random.default_rng(3)
east_obs = truth_east[0] + SIGMA_ARCSEC * rng.standard_normal(3)
north_obs = truth_north[0] + SIGMA_ARCSEC * rng.standard_normal(3)


def log_posterior(coordinates):
    """Gaussian astrometric likelihood plus the coordinate density."""
    orbits = block.forward(coordinates, system)["orbits"]
    east, north = orbits.offsets_arcsec(t_obs, 10.0)
    chi2 = jnp.sum(((east[0] - east_obs) ** 2 + (north[0] - north_obs) ** 2) / SIGMA_ARCSEC**2)
    return -0.5 * chi2 + block.log_prob(coordinates, system)


gradient = jax.grad(log_posterior)(coordinates)
print({name: float(value[0]) for name, value in gradient.items()})
```

Each entry is the slope of the log posterior along one coordinate, in the order of
`block.coordinate_names`. These are the numbers a gradient-based sampler such as HMC uses, and `jax.vmap` evaluates the same function over
a batch of coordinate draws.

## Two orbits with one sky track

Astrometry sees only the east and north coordinates. Mirror an orbit through the sky plane
and the sky positions at every time stay the same while the away coordinate changes sign,
so a fit to astrometry alone cannot tell the two apart. A radial velocity or a phase
dependent brightness can. `line_of_sight_sheet` reads which of the two an orbit is, as
+1 or -1, and `reflect_line_of_sight` returns the orbits with one planet mirrored.

```{code-cell} ipython3
mirrored = reflect_line_of_sight(system.orbits, 0)
print("sheet:", line_of_sight_sheet(system.orbits), "->", line_of_sight_sheet(mirrored))
same_east, same_north = mirrored.offsets_arcsec(t_obs, 10.0)
print("largest sky difference [arcsec]:", float(jnp.abs(same_east[0] - truth_east[0]).max()))
```

A likelihood that tells the sheets apart is summed over them as
`logaddexp(L(orbit), L(mirrored)) - log 2`.

## Precision

Block coordinates and log densities require float64, so enable it before the first JAX
call, as the setup cell does. A float64 block can fit a float32 `System`: it widens the
model values for inference and returns each update in the dtype of the leaf it writes.

## Other blocks

- `orbix.system.ThieleInnesBlock` frees one row through the Thiele-Innes chart and writes
  the star mass its coordinates imply, because that chart's rate and size fix a mass.
- In the Thiele-Innes chart the sky position of a planet is linear in the four constants
  $(A, B, F, G)$. `sky_design` gives the design matrix at a fixed orbit shape and
  `linear_gaussian_conditional` the exact Gaussian conditional of the constants under
  Gaussian astrometric errors; {doc}`../explanation/charts` shows the linearity.
- `orbix.system.SkyPositionBlock` frees the star-relative sky offsets of some planets at
  one time and holds each orbit's shape, for a fit of a single image.

All the blocks follow the `hwoutils.blocks.AbstractBlock` contract, which is how
photomancy fits use them.
