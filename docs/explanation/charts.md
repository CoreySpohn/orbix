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

# Why there are several orbit charts

A fitting code wants to move freely over a vector of real numbers. An orbit is not that: its
eccentricity lives in $[0, 1)$, its angles repeat every turn, and some combinations of
elements describe the same ellipse. A chart is a map between the two. orbix has several
because each is regular where another breaks. This page shows where the familiar
elements break, then what each chart is for. The mechanics of using a chart are in
{doc}`../how-to/fit_ready_orbits`.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import G, Msun2kg

from orbix.system import (
    CartesianChart,
    ClassicalChart,
    EccentricityVectorChart,
    FrameChart,
    FrameOrbit,
    ThieleInnesChart,
    sky_design,
)

jax.config.update("jax_enable_x64", True)
hwostyle.use("dark")

# Docs-builder setting, not a line to copy.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140

mu = G * Msun2kg


def orbit_from(e, w, m0):
    """A 1 AU orbit tilted one radian, with the given shape angles."""
    return FrameOrbit.from_classical(
        a_AU=1.0, e=e, i_rad=1.0, W_rad=0.3, w_rad=w, M0_rad=m0, mu_AU3_per_d2=mu
    )
```

## Two sets of elements for one orbit

Take a nearly circular orbit. Its argument of periapsis $\omega$ and its mean anomaly
$M_0$ are each defined by where periapsis is, and on a near-circle periapsis is
poorly defined. What the planet does depends mostly on their sum, the angle from the node
to the planet at the epoch. Here are two orbits with the same sum and very different
$\omega$ and $M_0$.

```{code-cell} ipython3
orbit_a = orbit_from(0.001, 0.5, 1.0)
orbit_b = orbit_from(0.001, 1.0, 0.5)
time_d = jnp.linspace(0.0, 365.25, 200)

fig, (ax_sky, ax_coord) = plt.subplots(1, 2, figsize=(9.0, 4.0), layout="constrained")
east_a, north_a = orbit_a.offsets_arcsec(time_d, 10.0)
east_b, north_b = orbit_b.offsets_arcsec(time_d, 10.0)
ax_sky.plot(east_a, north_a, label=r"$\omega=0.5,\ M_0=1.0$")
ax_sky.plot(east_b, north_b, "--", label=r"$\omega=1.0,\ M_0=0.5$")
ax_sky.set_xlim(*ax_sky.get_xlim()[::-1])
ax_sky.set_aspect("equal")
ax_sky.set_xlabel("RA offset [arcsec]")
ax_sky.set_ylabel("Dec offset [arcsec]")
ax_sky.legend(frameon=False, loc="center", fontsize=8)

w_line = np.linspace(0.0, 1.5, 2)
ax_coord.plot(w_line, 1.5 - w_line, color=hwostyle.palette.yellow, lw=1.0)
ax_coord.plot([0.5, 1.0], [1.0, 0.5], "o")
ax_coord.set_xlabel(r"$\omega$ [rad]")
ax_coord.set_ylabel(r"$M_0$ [rad]")
ax_coord.set_aspect("equal")
```

On the sky the two orbits are one curve. In the plane of $(\omega, M_0)$ they are two
distant points on the line $\omega + M_0 = 1.5$, and every point of that line is nearly
the same orbit. A posterior over classical elements therefore has a long thin ridge along
that line. Samplers crawl along ridges. The eccentricity-vector chart uses the sum as a
coordinate, and the eccentricity as a vector $(e\cos\omega, e\sin\omega)$ that has no
preferred direction at $e = 0$.

```{code-cell} ipython3
for chart in (ClassicalChart(), EccentricityVectorChart()):
    print(type(chart).__name__, chart.coordinate_names)
    for orbit in (orbit_a, orbit_b):
        print("  ", np.asarray(chart.from_orbit(orbit)).round(3))
```

The last coordinate of the eccentricity-vector chart, `M0_plus_w_rad`, is the same for
the two orbits.

## A circle is not an element set

Set the eccentricity to exactly zero. The classical chart has the logit of the
eccentricity as a coordinate, and the logit of zero is minus infinity.

```{code-cell} ipython3
circular = orbit_from(0.0, 0.5, 1.0)
for chart in (ClassicalChart(), EccentricityVectorChart(), FrameChart()):
    print(f"{type(chart).__name__:24s}", np.asarray(chart.from_orbit(circular)).round(3))
```

The classical chart cannot name a circular orbit, and the other two can. Orbits with
$e = 0$ are not exotic: any prior with mass at small eccentricity visits them nearly.

## Which chart for which job

- `ClassicalChart`: the coordinates are the elements one would publish, each mapped to the
  real line. Use it to read or report an orbit. It is undefined at $e = 0$ and at either
  inclination pole.
- `EccentricityVectorChart`: regular at $e = 0$ and the usual choice for sampling. It is
  still undefined at the inclination poles, which finite coordinates do not reach.
- `FrameChart`: carries the orientation as a quaternion, with a gauge that keeps its
  length near one. It has no poles at all, and isotropic orientation is a Gaussian draw.
- `CartesianChart`: the coordinates are the position and velocity at the epoch. Use it
  when the data constrain a state, such as a single astrometric epoch with a velocity.
- `ThieleInnesChart`: the coordinates include the four Thiele-Innes constants, in which
  the sky position is linear. A fit can then treat those four exactly.

The last point is worth seeing. At a fixed eccentricity vector and rate, the east and
north offsets are a fixed matrix times the constants $(A, B, F, G)$.

```{code-cell} ipython3
chart = ThieleInnesChart()
coordinates = chart.from_orbit(orbit_a)
print("coordinates:", dict(zip(chart.coordinate_names, np.asarray(coordinates).round(3))))

times = time_d[::40]
design = sky_design(orbit_a, times)  # (T, 2, 4), depends on the shape only
linear = jnp.einsum("tkp,p->tk", design, coordinates[3:])
direct = orbit_a.at(times)[0][:, :2]
print("largest difference [AU]:", float(jnp.abs(linear - direct).max()))
```

## One prior, any chart

A chart is a choice of coordinates, not of prior. An `orbix.system.OrbitLaw` is a density
over orbits, and `chart.log_volume` is the exact log of the volume that the chart adds,
so the density over coordinates is the law plus the volume. Changing the chart changes how
a sampler moves and what it can reach, and leaves the prior alone.
