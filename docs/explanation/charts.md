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
hwostyle.use("light")


mu = G * Msun2kg


def orbit_from(e, w, m0):
    """A 1 AU orbit tilted one radian, with the given shape angles."""
    return FrameOrbit.from_classical(
        a_AU=1.0, e=e, i_rad=1.0, W_rad=0.3, w_rad=w, M0_rad=m0, mu_AU3_per_d2=mu
    )
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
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
ax_sky.set_xlabel("east offset [arcsec]")
ax_sky.set_ylabel("north offset [arcsec]")
ax_sky.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8)

w_line = np.linspace(0.0, 1.5, 2)
ax_coord.plot(w_line, 1.5 - w_line, color=hwostyle.palette.yellow, lw=1.0)
ax_coord.plot([0.5, 1.0], [1.0, 0.5], "o")
ax_coord.set_xlabel(r"$\omega$ [rad]")
ax_coord.set_ylabel(r"$M_0$ [rad]")
ax_coord.set_aspect("equal");
```

On the sky the two orbits are one curve. In the plane of $(\omega, M_0)$ they are two
distant points on the line $\omega + M_0 = 1.5$, and every point of that line is nearly
the same orbit. A posterior over classical elements therefore has a long thin ridge along
that line. Samplers crawl along ridges. The eccentricity-vector chart uses the sum as a
coordinate, and the eccentricity as a vector $(e\cos\omega, e\sin\omega)$, through
coordinates $(u_x, u_y)$ with $u/\sqrt{1 + |u|^2}$ equal to that vector, so the vector has no
preferred direction at $e = 0$.

```{code-cell} ipython3
for chart in (ClassicalChart(), EccentricityVectorChart()):
    print(type(chart).__name__, chart.coordinate_names)
    for orbit in (orbit_a, orbit_b):
        print("  ", np.asarray(chart.from_orbit(orbit)).round(5))
```

The last coordinate of the eccentricity-vector chart, `M0_plus_w_rad`, is the same for
the two orbits, and the classical chart splits the same sum differently.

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

## A chart with no poles

Inclination has poles too. A face-on orbit has no line of nodes, so $\Omega$ and $\omega$
mean nothing separately, and $\mathrm{atanh}(\cos i)$ is infinite. Here is a face-on
orbit named by three charts.

```{code-cell} ipython3
face_on = FrameOrbit.from_classical(
    a_AU=1.0, e=0.1, i_rad=0.0, W_rad=0.3, w_rad=0.5, M0_rad=0.2, mu_AU3_per_d2=mu
)
for chart in (ClassicalChart(), EccentricityVectorChart(), FrameChart()):
    print(f"{type(chart).__name__:24s}", np.asarray(chart.from_orbit(face_on)).round(3))
```

The classical and eccentricity-vector charts return `inf` in the inclination coordinate.
`FrameChart` returns finite numbers, because it stores the orientation as a quaternion
$v = (v_w, v_x, v_y, v_z)$ and the orbit uses only the direction $v / |v|$.

The length of $v$ is therefore a gauge: it changes the coordinates and not the orbit. The
chart's `gauge_sd` is the standard deviation of a normal law on that length, centered on
one, and it keeps a sampler near unit length. We scale $v$ by two and compare.

```{code-cell} ipython3
chart = FrameChart()
coordinates = jnp.array([[0.0, 0.1, 0.1, 0.3, 0.5, -0.4, 0.8]])
doubled = coordinates.at[:, 3:].multiply(2.0)
print("same orbit:", bool(jnp.allclose(
    chart.to_orbit(coordinates, mu_AU3_per_d2=mu).quat,
    chart.to_orbit(doubled, mu_AU3_per_d2=mu).quat,
)))
length_one = float(jnp.linalg.norm(coordinates[0, 3:]))
length_two = float(jnp.linalg.norm(doubled[0, 3:]))
print(f"log volume at length {length_one:.2f}: {float(chart.log_volume(coordinates)[0]):.1f}")
print(f"log volume at length {length_two:.2f}: {float(chart.log_volume(doubled)[0]):.1f}")
```

The second number is far lower, so the density pulls the length back toward one.

With `gauge_sd=None` the gauge is instead the length of a Gaussian four-vector, and a
Gaussian draw of $v$ is then an exactly isotropic orientation. We draw two thousand
Gaussian four-vectors, build the orbits, and look at where each orbit normal points.

```{code-cell} ipython3
iso = FrameChart(gauge_sd=None)
draws = jax.random.normal(jax.random.key(0), (2000, 4))
x = jnp.concatenate([jnp.zeros((2000, 1)), jnp.full((2000, 2), 0.1), draws], axis=-1)
position_AU, velocity_AU_per_d = iso.to_orbit(x, mu_AU3_per_d2=mu).to_cartesian()
normal = jnp.cross(position_AU, velocity_AU_per_d)
normal = np.asarray(normal / jnp.linalg.norm(normal, axis=-1, keepdims=True))

fig = plt.figure(figsize=(9.0, 4.0), layout="constrained")
ax_sphere = fig.add_subplot(1, 2, 1, projection="3d")
ax_sphere.scatter(*normal.T, s=3, alpha=0.6)
ax_sphere.set_box_aspect((1, 1, 1))
ax_sphere.set_xlabel("east")
ax_sphere.set_ylabel("north")
ax_sphere.set_zlabel("away")
ax_hist = fig.add_subplot(1, 2, 2)
ax_hist.hist(normal[:, 2], bins=20, range=(-1, 1), density=True)
ax_hist.axhline(0.5, color=hwostyle.palette.pink)
ax_hist.set_xlabel("away component of the orbit normal")
ax_hist.set_ylabel("density");
```

The draws cover the sphere evenly, and the away component is flat between $-1$ and $1$,
the density of one half drawn as a line. Equal area on the sphere projects to a flat
distribution in the away component, so an isotropic orientation has $\cos i$ uniform, and
a prior on orientation needs no extra weight. That is why the same chart serves as a
sampler's coordinates and as a way to draw a population.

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
- `ThieleInnesChart`: the coordinates include the four Thiele-Innes constants, on the
  epoch mean-longitude axes, in which the sky position is linear. A fit can then treat those four exactly.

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
