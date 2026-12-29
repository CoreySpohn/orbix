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

The frame is fixed. The {doc}`conventions` page defined it, and {doc}`orbit_representation`
showed how a `FrameOrbit` stores an orbit in it without the singular places of the classical
elements. A fitting code needs one more thing: a vector of real numbers it can move freely,
with no wall at $e = 1$. An angle among them is a plain real number on which the orbit depends
periodically, and each chart's `periods` lists the period of every coordinate, in radians, or
`None` for a coordinate without one. A **chart** is a map between such a vector
and an orbit in the fixed frame, and every chart below produces the same kind of orbit, in
the same frame. Only the coordinates differ.
The name is borrowed from map making, for a reason the section {ref}`why-charts` shows once
the places where coordinates break are on the page.

orbix has several charts because each is regular where another breaks. When in doubt, use
`EccentricityVectorChart` unless the orbit can be face-on: it is regular at $e = 0$, which is the place a sampler
most often reaches, and it is the chart [the fitting guide](https://photomancy.readthedocs.io/en/latest/how-to/fit_ready_orbits.html)
builds on. This page shows where the familiar elements break, what each chart does about it,
and how to choose. The mechanics of using a chart in a fit are in that guide.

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


mu = G * Msun2kg  # G is in AU^3 kg^-1 d^-2, so mu is in AU^3/d^2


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

fig, (ax_sky, ax_coord) = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained")
east_a, north_a = orbit_a.offsets_arcsec(time_d, 10.0)
east_b, north_b = orbit_b.offsets_arcsec(time_d, 10.0)
ax_sky.plot(east_a, north_a, label=r"$\omega=0.5,\ M_0=1.0$")
ax_sky.plot(east_b, north_b, "--", label=r"$\omega=1.0,\ M_0=0.5$")
ax_sky.set_xlim(*ax_sky.get_xlim()[::-1])
ax_sky.set_aspect("equal")
ax_sky.set_xlabel("East offset [arcsec]")
ax_sky.set_ylabel("North offset [arcsec]")

w_line = np.linspace(0.0, 1.5, 2)
ax_coord.plot(w_line, 1.5 - w_line, color=hwostyle.palette.yellow, lw=1.0)
ax_coord.plot(0.5, 1.0, "o", color="C0")
ax_coord.plot(1.0, 0.5, "o", color="C1")
ax_coord.set_xlabel(r"$\omega$ [rad]")
ax_coord.set_ylabel(r"$M_0$ [rad]")
ax_coord.set_aspect("equal")
ax_coord.legend(*ax_sky.get_legend_handles_labels(), frameon=False, loc="upper right", fontsize=8)
```

On the sky the two orbits are one curve. In the plane of $(\omega, M_0)$ they are two
distant points on the line $\omega + M_0 = 1.5$, and every point of that line is nearly
the same orbit. A posterior over classical elements therefore has a long thin ridge along
that line, and samplers crawl along ridges. The fix is to use the sum as a coordinate.

## Why the eccentricity becomes a vector

The other half of the fix is to stop describing the shape by an angle $\omega$ that is
undefined at $e = 0$. A vector $(e\cos\omega, e\sin\omega)$ has no such problem. We draw the
same set of orbits twice, once in polar form $(e, \omega)$ and once as that vector. The
orbits have three eccentricities, 0, 0.02 and 0.04, and twelve values of $\omega$ each.

```{code-cell} ipython3
eccentricities = np.array([0.0, 0.02, 0.04])
omegas = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
e_grid, w_grid = np.meshgrid(eccentricities, omegas)

fig, (ax_polar, ax_vector) = plt.subplots(1, 2, figsize=(9.0, 4.0), layout="constrained")
for k, e_value in enumerate(eccentricities):
    ax_polar.plot(e_grid[:, k], w_grid[:, k], "o", color=f"C{k}", label=f"$e = {e_value}$")
    ax_vector.plot(e_grid[:, k] * np.cos(w_grid[:, k]), e_grid[:, k] * np.sin(w_grid[:, k]),
                   "o", color=f"C{k}", label=f"$e = {e_value}$")
ax_polar.legend(frameon=False, fontsize=8, loc="upper right")
ax_polar.set_xlabel("eccentricity $e$")
ax_polar.set_ylabel(r"$\omega$ [rad]")
ax_vector.set_aspect("equal")
ax_vector.set_xlabel(r"$e\cos\omega$")
ax_vector.set_ylabel(r"$e\sin\omega$");
```

In polar form the circular orbits, $e = 0$, are a whole column of distinct points that all
describe the same orbit. As a vector they are one point, the origin, and the orbits near it
are close to it. A sampler can cross the origin in the vector plane. In the $(e, \omega)$
rectangle it would have to jump between $\omega$ values.

The chart takes two plane coordinates $u = (u_x, u_y)$ over the whole real plane, and maps them into the disk
of allowed vectors by $u / \sqrt{1 + |u|^2}$. The disk is the set of vectors with length below one, which
are the bound orbits, and this map reaches every point of it from the whole plane, with a length that
rises smoothly toward one as $|u|$ grows. Any $u$, however large, gives a vector of length below one.
`plane_to_disk` computes this map, and `disk_to_plane` computes its inverse.

Here is the map on rings and rays. The left panel is the $u$ plane, with rings at four radii
and rays at twelve angles, and the right panel is where the map puts them. The dot is the
vector $u = (3, 4)$ used below.

```{code-cell} ipython3
radii = np.array([0.5, 1.0, 2.0, 4.0])
angles = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
ring_angle = np.linspace(0.0, 2 * np.pi, 200)
ray_radius = np.linspace(0.0, 4.5, 100)
u_demo = np.array([3.0, 4.0])


def to_disk(ux, uy):
    return ux / np.sqrt(1 + ux**2 + uy**2), uy / np.sqrt(1 + ux**2 + uy**2)


fig, (ax_plane, ax_disk) = plt.subplots(1, 2, figsize=(8.0, 3.8), layout="constrained")
for ax, mapped in ((ax_plane, False), (ax_disk, True)):
    for r_ring, color in zip(radii, ("C0", "C1", "C2", "C3")):
        x_ring, y_ring = r_ring * np.cos(ring_angle), r_ring * np.sin(ring_angle)
        ax.plot(*(to_disk(x_ring, y_ring) if mapped else (x_ring, y_ring)), color=color, lw=1.2,
                label=f"$|u| = {r_ring}$")
    for angle in angles:
        x_ray, y_ray = ray_radius * np.cos(angle), ray_radius * np.sin(angle)
        ax.plot(*(to_disk(x_ray, y_ray) if mapped else (x_ray, y_ray)), color="0.75", lw=0.7)
    ax.plot(*(to_disk(*u_demo) if mapped else u_demo), "o", color="black", ms=5)
    ax.set_aspect("equal")
ax_plane.set_xlim(-4.5, 4.5)
ax_plane.set_ylim(-4.5, 4.5)
fig.legend(*ax_plane.get_legend_handles_labels(), frameon=False, fontsize=8, loc="outside right center")
ax_plane.set_xlabel("$u_x$")
ax_plane.set_ylabel("$u_y$")
ax_disk.set_xlabel(r"$e\cos\omega$")
ax_disk.set_ylabel(r"$e\sin\omega$")
ax_disk.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="black", lw=1.0));
```

```{code-cell} ipython3
u = np.array([3.0, 4.0])
vector = u / np.sqrt(1 + u @ u)
print(f"|u| = {np.linalg.norm(u):.1f}, vector length e = {np.linalg.norm(vector):.4f}")
```

The vector of the chart is measured the way the classical elements measure it: its direction is
the argument of periapsis $\omega$, from the ascending node. The vector that `FrameOrbit`
stores, with its angle $\varpi$ from the axis $f$ ({doc}`orbit_representation`), is the same
vector turned back by $M_0 + \omega$. The two have the same length, which is the eccentricity.

```{code-cell} ipython3
chart = EccentricityVectorChart()
coordinates = np.asarray(chart.from_orbit(orbit_a))
u = coordinates[1:3]
chart_vector = u / np.sqrt(1 + u @ u)
print("chart vector:", chart_vector.round(6), " length", np.linalg.norm(chart_vector).round(6))
print("stored vector:", np.array([float(orbit_a.ex), float(orbit_a.ey)]).round(6),
      " length", float(orbit_a.e))
```

We now compare the coordinates the two charts give the two orbits of the previous section.
The classical chart lists $(\ln a, \mathrm{logit}\,e, \mathrm{atanh}\cos i, \Omega, \omega, M_0)$,
with $\mathrm{logit}\,e = \ln[e/(1-e)]$, which maps $(0, 1)$ onto the real line, and
$\mathrm{atanh}\cos i$, which maps the inclination the same way. The eccentricity-vector chart
replaces the eccentricity and $\omega$ by $(u_x, u_y)$ and the last angle by $M_0 + \omega$.

```{code-cell} ipython3
for chart in (ClassicalChart(), EccentricityVectorChart()):
    print(type(chart).__name__, chart.coordinate_names)
    for orbit in (orbit_a, orbit_b):
        print("  ", np.asarray(chart.from_orbit(orbit)).round(5))
```

Here are the two angle coordinates of each chart for the two orbits. The other coordinates
agree between the orbits to better than 0.002.

```{code-cell} ipython3
fig, axes = plt.subplots(
    1, 2, figsize=(7.0, 3.0), layout="constrained", sharey=True, gridspec_kw={"width_ratios": [1.6, 1]}
)
for ax, chart, names in (
    (axes[0], ClassicalChart(), ("w_rad", "M0_rad")),
    (axes[1], EccentricityVectorChart(), ("M0_plus_w_rad",)),
):
    positions = [chart.coordinate_names.index(name) for name in names]
    for orbit, color, label, size in ((orbit_a, hwostyle.palette.cyan, "orbit A", 13),
                                      (orbit_b, hwostyle.palette.pink, "orbit B", 6)):
        values = np.asarray(chart.from_orbit(orbit))[positions]
        ax.plot(range(len(names)), values, "o", color=color, mec="black", mew=0.5, ms=size, label=label)
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_title(type(chart).__name__)
axes[0].set_ylabel("Coordinate value [rad]")
axes[0].legend(frameon=False, loc="upper right");
```

The last coordinate of the eccentricity-vector chart, `M0_plus_w_rad`, is the same for
the two orbits, so in the right panel the small dot for orbit B sits on the large dot for
orbit A. The classical chart splits the same sum differently.

## A circle is not an element set

Set the eccentricity to exactly zero. The classical chart has the logit of the
eccentricity as a coordinate, and the logit of zero is minus infinity.

Here is the coordinate against the eccentricity near zero. It has no value at $e = 0$.

```{code-cell} ipython3
e_near = np.linspace(1e-4, 0.5, 400)
fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
ax.plot(e_near, np.log(e_near / (1 - e_near)), color=hwostyle.palette.cyan)
ax.axvline(0.0, color=hwostyle.palette.red, lw=1.4)
ax.text(0.02, -8.8, "no value at $e = 0$", color=hwostyle.palette.red)
ax.set_xlabel("eccentricity $e$")
ax.set_ylabel(r"$\mathrm{logit}\,e$");
```

```{code-cell} ipython3
circular = orbit_from(0.0, 0.5, 1.0)
for chart in (ClassicalChart(), EccentricityVectorChart(), FrameChart()):
    print(f"{type(chart).__name__:24s}", np.asarray(chart.from_orbit(circular)).round(3))
```

The classical chart cannot name a circular orbit, and the other two can. Orbits with
$e = 0$ are not exotic: any prior with mass at small eccentricity visits them nearly.

## Inclination has poles too

A face-on orbit has no line of nodes, so $\Omega$ and $\omega$ mean nothing separately, and
$\mathrm{atanh}(\cos i)$ is infinite at $i = 0$. Here is that coordinate
near a face-on orbit.

```{code-cell} ipython3
i_near = np.linspace(0.02, np.pi / 2, 400)
fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
ax.plot(np.rad2deg(i_near), np.arctanh(np.cos(i_near)), color=hwostyle.palette.cyan)
ax.axvline(0.0, color=hwostyle.palette.red, lw=1.4)
ax.text(4.0, 0.3, "infinite at $i = 0$", color=hwostyle.palette.red)
ax.set_xlabel("inclination $i$ [deg]")
ax.set_ylabel(r"$\mathrm{atanh}\,\cos i$");
```

```{code-cell} ipython3
face_on = FrameOrbit.from_classical(
    a_AU=1.0, e=0.1, i_rad=0.0, W_rad=0.3, w_rad=0.5, M0_rad=0.2, mu_AU3_per_d2=mu
)
for chart in (ClassicalChart(), EccentricityVectorChart(), FrameChart()):
    print(f"{type(chart).__name__:24s}", np.asarray(chart.from_orbit(face_on)).round(3))
```

The classical and eccentricity-vector charts return `inf` in the inclination coordinate.
`FrameChart` returns finite numbers, because it stores the orientation as a quaternion
$v = (v_w, v_x, v_y, v_z)$ and the orbit uses only the direction $v / |v|$. It has no poles.
`CartesianChart`, listed below, has none either, because it holds a position and a velocity.

(why-charts)=
## Why these are called charts

The word comes from map making, by way of geometry. A flat map of the Earth gives every place
two numbers, longitude and latitude. It works almost everywhere, but not at the poles. The
North Pole is one place, and the map stretches it along the whole top edge, where longitude
has no meaning. The two sections above found the same thing in the classical elements: a
circular orbit is one orbit, and the $(e, \omega)$ rectangle stretches it along the whole
edge $e = 0$, where $\omega$ has no meaning.

```{code-cell} ipython3
fig, (ax_map, ax_orb) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")

for lon in np.arange(-180, 181, 30):
    ax_map.plot([lon, lon], [-90, 90], color="0.8", lw=0.6)
for lat in np.arange(-90, 91, 30):
    ax_map.plot([-180, 180], [lat, lat], color="0.8", lw=0.6)
ax_map.plot([-180, 180], [90, 90], color=hwostyle.palette.yellow, lw=4)
ax_map.text(0, 80, "this whole edge is one place:\nthe North Pole", ha="center", va="top")
ax_map.set_xlim(-180, 180)
ax_map.set_ylim(-90, 92)
ax_map.set_xlabel("longitude [deg]")
ax_map.set_ylabel("latitude [deg]")

for w_value in np.linspace(0.0, 2 * np.pi, 13):
    ax_orb.plot([w_value, w_value], [0.0, 0.6], color="0.8", lw=0.6)
for e_value in np.arange(0.0, 0.61, 0.1):
    ax_orb.plot([0.0, 2 * np.pi], [e_value, e_value], color="0.8", lw=0.6)
ax_orb.plot([0.0, 2 * np.pi], [0.0, 0.0], color=hwostyle.palette.yellow, lw=4)
ax_orb.text(np.pi, 0.04, "this whole edge is one orbit:\na circle",
            ha="center", va="bottom")
ax_orb.set_xlim(0.0, 2 * np.pi)
ax_orb.set_ylim(-0.02, 0.6)
ax_orb.set_xlabel(r"argument of periapsis $\omega$ [rad]")
ax_orb.set_ylabel("eccentricity $e$");
```

This is not a fault of one map projection. No single flat map covers a whole sphere without
such a place, so an atlas uses several maps, each good where another is poor, and a city near
the edge of one page appears again on the next. Geometers took both words over: a **chart** is
one set of coordinates valid on a region of a curved space, and an **atlas** is a collection of
charts that together cover all of it.

The bound orbits around a star form such a space. Six numbers fix an orbit, but no single set
of six covers every orbit without a place where one of them loses its meaning: the classical
elements break at $e = 0$ and at $i = 0$. Orientation alone has the same property, which is
why the pole-free `FrameChart` spends four numbers on three rotations (the quaternion gauge
below).

So the orbit is not any of these coordinate lists. The orbit is the `FrameOrbit` in the fixed
frame; a chart is one page of the atlas, a way of writing that orbit down as numbers. Every
chart except `ThieleInnesChart` reads and writes the same `FrameOrbit`, the way two pages agree
on a city both show. `ThieleInnesChart`, below, covers one of the two line-of-sight sheets, the
one its `sheet` selects (+1 by default). An orbit on the other sheet comes back reflected
through the sky plane, with the same sky track and the opposite away coordinate and radial
velocity. That chart also takes the rate from its `ln_n_rad_per_d` coordinate and ignores the
`mu_AU3_per_d2` passed to `to_orbit`. Here one orbit goes through two charts and back, and the
sky positions agree.

```{code-cell} ipython3
for chart in (ClassicalChart(), EccentricityVectorChart()):
    back = chart.to_orbit(chart.from_orbit(orbit_a), mu_AU3_per_d2=mu)
    east_back, north_back = back.offsets_arcsec(time_d, 10.0)
    gap = float(jnp.max(jnp.hypot(east_back - east_a, north_back - north_a)))
    print(f"{type(chart).__name__:24s} largest sky difference: {gap:.1e} arcsec")
```

## What the volume of a map is

A chart changes more than the names of the coordinates. It stretches some regions and
squeezes others, and a probability density has to follow. Let's see it for one coordinate. A
prior that is flat in the eccentricity, $e$ uniform on $[0, 1)$, says every eccentricity is
equally likely. A sampler working in $x = \mathrm{logit}\,e$ draws $x$, and the density of $x$
is not flat.

```{code-cell} ipython3
rng = np.random.default_rng(0)
e_draws = rng.uniform(0.0, 1.0, 20_000)
x_draws = np.log(e_draws / (1 - e_draws))
x_line = np.linspace(-6.0, 6.0, 200)
e_of_x = 1 / (1 + np.exp(-x_line))

fig, (ax_e, ax_x) = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
ax_e.hist(e_draws, bins=20, density=True)
ax_e.set_xlabel("eccentricity $e$")
ax_e.set_ylabel("density")
ax_x.hist(x_draws, bins=60, range=(-6, 6), density=True)
ax_x.plot(x_line, e_of_x * (1 - e_of_x), color=hwostyle.palette.pink, lw=1.6)
ax_x.set_xlabel(r"$x = \mathrm{logit}\,e$")
ax_x.set_ylabel("density");
```

The density in $x$ is not flat. It follows the curve $e(1-e)$, drawn on the right, which is
how much of $e$ one unit of $x$ covers: $\mathrm{d}e/\mathrm{d}x = e(1-e)$. That factor is the
Jacobian of the map. Its logarithm is what a density over coordinates picks up from the chart.

```{code-cell} ipython3
for e_value in (0.5, 0.9, 0.99):
    print(f"e = {e_value}: de/dx = {e_value * (1 - e_value):.4f}, log = {np.log(e_value * (1 - e_value)):.2f}")
```

`chart.log_volume` is the sum of such terms for every coordinate of an orbit, computed
exactly: no constant is left out. A density over orbits $p(\text{orbit})$ becomes a density
over coordinates by

$$
\log p(x) = \log p\bigl(\text{chart.to\_orbit}(x)\bigr) + \text{chart.log\_volume}(x).
$$

Here $p(\text{orbit})$ is a density against one reference measure that every chart shares:
the normalized Haar measure of the orientation,
$\mathrm{d}(\cos i)\,\mathrm{d}\Omega\,\mathrm{d}(M_0 + \omega) / 8\pi^2$, times
$\mathrm{d}e_x\,\mathrm{d}e_y$, times $\mathrm{d}(\ln a)$. For `ThieleInnesChart` it is that
measure times $\mathrm{d}(\ln \mu)$.
A density written over other variables, such as $(a, e, i, \Omega, \omega, M_0)$ or
$(e, \omega)$, must first be converted to this measure. The formula raises no error if it is
not.

The quaternion chart below has one coordinate with no counterpart in the orbit, its length, and
its volume term is what keeps that length near one.

### The quaternion gauge

The length of $v$ is a gauge: it changes the coordinates and not the orbit. The chart's
`gauge_sd` is the standard deviation of a normal law on that length, centered on one, and
it keeps a sampler near unit length. We scale $v$ by two and compare.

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

The second number is far lower, so the density pulls the length back toward one. Here is the
log volume as the length of $v$ changes, with the two lengths above marked. The peak sits just
below one, at about 0.97, because the volume term also carries a power of the length.

```{code-cell} ipython3
scales = np.linspace(0.3, 3.0, 100)
log_volumes = [
    float(chart.log_volume(coordinates.at[:, 3:].multiply(scale))[0]) for scale in scales
]
fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
ax.plot(scales * length_one, log_volumes, color=hwostyle.palette.cyan)
for length, color in ((length_one, "black"), (length_two, hwostyle.palette.pink)):
    at_length = float(chart.log_volume(coordinates.at[:, 3:].multiply(length / length_one))[0])
    ax.plot(length, at_length, "o", color=color, ms=7, mec="black")
    ax.text(length + 0.08, at_length + 8.0, f"length {length:.2f}", color=color)
ax.set_ylim(top=25.0)
ax.set_xlabel("length of $v$")
ax.set_ylabel("log volume");
```

### Isotropic orientation

With `gauge_sd=None` the gauge is instead the length of a Gaussian four-vector, and a
Gaussian draw of $v$ is then an exactly isotropic orientation. We draw ten thousand
Gaussian four-vectors, build the orbits, and look at where each orbit normal points.

```{code-cell} ipython3
iso = FrameChart(gauge_sd=None)
draws = jax.random.normal(jax.random.key(0), (10_000, 4))
x = jnp.concatenate([jnp.zeros((10_000, 1)), jnp.full((10_000, 2), 0.1), draws], axis=-1)
position_AU, velocity_AU_per_d = iso.to_orbit(x, mu_AU3_per_d2=mu).to_cartesian()
normal = jnp.cross(position_AU, velocity_AU_per_d)
normal = np.asarray(normal / jnp.linalg.norm(normal, axis=-1, keepdims=True))

fig = plt.figure(figsize=(4.0, 3.6), layout="constrained")
ax_sphere = fig.add_subplot(1, 1, 1, projection="3d")
ax_sphere.scatter(*normal.T, s=1, alpha=0.4)
ax_sphere.set_box_aspect((1, 1, 1), zoom=1.2)
ax_sphere.set_xlabel("East")
ax_sphere.set_ylabel("North")
ax_sphere.set_zlabel("Away");
```

The draws cover the sphere evenly. Equal area on a sphere projects to a flat
distribution in the height along one axis, so the away component of the normal should be flat
between $-1$ and $1$, with a density of one half.

```{code-cell} ipython3
fig, ax_hist = plt.subplots(figsize=(5.0, 3.4), layout="constrained")
ax_hist.hist(normal[:, 2], bins=20, range=(-1, 1), density=True)
ax_hist.axhline(0.5, color=hwostyle.palette.pink)
ax_hist.set_xlabel("away component of the orbit normal")
ax_hist.set_ylabel("density");
```

An isotropic orientation therefore has $\cos i$ uniform, which is what drawing the normal
uniformly on the sphere gives. That is why the same chart serves as a sampler's coordinates and as a way to
draw a population.

## A chart that makes the sky linear

One more chart is worth seeing before the list of choices, because it does something none of the
others can. At a fixed eccentricity vector and rate, the east and north offsets are a fixed
matrix times the four Thiele-Innes constants $(A, B, F, G)$. These are the classical
constants, with $A$ and $F$ the north components and $B$ and $G$ the east components, here
measured from the stored orbit's reference axis $f$ and not from periapsis. Here $G$ is a
Thiele-Innes constant and not the gravitational constant. Green (1985), *Spherical
Astronomy*, section 19.3, derives them. `ThieleInnesChart` carries them as
coordinates, and `sky_design` gives the matrix.
The orbital rate enters as the logarithm of the mean motion, `ln_n_rad_per_d`, which keeps it positive.
The printout lists all the coordinate names.

```{code-cell} ipython3
chart = ThieleInnesChart()
coordinates = chart.from_orbit(orbit_a)
print({k: round(float(v), 3) for k, v in zip(chart.coordinate_names, coordinates)})

times = time_d[::40]
design = sky_design(orbit_a, times)  # (T, 2, 4), depends on the shape only
linear = jnp.einsum("tkp,p->tk", design, coordinates[3:])
direct = orbit_a.at(times)[0][:, :2]
print("largest difference [AU]:", float(jnp.abs(linear - direct).max()))
```

The printed difference is at rounding level. Here are the two on the sky, the orbit as a line and the matrix product as dots.

```{code-cell} ipython3
fine = time_d
linear_fine = jnp.einsum("tkp,p->tk", sky_design(orbit_a, fine), coordinates[3:])
direct_fine = orbit_a.at(fine)[0][:, :2]
fig, ax = plt.subplots(figsize=(4.6, 4.6), layout="constrained")
ax.plot(direct_fine[:, 0], direct_fine[:, 1], color=hwostyle.palette.cyan, lw=1.6)
ax.plot(linear_fine[::8, 0], linear_fine[::8, 1], "o", color="black", ms=3.5)
ax.set_xlim(*ax.get_xlim()[::-1])
ax.set_aspect("equal")
ax.set_xlabel("East offset [AU]")
ax.set_ylabel("North offset [AU]");
```

The sky position computed as a matrix times the constants is the sky position of the orbit,
to rounding. A fit can therefore treat those four coordinates exactly, as a linear
problem, and keep the nonlinear solver for the rest.

Two functions of `orbix.system` solve that linear problem at a fixed shape. Both refuse input
that is not float64.

- `fit_linear_map(orbit_shape, time_d, x, y, cov_or_errors)` is the least-squares fit. The
  offsets `x` (east) and `y` (north) are in AU, an offset in arcsec times the distance in pc.
  It returns the block `[[B, G], [A, F]]` in AU, the covariance of (A, B, F, G) in AU^2, the
  chi-square and the numerical rank.
- `linear_gaussian_conditional(design, target, precision, prior_precision)` takes a design
  such as `sky_design` and a zero-mean Gaussian prior on the constants. It returns the mean
  and the Cholesky factor of the conditional, and the log marginal likelihood.

`sky_block_to_frame` turns a block back into `a_AU` and `quat` on one line-of-sight sheet,
and `frame_to_sky_block` does the reverse. `line_of_sight_sheet` gives the sheet of an orbit,
+1 or -1, and `sky_block_geometry` gives the largest singular value of the block and the gap
between the squares of its two singular values.

## Which chart for which job

- `ClassicalChart`: the coordinates are the elements one would publish, each mapped to the
  real line. Use it to read or report an orbit. It is undefined at $e = 0$ and at either
  inclination pole.
- `EccentricityVectorChart`: regular at $e = 0$ and the usual choice for sampling. It is
  still undefined at the inclination poles, which finite coordinates do not reach.
- `FrameChart`: carries the orientation as a quaternion, with a gauge that keeps its
  length near one. It has no poles at all, and isotropic orientation is a Gaussian draw.
- `CartesianChart`: the coordinates are a position and a velocity-like triple at the epoch.
  Use it when the data constrain a state, such as a single astrometric epoch with a velocity.
  It has no poles: circular and face-on orbits are regular, and only exactly radial states,
  which are not bound orbits, are excluded.
- `ThieleInnesChart`: the four Thiele-Innes constants among the coordinates, as above. It
  covers one line-of-sight sheet, and it takes the rate from `ln_n_rad_per_d`, not from
  `mu_AU3_per_d2`.

`CartesianChart` is the one we have not yet used, so we print the coordinates of the same orbit.

```{code-cell} ipython3
cartesian = CartesianChart()
print({k: round(float(v), 3) for k, v in zip(cartesian.coordinate_names, cartesian.from_orbit(orbit_a))})
```

The first three are the position of the planet in AU, in the (east, north, away) frame of
{doc}`conventions`, and the last three describe its velocity.

## A chart is not a prior

A chart is a choice of coordinates, not of prior. The density over coordinates is a
density over orbits plus the volume the chart adds, so it differs from chart to chart, and
every chart gives the orbit back, `ThieleInnesChart` only on its own sheet. A fit states the
density over orbits once, and
[the fitting guide](https://photomancy.readthedocs.io/en/latest/how-to/fit_ready_orbits.html) shows it with a chart around it.

Besides `to_orbit`, `from_orbit` and `log_volume`, every chart has the methods a fit uses.

- `sample_coordinates(key, orbit)` returns the coordinates of an orbit, with every angle
  coordinate reduced to $[0, 2\pi)$. For `FrameChart` it also draws the length and sign of the
  quaternion from the gauge law with the JAX key `key`. The other charts do not use the key.
- `unit_coordinates(c, orbit)` does the same with the gauge taken from values `c` in $(0, 1)$.
  The trailing axis of `c` has `gauge_unit_size` values: two for `FrameChart` (length and
  sign), and none for the other charts.
- `constrain(y, support)` maps unbounded coordinates `y` into the bounds of a prior. It returns
  the chart coordinates and $\log|\mathrm{d}x/\mathrm{d}y|$. `support` is a dict with two
  optional keys: `"ln_size"`, the `(low, high)` interval of the first coordinate ($\ln a$, or
  $\ln n$ for `ThieleInnesChart`), and `"e"`, the interval of the eccentricity. On the charts
  with $(u_x, u_y)$ only the upper end of `"e"` enters the map, so eccentricities below a
  positive lower end are still reached. `CartesianChart` has neither coordinate and ignores
  both keys.
- `unconstrain(x, support)` is the inverse of `constrain`. A row outside the bounds is NaN.
- `exclude(x)` replaces coordinates that have no orbit by a regular point, and returns a mask
  of them: zero position or radial motion for `CartesianChart`, a zero sky block for
  `ThieleInnesChart`. The other charts exclude nothing.
- `ThieleInnesChart.implied_mu(x)` returns the gravitational parameter $n^2 a^3$, in
  AU^3/d^2, that the coordinates imply.

`periapsis_chart_shape(T_d, e, tp_d, epoch_d)` gives $(\ln n, e_x, e_y)$ of the stored orbit
from a period in days, an eccentricity and a time of periapsis in days. `disk_to_plane` turns
$(e_x, e_y)$ into the $(u_x, u_y)$ of `ThieleInnesChart`.

## What to pick

The list above is the choice. In short, report with `ClassicalChart`, sample with
`EccentricityVectorChart`, and switch to `FrameChart` for face-on orbits or an isotropic
population.

[The fitting guide](https://photomancy.readthedocs.io/en/latest/how-to/fit_ready_orbits.html) takes `EccentricityVectorChart` and builds
a differentiable log density from it.
