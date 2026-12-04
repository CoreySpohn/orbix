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

# Using orbix with skyscapes

An orbit says where a planet is. It does not say how bright the planet is, how bright its star
is, or how much dust is in the way, and those are what an exposure-time estimate or an image
simulator needs. Two libraries divide the job so that neither one does the other's work.
[skyscapes](https://skyscapes.readthedocs.io) holds what is on the sky, and orbix holds where
it is. This page shows the boundary: what each side owns, the one object that crosses it, and
the quantities that travel with it.

## What each library owns

**orbix** owns where things are.

- The orbits of the star and its planets, in the frame of {doc}`conventions`.
- The projection of those orbits onto the sky: offsets, separations, position angles.
- The angle between star, planet and observer, the phase angle $\beta$.
- The observatory: an L2 halo orbit, keepout zones, and the direction of a target in
  ecliptic coordinates.

**skyscapes** owns what is there.

- The star: its brightness and spectrum.
- The planets: how a planet reflects and emits light at a given phase angle and distance from
  its star.
- Disks, the local zodiacal light and background sources.
- The `skyscapes.Scene` that composes them.

The line between them is that orbix never knows a flux, and skyscapes never solves an orbit.

## The same system on both sides

The system used across these docs is a Sun-like star at 10 pc with an Earth-like planet at
1 AU, tilted 60 degrees. In orbix it is a `System`. We solve it at five times and read the
quantities that a brightness model needs.

```{code-cell} ipython3
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch

from orbix.observatory import ecliptic_pointing
from orbix.system import Body, SkyFrame, System

frame = SkyFrame(10.0, epoch=Epoch(jd1=2461041.0, jd2=0.5), ra_deg=150.0, dec_deg=20.0)
system = System.from_classical(
    Body(1.0),
    Body([3.0e-6]),
    frame,
    a_AU=[1.0],
    e=[0.0167],
    i_rad=[np.deg2rad(60.0)],
    W_rad=[0.0],
    w_rad=[0.0],
    M0_rad=[0.0],
)
time_d = jnp.linspace(0.0, 365.25, 5)
ephemeris = system.solve(time_d)
print("time [d]:               ", np.asarray(time_d).round(1))
print("phase angle [deg]:      ", np.rad2deg(np.asarray(ephemeris.phase_angle_rad(1))).round(1))
print("star-planet distance [AU]:", np.asarray(ephemeris.distance_AU(1)).round(4))
print("separation [arcsec]:    ", np.asarray(ephemeris.separation_arcsec(1)).round(4))
```

```{code-cell} ipython3
import hwostyle
import matplotlib
import matplotlib.pyplot as plt

hwostyle.use("light")
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

Here are the same three quantities through the year, with the five times above as dots.

```{code-cell} ipython3
t_dense = jnp.linspace(0.0, 365.25, 200)
dense = system.solve(t_dense)
curves = (
    ("Phase angle\n[deg]", jnp.rad2deg(dense.phase_angle_rad(1)),
     np.rad2deg(np.asarray(ephemeris.phase_angle_rad(1))), hwostyle.palette.pink),
    ("Star-planet\ndistance [AU]", dense.distance_AU(1),
     np.asarray(ephemeris.distance_AU(1)), hwostyle.palette.purple),
    ("Separation\n[arcsec]", dense.separation_arcsec(1),
     np.asarray(ephemeris.separation_arcsec(1)), hwostyle.palette.cyan),
)
fig, axes = plt.subplots(3, 1, figsize=(6.0, 5.4), layout="constrained", sharex=True)
for ax, (label, values, samples, color) in zip(axes, curves):
    ax.plot(t_dense, values, color=color)
    ax.plot(time_d, samples, "o", color=color, mec="black", ms=6)
    ax.set_ylabel(label)
axes[-1].set_xlabel("Time [d]");
```

A reflecting planet's brightness, relative to its star, depends on two of these numbers: the
phase angle, which sets how much of the lit face we see, and the distance from the star, which
sets how much light falls on it. The separation says where on the image the planet lands,
and so how much of its light a coronagraph lets through. All three come from the orbit.

## What crosses

A `skyscapes.Scene` is built from the same masses, elements and distance as the `System` above,
and it holds that system in its `dynamics` attribute. The call below is a sketch and is not run.

```python notest
from skyscapes import Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet

star = BlackbodyStar(
    teff_K=5772.0, radius_m=6.957e8
)  # the Sun: temperature, radius in metres
earth = Planet(
    jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3]))
)  # 1 Earth radius, albedo 0.3
scene = Scene.from_classical(
    star,
    earth,
    star_mass_Msun=1.0,
    planet_mass_Msun=3e-6,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=jnp.deg2rad(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
)
scene.dynamics  # an orbix.system.System, built from the same elements
scene.contrasts(550.0, time_d)  # at 550 nm: the planet-to-star flux ratio at each time
```

Everything the scene says about geometry is read from `scene.dynamics`, so its numbers are the
ones printed above: `scene.positions(time_d)` returns the east and north offsets in arcseconds, as
`Ephemeris.offset_arcsec` does, in the frame of {doc}`conventions`, and `scene.ephemeris(time_d)` is
the `Ephemeris` itself. The quantities that cross are these.

| orbix quantity | What it is | Where skyscapes uses it |
|---|---|---|
| (east, north, away) position, AU | where each body is, relative to the star or the barycenter | `scene.positions`, as east and north offsets in arcseconds, and the sky position handed to an image simulator |
| Phase angle $\beta$ | star-planet-observer angle at the planet, zero at full phase | the planet's physical model, through `scene.contrasts` and `scene.planet_flux_densities` |
| Star-planet distance $r$ | length of the star-planet vector, AU | the same model, which scales the planet's light by $1/r^2$ |
| Separation | projected distance from the star, arcsec | an image simulator, which places the planet on the detector and applies the coronagraph's response at that separation |
| Ecliptic latitude and helioecliptic longitude | where the target lies above the ecliptic, and how far from the Sun along it | the local zodiacal-light models |

The first four are properties of the orbit and arrive through `scene.dynamics`. The last is a
property of the observatory, and it travels the other way: orbix computes it, and skyscapes asks
for it. We compute it for the target of this system, which we placed at a right ascension of 150
degrees and a declination of 20 degrees.

```{code-cell} ipython3
days = jnp.array([0.0, 91.0, 182.0])
ecliptic_latitude, helioecliptic_longitude = ecliptic_pointing(
    frame.ra_deg, frame.dec_deg, frame.epoch, days
)
print("day:                       ", np.asarray(days))
print("ecliptic latitude [deg]:   ", np.asarray(ecliptic_latitude).round(1))
print("helioecliptic longitude [deg]:", np.asarray(helioecliptic_longitude).round(1))
```

Here are both angles through a full year, with the three days above as dots.

```{code-cell} ipython3
year_d = jnp.linspace(0.0, 365.0, 400)
lat_year, lon_year = ecliptic_pointing(frame.ra_deg, frame.dec_deg, frame.epoch, year_d)
lon_line = np.asarray(lon_year).copy()
lon_line[1:][np.abs(np.diff(lon_line)) > 180.0] = np.nan  # break the line where it wraps
fig, (ax_lat, ax_lon) = plt.subplots(2, 1, figsize=(6.0, 4.2), layout="constrained", sharex=True)
ax_lat.plot(year_d, np.broadcast_to(lat_year, year_d.shape), color=hwostyle.palette.cyan)
ax_lat.plot(days, np.broadcast_to(ecliptic_latitude, days.shape), "o", color=hwostyle.palette.cyan, mec="black", ms=6)
ax_lon.plot(year_d, lon_line, color=hwostyle.palette.pink)
ax_lon.plot(days, helioecliptic_longitude, "o", color=hwostyle.palette.pink, mec="black", ms=6)
ax_lat.set_ylabel("Ecliptic latitude [deg]")
ax_lat.set_ylim(float(lat_year.mean()) - 10.0, float(lat_year.mean()) + 10.0)
ax_lon.set_ylabel("Helioecliptic\nlongitude [deg]")
ax_lon.set_xlabel("Time [d]");
```

The latitude is a single number, because the target does not move on the sky. The
longitude is measured from the Sun, and the Sun moves round the ecliptic through the year, so the
longitude does. The zodiacal light depends on both, which is why the observatory page,
{doc}`../how-to/observatory`, computes it.

## Where to go next

The skyscapes tutorial
[A planetary system over an observing season](https://skyscapes.readthedocs.io/en/latest/tutorials/system_through_time.html)
builds the scene sketched above, then follows the planet's sky position, phase angle and
contrast through a year, and uses this page's orbit on its side of the boundary. The skyscapes
explanation
[what a scene holds](https://skyscapes.readthedocs.io/en/latest/explanation/the_scene.html)
describes how a scene composes its sources with a `System`.

- {doc}`conventions` for the frame and the phase angle, which the scene uses unchanged.
- {doc}`../how-to/observatory` for the observatory geometry behind the last row of the table.
