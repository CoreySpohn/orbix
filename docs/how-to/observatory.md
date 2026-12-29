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

# Check when a target can be observed from L2

A telescope at the Sun-Earth L2 point cannot point at every star on every day. It must
keep the Sun a minimum angle away from its line of sight, and the angle between a target
and the Sun changes through the year. `orbix.observatory` answers two questions about one
target: is it outside the keepout zone at a given time, and for what fraction of an
interval is it. The same module also gives the two angles that the local zodiacal light
depends on.

Times are days from a static `hwoutils.epoch.Epoch`, not absolute dates: a float32
number cannot hold a Julian date to better than the step printed below, while a few hundred
days from a fixed epoch it keeps a resolution of a few seconds. A target is its right ascension and
declination in degrees, J2000.

`Epoch(jd)` takes a Julian date in days. `Epoch(2400000.5, mjd)` takes a modified Julian
date, because the two arguments add up to the Julian date. The Sun, Earth and observatory
positions raise a ValueError for an epoch more than five centuries from J2000.
`Epoch(60000.0)`, a modified Julian date passed as a Julian date, is such an epoch.
No time scale is converted: the positions read every date on the time scale of the epoch.
A UTC time read as TDB is about 69 s off, which moves the Earth about 1.4e-5 AU along its
orbit.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.epoch import Epoch

import eyepiece as ep
from orbix.observatory import L2HaloObserver, Spacecraft, ecliptic_pointing

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

epoch = Epoch(2462502.5)  # 2030-01-01, the day that time_d counts from
targets = {
    "Sirius": (101.287, -16.716),
    "north ecliptic pole": (270.0, 66.56),
}

spacecraft = Spacecraft(
    orbit=L2HaloObserver.from_default(),
    sun_keepout_min_deg=45.0,
    sun_keepout_max_deg=180.0,
)
print("float32 step at a Julian date [d]:", float(np.spacing(np.float32(epoch.jd1 + epoch.jd2))))
print("float32 step at 300 days [s]:", float(np.spacing(np.float32(300.0))) * 86400.0)
```

The minimum Sun angle is 45 degrees here, a value chosen for the example, and there is no
limit on the far side, so the maximum is 180 degrees. A `Spacecraft` built without the two
keywords has the limits 0 and 180 degrees, which keep nothing out: every target is then
reported observable at every time. Set the limits of your telescope.

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

## The spacecraft and its observer

`orbix.observatory.Spacecraft` composes an observer trajectory with the keepout limits.
`orbix.observatory.L2HaloObserver` is the halo orbit around L2. Other observers share
the interface: `GeocentricObserver` is the Earth, and `PrecomputedObserver` is a tabulated
mission ephemeris.

A `PrecomputedObserver` covers only the days of its table. `is_observable_at` and
`observability` raise a ValueError for a concrete time outside that span. A traced time or
a traced observer, as under `jax.jit` or `jax.grad`, is not checked. Outside the table the
position is NaN and the answer is `False`, which does not mean that the target is in the
keepout zone. Check such times first on the host with the observer's `covers` method.

The observer takes the same two arguments everywhere, an epoch and days from it.
`position_ecliptic_AU` returns the heliocentric ecliptic position in AU, the frame of the
keepout geometry, and `position_AU` returns the position relative to the solar system
barycentre on the ICRS axes, the frame of parallax.

```{code-cell} ipython3
print("heliocentric ecliptic [AU]:", spacecraft.orbit.position_ecliptic_AU(epoch, 91.0))
print("barycentric ICRS [AU]:     ", spacecraft.orbit.position_AU(epoch, 91.0))
```

## The keepout is a limit on the solar elongation

The solar elongation is the angle between the Sun and the target as the spacecraft sees
them. The keepout asks that it stay between `sun_keepout_min_deg` and `sun_keepout_max_deg`.
Here is the elongation through the year for two targets, with the forbidden region
shaded.

```{code-cell} ipython3
time_d = jnp.linspace(0.0, 365.25, 200)

fig, ax = plt.subplots(figsize=(6.0, 3.8), layout="constrained")
for name, (ra_deg, dec_deg) in targets.items():
    elongation = jax.vmap(
        lambda t: spacecraft.orbit.solar_elongation_deg(ra_deg, dec_deg, epoch, t)
    )(time_d)
    ax.plot(time_d, elongation, label=name)
ax.axhspan(0.0, float(spacecraft.sun_keepout_min_deg), color="gray", alpha=0.35, label="keepout")
ax.set_xlabel("Time [d]")
ax.set_ylabel("Solar elongation [deg]")
ax.legend(frameon=False, loc="lower right");
```

A target at moderate ecliptic latitude sweeps through a large range of elongations in a
year, and spends part of it inside the shaded keepout. A target at the ecliptic pole is always
about 90 degrees from the Sun, so it is never excluded.

## Ask whether a target is visible

A single time answers "now". Give `is_observable_at` an array of times for a list of
yes-or-no answers.

```{code-cell} ipython3
ra_deg, dec_deg = targets["Sirius"]
quarter_years_d = jnp.array([0.0, 91.0, 182.0, 273.0])
print(spacecraft.is_observable_at(ra_deg, dec_deg, epoch, quarter_years_d))
```

To ask how long the target stays visible, give `observability` an interval. It returns an
`orbix.observatory.Observability` with the sampled decisions and the visible fraction.

```{code-cell} ipython3
for name, (ra_deg, dec_deg) in targets.items():
    window = spacecraft.observability(ra_deg, dec_deg, epoch, 0.0, 365.25, n_samples=73)
    print(f"{name:20s} visible fraction {float(window.fraction):.3f}, "
          f"ever visible {bool(window.any)}, always visible {bool(window.all)}")
```

Here are the stretches of the year for both targets, in color where the target can be observed
and in gray where it is inside the keepout, with the four times above marked by dashed lines.

```{code-cell} ipython3
fig, axes = plt.subplots(2, 1, figsize=(6.0, 2.8), layout="constrained", sharex=True)
for ax, (name, (ra_deg, dec_deg)) in zip(axes, targets.items()):
    visible = spacecraft.is_observable_at(ra_deg, dec_deg, epoch, time_d)
    ax.set_xlim(-8.0, 373.0)
    ep.plot.shade_intervals(np.asarray(time_d), np.asarray(visible), ax=ax, color=hwostyle.palette.cyan)
    ep.plot.shade_intervals(np.asarray(time_d), ~np.asarray(visible), ax=ax, color="gray")
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center")
    for quarter in np.asarray(quarter_years_d):
        ax.axvline(quarter, color="black", lw=1.2, ls="--", zorder=5)
axes[-1].set_xlabel("Time [d]");
```

`observability` samples the interval on a uniform grid and refines every change between
visible and hidden by bisection, so the fraction is accurate to a small part of the grid
spacing. A keepout window narrower than the grid spacing can fall between two samples, so
choose `n_samples` so that the spacing is smaller than the shortest window you care
about. The 73 samples above are one every five days, fine for a keepout that moves over
weeks. Both functions are pure, so `jax.vmap` over targets to score a whole list.

`orbix.observatory.is_observable` is the lower-level check at one position. Its Sun limits
default to 45 and 180 degrees, unlike the 0 and 180 degrees of `Spacecraft`, so the two give
different answers for the same target and time unless the limits are passed. It also takes
Earth keepout limits, 0 and 180 degrees by default, which `Spacecraft` leaves open.

## The zodiacal light angles

The local zodiacal light depends on where the target sits relative to the Sun.
`ecliptic_pointing` returns the ecliptic latitude and the helioecliptic longitude, the
target longitude minus the Sun longitude. They are the two angles the skyscapes zodi
models take.

```{code-cell} ipython3
ra_deg, dec_deg = targets["Sirius"]
latitude_deg, helioecliptic_longitude_deg = ecliptic_pointing(
    ra_deg, dec_deg, epoch, quarter_years_d
)
print("ecliptic latitude [deg]:", latitude_deg)
print("helioecliptic longitude [deg]:", helioecliptic_longitude_deg)
```

Here is the longitude through the year, with the four times above as dots. The line breaks where
the angle wraps from 180 to minus 180 degrees.

```{code-cell} ipython3
dense_d = jnp.linspace(0.0, 365.25, 1000)
_, lon_year = ecliptic_pointing(ra_deg, dec_deg, epoch, dense_d)
wraps = np.nonzero(np.abs(np.diff(np.asarray(lon_year))) > 180.0)[0] + 1
time_line = np.insert(np.asarray(dense_d, dtype=float), wraps, np.nan)
lon_line = np.insert(np.asarray(lon_year, dtype=float), wraps, np.nan)
fig, ax_lon = plt.subplots(figsize=(6.0, 2.8), layout="constrained")
ax_lon.plot(time_line, lon_line, color=hwostyle.palette.pink)
ax_lon.plot(quarter_years_d, helioecliptic_longitude_deg, "o", color=hwostyle.palette.pink,
            mec="black", ms=6)
ax_lon.set_ylabel("Helioecliptic\nlongitude [deg]")
ax_lon.set_xlabel("Time [d]");
```

The latitude of a star does not change, which is why the printout above is enough for it, while the longitude follows the Sun around the
year. Where the longitude is near plus or minus 180 degrees the target is opposite the
Sun. The elongation of the keepout is a different angle from this longitude.
