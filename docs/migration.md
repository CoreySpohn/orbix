# Migrating from 4.x to 5.0

orbix 5.0 changes the order of raw state rows, corrects the sky axes of
`position_arcsec`, and moves several modules to other libraries.

## Raw state row order

* Raw `propagate` rows are now (east, north, away), right-handed, instead
  of (north, east, away). Positions are in AU and velocities use the same
  order in AU/day. The same row order applies to the exported helpers
  `AB_matrices`, `AB_matrices_reduced`, `single_r`, `single_r_v`,
  `system_r` and `system_r_v`. `position_arcsec` keeps its (ra, dec) return
  order, but the two numbers swap relative to 2.x: the first now holds the
  east offset and the second the north offset, where 2.x put the north offset
  first (see Sky positions). `state_vector_to_keplerian` now expects both
  position and velocity in (east, north, away) order. Swap the first two
  components of stored raw states before passing them to the new API.
  Orbital elements and the z sign are unchanged: dz/dt is the body's
  radial velocity relative to the star, positive receding. Phase angle
  is denoted beta, with cos(beta) = z/r; alpha denotes angular separation.
  The 3D orbit view now agrees with the sky panel when viewed from -z.

## Sky positions

* `position_arcsec` now returns (Delta alpha*, Delta Dec) = (east, north),
  where Delta alpha* = Delta RA cos Dec. Earlier releases returned these
  swapped, reflecting the sky about the diagonal; earlier sky outputs and
  anything fitted against them followed that old convention. The phase-angle
  documentation now states that z points away from the observer and the
  returned angle is the standard star-planet-observer phase angle beta.
  The phase-angle numbers are unchanged; the raw row-order change is
  described above. Published elements (standard convention) now give the correct
  sky positions; elements fitted against earlier `position_arcsec` outputs
  convert by i' = 180 deg - i, Omega' = (90 deg - Omega) mod 360, with a, e,
  omega and the epoch terms unchanged. Rerun figures drawn from
  `position_arcsec`.

## Removed and moved

* Orbit fitting (the `fitting` module and its `numpyro` extra) moved to photomancy.
* `Planets`/`System`/`Star` and the EXOSIMS integration moved to exosims-plugins.
* Zodiacal photometry moved to skyscapes.
* `quasi_random` (the vendored Roberts quasi-random sequence) moved to photomancy.
* The broken predict/pdet functions and the `discrete_e` factory were removed
  (they did not work correctly and had no working callers).

# Migrating from 5.0 to 6.0

* The Kepler solvers (`Markley`, `Halley`, `Grid`, `AbstractKeplerSolver`) and the
  non-singular `kepler` function are no longer re-exported by `orbix.system`.
  Import them from `orbix.kepler`.
* `orbix.system.line_of_sight_branch` is `line_of_sight_sheet`, and
  `sky_block_to_frame(..., branch=)` takes `sheet=`.
* The solar gravitational parameter `GM_SUN_AU3_PER_D2` lives in
  `hwoutils.constants`.
* `Observatory` no longer has `overhead_multi`, `overhead_fixed_s`, `stability_fact`
  or `temperature_K`. Overheads belong to the survey simulator, the speckle
  stability factor is `optixstuff.PostProcessing.speckle_residual_fraction`, and the
  telescope temperature is `optixstuff.WarmEmission` on the instrument.
* The observatory takes sky angles in degrees. `body_angle(obs_pos, body_pos,
  ra_rad, dec_rad, mjd)` is `body_angle_deg(obs_pos, body_pos, ra_deg, dec_deg)`, and
  `is_observable` takes `ra_deg` and `dec_deg`.

# Migrating from 6.0 to 7.0

* `orbix.observatory.Observatory` is `orbix.observatory.Spacecraft`, and its module is
  `orbix.observatory.spacecraft` (the old module path no longer imports). Fields, defaults and
  methods are unchanged; replace the name in imports and constructors, for example
  `Spacecraft(orbit=orbit, sun_keepout_min_deg=45.0)`. `Observability` is imported from
  `orbix.observatory`. The subpackage keeps the name `orbix.observatory`.
  `optixstuff.Observatory` is the hardware model of the stack and is unrelated.
  The change gives the stack one class named `Observatory`.
* `Spacecraft.keepout_min_deg` and `keepout_max_deg` are renamed `sun_keepout_min_deg`
  and `sun_keepout_max_deg`, since they limit the angle to the Sun. The old keywords are
  removed without aliases: `Spacecraft(orbit=orbit, keepout_min_deg=45.0)` becomes
  `Spacecraft(orbit=orbit, sun_keepout_min_deg=45.0)`.
* `ObservatoryL2Halo` is `orbix.observatory.L2HaloObserver`, a subclass of the new
  `AbstractObserver`. The old name still imports from `orbix.observatory` with a
  `DeprecationWarning` and will be removed in the next major release. It gains
  `position_AU(epoch, time_d)`, and its `position_ecliptic(epoch, time_d)` is renamed
  `position_ecliptic_AU(epoch, time_d)`, which accepts any shape of `time_d` and returns
  shape `time_d.shape + (3,)`; the unit suffix matches every other position in orbix.
* An observer is a trajectory with one abstract method, `position_AU(epoch, time_d)`: the
  position relative to the solar system barycentre on the ICRS axes, in AU, shape
  `time_d.shape + (3,)`. `position_ecliptic_AU` and `solar_elongation_deg` are methods of
  every `AbstractObserver`: the heliocentric ecliptic position is `position_AU` less the
  Sun's barycentric offset, rotated to the J2000 ecliptic. `L2HaloObserver` keeps its
  closed form for both. `GeocentricObserver()` is the Earth of the Vallado ephemeris,
  `L2HaloObserver` the halo orbit, and `PrecomputedObserver(times_d, positions_AU,
  epoch=...)` a tabulated mission ephemeris (pre-release builds named the arguments
  `time_d` and `position_AU`). `sun_position_barycentric_AU(epoch, time_d)` is the Sun's
  offset from the barycentre that every observer includes (pre-release builds named it
  `sun_position_barycentric`). For tests of code that consumes an observer,
  `orbix.testing.FixedObserver(at_AU)` holds one barycentric position at every time.
* `orbix.observatory.solar_system.earth_position_equatorial` is
  `earth_position_equatorial_AU`, so the unit is in the name; its arguments and result are
  unchanged.
* The parallax reads are new in 7.0, so 6.0 code has nothing to migrate for them; the
  `parallax_factor_au` spelling, its `epoch` and `time_d` arguments and the `observer_AU=`
  keyword appeared only in pre-release builds. `parallax_factor_AU(ra_deg, dec_deg,
  observer_AU)` is a pure projection of a given barycentric position, and
  `SkyFrame.parallax_factor(time_d, observer)` takes a required observer and asks it for
  the position at the frame's own epoch, so every parallax names the trajectory that saw
  it. `GeocentricObserver()` gives the Earth; its positions include the barycentric offset
  of the Sun, up to about 0.01 AU.
* `Spacecraft.orbit` is any `AbstractObserver`. The keepout geometry takes the heliocentric
  position from the observer's barycentric one.
* `Spacecraft.is_observable_at` and `Spacecraft.observability` raise `ValueError` when a
  concrete time lies outside a tabulated orbit (`PrecomputedObserver`), instead of
  returning not observable, because a position outside the table is unknown, not a keepout.
  Traced times and a traced orbit are not checked; check the times on the host with
  `orbit.require_covers(epoch, times, what)` before tracing.
* `SkyFrame.dist_pc`, `ra_deg` and `dec_deg` are floating leaves at the working precision,
  so one sky frame has one dtype; an integer distance such as `SkyFrame(10)` was an integer
  array and is now a float.

```text
# 6.0
from orbix.observatory import Observatory, ObservatoryL2Halo

orbit = ObservatoryL2Halo.from_default()
observatory = Observatory(orbit=orbit, keepout_min_deg=45.0)
```

```python
import jax.numpy as jnp

from orbix.observatory import GeocentricObserver, L2HaloObserver, Spacecraft
from orbix.system import SkyFrame

orbit = L2HaloObserver.from_default()
spacecraft = Spacecraft(orbit=orbit, sun_keepout_min_deg=45.0)

# New in 7.0: a parallax read names its observer.
frame = SkyFrame(10.0, ra_deg=120.0, dec_deg=-30.0)
p_east, p_north = frame.parallax_factor(jnp.array([0.0, 91.0]), GeocentricObserver())
```

The observer's ecliptic position and the Sun's offset carry the unit in their names:

```text
# 6.0
position = orbit.position_ecliptic(epoch, 10.0)
```

```python
import jax.numpy as jnp
from hwoutils.epoch import Epoch

from orbix.observatory import L2HaloObserver, sun_position_barycentric_AU

orbit = L2HaloObserver.from_default()
epoch = Epoch(2451545.0)
times = jnp.array([0.0, 10.0])
position = orbit.position_ecliptic_AU(epoch, times)  # shape (2, 3)
sun = sun_position_barycentric_AU(epoch, times)
```

## Unused `FrameOrbit` methods are removed

* `FrameOrbit.in_plane_each` and `FrameOrbit.to_periapsis_elements` are removed; nothing in the stack called them. For the paired position and rate use `FrameOrbit.at_each` and multiply by `plane_basis()`, or call `plane_coordinates` on a time array. To read periapsis elements back, use `to_classical()` and take `cos(i_rad)`, `cos(w_rad)` and `sin(w_rad)` from it; the time of periapsis is `epoch_d - M0_rad / n_rad_per_d`.

## Sky-track functions in `orbix.viz`

Earlier releases drew sky tracks directly through `eyepiece.plot.sky_fan`.
`plot_sky_track` and `animate_orbit(kind="sky")` now prepare the tracks first and render
them through eyepiece (see {doc}`how-to/prepared_sky_tracks`), which changes the following
behavior.

- Bare tracks are shaped `(K, T, 2)`, (RA, Dec) last, or given as an
  `(ra, dec)` pair of `(T,)` or `(K, T)` arrays. The earlier `(2, T)` and
  `(K, 2, T)` arrays are no longer read: pass a `(2, T)` array as the pair
  `tuple(tracks)`, and a `(K, 2, T)` array as `np.moveaxis(tracks, 1, 2)`.
- `invert_ra=` is removed. RA always increases to the left.
- `plot_sky_track` returns an `eyepiece.mpl.MplResult`, not a `PlotResult`.
  Track `k`'s line is `result.parts["path/k"]`, and the IWA disk and the
  observations are `result.parts["iwa"]` and `result.parts["observations"]`.
- Bare tracks are in arcsec and get the same RA and Dec offset axis labels
  as propagated orbits.
- A lone track is drawn at opacity 0.80, the top of the shared weight
  mapping, rather than 0.75. Heads carry their track's weight and fade with
  it; the star and the observations carry the top track weight, so they
  stay at full opacity.
- `plot_sky_track` and `animate_orbit(kind="sky")` take the measured offsets as
  `observations=(xy, xerr, yerr)` and the inner working angle as `iwa_arcsec=`;
  the earlier `data=` and `iwa=` keywords are gone. Convert `(ra, dec, err)` by
  hand:

```python
import matplotlib

matplotlib.use("Agg")
import numpy as np
from orbix.viz import plot_sky_track

t = np.linspace(0.0, 6.0, 10)
ra, dec, err = np.cos(t), np.sin(t), np.full(10, 0.05)
result = plot_sky_track(
    (ra, dec),
    observations=(np.column_stack([ra, dec]), err, err),
    iwa_arcsec=0.1,
)
```

- `animate_orbit(kind="sky")` refuses `style=`, `base_ms=`, and `marks=`,
  which apply to `kind="3d"` only; sky colors come from the cast. It needs
  `time_d=` for bare tracks too, because the sample times drive its clock and
  its physical-time playback.
