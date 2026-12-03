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

# How an orbit is stored

We described the Earth analog of the {doc}`../tutorials/first_orbit` by six classical
numbers, but `orbix.system.FrameOrbit` does not store them. It stores a semi-major axis, a
mean motion, an eccentricity vector, a quaternion and an epoch. This page says why, and
shows how to move between the two descriptions.

```{code-cell} ipython3
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import G, Msun2kg

from orbix.system import FrameOrbit

jax.config.update("jax_enable_x64", True)
mu = G * Msun2kg


def orbit_from(W_rad, w_rad, i_rad=np.deg2rad(60.0), e=0.0167):
    """The Earth analog with chosen node, periapsis and inclination."""
    return FrameOrbit.from_classical(
        a_AU=1.0, e=e, i_rad=i_rad, W_rad=W_rad, w_rad=w_rad, M0_rad=0.0, mu_AU3_per_d2=mu
    )


orbit = orbit_from(0.0, 0.0)
print(orbit)
```

## What each field holds

- `a_AU` and `n_rad_per_d` are the size and the rate. Both are stored, tied by Kepler's
  third law for the mass the orbit was built with, so an orbit carries its own mass and
  needs no `mu` to propagate.
- `ex` and `ey` are the eccentricity vector, $e(\cos\varpi, \sin\varpi)$, in the orbit
  plane, with $\varpi$ the longitude of periapsis measured from the axis along which the
  mean longitude is zero at the epoch, not from the node. It is a vector rather than $(e, \omega)$ so that a circular orbit is the
  point $(0, 0)$ and not a place where the direction is undefined.
- `quat` is the orientation of the orbit plane, as a unit quaternion that rotates the
  orbit's own axes into (east, north, away).
- `epoch_d` is the time at which the mean longitude is zero. The phase is therefore not a
  separate field: it is carried by the epoch and the eccentricity vector.

All fields share one batch shape, so a vector of orbits is a `FrameOrbit` with array
fields, and everything below works on a batch.

## Why a quaternion instead of three angles

Three angles describe an orientation, and at some orientations two of them stop being
independent. For a face-on orbit the node and the argument of periapsis only enter as
their sum. Here are two orbits that differ in both angles and not in the plane.

```{code-cell} ipython3
first = orbit_from(0.2, 0.5, i_rad=0.0)
second = orbit_from(0.5, 0.2, i_rad=0.0)
print(first.quat, second.quat)
```

The quaternion is the same, and so is every position the orbit gives. A description that
keeps $\Omega$ and $\omega$ separate has a direction there in which nothing changes,
and a fit over those angles meets it as a ridge. The quaternion names the plane once, and
`FrameOrbit` stays differentiable through it.

```{code-cell} ipython3
def east_at_100_days(W_rad, w_rad):
    return orbit_from(W_rad, w_rad, i_rad=0.0).offsets_arcsec(jnp.array(100.0), 10.0)[0]


d_east_d_node, d_east_d_periapsis = jax.grad(east_at_100_days, argnums=(0, 1))(0.2, 0.5)
print(f"d east / d Omega = {float(d_east_d_node):.4f}, d east / d omega = {float(d_east_d_periapsis):.4f}")
```

The two derivatives are equal and finite: at $i = 0$ the orbit responds to the sum of the
angles only, and the derivatives are still defined.

## Going back to classical elements

`FrameOrbit.from_classical` builds an orbit from elements, and `to_classical` reads them
back. The angles come back as one representative modulo a turn, and for a degenerate
orbit as one of the many equivalent splits.

```{code-cell} ipython3
print(orbit_from(0.5, 0.7).to_classical())
```

The node of 0.5 and the argument of periapsis of 0.7 come back as they went in. An angle
of zero may come back as $2\pi$ or $-0$, since the angles are only defined modulo a turn.

`from_cartesian` and `to_cartesian` do the same for a position and velocity at the epoch,
and `FrameOrbit.period_d` and `FrameOrbit.e` read the derived quantities.

```{code-cell} ipython3
position_AU, velocity_AU_per_d = orbit.to_cartesian()
print("position [AU]:", np.asarray(position_AU))
print("velocity [AU/d]:", np.asarray(velocity_AU_per_d))
print(f"period {float(orbit.period_d):.2f} d")
```

The same reasoning, taken to a fit, is why there are several {doc}`charts`: a fit
needs coordinates, and each way of naming an orbit has places where it fails.
