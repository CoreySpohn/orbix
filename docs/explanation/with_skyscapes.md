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

orbix and [skyscapes](https://skyscapes.readthedocs.io) divide one job. orbix owns where
things are: orbits, the geometry of the sky they project onto, and the observatory that
looks at them. skyscapes owns what is there: the star, the planets' brightness, disks and
the zodiacal light. A `skyscapes.Scene` holds an `orbix.system.System`, and every position,
phase angle and separation it reports is read from that system.

## The hand-off

Two things cross from orbix into a scene.

- The orbits. A scene is built from the same masses, elements and distance as the
  `System` of the {doc}`../tutorials/first_orbit`, and `scene.dynamics` is that
  `System`. Positions come out in the (east, north, away) frame of the
  {doc}`conventions`, in AU, and the scene turns them into arcseconds at the system's
  distance.
- The phase angle. A planet's brightness depends on the star-planet-observer angle
  $\beta$. skyscapes reads it from the `Ephemeris`, with the sign convention of
  {doc}`conventions`: zero at full phase, $\pi$ at new phase.

The observatory crosses in the other direction. The zodiacal light models of skyscapes
take the ecliptic latitude and helioecliptic longitude of the target, which
`orbix.observatory.ecliptic_pointing` computes, as shown in {doc}`../how-to/observatory`.

## The same system on both sides

The system used across these docs is a Sun-like star at 10 pc with an Earth-like planet at
1 AU, tilted 60 degrees. In orbix it is a `System`, and we read the phase angle from its
`Ephemeris`.

```{code-cell} ipython3
import jax.numpy as jnp
import numpy as np

from orbix.system import Body, SkyFrame, System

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
ephemeris = system.solve(jnp.linspace(0.0, 365.25, 5))
print(np.rad2deg(np.asarray(ephemeris.phase_angle_rad(1))).round(1))
```

In skyscapes the same elements build a `Scene`, and the scene's `dynamics` is a `System`
like the one above. The tutorial
[A planetary system over an observing season](https://skyscapes.readthedocs.io/en/latest/tutorials/system_through_time.html)
builds that scene and then follows its sky position, phase angle and flux over a year.

## Where to read next

- {doc}`conventions` for the frame and angles the scene uses unchanged.
- The skyscapes
  [Scene](https://skyscapes.readthedocs.io/en/latest/explanation/the_scene.html)
  explanation for how a scene composes sources with a `System`.
