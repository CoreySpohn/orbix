---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Plot orbits, fans and movies

`orbix.viz` turns an orbit into a figure in one call. It is installed with the `viz` extra
(`pip install 'orbix[viz]'`) and built on eyepiece. Each function draws into an axes you
give it, or into a new figure, and returns an object that holds every artist it drew. Style
comes from hwostyle at call time.

Start by activating a style, importing the plotting module, and naming one color per
planet. `SourceStyles` hands out the colors, so a planet keeps its color in every panel.
`styles[name]` is the style of one planet: a mapping whose `"color"` entry is its color.
`plot_orbit` takes such an entry, or a bare color, as `style=`. The sky functions take no
`style`. They color each track by its source, the name given in `source_ids`, and tracks with
the same name share a color. The colors are those of `profile`, an
`eyepiece.style.RenderProfile`, which is a snapshot of the active style when you pass none.
`cast`, an `eyepiece.style.SourceCast`, assigns them to the names, by default in the order in
which the names first appear. The sky cells below therefore replace the `colors` of the
profile with the colors that `styles` holds for the planets, in the order of `source_ids`.

```{code-cell} ipython3
import hwostyle
import matplotlib
import jax.numpy as jnp
import numpy as np
from dataclasses import replace
import eyepiece as ep

from orbix.system import Body, FrameOrbit, SkyFrame, System, offset_arcsec
from hwoutils.constants import G, Msun2kg
from orbix import viz

hwostyle.use("light")

styles = ep.style.SourceStyles(["planet b", "planet c", "planet d"])
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 160
```

## One orbit on the sky

`plot_sky_track` propagates an orbit and draws its sky-plane track in arcseconds, with the
star at the origin and an equal aspect so the ellipse is not distorted. The x axis is the
east offset and increases to the left, as on the sky, and the y axis is the north offset.
These are the first two components of the {doc}`../explanation/conventions`. The functions
that draw the sky plane share one preparation step that propagates the orbit once; the
{doc}`prepared_sky_tracks` page uses it directly for a still, a strip and a movie from one
set of tracks.

```{code-cell} ipython3
MU = G * Msun2kg  # G is in AU^3 kg^-1 d^-2, so MU is in AU^3/d^2

# The elements are named because the posterior fan below is built around this orbit.
A_AU, ECC, INC_RAD = 1.3, 0.31, 1.05
BIG_OMEGA_RAD, SMALL_OMEGA_RAD, M0_RAD = 2.3, -0.7, 0.4
T0_D = 0.0  # float days from the chosen epoch

# Kepler's third law for a solar-mass star, so the track spans exactly one
# period and the ellipse closes instead of stopping in mid-air.
PERIOD_D = 2 * np.pi * np.sqrt(A_AU**3 / MU)
PERIAPSIS_D = T0_D - M0_RAD * PERIOD_D / (2.0 * np.pi)

orbit = FrameOrbit.from_classical(
    a_AU=A_AU,
    e=ECC,
    W_rad=BIG_OMEGA_RAD,
    i_rad=INC_RAD,
    w_rad=SMALL_OMEGA_RAD,
    M0_rad=M0_RAD,
    mu_AU3_per_d2=MU,
    epoch_d=T0_D,
)
time_d = jnp.linspace(T0_D, T0_D + PERIOD_D, 240)

# Three near-coplanar planets for the 3D views, as in a real planetary system. Their
# inclinations are small (7 to 16 degrees), so the orbits read as nested ellipses.
PLANETS = ["planet b", "planet c", "planet d"]
SYS_A_AU = np.array([0.72, 1.30, 2.35])
SYS_ECC = np.array([0.05, 0.21, 0.40])
SYS_BIG_OMEGA = np.array([2.20, 2.35, 2.50])
SYS_INC = np.array([0.12, 0.20, 0.28])
SYS_SMALL_OMEGA = np.array([-0.40, -0.70, 0.90])
SYS_M0 = np.array([0.00, 2.10, 4.30])

system = System.from_classical(
    Body(1.0),
    Body(np.zeros(3)),
    SkyFrame(10.0),
    a_AU=SYS_A_AU,
    e=SYS_ECC,
    W_rad=SYS_BIG_OMEGA,
    i_rad=SYS_INC,
    w_rad=SYS_SMALL_OMEGA,
    M0_rad=SYS_M0,
    epoch_d=T0_D,
)

# The same three planets one at a time. plot_orbit applies one style to every track it
# is handed, so a planet gets its own color through its own call.
one_planet = [
    FrameOrbit.from_classical(
        a_AU=SYS_A_AU[k : k + 1],
        e=SYS_ECC[k : k + 1],
        W_rad=SYS_BIG_OMEGA[k : k + 1],
        i_rad=SYS_INC[k : k + 1],
        w_rad=SYS_SMALL_OMEGA[k : k + 1],
        M0_rad=SYS_M0[k : k + 1],
        mu_AU3_per_d2=MU,
        epoch_d=T0_D,
    )
    for k in range(3)
]

OUTER_PERIOD_D = 2 * np.pi * np.sqrt(SYS_A_AU[-1] ** 3 / MU)
t_system = jnp.linspace(T0_D, T0_D + OUTER_PERIOD_D, 240)

result = viz.plot_sky_track(
    orbit,
    time_d=time_d,
    dist_pc=10.0,
    source_ids="planet b",
    profile=replace(ep.style.snapshot_profile(), colors=(styles["planet b"]["color"],)),
    iwa_arcsec=0.06,
)
```

The shaded disk is the inner working angle: the smallest angle from the star at which a
coronagraph can still detect a planet, drawn here in the same arcsecond units as the track.

## A posterior fan

A `(K,)`-batched orbit draws as a fan of candidate tracks. Optional per-track weights fade the
less likely ones, and the weights here are equal, so every track has the same strength.
`FrameOrbit.from_classical` broadcasts the sampled elements into a batch. The sampled
periods set the semi-major axes through the gravitational parameter.

```{code-cell} ipython3
rng = np.random.default_rng(7)

# Three fake measurements: points on the orbit above, perturbed by the measurement error.
SIGMA_ARCSEC = 0.008
t_obs = T0_D + np.array([70.0, 250.0, 430.0])
east_true, north_true = offset_arcsec(orbit.at(t_obs)[0], 10.0)
# Observations are (xy, xerr, yerr): positions shaped (P, 2) and one-sigma errors.
epochs = (
    np.column_stack(
        [
            np.asarray(east_true) + SIGMA_ARCSEC * rng.standard_normal(3),
            np.asarray(north_true) + SIGMA_ARCSEC * rng.standard_normal(3),
        ]
    ),
    np.full(3, SIGMA_ARCSEC),
    np.full(3, SIGMA_ARCSEC),
)

K = 40
periods_d = PERIOD_D * (1.0 + 0.04 * rng.standard_normal(K))
periapsis_d = PERIAPSIS_D + 12.0 * rng.standard_normal(K)
fan = FrameOrbit.from_classical(
    a_AU=(MU * (periods_d / (2 * np.pi)) ** 2) ** (1 / 3),
    e=np.clip(ECC + 0.04 * rng.standard_normal(K), 0.0, 0.9),
    i_rad=np.arccos(np.clip(np.cos(INC_RAD) + 0.06 * rng.standard_normal(K), -1, 1)),
    W_rad=BIG_OMEGA_RAD + 0.08 * rng.standard_normal(K),
    w_rad=SMALL_OMEGA_RAD + 0.15 * rng.standard_normal(K),
    M0_rad=2 * np.pi * (T0_D - periapsis_d) / periods_d,
    mu_AU3_per_d2=MU,
    epoch_d=T0_D,
)
result = viz.plot_sky_track(
    fan,
    time_d=time_d,
    dist_pc=10.0,
    source_ids="planet b",
    profile=replace(ep.style.snapshot_profile(), colors=(styles["planet b"]["color"],)),
    weights=np.full(K, 1 / K),
    iwa_arcsec=0.06,
    observations=epochs,
)
```

Every function that accepts an orbit also accepts bare arrays, so tracks loaded from a file
draw the same way: `viz.plot_sky_track((east, north))`.

## The orbit in three dimensions

The 3D axes show the (east, north, away) components of the {doc}`../explanation/conventions`
directly. Looking along the line of sight from the observer, which is `elev=-90, azim=90`,
shows east to the left and north up, matching the sky panel.

`plot_orbit` draws the star-centric orbit in AU, dashed, with the half nearer to the camera
solid. It takes the text color, or that of a source through `style=`.
Set the camera before calling it, because the depth cue on a still is baked from the camera
at call time. `marks` adds the exact periapsis (a diamond) and the line of nodes (triangles
where each orbit pierces the sky plane). It needs a Kepler ellipse: a `FrameOrbit`, a `System`
with one planet, or a `System` whose planets are all massless. For bare positions, or for a
`System` with more than one planet of which any has mass, `marks` raises a ValueError. The
same holds for `marks` in `animate_orbit` with `kind="3d"`.

The next figure draws the three-planet system beside the same system on the sky. A `System`
takes its distance from its `SkyFrame`; `dist_pc` is for a `FrameOrbit` and has no effect on a
`System`. Each planet
keeps its colour in both panels: the outer yellow ring at 2.35 AU on the left is the yellow ring
reaching about 0.3 arcsec on the right. The 3D camera here looks nearly along the line of sight,
`elev=-70, azim=90`, tipped 20 degrees off it so that the near half of each orbit can still be told
from the far half. East is then to the left and north up, as in the sky panel, and each ellipse
on the left can be matched to the one on the right. The away axis points almost at the viewer, so
its ticks are left off. The default view of Matplotlib sits 63 degrees off the normals of these
orbits, which squashes each ellipse to under half its width.

```{code-cell} ipython3
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

fig = plt.figure(figsize=(7.2, 3.4), layout="constrained")
gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.0])
ax3d = fig.add_subplot(gs[0], projection="3d")
ax3d.view_init(elev=-70.0, azim=90.0)
axsky = fig.add_subplot(gs[1])

for name, planet in zip(PLANETS, one_planet):
    viz.plot_orbit(
        planet,
        time_d=t_system,
        ax=ax3d,
        style=styles[name],
        marks={"periapsis"},
    )

# plot_orbit sizes the 3D box as a cube, which leaves a flat system mostly empty height.
# Shrinking the z limit and the box aspect by the same factor fills the frame and keeps
# the scale equal on all three axes.
z_half = 1.15 * float(
    np.max(np.abs(np.asarray(system.solve(t_system).position_AU)[1:, :, 2]))
)
xy_half = ax3d.get_xlim()[1]
ax3d.set_zlim(-z_half, z_half)
ax3d.set_box_aspect((1.0, 1.0, z_half / xy_half))
# Nearly along the line of sight, the away axis is foreshortened and its labels crowd.
ax3d.set_zticks([])
ax3d.set_zlabel("")
ax3d.set_title("plot_orbit: star-centric, AU", pad=26)

viz.plot_sky_track(
    system,
    time_d=t_system,
    ax=axsky,
    source_ids=PLANETS,
    profile=replace(
        ep.style.snapshot_profile(),
        colors=tuple(styles[name]["color"] for name in PLANETS),
        stroke_width_pt=1.8,
    ),
    iwa_arcsec=0.06,
)
axsky.set_title("plot_sky_track: as seen from Earth")
axsky.legend(
    handles=[
        Line2D([], [], color=styles[n]["color"], lw=2.5, label=n) for n in PLANETS
    ],
    loc="lower left",
    frameon=False,
    fontsize=9,
);
```

## Animation

`animate_orbit` returns a lazy `eyepiece.render.Animation`. Nothing renders until you ask for
a sink, and one animation can go to several sinks in one pass
(`.save("orbit.mp4", "orbit.gif")`). The 3D defaults draw dim paths, a moving dot
per orbit that swells on the near side of its trajectory, and a 40 degree sweep around a
cone at 55 degrees from the orbit normal (`rotate="auto"`), in which azimuth and elevation
both change. `rotate` also takes a dict of `(start_deg, stop_deg)` pairs and holds any axis
you leave out, so the call below sweeps azimuth alone. `None` holds the camera still.

Place the sweep with care. The projected area of a planar ellipse goes as the cosine of the
angle between the line of sight and the orbit normal, so an azimuth window that changes that
angle changes the drawn size, and the orbits look like they inflate instead of turning. We
measure it for the middle planet over the 40 degree window used below, at elevation 46, once
centered on the azimuth where that angle is largest and once a quarter turn away.

```{code-cell} ipython3
f_axis, g_axis = np.asarray(one_planet[1].plane_basis())[0].T
normal = np.cross(f_axis, g_axis)
normal /= np.linalg.norm(normal)


def drawn_size_ratio(azim_start_deg):
    azim = np.deg2rad(azim_start_deg + np.linspace(0.0, 40.0, 200))
    elev = np.deg2rad(46.0)
    camera = np.stack(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev) * np.ones_like(azim)],
        axis=1,
    )
    area = np.abs(camera @ normal)
    return area.max() / area.min()


print(f"window used below (azimuth -150 to -110): {drawn_size_ratio(-150.0):.2f} times")
print(f"window a quarter turn away:               {drawn_size_ratio(-60.0):.2f} times")
```

The first window holds the drawn size nearly fixed and the second changes it by about a seventh.
Elevation 46 keeps the camera between about 32 and 56 degrees off the normal for this planet, far
enough from face-on that the depth cue still reads.

The `history` argument controls the trail. `"all"` accumulates from the first epoch, an
integer keeps a trailing window, and `"none"` moves the head markers alone
(`prepare_sky_track` takes `None` for this and refuses `"none"`). The base marker
size is the anchor the depth cue swells around, and `size_by_radius` maps planet radii in
Earth radii onto marker diameters. With `kind="sky"`, `animate_orbit` animates the sky-plane
track instead, played in physical time from the prepared sequence described in
{doc}`prepared_sky_tracks`. The 3D-only arguments `style`, `base_ms`, `marks` and a `rotate`
dict raise a ValueError with `kind="sky"`, so the call below needs them removed first. The
sky-only arguments `source_ids`, `observations`, `iwa_arcsec`, `run_time`, `cast` and
`profile` raise a ValueError with `kind="3d"`.

```{code-cell} ipython3
from IPython.display import HTML

t_anim = jnp.linspace(T0_D, T0_D + OUTER_PERIOD_D, 72)

anim = viz.animate_orbit(
    system,
    time_d=t_anim,
    kind="3d",
    history="none",
    base_ms=viz.size_by_radius([1.0, 3.9, 11.2]),
    fps=15,
    rotate={"azim": (-150.0, -110.0), "elev": (46.0, 46.0)},
)
HTML(anim.jshtml(dpi=130))
```
