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

# The viz reference

Every function `orbix.viz` exports, with the smallest call that produces a picture. The page
is organized by function, so it answers "what does this one draw?" The walkthrough that
builds a figure up argument by argument is {doc}`../how-to/plot_orbits`.

Every figure is made from seeded synthetic data and runs when the docs are built, so a
function that stops rendering fails the build.

```{code-cell} ipython3
import hwostyle
import matplotlib
import jax.numpy as jnp
import numpy as np
from dataclasses import replace
import eyepiece as ep
from eyepiece.style import SourceCast

from orbix.system import Body, FrameOrbit, SkyFrame, System, offset_arcsec
from hwoutils.constants import G, Msun2kg
from orbix import viz

hwostyle.use("light")

MU = G * Msun2kg
styles = ep.style.SourceStyles(["planet b", "planet c", "planet d"])

# One eccentric, inclined orbit carries most of this page. Its elements are named
# because the posterior fan below is built around them.
A_AU, ECC, INC_RAD = 1.3, 0.31, 1.05
BIG_OMEGA_RAD, SMALL_OMEGA_RAD, M0_RAD = 2.3, -0.7, 0.4
T0_D = 0.0  # float days from the chosen epoch

# Kepler's third law for a solar-mass star, so the track spans one period and closes.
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

# Three near-coplanar planets for the 3D views. Their inclinations are small (7 to 16
# degrees), so the orbits read as nested ellipses.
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
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 160
```

## `plot_sky_track`

The sky-plane track in arcseconds, with the star at the origin and an equal aspect. East
offset increases to the left, as on the sky, and north is up. The direction and the aspect
are part of the prepared view, not options. `iwa_arcsec` shades the inner working angle a
coronagraph cannot see into. The function labels its axes "RA offset" and "Dec offset", so
the figures here relabel them east and north to match the
{doc}`../explanation/conventions`.

```{code-cell} ipython3
result = viz.plot_sky_track(
    orbit,
    time_d=time_d,
    dist_pc=10.0,
    source_ids="planet b",
    profile=replace(ep.style.snapshot_profile(), colors=(styles["planet b"]["color"],)),
    iwa_arcsec=0.06,
)
result.ax.set_xlabel("east offset [arcsec]")
result.ax.set_ylabel("north offset [arcsec]");
```

The same function draws a `(K,)`-batched orbit as a fan of candidates faded
by weight, which is what a posterior looks like. `observations` overlays
measured epochs as points with error bars, given as `(xy, xerr, yerr)` with
`xy` shaped `(P, 2)`.

```{code-cell} ipython3
rng = np.random.default_rng(11)
# Three fake measurements: points on the orbit above, perturbed by the measurement error.
SIGMA_ARCSEC = 0.008
t_obs = T0_D + np.array([70.0, 250.0, 430.0])
east_true, north_true = offset_arcsec(orbit.at(t_obs)[0], 10.0)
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

# The fan is a posterior scattered around the same orbit.
K = 60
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
weights = rng.dirichlet(np.full(K, 3.0))
result = viz.plot_sky_track(
    fan,
    time_d=time_d,
    dist_pc=10.0,
    source_ids="planet b",
    profile=replace(ep.style.snapshot_profile(), colors=(styles["planet b"]["color"],)),
    weights=weights,
    iwa_arcsec=0.06,
    observations=epochs,
)
result.ax.set_xlabel("east offset [arcsec]")
result.ax.set_ylabel("north offset [arcsec]");
```

Bare arrays work anywhere an orbit does, so tracks loaded from a file draw the same way:
`viz.plot_sky_track((east, north))`.

## `plot_orbit`

Orbit vectors use the right-handed (east, north, away) frame in AU, and velocities share
the frame in AU/day; positive dz/dt means receding. The 3D axes show these components
directly. Looking along the line of sight from the observer, `elev=-90, azim=90`, shows
east to the left and north up, matching the sky panel.

`plot_orbit` draws star-centric orbits in AU. The figure below puts the three-planet system
beside the same system on the sky. Each planet keeps its color in both panels, because the
colors come from one `SourceStyles`: the yellow ring 2.35 AU out on the left is the yellow
ring reaching about 0.3 arcsec on the right. The left panel is the geometry the star sees,
with the outer planet's eccentricity visible as the star sitting off center. The right
panel is the geometry the telescope sees, with the inner working angle that decides what is
observable.

The camera looks down on the system's plane. The default 3D view sits 79 degrees off an
orbit normal like this one, which squashes an ellipse to a fifth of its width, while
`elev=42, azim=-130` is open enough to read and far enough from face-on for the depth cue
to work. `marks` adds the exact periapsis as a diamond in each planet's color.

Set the camera before calling, because the depth cue on a still is baked from the camera at
call time. That is why this page creates the 3D axes by hand.

```{code-cell} ipython3
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

fig = plt.figure(figsize=(11.5, 4.8), layout="constrained")
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
ax3d = fig.add_subplot(gs[0], projection="3d")
ax3d.view_init(elev=42.0, azim=-130.0)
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
ax3d.zaxis.set_major_locator(MaxNLocator(3))
ax3d.set_title("plot_orbit: star-centric, AU")

viz.plot_sky_track(
    system,
    time_d=t_system,
    dist_pc=10.0,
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
axsky.set_xlabel("east offset [arcsec]")
axsky.set_ylabel("north offset [arcsec]")
axsky.legend(
    handles=[
        Line2D([], [], color=styles[n]["color"], lw=2.5, label=n) for n in PLANETS
    ],
    loc="upper left",
    frameon=False,
    fontsize=9,
);
```

## `animate_orbit`

Returns a lazy `eyepiece.render.Animation`. Nothing renders until you ask for a sink, and one
animation feeds several sinks in a single draw pass (`.save("orbit.mp4", "orbit.gif")`).
Here it goes to `jshtml`, which needs no ffmpeg.

`kind="3d"` draws the orbits in AU and `kind="sky"` the sky-plane track. `history` controls
the trail: `"all"` accumulates, an integer keeps a trailing window, and `"none"` moves the
heads alone.

`rotate` controls the camera sweep. A dict of `(start_deg, stop_deg)` pairs gives manual
control, and any axis left out is held, so the call below sweeps azimuth alone with the
elevation pinned. `rotate="auto"` instead travels a cone about the orbit normal at fixed
tilt, which holds the drawn size exactly but moves azimuth and elevation together, and
`None` holds the camera still.

Place the sweep with care. The projected area of a planar ellipse is
`pi * a * b * cos(tilt)`, with the tilt measured to the orbit normal, so an azimuth sweep
that changes the tilt changes the drawn size, and the orbits look like they inflate instead
of turning. This system's normal is only 14 degrees off the rotation axis. A window centered
on that normal's azimuth holds the drawn size to 1.02 times, where a window a quarter turn
away gives 1.18 times. Elevation 46 puts the camera 58 degrees off the normal, far enough
from face-on that the depth cue still reads across the outer planet.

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

## `prepare_sky_view` and `prepare_sky_track`

These two functions sit under `plot_sky_track` and `animate_orbit(kind="sky")`. They
propagate over the whole time grid once, project to arcseconds, and return eyepiece prepared
records rather than a figure. `prepare_sky_view` returns a static `TrackView`.
`prepare_sky_track` returns a `Sequence` whose samples are the propagated epochs, with a
head per track, an optional trail and a clock. `eyepiece.mpl` draws either one. Each element
has a stable ID (`path/<k>`, `head/<k>`, `trail/<k>`, `observations`, `iwa`, `star`,
`clock`), which is how you reach its artist afterwards. {doc}`../how-to/prepared_sky_tracks`
takes one sequence to a still, a strip and a movie.

```{code-cell} ipython3
import eyepiece.mpl as mpl
from eyepiece.style import snapshot_profile
from matplotlib.font_manager import FontProperties

view = viz.prepare_sky_view(
    fan,
    time_d=time_d,
    dist_pc=10.0,
    source_ids="planet b",
    weights=weights,
    observations=epochs,
    iwa_arcsec=0.06,
)
sequence = viz.prepare_sky_track(
    orbit,
    time_d=time_d,
    dist_pc=10.0,
    source_ids="planet b",
    observations=epochs,
    iwa_arcsec=0.06,
    history=60,
)
cast = SourceCast(["planet b"])
# A profile names one font family, so give it the face Matplotlib resolves from the style.
profile = snapshot_profile(
    font_family=FontProperties(family=plt.rcParams["font.sans-serif"]).get_name(),
    text_size_pt=plt.rcParams["font.size"],
    stroke_width_pt=plt.rcParams["lines.linewidth"],
)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), layout="constrained")
mpl.render(view, ax=axes[0], cast=cast, profile=profile)
axes[0].set_title("prepare_sky_view", fontsize=10.5)
mpl.render(sequence.frame(100), ax=axes[1], cast=cast, profile=profile)
axes[1].set_title("prepare_sky_track, frame 100", fontsize=10.5)
for ax in axes:
    ax.set_xlabel("east offset [arcsec]")
    ax.set_ylabel("north offset [arcsec]")
```

## The same plot, different options

Each function above takes the same data and renders it several ways. These panels vary one
argument at a time, so the effect of each shows on its own.

`plot_sky_track` on one posterior fan, one option added per panel:

```{code-cell} ipython3
# Three period-alias families as sources: the renderer colors each track by its source.
aliases = [f"alias {c}" for c in "ABC"] * (len(weights) // 3)
alias_cast = SourceCast(["alias A", "alias B", "alias C"])

# Lumpy weights, because a near-uniform posterior fades almost invisibly.
lumpy = np.random.default_rng(3).dirichlet(np.full(len(weights), 0.35))

planet_b_profile = replace(ep.style.snapshot_profile(), colors=(styles["planet b"]["color"],))

variants = [
    ("plot_sky_track(fan, ...)", {}),
    ("weights=posterior_mass", {"weights": lumpy}),
    ("source_ids=aliases", {"source_ids": aliases, "cast": alias_cast, "profile": None}),
    ("profile=thicker stroke", {"profile": replace(planet_b_profile, stroke_width_pt=2.4)}),
    ("iwa_arcsec=0.06", {"iwa_arcsec": 0.06}),
    ("observations=(xy, xerr, yerr)", {"observations": epochs}),
]
fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.4), layout="constrained")
for ax, (label, kw) in zip(axes.ravel(), variants):
    viz.plot_sky_track(
        fan,
        time_d=time_d,
        dist_pc=10.0,
        ax=ax,
        **{"profile": planet_b_profile, **kw},
    )
    ax.set_title(label, fontsize=10.5)
    ax.set_xlabel("east offset [arcsec]")
    ax.set_ylabel("north offset [arcsec]")
```

With a cast, `source_ids=` has the renderer color each track by its source, so the three
alias families each get a color. That panel passes `profile=None` to keep the cast colors,
and the other panels pass a profile with one color. East increases to the left in every
panel, because the view fixes the direction.

Next, `plot_orbit` on the same system. With no `style` it draws a dashed gray path with
markers in the text color, and `style=` gives a source its own solid color instead:

```{code-cell} ipython3
fig, axes = plt.subplots(
    1,
    3,
    figsize=(12.6, 4.2),
    layout="constrained",
    subplot_kw={"projection": "3d"},
)
orbit_variants = [
    ("star-chart default", {}),
    ("style=", {"style": styles["planet b"]}),
    (
        "marks={'periapsis', 'nodes'}",
        {"style": styles["planet b"], "marks": {"periapsis", "nodes"}},
    ),
]
for ax, (label, kw) in zip(axes, orbit_variants):
    ax.view_init(elev=42.0, azim=-130.0)
    viz.plot_orbit(system, time_d=t_system, ax=ax, **kw)
    ax.set_title(label, fontsize=10.5)
```

Last, the trail. `history` decides how much of the path behind each planet stays drawn.
This only shows against a solid `style`, because under the default the trail is the same
dim gray as the ghost path and the three settings look identical.

`animate_orbit` builds its own figure and takes no `ax`, unlike the static functions, so
these three frames are rendered separately and tiled:

```{code-cell} ipython3
import io

frames = []
for history in ["all", 15, "none"]:
    anim = viz.animate_orbit(
        system,
        time_d=t_system[::4],
        kind="3d",
        history=history,
        rotate=None,
        style=styles["planet b"],
        base_ms=viz.size_by_radius([1.0, 3.9, 11.2]),
    )
    for i, frame in enumerate(anim.frames):
        anim.draw(frame, i)
        if i == 44:
            break
    buf = io.BytesIO()
    anim.fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    plt.close(anim.fig)
    buf.seek(0)
    frames.append(plt.imread(buf))

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), layout="constrained")
for ax, image, label in zip(
    axes, frames, ['history="all"', "history=15", 'history="none"']
):
    ax.imshow(image)
    ax.set_axis_off()
    ax.set_title(label, fontsize=10.5)
```

## `size_by_radius`

Marker diameters from planet radii in Earth radii, interpolated geometrically between
Mercury and Jupiter by default. The resting marker size is the anchor the depth cue swells
around, so it is where physical meaning belongs.

```{code-cell} ipython3
names = ["Mercury", "Earth", "Neptune", "Jupiter"]
radii = [0.38, 1.0, 3.9, 11.2]

# One vectorized call. The result is always an array of shape (K,).
for name, r_earth, ms in zip(names, radii, viz.size_by_radius(radii)):
    print(f"{name:8s} {r_earth:5.2f} R_earth -> {ms:5.2f} pt")
```

The result is a set of marker diameters, which is what `animate_orbit(base_ms=...)` takes.
Do not hand it to `plot_orbit(marker_scale=...)`, which reaches `scatter(s=...)`, an area,
so the encoding would be silently square-rooted.

## `depth_scale` and `depth_size`

The two halves of the depth cue, public so you can reproduce it on your own artist.
`depth_scale` turns positions and a camera into a factor in `[0, 1]`, with 0 at the far side
of the orbit and 1 at the near side. `depth_size` maps that factor onto a marker-diameter
multiplier. Positions are `(N, 3)`, one row per point, as an unbatched `FrameOrbit.at`
returns them.

```{code-cell} ipython3
xyz = np.asarray(orbit.at(time_d)[0])
depth = viz.depth_scale(xyz, azim_deg=-50.0, elev_deg=25.0)
mult = viz.depth_size(depth)

print(f"depth  in [{depth.min():.2f}, {depth.max():.2f}]")
print(f"marker in [{mult.min():.3f}, {mult.max():.3f}] x base")
```

Both return plain arrays, so the last picture is drawn with plain matplotlib.

```{code-cell} ipython3
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2), layout="constrained")

ax1.plot(depth, lw=1.5)
ax1.set_xlabel("epoch index along the orbit")
ax1.set_ylabel("depth factor")
ax1.set_title("depth_scale along the track")

grid = np.linspace(0.0, 1.0, 200)
ax2.plot(grid, viz.depth_size(grid), lw=1.5)
ax2.set_xlabel("depth factor")
ax2.set_ylabel("diameter multiplier")
ax2.set_title("depth_size, peaking at +22%");
```

The far side stays at exactly the base size and the near side swells by about a fifth, so
depth reads as a brief swell and the resting size stays free to mean something physical.
