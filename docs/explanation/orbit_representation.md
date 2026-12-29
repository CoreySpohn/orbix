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

The {doc}`conventions` page fixed the frame an orbit lives in and described it by six
classical numbers: $a$, $e$, $i$, $\Omega$, $\omega$ and $M_0$. Those are the numbers
people publish, and they have places where they stop making sense. A circular orbit has no
periapsis, so $\omega$ and $M_0$ mean nothing separately. A face-on orbit has no line of
nodes, so $\Omega$ and $\omega$ mean nothing separately. Code that fits orbits runs into
those places, because a sampler visits near-circular and near-face-on orbits all the time.

`orbix.system.FrameOrbit` therefore stores an orbit in a form with no such places: a size, a
rate, an eccentricity vector, a quaternion and an epoch. Nothing in that list looks like a
position, so this page builds one. It starts from the familiar elements, stores them, and
then rebuilds the planet's place on the sky from the stored numbers alone, one step at a time,
checking each step against the library. The sections after the walkthrough say why each
field has the form it has, and how to go back to classical elements. The page after them,
{doc}`charts`, turns the stored form into coordinates for a fit.

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import G, Msun2kg
from matplotlib.patches import Arc

from orbix.kepler import kepler
from orbix.system import FrameChart, FrameOrbit, from_axis_angle, rotate

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
mu = G * Msun2kg  # G is in AU^3 kg^-1 d^-2, so mu is in AU^3/d^2


def orbit_from(W_rad, w_rad, i_rad=np.deg2rad(60.0), e=0.0167, M0_rad=0.0, epoch_d=0.0):
    """The Earth analog with chosen node, periapsis, inclination and phase."""
    return FrameOrbit.from_classical(
        a_AU=1.0, e=e, i_rad=i_rad, W_rad=W_rad, w_rad=w_rad, M0_rad=M0_rad,
        mu_AU3_per_d2=mu, epoch_d=epoch_d,
    )
```

```{code-cell} ipython3
:tags: [remove-cell]

# Docs-builder rendering settings: a fallback font and a sharper figure.
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
matplotlib.rcParams["figure.dpi"] = 140
```

```{code-cell} ipython3
:tags: [hide-input]

# Drawing helpers for the walkthrough. The 3D view is the one of the conventions page:
# the plotting axes are (away, east, north), seen from the observer's side.
AXIS_COLORS = {"f": hwostyle.palette.cyan, "g": hwostyle.palette.pink, "h": hwostyle.palette.purple}


def to_view(p):
    """Map (east, north, away) onto the 3D plotting axes (away, east, north)."""
    p = np.asarray(p, dtype=float)
    return p[..., 2], p[..., 0], p[..., 1]


def observer_view(ax, lim=1.0, elev=20.0, azim=150.0, zoom=1.15):
    """A 3D view from the observer's side: north up, away into the page."""
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.set_axis_off()


def sky_frame(ax, length=1.05):
    """The (east, north, away) axes as thin gray arrows."""
    for vector, name in (((1, 0, 0), "east"), ((0, 1, 0), "north"), ((0, 0, 1), "away")):
        tip = to_view(np.array(vector) * length)
        ax.quiver(0, 0, 0, *tip, color="0.55", arrow_length_ratio=0.06, lw=0.8)
        ax.text(*(1.2 * np.array(tip)), name, color="0.4", ha="center", va="center", fontsize=8)
    ax.plot(0, 0, 0, "*", color=hwostyle.palette.yellow, ms=12, mec="black", mew=0.5)


def plane_disk(ax, f, g, radius=0.95, alpha=0.12):
    """A faint disk in the plane spanned by f and g."""
    r, theta = np.meshgrid(np.linspace(0.0, radius, 2), np.linspace(0.0, 2 * np.pi, 60))
    points = r[..., None] * (np.cos(theta)[..., None] * f + np.sin(theta)[..., None] * g)
    ax.plot_surface(*to_view(points), color="0.5", alpha=alpha, shade=False)


def plane_axes(ax, f, g, h, length=0.85, names="fgh"):
    """The plane axes as thick colored arrows with labels."""
    for vector, name in zip((f, g, h), names):
        tip = to_view(np.asarray(vector) * length)
        ax.quiver(0, 0, 0, *tip, color=AXIS_COLORS[name], arrow_length_ratio=0.1, lw=2.4)
        ax.text(*(1.14 * np.array(tip)), f"${name}$", color=AXIS_COLORS[name], ha="center", va="center", fontsize=12)
```

## Building an orbit from the stored numbers

### Step 1: Store the classical elements

We take the Earth-like planet at 1 AU around a Sun-like star at 10 pc, as on the
{doc}`conventions` page, with the same 60 degree inclination and the same 40 degree node.
The eccentricity is the one change. The Earth's own value gives an ellipse that the eye
reads as a circle, and the eccentricity vector, periapsis and apoapsis below would be too
small to see. We use a visibly eccentric value, and every step works unchanged at the
Earth's. The two angles $\omega$ and $M_0$ are set to values we can tell apart in the figures.
`FrameOrbit.from_classical` takes its angles in radians and checks no values. An inclination
in degrees, or an eccentricity of 1 or more, is stored without an error.
`System.from_classical` refuses an eccentricity outside $[0, 1)$ and an inclination beyond
$\pm\pi$.

```{code-cell} ipython3
elements = dict(a_AU=1.0, e=0.3, i_deg=60.0, W_deg=40.0, w_deg=65.0, M0_deg=40.0)
walk = FrameOrbit.from_classical(
    a_AU=elements["a_AU"], e=elements["e"], i_rad=np.deg2rad(elements["i_deg"]),
    W_rad=np.deg2rad(elements["W_deg"]), w_rad=np.deg2rad(elements["w_deg"]),
    M0_rad=np.deg2rad(elements["M0_deg"]), mu_AU3_per_d2=mu, epoch_d=0.0,
)
print(elements)
print(walk)
```

The printout shows the six stored fields with their types and shapes: all scalars except the
four-component `quat`. The elements went in and no angle came out, so we read the fields to
see what replaced them.

```{code-cell} ipython3
for name in ("a_AU", "n_rad_per_d", "ex", "ey", "quat", "epoch_d"):
    print(f"{name:12s}", np.asarray(getattr(walk, name)).round(5))
```

`a_AU` is the semi-major axis and `n_rad_per_d` is the mean motion, the angle the planet
sweeps per day on average. Both are stored, tied by Kepler's third law for the mass the
orbit was built with, $n^2 a^3 = \mu$. An orbit therefore carries its own mass and needs no
$\mu$ to be propagated.

```{code-cell} ipython3
print(f"n^2 a^3 = {float(walk.n_rad_per_d**2 * walk.a_AU**3):.6e} AU^3/d^2")
print(f"mu      = {mu:.6e} AU^3/d^2")
print(f"period  = {float(walk.period_d):.2f} d")
```

The remaining four fields, `ex`, `ey`, `quat` and `epoch_d`, hold what $e$, $i$, $\Omega$,
$\omega$ and $M_0$ said. Steps 2 to 4 take the orientation and the shape, and step 5 the time.
From here on the walkthrough uses only the printed numbers, and `walk` itself only to check.

### Step 2: The orbit lives in its own plane

The planet moves in one plane through the star. Two perpendicular unit vectors $f$ and $g$ in
that plane, and the normal $h$ to it, form a right-handed set that we can carry around with
the orbit. The figure draws that set against the sky axes of the {doc}`conventions` page,
with the orbit the library computes in the plane.

```{code-cell} ipython3
f_axis, g_axis, h_axis = (np.asarray(rotate(walk.quat, v)) for v in jnp.eye(3))
print("f (east, north, away):", f_axis.round(4))
print("g (east, north, away):", g_axis.round(4))
print("h (east, north, away):", h_axis.round(4))
print(f"f . g = {f_axis @ g_axis:.1f}, f x g - h = {np.abs(np.cross(f_axis, g_axis) - h_axis).max():.1f}")
```

```{code-cell} ipython3
:tags: [hide-input]

times = float(walk.epoch_d) + float(walk.period_d) * np.linspace(0.0, 1.0, 200)
orbit_AU = np.asarray(walk.at(jnp.asarray(times))[0])

fig = plt.figure(figsize=(4.2, 3.6), layout="constrained")
ax = fig.add_subplot(projection="3d")
observer_view(ax, 1.0)
sky_frame(ax)
plane_disk(ax, f_axis, g_axis, radius=1.15)
ax.plot(*to_view(orbit_AU), color="0.25", lw=1.4)
plane_axes(ax, f_axis, g_axis, h_axis)
```

The three colored arrows are $f$, $g$ and $h$, and the gray disk is the orbit plane they
span. The orbit lies in the disk, with the star at one focus of the ellipse, and $h$ is the
direction the right hand gives when the fingers follow the planet's motion. The printout above
confirms the set is orthonormal and right-handed: $f \cdot g$ is zero and $f \times g$ is $h$.
Seen from inside the plane, with $f$ to the right and $g$ up, the same orbit is an ordinary
ellipse.

```{code-cell} ipython3
:tags: [hide-input]

plane_xy = np.asarray(walk.plane_coordinates(jnp.asarray(times))[0]) * float(walk.a_AU)

fig, ax = plt.subplots(figsize=(5.4, 4.0), layout="constrained")
ax.plot(plane_xy[:, 0], plane_xy[:, 1], color="0.25", lw=1.4)
ax.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
for tip, color in (((1.0, 0.0), AXIS_COLORS["f"]), ((0.0, 0.8), AXIS_COLORS["g"])):
    ax.annotate("", xy=tip, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": color})
ax.text(1.04, 0.0, "$f$\nreference axis", color=AXIS_COLORS["f"], va="center", ha="left")
ax.text(0.04, 0.82, "$g$", color=AXIS_COLORS["g"], va="bottom")
ax.set_xlim(-1.5, 2.0)
ax.set_ylim(-1.05, 1.3)
ax.set_aspect("equal")
ax.set_xlabel("Position along $f$ [AU]")
ax.set_ylabel("Position along $g$ [AU]")
```

The plane axes are the reference every later step measures from. The orbit is not symmetric
about $f$ and the star is not at the center, and the next steps put numbers on both. For
now the point is that the orbit has a fixed shape and size in this plane, and the only thing
that ties the plane to the sky is the rotation that carries $(f, g, h)$ onto (east, north,
away).

### Step 3: A quaternion carries the plane onto the sky

That rotation is `quat`. A unit quaternion is four numbers $(w, x, y, z)$ that name one
rotation: turn by an angle $\theta$ about a unit axis $\hat n$, and set

$$
(w, x, y, z) = \left(\cos\tfrac{\theta}{2},\ \sin\tfrac{\theta}{2}\,\hat n\right) .
$$

The first number is the cosine of half the angle and the last three are the axis, scaled by
the sine of half the angle. We turn the east axis by 50 degrees about the line of sight, with
`orbix.system.from_axis_angle`, and rotate with `orbix.system.rotate`.

```{code-cell} ipython3
theta = np.deg2rad(50.0)
q = from_axis_angle(np.array([0.0, 0.0, 1.0]), theta)
print("quaternion (w, x, y, z):", np.asarray(q).round(4))
print("cos, sin of half the angle:", np.round([np.cos(theta / 2), np.sin(theta / 2)], 4))
print("length:", float(jnp.linalg.norm(q)))
print("east turned:", np.asarray(rotate(q, jnp.array([1.0, 0.0, 0.0]))).round(4))
print("cos, sin of the angle:      ", np.round([np.cos(theta), np.sin(theta)], 4))
```

The quaternion has length one, and the turned east axis is $(\cos\theta, \sin\theta, 0)$: east
swung toward north by the angle we asked for, because the right-hand rule about the away axis
turns east toward north. Writing $\mathbf{q} = (x, y, z)$, the rotation of a vector $\mathbf{v}$
is

$$
\mathbf{v}' = \mathbf{v} + 2w\,(\mathbf{q} \times \mathbf{v}) + 2\,\mathbf{q} \times (\mathbf{q} \times \mathbf{v}) ,
$$

which is the arithmetic `rotate` does. It reads as the vector plus a correction that is
perpendicular to the axis and to the vector, and a second correction that bends the first
back onto the circle the vector sweeps. Flipping the sign of all four numbers gives the same
rotation, so every rotation has two quaternions.

#### The three familiar turns

The classical angles are three turns, and the stored quaternion is their combination. We
start with the plane axes laid on the sky, face-on: $f$ points north, $g$ points east and $h$
points toward the observer. From there, three turns reach the orbit.

1. Turn by $u = \omega + M_0$ about the line of sight, which moves $f$ away from north.
2. Tilt by the inclination $i$ about the north axis, which is the line of nodes at this stage.
3. Turn by the node $\Omega$ about the line of sight, which carries the line of nodes to
   its place on the sky.

The turns about the line of sight are negative in the code. The classical angles turn north
toward east, and the right-hand rule about the away axis turns north toward west.

```{code-cell} ipython3
away = np.array([0.0, 0.0, 1.0])
north = np.array([0.0, 1.0, 0.0])
u_rad = np.deg2rad(elements["w_deg"] + elements["M0_deg"])
turns = [
    (away, -u_rad, "turn 1: $u$ about the line of sight"),
    (north, -np.deg2rad(elements["i_deg"]), "turn 2: $i$ about the line of nodes"),
    (away, -np.deg2rad(elements["W_deg"]), "turn 3: $\\Omega$ about the line of sight"),
]
start = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # f, g, h at the start
stages = [start]
for axis, angle, _ in turns:
    stages.append(np.asarray(rotate(from_axis_angle(axis, angle), stages[-1])))
final = np.stack([f_axis, g_axis, h_axis])
print(f"largest difference from the library axes after three turns: {np.abs(stages[-1] - final).max():.1e}")
```

The turned axes match the ones `quat` gave, so the three turns and the quaternion carry the
plane to the same place. The figure shows the axes turning.

```{code-cell} ipython3
:tags: [hide-input]

fig = plt.figure(figsize=(6.6, 5.0), layout="constrained")
titles = ["start: face-on, $f$ north, $g$ east", *(t for _, _, t in turns)]
for k, (stage, title) in enumerate(zip(stages, titles)):
    ax = fig.add_subplot(2, 2, k + 1, projection="3d")
    observer_view(ax, 1.0, zoom=1.3)
    sky_frame(ax)
    plane_disk(ax, stage[0], stage[1], radius=0.95)
    plane_axes(ax, *stage)
    if k > 0:
        axis = turns[k - 1][0]
        ax.plot(*to_view(np.array([-1.5 * axis, 1.5 * axis])), "--", color="black", lw=1.8)
    ax.set_title(title, fontsize=10)
```

In each panel the dashed black line is the axis the turn goes about. The first turn spins
the axes inside the face-on plane, the second tips the plane over about the north axis, and
the third swings the tipped plane around the line of sight. The plane in the last panel is the
disk of step 2.

#### One quaternion, one step

Turns combine by multiplication, and the quaternion of the combined turn is the product of the
quaternions of the three turns and of the starting layout. The starting layout is itself a
half turn about the axis midway between east and north.

```{code-cell} ipython3
def hamilton(a, b):
    """Product of two scalar-first quaternions: the turn b, then the turn a."""
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ])


q_start = np.asarray(from_axis_angle(np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), np.pi))
product = q_start
for axis, angle, _ in turns:
    product = hamilton(np.asarray(from_axis_angle(axis, angle)), product)
print("product of the turns:", product.round(5))
print("stored quat:         ", np.asarray(walk.quat).round(5))
```

The product is the stored quaternion, up to the overall sign that names the same rotation. So
`quat` holds three classical angles and the layout in four numbers, and it applies them in one
step. The same four numbers also form a rotation matrix, whose columns are $f$, $g$ and $h$.

```{code-cell} ipython3
def matrix_from_quaternion(q):
    """The rotation matrix of a scalar-first unit quaternion."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


rotation = matrix_from_quaternion(np.asarray(walk.quat))
basis = np.asarray(walk.plane_basis())
print("rotation matrix from quat (columns f, g, h):")
print(rotation.round(4))
print("plane_basis() columns f, g (AU), with h = f x g:")
print(np.column_stack([basis, np.cross(basis[:, 0], basis[:, 1])]).round(4))
```

The first two columns of the matrix are the two columns of `FrameOrbit.plane_basis`, scaled
there by the semi-major axis, and the third is the normal that step 2 printed. That
two-column matrix is all that step 6 needs from the quaternion.

#### What is inside the quaternion

Of the six classical numbers, $i$ and $\Omega$ are in the quaternion, and so is the sum
$u = \omega + M_0$. The two angles $\omega$ and $M_0$ enter it only together, because $f$ is
placed an angle $u$ from the line of nodes. We build a second orbit with a different split of
the same sum.

```{code-cell} ipython3
other = FrameOrbit.from_classical(
    a_AU=1.0, e=0.3, i_rad=np.deg2rad(60.0), W_rad=np.deg2rad(40.0),
    w_rad=np.deg2rad(45.0), M0_rad=np.deg2rad(60.0), mu_AU3_per_d2=mu,
)
print("same quaternion:", bool(np.allclose(other.quat, walk.quat)))
print("(ex, ey) of walk: ", np.asarray([walk.ex, walk.ey]).round(4))
print("(ex, ey) of other:", np.asarray([other.ex, other.ey]).round(4))
```

The two orbits share a plane and the axis $f$, and they differ in the direction of the
eccentricity vector. The reason $f$ sits at $u$, and not at $\omega$ or at the node, is the
subject of the next two steps.

The clip replays the three turns and the one turn, with the same $f$, $g$, $h$ at the end.

```{raw} html
<video controls playsinline preload="metadata" poster="../_static/animations/quaternion-turns-poster.png" aria-label="Animation. A star sits at the center of a gray disk seen face-on, with three arrows from it: f pointing north in cyan, g pointing east in pink and h pointing toward the observer in purple, and an ellipse in the disk. Three turns play one at a time with a dashed axis drawn first and an angle readout counting: u = omega + M0 about the line of sight, the inclination about the line of nodes, then the node longitude about the line of sight; each finished step dims in the list beside the scene. The layout then returns to the start, faint arrows mark where the three turns ended, and one turn about one new dashed axis, with its rotation angle counting, carries the same f, g and h onto exactly those faint arrows. The clip ends on the final layout and the four stored numbers of the quaternion." style="width:100%;max-width:960px;display:block;margin:1em auto">
  <source src="../_static/animations/quaternion-turns.mp4" type="video/mp4">
</video>
```

Watch the faint arrows: they mark where the three turns end, and the single quaternion turn about its own dashed axis carries $f$, $g$ and $h$ onto exactly those marks.

### Step 4: The eccentricity vector sits in the plane

The shape of the ellipse is two numbers, and so is the direction of its long axis. `ex` and
`ey` carry all three, as the components of the eccentricity vector along $f$ and $g$. The
vector points from the star to periapsis, the closest point, and has length $e$. We draw it
in the plane of step 2, and build the ellipse from the stored numbers.

```{code-cell} ipython3
a_AU, ex, ey = float(walk.a_AU), float(walk.ex), float(walk.ey)
e_mag = np.hypot(ex, ey)
varpi = np.arctan2(ey, ex)
print(f"e = {e_mag:.4f}, longitude of periapsis = {np.rad2deg(varpi):.1f} deg from f")

# Positions with x toward periapsis: (cos E - e, sqrt(1 - e^2) sin E), then turned by varpi.
E_grid = np.linspace(0.0, 2 * np.pi, 300)
peri_x, peri_y = np.cos(E_grid) - e_mag, np.sqrt(1 - e_mag**2) * np.sin(E_grid)
ellipse = a_AU * np.stack(
    [np.cos(varpi) * peri_x - np.sin(varpi) * peri_y, np.sin(varpi) * peri_x + np.cos(varpi) * peri_y], -1
)
# The library orbit lies on the same ellipse.
library_xy = np.asarray(walk.plane_coordinates(jnp.asarray(times))[0])
shift = library_xy + np.array([ex, ey])
turned = np.stack(
    [np.cos(varpi) * shift[:, 0] + np.sin(varpi) * shift[:, 1],
     -np.sin(varpi) * shift[:, 0] + np.cos(varpi) * shift[:, 1]], -1
)
residual = np.abs(turned[:, 0] ** 2 + turned[:, 1] ** 2 / (1 - e_mag**2) - 1).max()
print(f"largest departure of the library orbit from this ellipse: {residual:.1e}")
```

The ellipse is a unit circle of radius $a$ squeezed along one direction by $\sqrt{1 - e^2}$
and shifted so that the star is at a focus. Its parameter $E$ is the eccentric anomaly of the
{doc}`kepler_solvers` page. Turning it by the angle of the vector, $\varpi$, points
the long axis at periapsis. The library orbit lies on this ellipse to rounding.

```{code-cell} ipython3
:tags: [hide-input]

center = -a_AU * np.array([ex, ey])
direction = np.array([np.cos(varpi), np.sin(varpi)])
periapsis = a_AU * (1 - e_mag) * direction
apoapsis = -a_AU * (1 + e_mag) * direction
purple = hwostyle.palette.purple

fig, ax = plt.subplots(figsize=(5.6, 4.6), layout="constrained")
ax.plot(*ellipse.T, color="0.25", lw=1.4)
ax.axhline(0, color="0.8", lw=0.8, zorder=0)
ax.axvline(0, color="0.8", lw=0.8, zorder=0)
ax.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5, zorder=4)
ax.annotate("", xy=(ex * a_AU, ey * a_AU), xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "lw": 2.4, "color": purple, "shrinkA": 0, "shrinkB": 0})
ax.plot([ex * a_AU, ex * a_AU], [0, ey * a_AU], ":", color=purple, lw=1.2)
ax.plot([0, ex * a_AU], [ey * a_AU, ey * a_AU], ":", color=purple, lw=1.2)
ax.text(ex * a_AU + 0.05, ey * a_AU - 0.03, "$\\vec{e}$", color=purple, ha="left", va="top", fontsize=13)
ax.text(ex * a_AU, 0.04, "$e_x$", color=purple, ha="center", va="bottom")
ax.text(-0.04, ey * a_AU, "$e_y$", color=purple, ha="right", va="center")
for point, name, offset, align in ((periapsis, "periapsis", (0.07, 0.0), "left"), (apoapsis, "apoapsis", (0.0, -0.1), "center")):
    ax.plot(*point, "o", color="black", ms=5)
    ax.text(point[0] + offset[0], point[1] + offset[1], name, ha=align, va="center")
ax.plot(*center, "+", color="0.4", ms=8)
ax.text(center[0], center[1] + 0.06, "center", color="0.4", ha="center", va="bottom")
ax.annotate("", xy=(1.2, 0.0), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": AXIS_COLORS["f"]})
ax.annotate("", xy=(0.0, 0.9), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": AXIS_COLORS["g"]})
ax.text(1.22, 0.0, "$f$", color=AXIS_COLORS["f"], va="center")
ax.text(0.03, 0.92, "$g$", color=AXIS_COLORS["g"], va="bottom")
ax.set_xlim(-1.5, 1.4)
ax.set_ylim(-1.0, 1.3)
ax.set_aspect("equal")
ax.set_xlabel("Position along $f$ [AU]")
ax.set_ylabel("Position along $g$ [AU]")
```

The purple arrow runs from the star toward periapsis, and its components along $f$ and $g$ are
the stored numbers `ex` and `ey`. Periapsis is at distance $a(1 - e)$ from the star and apoapsis
at $a(1 + e)$, and the center of the ellipse lies a distance $ae$ from the star on the opposite side
from periapsis. The arrow is drawn at length $ae$ so that it shares the axes with the orbit.

The vector's angle $\varpi$ is the **longitude of periapsis**: the angle from $f$ to
periapsis. It is not $\omega$, which is measured from the ascending node. The next section
says where $\varpi$ comes from.

### Where did $M_0$ go?

The stored fields have no mean anomaly, and the reason needs one picture. The mean anomaly $M$
is a steady angle: imagine a point, the **mean position**, that circles the star at the
constant rate $n$ and passes periapsis when $M = 0$. $M$ is the angle of that point at the star,
measured from periapsis. This circle is centered on the star, not on the center of the ellipse. This is the angle that grows steadily with time, as the
{doc}`kepler_solvers` page explains.

Measured from periapsis, the angle depends on where periapsis is, and on a circle that is
nowhere in particular. orbix measures it from a fixed axis instead. The axis $f$ is the
direction of the mean position at the moment `epoch_d`. The angle of the mean position
from $f$ is the **mean longitude** $\lambda$. It equals $M + \varpi$, since $M$ runs from periapsis
and periapsis sits $\varpi$ from $f$. At `epoch_d` the mean position lies along $f$, so
$\lambda = 0$ there, and $M = M_0$ there by definition of $M_0$. Putting these together,

$$
0 = M_0 + \varpi \quad\Rightarrow\quad \varpi = -M_0 .
$$

The equation says periapsis lies $M_0$ behind $f$: the planet's phase at the epoch is the
position of periapsis. It also says why $f$ sits at $u = \omega + M_0$ from the node.
Periapsis is $\omega$ along from the node, and the mean position at the epoch is $M_0$ beyond
periapsis. The figure shows the mean position and periapsis for this orbit.

```{code-cell} ipython3
:tags: [hide-input]

m0_pic = np.deg2rad(elements["M0_deg"])
theta_circle = np.linspace(0.0, 2 * np.pi, 300)
fig, ax = plt.subplots(figsize=(4.4, 4.4), layout="constrained")
ax.plot(np.cos(theta_circle), np.sin(theta_circle), color="0.7", lw=1.0)
ax.annotate("", xy=(1.25, 0.0), xytext=(0.0, 0.0), arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": AXIS_COLORS["f"]})
ax.text(1.28, 0.02, "$f$", color=AXIS_COLORS["f"], va="bottom")
ax.plot([0.0, np.cos(-m0_pic)], [0.0, np.sin(-m0_pic)], color=purple, lw=1.6)
ax.plot(np.cos(-m0_pic), np.sin(-m0_pic), "o", color=purple)
ax.text(1.05 * np.cos(-m0_pic), 1.05 * np.sin(-m0_pic) - 0.08, "periapsis", color=purple, ha="center")
ax.plot(1.0, 0.0, "o", mfc="white", mec="black", ms=8)
ax.text(1.05, -0.12, "mean position\nat the epoch", va="top")
arc = np.linspace(-m0_pic, 0.0, 40)
ax.plot(0.45 * np.cos(arc), 0.45 * np.sin(arc), color="black")
ax.text(0.52, -0.16, "$M_0$")
ax.plot([0.0], [0.0], marker="*", color=hwostyle.palette.yellow, ms=12, mec="black", mew=0.5, ls="none")
ax.set_xlim(-1.3, 1.9)
ax.set_ylim(-1.35, 1.1)
ax.set_aspect("equal")
ax.axis("off");
```

The orbit above was built with $M_0$ as printed in `elements`, so the stored vector should be
$e(\cos M_0, -\sin M_0)$.

```{code-cell} ipython3
m0 = np.deg2rad(elements["M0_deg"])
print(f"stored (ex, ey):         ({ex:+.5f}, {ey:+.5f})")
print(f"(e cos M0, -e sin M0):   ({e_mag * np.cos(m0):+.5f}, {-e_mag * np.sin(m0):+.5f})")
print(f"varpi = {np.rad2deg(varpi):+.1f} deg, -M0 = {-elements['M0_deg']:+.1f} deg")
print(f"stored epoch_d: {float(walk.epoch_d)}")
```

The two lines agree, so $M_0$ is in the vector. The stored `epoch_d` is the epoch we
passed in. It is the time at which the mean longitude is zero, which is the time at which
the planet is at mean anomaly $M_0$ and the reference axis $f$ points at its mean position.
Changing `epoch_d` slides the motion in time and nothing else.

### Step 5: Time moves the planet along the ellipse

The planet's place on the ellipse at time $t$ comes from the mean longitude. It grows at the
rate $n$ from zero at the epoch,

$$
\lambda = n\,(t - t_0) ,
$$

where $t_0$ is `epoch_d`. The equation says that after one period $\lambda$ has advanced a
full turn, and that the mean position is the one of the figure above when $\lambda = 0$.
The eccentric longitude $F$ follows from Kepler's equation of the {doc}`kepler_solvers` page,
which `orbix.kepler.kepler` solves for $\sin F$ and $\cos F$. We take $t = 250$ d.

```{code-cell} ipython3
t_obs = 250.0
n_rad, epoch = float(walk.n_rad_per_d), float(walk.epoch_d)
lam = n_rad * (t_obs - epoch)
sin_F, cos_F = (float(v) for v in kepler(lam, ex, ey))
F = np.arctan2(sin_F, cos_F)
print(f"mean longitude: {lam:.4f} rad ({np.rad2deg(lam):.1f} deg)")
print(f"eccentric longitude: {F:.4f} rad ({np.rad2deg(F):.1f} deg)")
print(f"check: F - ex sin F + ey cos F = {F - ex * sin_F + ey * cos_F:.4f}")
```

The last line returns $\lambda$, the equation the solver answers. The position in the plane
is the point of the ellipse at that anomaly, in units of $a$. With $E = F - \varpi$,

$$
\begin{pmatrix} x \\ y \end{pmatrix} =
\begin{pmatrix} \cos\varpi & -\sin\varpi \\ \sin\varpi & \cos\varpi \end{pmatrix}
\begin{pmatrix} \cos E - e \\ \sqrt{1 - e^2}\,\sin E \end{pmatrix} ,
$$

which is the ellipse of step 4 read at one value of $E$: the right-hand vector is the position
with $x$ toward periapsis, and the matrix turns it onto $f$ and $g$.

```{code-cell} ipython3
E = F - varpi
peri_pos = np.array([np.cos(E) - e_mag, np.sqrt(1 - e_mag**2) * np.sin(E)])
turn = np.array([[np.cos(varpi), -np.sin(varpi)], [np.sin(varpi), np.cos(varpi)]])
xy_plane = turn @ peri_pos
library_plane = np.asarray(walk.plane_coordinates(t_obs)[0])
print("position in the plane [a]:", xy_plane.round(5))
print("plane_coordinates:       ", library_plane.round(5))
print(f"difference: {np.abs(xy_plane - library_plane).max():.1e}")
```

The library gets the same point without forming $\varpi$ or $E$, which is how it stays
regular on a circular orbit. The figure marks the planet and the mean position, both seen
from the star, against the angle $\lambda$.

```{code-cell} ipython3
:tags: [hide-input]

fig, ax = plt.subplots(figsize=(5.2, 4.2), layout="constrained")
ax.plot(*ellipse.T, color="0.25", lw=1.4)
ax.plot(np.cos(theta_circle) * a_AU, np.sin(theta_circle) * a_AU, color="0.8", lw=1.0, zorder=0)
ax.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5, zorder=4)
ax.annotate("", xy=(1.2, 0.0), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": AXIS_COLORS["f"]})
ax.text(1.22, 0.0, "$f$", color=AXIS_COLORS["f"], va="center")
mean_position = a_AU * np.array([np.cos(lam), np.sin(lam)])
ax.plot([0, mean_position[0]], [0, mean_position[1]], "--", color="0.5", lw=1.0)
ax.plot(*mean_position, "o", mfc="white", mec="black", ms=8)
for point, name, color in ((mean_position, "mean position", "black"), (a_AU * xy_plane, "planet", hwostyle.palette.pink)):
    outward = point / np.linalg.norm(point)
    ax.text(*(point + 0.09 * outward), name, color=color, ha="left" if outward[0] > 0 else "right", va="center")
ax.add_patch(Arc((0, 0), 0.5, 0.5, theta1=0.0, theta2=np.rad2deg(lam), color="black", lw=1.2))
ax.text(0.37 * np.cos(lam / 2), 0.37 * np.sin(lam / 2), "$\\lambda$", ha="center", va="center")
planet = a_AU * xy_plane
ax.plot([0, planet[0]], [0, planet[1]], color=hwostyle.palette.pink, lw=1.2)
ax.plot(*planet, "o", color=hwostyle.palette.pink, mec="black", ms=9, zorder=5)
ax.set_xlim(-1.8, 1.8)
ax.set_ylim(-1.35, 1.25)
ax.set_aspect("equal")
ax.set_xlabel("Position along $f$ [AU]")
ax.set_ylabel("Position along $g$ [AU]")
```

The mean position moves steadily on the circle and the planet does not. The planet leads
the mean position on one side of the line from periapsis to apoapsis and trails it on the
other, and the two share a direction only at periapsis and apoapsis. The gap between them
is what Kepler's equation supplies.

### Step 6: The basis turns plane coordinates into the sky

The plane position is two numbers, and the sky position is three, (east, north, away). The
columns of `plane_basis` are $f$ and $g$ in the sky frame, scaled by $a$, so the position is
a weighted sum of them,

$$
\mathbf{r} = x\,a\,f + y\,a\,g .
$$

The equation reads as walking $x$ units along $f$ and $y$ units along $g$, with the unit equal
to $a$. The product of the basis matrix and the plane position does it in one line.

```{code-cell} ipython3
position_AU = basis @ xy_plane
library_position = np.asarray(walk.at(t_obs)[0])
print("position [AU] (east, north, away):", position_AU.round(5))
print("FrameOrbit.at:                    ", library_position.round(5))
print(f"difference: {np.abs(position_AU - library_position).max():.1e}")
```

```{code-cell} ipython3
:tags: [hide-input]

fig = plt.figure(figsize=(4.4, 3.6), layout="constrained")
ax = fig.add_subplot(projection="3d")
observer_view(ax, 1.0, elev=20.0, azim=80.0)
sky_frame(ax)
grid = np.array([-1.2, 1.2])
east_grid, north_grid = np.meshgrid(grid, grid)
ax.plot_surface(np.zeros_like(east_grid), east_grid, north_grid, color="gray", alpha=0.10, shade=False)
ax.plot(*to_view(orbit_AU), color="0.6", lw=1.0)
foot = np.array([position_AU[0], position_AU[1], 0.0])
ax.plot(*to_view(np.array([[0.0, 0.0, 0.0], position_AU])), color=hwostyle.palette.pink, lw=2.0)
ax.plot(*to_view(np.array([position_AU, foot])), ":", color="black", lw=1.2)
ax.plot(*to_view(position_AU), "o", color=hwostyle.palette.pink, mec="black", ms=9)
ax.plot(*to_view(foot), "o", mfc="white", mec="black", ms=8)
ax.text(*to_view(foot + np.array([0.0, -0.1, 0.0])), "on the sky", ha="center", va="top")
ax.text(*to_view(position_AU + np.array([0.0, 0.1, 0.0])), "planet", color=hwostyle.palette.pink, ha="center", va="bottom")
```

The pink segment is the star-to-planet vector in space, and the dotted line drops from the
planet to the sky plane, where the away coordinate is zero. What the telescope sees is the
foot of that line: the east and north components. The offsets in arcseconds are those
components in AU divided by the distance in parsecs.

```{code-cell} ipython3
dist_pc = 10.0
by_hand_arcsec = position_AU[:2] / dist_pc
library_arcsec = np.asarray(walk.offsets_arcsec(t_obs, dist_pc))
print("east, north offset [arcsec]:", by_hand_arcsec.round(6))
print("FrameOrbit.offsets_arcsec:  ", library_arcsec.round(6))
print(f"difference: {np.abs(by_hand_arcsec - library_arcsec).max():.1e} arcsec")
```

The chain from the stored numbers to the sky, steps 3 to 6, agrees with the library to
rounding.

### Step 7: The whole orbit, in the plane and on the sky

We run the chain at many times and number eight equally spaced times of one period, from the
epoch, on both panels. Dot $k$ is at $t = k P / 8$ for the period $P$ printed in step 1. The left panel is the orbit in its own plane, the right one is the same
orbit on the sky.

```{code-cell} ipython3
def sky_from_stored(orbit, t_d, dist_pc):
    """Steps 4 to 6 from the stored numbers: east and north offsets in arcseconds."""
    ex_, ey_ = float(orbit.ex), float(orbit.ey)
    e_ = np.hypot(ex_, ey_)
    varpi_ = np.arctan2(ey_, ex_)
    lam_ = float(orbit.n_rad_per_d) * (np.asarray(t_d) - float(orbit.epoch_d))
    sin_F_, cos_F_ = (np.asarray(v) for v in kepler(lam_, ex_, ey_))
    E_ = np.arctan2(sin_F_, cos_F_) - varpi_
    px, py = np.cos(E_) - e_, np.sqrt(1 - e_**2) * np.sin(E_)
    plane = np.stack([np.cos(varpi_) * px - np.sin(varpi_) * py, np.sin(varpi_) * px + np.cos(varpi_) * py], -1)
    sky = plane @ np.asarray(orbit.plane_basis()).T  # (east, north, away) in AU
    return plane, sky[..., :2] / dist_pc


period = float(walk.period_d)
dense = np.linspace(0.0, period, 400)
marks = period * np.arange(8) / 8
plane_dense, sky_dense = sky_from_stored(walk, dense, dist_pc)
plane_marks, sky_marks = sky_from_stored(walk, marks, dist_pc)
library_sky = np.stack([np.asarray(v) for v in walk.offsets_arcsec(jnp.asarray(dense), dist_pc)], -1)
print(f"largest difference from offsets_arcsec over the period: {np.abs(sky_dense - library_sky).max():.1e} arcsec")
```

```{code-cell} ipython3
:tags: [hide-input]

fig, (ax_plane, ax_sky) = plt.subplots(1, 2, figsize=(9.6, 4.4), layout="constrained")
pink = hwostyle.palette.pink


def number_marks(ax, points):
    """Label point k with k, pushed away from the middle of the points."""
    middle = points.mean(axis=0)
    push = points - middle
    push = push / np.linalg.norm(push, axis=1, keepdims=True)
    reach = 0.1 * np.ptp(points, axis=0).max()
    for k, (point, step) in enumerate(zip(points, push)):
        ax.text(*(point + reach * step), str(k), ha="center", va="center")


ax_plane.plot(*(plane_dense * a_AU).T, color="0.7", lw=1.2)
ax_plane.scatter(*(plane_marks * a_AU).T, color=pink, s=70, edgecolor="black", zorder=3)
number_marks(ax_plane, plane_marks * a_AU)
ax_plane.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
ax_plane.annotate("", xy=(1.2, 0.0), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": AXIS_COLORS["f"]})
ax_plane.text(1.22, 0.0, "$f$", color=AXIS_COLORS["f"], va="center")
ax_plane.set_xlim(-1.5, 1.5)
ax_plane.set_ylim(-1.2, 1.4)
ax_plane.set_aspect("equal")
ax_plane.set_xlabel("Position along $f$ [AU]")
ax_plane.set_ylabel("Position along $g$ [AU]")
ax_plane.set_title("in the orbit plane")
ax_sky.plot(*sky_dense.T, color="0.7", lw=1.2)
ax_sky.scatter(*sky_marks.T, color=pink, s=70, edgecolor="black", zorder=3)
number_marks(ax_sky, sky_marks)
ax_sky.plot(0, 0, "*", color=hwostyle.palette.yellow, ms=14, mec="black", mew=0.5)
lim = 1.15 * np.abs(sky_dense).max()
ax_sky.set_xlim(lim, -lim)
ax_sky.set_ylim(-lim, lim)
ax_sky.set_aspect("equal")
ax_sky.set_xlabel("East offset [arcsec]")
ax_sky.set_ylabel("North offset [arcsec]")
ax_sky.set_title("on the sky")
```

The same eight dots run in the same order on both panels, and they crowd together at one end
and spread at the other: the planet is quick near periapsis and slow near apoapsis. The sky
panel is the plane panel seen at a tilt, so the ellipse is squeezed along one direction and
the star no longer sits at a focus of it.

The clip assembles this whole orbit from its stored numbers, in one pass.

```{raw} html
<video controls playsinline preload="metadata" poster="../_static/animations/assembled-orbit-poster.png" aria-label="Animation. A star sits at the center of a gray disk seen face-on, with three arrows from it: f north in cyan, g east in pink and h toward the observer in purple. A purple eccentricity vector grows in the plane and a circle becomes an ellipse with a black periapsis dot. One dashed axis appears with a counting angle, and a single turn carries the plane, the ellipse, the vector and the arrows onto their tilted place on the sky. A pink planet appears on the ellipse; a mean-longitude counter runs from 0 to 360 degrees while the planet goes once around, a dotted line drops from it to the sky plane, and at the right a sky panel, east to the left and north up, draws the track its foot makes. The clip ends on the finished tilted orbit with its sky track." style="width:100%;max-width:960px;display:block;margin:1em auto">
  <source src="../_static/animations/assembled-orbit.mp4" type="video/mp4">
</video>
```

Watch one dashed axis and one turn carry the plane, the ellipse and the vector onto the sky, and then the planet's foot trace out the sky track on the right.

## Why each field has this form

The walkthrough used the stored numbers as given. The sections that follow say why a vector
and a quaternion were chosen, in the places where the classical angles fail.

### Why a vector for the eccentricity

Step 4 stored the eccentricity as a vector. Let's see why that is better than the pair
$(e, \omega)$, the length and the angle of periapsis. On a circular orbit, $e = 0$, and only the sum $\omega + M_0$
places the planet, because a circle has no periapsis to point at.

```{code-cell} ipython3
for w in (0.5, 2.0):
    circle = orbit_from(0.5, w, e=0.0)
    print(f"omega = {w}: (ex, ey) = ({float(circle.ex) + 0.0:.1f}, {float(circle.ey) + 0.0:.1f})")
```

Two different values of $\omega$ give the same stored vector, the single point $(0, 0)$, and
the point is a regular place to be: moving the vector slightly away from it changes the
orbit smoothly. The pair $(e, \omega)$ is not smooth there, because the direction is
undefined at the origin of a polar plane. This is the same reason the polar coordinates of the
origin of a map have no angle.

The clip moves the vector through the origin and shows the same path in $(e, \omega)$.

```{raw} html
<video controls playsinline preload="metadata" poster="../_static/animations/eccentricity-vector-poster.png" aria-label="Animation. Left, an orbit plane with the star, the f axis in cyan pointing right and the g axis in pink pointing up, and a circle around the star. Right, an empty rectangle with e on the horizontal axis and the periapsis angle omega, from 0 to 2 pi, on the vertical axis. A purple eccentricity vector grows from the star: its length is e, it points to periapsis, and the circle becomes an ellipse while a purple dot traces the same state in the rectangle. The vector turns, and the ellipse and dot follow. The vector is then carried in a straight line toward the star: the ellipse relaxes to a circle at e = 0, where the periapsis marker disappears, and in the rectangle the dot jumps by pi in omega, joined to its old place by a dashed line. The vector continues out the other side, the ellipse grows the other way round, and the dot rises again at the new omega. The clip ends with the straight path of the vector on the left and the jump on the right." style="width:100%;max-width:960px;display:block;margin:1em auto">
  <source src="../_static/animations/eccentricity-vector.mp4" type="video/mp4">
</video>
```

Watch the dot in the right-hand rectangle: it leaps by $\pi$ in $\omega$ as the vector crosses the origin, while the ellipse on the left changes smoothly.


### Why a quaternion instead of three angles

Step 3 stored the orientation of the plane as a quaternion. The alternative is the three angles it was built from, and they fail where the plane is face-on. Here are two orbits that differ in both $\Omega$ and $\omega$ and
not in the plane.

```{code-cell} ipython3
first = orbit_from(0.2, 0.5, i_rad=0.0)
second = orbit_from(0.5, 0.2, i_rad=0.0)
print(first.quat)
print(second.quat)
```

The two quaternions are the same, and so is every position the two orbits give. For a
face-on orbit only $\Omega + \omega$ enters, so a description that keeps $\Omega$ and $\omega$
separate has a direction in which nothing changes. The figure shows the east offset of the
planet at day 100 over a grid of $\Omega$ and $\omega$, face-on on the left and tilted by 60
degrees on the right.

```{code-cell} ipython3
def east_at_100_days(W_rad, w_rad, i_rad):
    return orbit_from(W_rad, w_rad, i_rad=i_rad).offsets_arcsec(jnp.array(100.0), 10.0)[0]


angles = jnp.linspace(0.0, 2 * jnp.pi, 41)
grid = jax.vmap(jax.vmap(east_at_100_days, in_axes=(None, 0, None)), in_axes=(0, None, None))
fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), layout="constrained", sharey=True)
for ax, i_deg in zip(axes, (0.0, 60.0)):
    values = grid(angles, angles, np.deg2rad(i_deg))
    image = ax.contourf(angles, angles, values.T, levels=14, cmap=hwostyle.cmaps.residual)
    ax.set_title(f"$i = {i_deg:.0f}^\\circ$")
    ax.set_xlabel(r"$\Omega$ [rad]")
    ax.set_aspect("equal")
axes[0].set_ylabel(r"$\omega$ [rad]")
fig.colorbar(image, ax=axes, label="East offset at day 100 [arcsec]");
```

On the left the contours are straight diagonals, lines of constant $\Omega + \omega$. A fit
that moves along a diagonal changes nothing and sees a ridge in its posterior, which a sampler
crawls along. On the right the tilt breaks the symmetry and the contours bend.

The ridge is a property of the three angles, and we can count it. The orientation of the plane
is three numbers, and a good set of coordinates lets each of the three move it in its own
direction. The Jacobian of the plane's two axes with respect to $(\Omega, i, \omega)$ has three
singular values, which are the strengths of the three independent directions. At $i = 1$ rad all
three are nonzero. At $i = 0$ one is zero.

```{code-cell} ipython3
def axes_from_angles(x):
    return orbit_from(x[0], x[2], i_rad=x[1]).plane_basis().ravel()


for i_value in (1.0, 0.0):
    jac = jax.jacobian(axes_from_angles)(jnp.array([0.3, i_value, 0.5]))
    strengths = np.linalg.svd(np.asarray(jac), compute_uv=False)
    print(f"i = {i_value}: strengths {strengths.round(3)}")
```

At $i = 0$ the third strength is zero, so the angles have lost a direction. The quaternion keeps
all three, wherever the orbit points. We take the same Jacobian with respect to the four
numbers of the quaternion chart of the {doc}`charts` page, at a face-on orientation and at a generic one.

```{code-cell} ipython3
chart = FrameChart()


def axes_from_quaternion(v):
    x = jnp.concatenate([jnp.array([0.0, 0.1, 0.1]), v])[None]
    return chart.to_orbit(x, mu_AU3_per_d2=mu).plane_basis().reshape(-1)


for label, v in (("face-on", [1.0, 0.0, 0.0, 0.0]), ("generic", [0.3, 0.5, -0.4, 0.8])):
    jac = jax.jacobian(axes_from_quaternion)(jnp.array(v))
    strengths = np.linalg.svd(np.asarray(jac), compute_uv=False)
    print(f"{label}: strengths {strengths.round(3)}")
```

Both cases have three nonzero strengths. The fourth is zero in both and is not a loss: it is the
overall length of the four numbers, which changes nothing about the orientation and which the
chart handles with a gauge. The quaternion has no flat direction among the three that matter, at
any orientation, and `FrameOrbit` stays differentiable through it.


## Going back to classical elements

`FrameOrbit.from_classical` builds an orbit from the six numbers, and `to_classical` reads
them back. The angles come back as one representative modulo a turn, and for a degenerate
orbit as one of the many equivalent splits. The round trip of the walkthrough orbit is exact up to
that choice.

```{code-cell} ipython3
back = walk.to_classical()
for name, key, given in (("W", "W_rad", "W_deg"), ("w", "w_rad", "w_deg"), ("M0", "M0_rad", "M0_deg"), ("i", "i_rad", "i_deg")):
    print(f"{name:3s} given {elements[given]:6.2f} deg   read back {float(np.rad2deg(back[key])):6.2f} deg")
print(f"e   given {elements['e']:6.4f}       read back {float(back['e']):6.4f}")
```

An angle of zero may come back just below $2\pi$, since the angles are only defined modulo
a turn.

`from_cartesian` and `to_cartesian` do the same for a position and velocity at the epoch,
which is a third description of the same orbit. `FrameOrbit.period_d` and `FrameOrbit.e`
read derived quantities.

```{code-cell} ipython3
state_position, state_velocity = walk.to_cartesian()
print("position [AU]:  ", np.asarray(state_position).round(5))
print("velocity [AU/d]:", np.asarray(state_velocity).round(5))
rebuilt = FrameOrbit.from_cartesian(state_position, state_velocity, mu_AU3_per_d2=mu)
print(f"period from the state: {float(rebuilt.period_d):.2f} d")
```

The period recovered from a single position and velocity is the period of the orbit we
started with, so the stored orbit is a faithful summary of the state.


## What you can now do

You can read what each field of a `FrameOrbit` holds and rebuild a position from them: the
quaternion gives the plane axes, the eccentricity vector gives the ellipse in the plane, the
epoch and rate give the mean longitude, and Kepler's equation turns that into a point. You can
build an orbit from classical elements or from a position and velocity, and convert back, and
you know where the classical numbers break. The next page, {doc}`charts`, builds on one more
fact: an orbit has many names, and each name has places where it fails. A fit needs one of
them as its coordinates.
