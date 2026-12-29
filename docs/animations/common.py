"""Shared pieces of the orbit-representation explainer clips.

The clips draw the walkthrough orbit of ``docs/explanation/orbit_representation.md``
with one fixed camera. Every geometric quantity comes from orbix: the stored
orbit is ``FrameOrbit.from_classical``, the plane axes are ``rotate(quat, e_k)``,
the turns are ``from_axis_angle`` and ``rotate``, and the in-plane ellipse is
``FrameOrbit.plane_coordinates``. The camera is a fixed orthographic projection
of the page's 3D view (elevation 20, azimuth 150, east to the left, north up),
applied by hand so the marks can be eyepiece's 2D moves.

Frame: this module only holds helpers; the clips own their medium argument.
"""

from dataclasses import dataclass

import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import G, Msun2kg
from matplotlib.patches import Polygon

from orbix.system import FrameOrbit, from_axis_angle, rotate

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

FPS = 30
DPI = 100
FIG_SIZE = (12.8, 7.2)

MU = G * Msun2kg  # G is in AU^3 kg^-1 d^-2, so MU is in AU^3/d^2
ELEMENTS = dict(a_AU=1.0, e=0.3, i_deg=60.0, W_deg=40.0, w_deg=65.0, M0_deg=40.0)
DIST_PC = 10.0

AWAY = np.array([0.0, 0.0, 1.0])
NORTH = np.array([0.0, 1.0, 0.0])
EAST = np.array([1.0, 0.0, 0.0])
# Plane axes f, g, h in (east, north, away) at the start: face-on,
# f north, g east, h toward the observer.
START = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

ARROW_LEN = 0.85
DISK_RADIUS = 1.3


def walk_orbit():
    """The walkthrough orbit, built the way the page builds it."""
    el = ELEMENTS
    return FrameOrbit.from_classical(
        a_AU=el["a_AU"],
        e=el["e"],
        i_rad=np.deg2rad(el["i_deg"]),
        W_rad=np.deg2rad(el["W_deg"]),
        w_rad=np.deg2rad(el["w_deg"]),
        M0_rad=np.deg2rad(el["M0_deg"]),
        mu_AU3_per_d2=MU,
        epoch_d=0.0,
    )


def plane_axes_of(orbit):
    """The orbit's own f, g, h in (east, north, away), as rows."""
    return np.stack([np.asarray(rotate(orbit.quat, v)) for v in jnp.eye(3)])


def turn_list():
    """The three familiar turns as (axis, signed angle in radians, angle in degrees)."""
    el = ELEMENTS
    u = el["w_deg"] + el["M0_deg"]
    return [
        (AWAY, -np.deg2rad(u), u),
        (NORTH, -np.deg2rad(el["i_deg"]), el["i_deg"]),
        (AWAY, -np.deg2rad(el["W_deg"]), el["W_deg"]),
    ]


def hamilton(a, b):
    """Product of scalar-first quaternions: turn b, then turn a (the page's helper)."""
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def turn_by(axis, angle_rad, vectors):
    """Rotate row vectors about a fixed sky axis with orbix."""
    return np.asarray(
        rotate(
            from_axis_angle(np.asarray(axis, float), angle_rad),
            np.asarray(vectors, float),
        )
    )


def start_quaternion():
    """The starting layout as a half turn about the axis between east and north."""
    return np.asarray(from_axis_angle(np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), np.pi))


def single_turn(orbit):
    """The one quaternion turn that carries the start layout onto the sky.

    Returns the unit axis, the angle in radians (0 to pi) and the quaternion.
    It is the stored quaternion with the starting layout taken off,
    ``quat = turn * q_start``.
    """
    q_start = start_quaternion()
    conj = q_start * np.array([1.0, -1.0, -1.0, -1.0])
    q = hamilton(np.asarray(orbit.quat, float), conj)
    if q[0] < 0:
        q = -q
    angle = 2.0 * np.arccos(np.clip(q[0], -1.0, 1.0))
    axis = q[1:] / np.linalg.norm(q[1:])
    return axis, angle, q


@dataclass(frozen=True)
class View:
    """A fixed orthographic camera on (east, north, away) coordinates."""

    elev_deg: float = 20.0
    azim_deg: float = 150.0

    def basis(self):
        """Screen right, up and toward-the-viewer, as rows in (east, north, away)."""
        el, az = np.deg2rad(self.elev_deg), np.deg2rad(self.azim_deg)
        # Plotting axes are (away, east, north), as on the page.
        right = np.array([-np.sin(az), np.cos(az), 0.0])
        up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
        toward = np.array(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        )
        to_sky = lambda p: np.array([p[1], p[2], p[0]])  # noqa: E731
        return np.stack([to_sky(right), to_sky(up), to_sky(toward)])

    def project(self, points):
        """Screen (x, y) of (east, north, away) points of any leading shape."""
        b = self.basis()
        points = np.asarray(points, float)
        return np.stack([points @ b[0], points @ b[1]], axis=-1)


VIEW = View()
COLORS = {
    "f": hwostyle.palette.cyan,
    "g": hwostyle.palette.pink,
    "h": hwostyle.palette.purple,
    "e": hwostyle.palette.purple,
    "planet": hwostyle.palette.pink,
    "star": hwostyle.palette.yellow,
}


def ink(level=1.0):
    """Text or neutral ink at a contrast level."""
    return ep.style.neutral(level)


class SceneAxes:
    """The 2D screen of the projected scene, with equal aspect and no frame."""

    def __init__(self, fig, rect, half=1.4):
        """Create the artists."""
        w, h = fig.get_size_inches() * np.array([rect[2], rect[3]])
        self.ax = fig.add_axes(rect)
        self.ax.set_xlim(-half * w / h, half * w / h)
        self.ax.set_ylim(-half, half)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.axis("off")

    def arrow(self, vector, *, color, lw=3.4, head_size=1.15, zorder=6, **kw):
        """An eyepiece arrow from the origin to the projected vector, in the scene."""
        return ep.motion.arrow(
            (0.0, 0.0),
            tuple(VIEW.project(vector)),
            ax=self.ax,
            color=color,
            lw=lw,
            head_size=head_size,
            zorder=zorder,
            grow="scaled",
            **kw,
        )

    def text(self, vector, s, *, color, fontsize=20, pad=1.14, **kw):
        """A label riding on the projected tip of a vector."""
        xy = VIEW.project(np.asarray(vector) * pad)
        return self.ax.text(
            *xy,
            s,
            color=color,
            ha="center",
            va="center",
            fontsize=fontsize,
            zorder=9,
            **kw,
        )


def sky_frame(scene, length=1.35):
    """East, north and away as thin gray arrows with labels, plus the star."""
    artists = []
    for vec, name, pad in (
        (EAST, "east", 1.17),
        (NORTH, "north", 1.17),
        (AWAY, "away", 1.5),
    ):
        res = scene.arrow(vec * length, color=ink(0.5), lw=1.3, head_size=0.7, zorder=3)
        artists += [res.artists["arrow"]]
        artists.append(
            scene.text(vec * length, name, color=ink(0.62), fontsize=15, pad=pad)
        )
    star = scene.ax.plot(
        [0.0],
        [0.0],
        "*",
        color=COLORS["star"],
        ms=22,
        mec="black",
        mew=0.6,
        zorder=8,
        ls="none",
    )[0]
    return [*artists, star]


class PlaneParts:
    """The orbit plane on screen: disk, ellipse, and the f, g, h arrows with labels."""

    def __init__(self, scene, ellipse_xy):
        """Create the artists."""
        ax = scene.ax
        self.scene = scene
        self.ellipse_xy = np.asarray(ellipse_xy)
        theta = np.linspace(0.0, 2 * np.pi, 72)
        self.rim = np.stack([np.cos(theta), np.sin(theta)], -1) * DISK_RADIUS
        self.disk = Polygon(
            np.zeros((len(theta), 2)),
            closed=True,
            facecolor=ink(0.5),
            edgecolor=ink(0.4),
            alpha=0.18,
            lw=0.8,
            zorder=1,
        )
        ax.add_patch(self.disk)
        (self.ellipse,) = ax.plot([], [], color=ink(0.85), lw=2.4, zorder=2)
        self.arrows = {}
        self.labels = {}
        for name in "fgh":
            self.arrows[name] = scene.arrow(
                START["fgh".index(name)] * ARROW_LEN, color=COLORS[name]
            )
            self.labels[name] = scene.text(
                START["fgh".index(name)] * ARROW_LEN,
                f"${name}$",
                color=COLORS[name],
                fontsize=24,
            )
        self.set_axes(START)

    def disk_xy(self, axes):
        """The disk rim projected for plane axes ``axes`` (rows f, g, h)."""
        pts = self.rim[:, :1] * axes[0] + self.rim[:, 1:] * axes[1]
        return VIEW.project(pts)

    def ellipse_points(self, axes):
        """The 3D ellipse points in the sky frame for plane axes ``axes``."""
        return self.ellipse_xy[:, :1] * axes[0] + self.ellipse_xy[:, 1:] * axes[1]

    def set_axes(self, axes, grow=None):
        """Place every part for plane axes ``axes`` (rows f, g, h)."""
        axes = np.asarray(axes)
        self.disk.set_xy(self.disk_xy(axes))
        self.ellipse.set_data(*VIEW.project(self.ellipse_points(axes)).T)
        for k, name in enumerate("fgh"):
            tip = axes[k] * ARROW_LEN
            u = 1.0 if grow is None else grow.get(name, 1.0)
            self.arrows[name].update(u, tail=(0.0, 0.0), head=tuple(VIEW.project(tip)))
            tip2d = VIEW.project(tip)
            norm = float(np.hypot(*tip2d))
            direction = tip2d / norm if norm > 1e-6 else np.array([0.0, 1.0])
            self.labels[name].set_position(tuple(tip2d + 0.2 * direction))


class Column:
    """A right-hand column of step rows (heading and detail), staged by group."""

    def __init__(self, fig, rect, rows, ys):
        """Create the artists."""
        self.ax = fig.add_axes(rect)
        self.ax.set(xlim=(0, 1), ylim=(0, 1))
        self.ax.axis("off")
        self.groups = {}
        for i, ((heading, detail), y) in enumerate(zip(rows, ys, strict=True)):
            parts = [
                self.ax.text(
                    0.0,
                    y,
                    heading,
                    va="top",
                    ha="left",
                    fontsize=19,
                    fontweight="bold",
                    color=ink(1.0),
                )
            ]
            if detail:
                parts.append(
                    self.ax.text(
                        0.03,
                        y - 0.05,
                        detail,
                        va="top",
                        ha="left",
                        fontsize=16,
                        color=ink(1.0),
                        linespacing=1.3,
                    )
                )
            self.groups[f"row{i}"] = parts


def new_figure():
    """The 1280 x 720 light figure the docs clips draw on."""
    hwostyle.use("light")
    plt.rcParams.update({"font.size": 16, "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI, facecolor="white")
    return fig


def readout_pair(ax, xy, prefix, suffix, fmt=".1f", fontsize=22, digits=3):
    """A counting readout anchored at an axes point."""
    return ep.motion.readout(
        ep.motion.Anchor(ax=ax, xy=xy),
        0.0,
        fmt=fmt,
        prefix=prefix,
        suffix=suffix,
        digits=digits,
        ease="linear",
        fontsize=fontsize,
        color=ink(1.0),
    )


_QUAT_ID = jnp.array([1.0, 0.0, 0.0, 0.0])
_ONE_PERIOD = jnp.linspace(
    0.0, 2.0 * jnp.pi, 240
)  # one period when n = 1 rad per unit time


@jax.jit
def plane_ellipses(ex, ey):
    """Orbix's in-plane track, in units of a, for each (ex, ey): shape (K, 240, 2).

    The orbit is built straight from the stored eccentricity vector, so a vector
    through the origin is a circle and the track is smooth there.
    """

    def one(x, y):
        orbit = FrameOrbit(
            a_AU=1.0, n_rad_per_d=1.0, ex=x, ey=y, quat=_QUAT_ID, epoch_d=0.0
        )
        return orbit.plane_coordinates(_ONE_PERIOD)[0]

    return jax.vmap(one)(ex, ey)
