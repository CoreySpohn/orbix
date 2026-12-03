"""Clip: the stored orbit assembled from its numbers, then the planet around it.

Medium gate: the rate is the concept (ground 2). The eccentricity vector and
the single quaternion turn are shown once each; the last beat is a planet
advancing at a constant rate in mean longitude, whose sky track grows as it
goes, and a strip of poses cannot show a rate or a track being traced. The
page's static figures are the stills; this clip is the one that ties them
together.

Motion contract. The eccentricity vector grows in the face-on plane and the
ellipse follows it; nothing else moves then. The quaternion turn moves the
plane, ellipse, vector, periapsis and f, g, h as one rigid body. The planet's
mean longitude then advances linearly with time (``Timeline.run``): the planet,
its drop line, its foot, the foot's 3D track and the sky panel's track move
together, and nothing else does. Positions are the page's chain from the stored
numbers (``kepler`` for the eccentric longitude), checked against
``FrameOrbit.at`` and ``offsets_arcsec`` by ``gate()``.
"""

import textwrap

import eyepiece as ep
import jax.numpy as jnp
import numpy as np
from matplotlib.patches import Polygon

from orbix.kepler import kepler

from .common import (
    COLORS,
    DIST_PC,
    FPS,
    START,
    VIEW,
    PlaneParts,
    SceneAxes,
    ink,
    new_figure,
    plane_axes_of,
    plane_ellipses,
    readout_pair,
    single_turn,
    sky_frame,
    turn_by,
    walk_orbit,
)


def wrap(text, width=60):
    """Break a caption into lines that fit the frame."""
    return textwrap.fill(text, width=width)


CAPTIONS = {
    "cap0": (
        "Start with the orbit's own plane, face-on: $f$ north, $g$ east, $h$ toward "
        "you."
    ),
    "cap1": (
        "The eccentricity vector $(e_x,\\,e_y)$ lies in the plane. The ellipse takes "
        "its shape from it."
    ),
    "cap2": "One quaternion turn about one axis carries the whole plane onto the sky.",
    "cap3": (
        "The planet starts at mean longitude zero, which fixes where it is on the "
        "ellipse."
    ),
    "cap4": "Mean longitude grows steadily. Kepler's equation gives the place.",
    "cap5": (
        "Drop the planet to the sky plane: east and north are what the telescope sees."
    ),
    "cap6": "The sky track, east to the left and north up.",
    "cap7": (
        "One period. The stored numbers give both the orbit in space and its track on "
        "the sky."
    ),
}
ALT = (
    "Animation. A star sits at the center of a gray disk seen face-on, with three "
    "arrows from it: f north "
    "in cyan, g east in pink and h toward the observer in purple. A purple "
    "eccentricity vector grows in the "
    "plane and a circle becomes an ellipse with a black periapsis dot. One dashed "
    "axis appears with a "
    "counting angle, and a single turn carries the plane, the ellipse, the vector and "
    "the arrows onto "
    "their tilted place on the sky. A pink planet appears on the ellipse; a "
    "mean-longitude counter runs "
    "from 0 to 360 degrees while the planet goes once around, a dotted line drops "
    "from it to the sky "
    "plane, and at the right a sky panel, east to the left and north up, draws the "
    "track its foot makes. "
    "The clip ends on the finished tilted orbit with its sky track."
)


def stored_plane_position(orbit, lam):
    """Plane position in units of a from mean longitude, using only the stored numbers.

    The chain of steps 4 and 5 of the page: ``kepler`` gives sin F and cos F, and
    the ellipse point at ``E = F - varpi`` is turned by ``varpi`` onto f and g.
    """
    ex, ey = float(orbit.ex), float(orbit.ey)
    e = np.hypot(ex, ey)
    varpi = np.arctan2(ey, ex)
    sin_f, cos_f = (np.asarray(v) for v in kepler(jnp.asarray(lam), ex, ey))
    big_e = np.arctan2(sin_f, cos_f) - varpi
    px, py = np.cos(big_e) - e, np.sqrt(1.0 - e**2) * np.sin(big_e)
    return np.stack(
        [
            np.cos(varpi) * px - np.sin(varpi) * py,
            np.sin(varpi) * px + np.cos(varpi) * py,
        ],
        -1,
    )


class Clip:
    """Scene, plan and draw of the assembled-orbit clip."""

    def __init__(self):
        """Build the scene, the stage and the plan."""
        self.orbit = walk_orbit()
        self.final = plane_axes_of(self.orbit)
        self.q_axis, self.q_angle, _ = single_turn(self.orbit)
        self.ex, self.ey = float(self.orbit.ex), float(self.orbit.ey)
        self.e = float(np.hypot(self.ex, self.ey))
        self.a = float(self.orbit.a_AU)
        self.period = float(self.orbit.period_d)
        self.fig = new_figure()
        self.scene = SceneAxes(self.fig, (0.01, 0.10, 0.60, 0.88), half=1.5)
        ax = self.scene.ax
        self.sky = sky_frame(self.scene)
        side = 1.15
        corners = np.array(
            [
                [-side, -side, 0.0],
                [side, -side, 0.0],
                [side, side, 0.0],
                [-side, side, 0.0],
            ]
        )
        self.sky_plane = Polygon(
            VIEW.project(corners),
            closed=True,
            facecolor=ink(0.5),
            edgecolor=ink(0.35),
            alpha=0.10,
            lw=1.0,
            zorder=0.5,
        )
        ax.add_patch(self.sky_plane)
        self.plane = PlaneParts(self.scene, np.zeros((240, 2)))
        # Eccentricity vector, periapsis marker.
        self.evec = self.scene.arrow(
            START[0] * 0.3, color=COLORS["e"], lw=4.0, head_size=1.3, zorder=7
        )
        (self.peri,) = ax.plot([], [], "o", color="black", ms=9, zorder=8, ls="none")
        self.evec_label = ax.text(
            0,
            0,
            "$\\vec{e}$",
            color=COLORS["e"],
            fontsize=24,
            ha="center",
            va="center",
            zorder=9,
        )
        # Rotation axis of the single turn.
        self.axis_line = ax.plot([], [], "--", color=ink(1.0), lw=2.4, zorder=7)[0]
        self.axis_label = ax.text(
            0,
            0,
            "$\\hat n$",
            color=ink(1.0),
            fontsize=20,
            ha="center",
            va="center",
            zorder=9,
        )
        self.axis_label.set_position(tuple(VIEW.project(1.55 * self.q_axis)))
        self.axis_line.set_data(
            *VIEW.project(np.array([-1.35 * self.q_axis, 1.35 * self.q_axis])).T
        )
        # Planet, its drop line, foot and the foot's track on the sky plane.
        (self.planet,) = ax.plot(
            [],
            [],
            "o",
            color=COLORS["planet"],
            ms=15,
            mec="black",
            mew=0.8,
            zorder=9,
            ls="none",
        )
        (self.drop,) = ax.plot([], [], ":", color=ink(1.0), lw=1.8, zorder=6)
        (self.foot,) = ax.plot(
            [], [], "o", mfc="white", mec="black", ms=9, zorder=6, ls="none"
        )
        (self.shadow,) = ax.plot([], [], color=ink(0.7), lw=1.8, zorder=2)
        self.lam_readout = readout_pair(
            ax, (-1.62, -1.3), "mean longitude $\\lambda=$\u2002", "$^\\circ$", digits=3
        )
        self.lam_readout.set(360.0)
        self.turn_readout = readout_pair(
            ax, (-1.62, -1.3), "turn angle $\\theta=$\u2002", "$^\\circ$", digits=3
        )
        self.turn_readout.set(float(np.rad2deg(self.q_angle)))

        # Sky panel: east to the left, north up.
        S = self.fig.add_axes((0.67, 0.31, 0.30, 0.50))
        self.sky_ax = S
        lim = 0.16
        S.set(
            xlim=(lim, -lim),
            ylim=(-lim, lim),
            xticks=[0.1, 0.0, -0.1],
            yticks=[-0.1, 0.0, 0.1],
        )
        S.set_aspect("equal", adjustable="box")
        S.set_xlabel("East offset [arcsec]", fontsize=17)
        S.set_ylabel("North offset [arcsec]", fontsize=17)
        S.set_title("on the sky", fontsize=20)
        S.tick_params(labelsize=15)
        for sp in ("top", "right"):
            S.spines[sp].set_visible(False)
        (self.sky_track,) = S.plot([], [], color=ink(0.85), lw=2.4, zorder=3)
        (self.sky_planet,) = S.plot(
            [],
            [],
            "o",
            color=COLORS["planet"],
            ms=13,
            mec="black",
            mew=0.8,
            zorder=6,
            ls="none",
        )
        (self.sky_star,) = S.plot(
            [0],
            [0],
            "*",
            color=COLORS["star"],
            ms=18,
            mec="black",
            mew=0.6,
            zorder=5,
            ls="none",
        )
        self.fig.canvas.draw()
        self.sky_build = ep.motion.build_axes(S, axis="both", label=True, title=True)

        self.captions = {
            key: self.fig.text(
                0.5,
                0.02,
                wrap(text),
                ha="center",
                va="bottom",
                fontsize=24,
                color=ink(1.0),
                linespacing=1.15,
            )
            for key, text in CAPTIONS.items()
        }
        groups = {
            "sky": [*self.sky, self.sky_plane],
            "disk": [self.plane.disk],
            "orbit": [self.plane.ellipse],
            "evec": [self.evec.artists["arrow"], self.evec_label],
            "peri": [self.peri],
            "axis": [self.axis_line, self.axis_label],
            "planet": [self.planet],
            "drop": [self.drop, self.foot, self.shadow],
            "skystar": [self.sky_star, self.sky_planet, self.sky_track],
            "lam": list(self.lam_readout.artists["text"]),
            "turn": list(self.turn_readout.artists["text"]),
        }
        for n in "fgh":
            groups[f"arrow_{n}"] = [self.plane.arrows[n].artists["arrow"]]
            groups[f"label_{n}"] = [self.plane.labels[n]]
        groups.update({key: [t] for key, t in self.captions.items()})
        self.stage = ep.motion.Stage(groups)

        self.plan = self._plan()
        self._precompute()

    def _plan(self):
        tl = ep.clock.Timeline(
            {"egrow": 0.0, "qturn": 0.0, "phase": 0.0},
            tempo=ep.clock.Tempo(factor=1.0, settle_s=0.5),
        )
        tl.hold(0.4, name="open")
        tl.enter("sky", 1.0)
        tl.text("cap0")
        tl.enter("disk", 0.8)
        tl.enter("orbit", 0.8)
        tl.enter("f", 0.6)
        tl.enter("g", 0.6)
        tl.enter("h", 0.6)
        tl.hold(1.0, name="read0")
        tl.leave("cap0", 0.3)
        tl.text("cap1")
        tl.hold(0.8, name="read1")
        tl.move("egrow", 2.6, to=1.0)
        tl.hold(0.8, name="value-e")
        tl.leave("cap1", 0.3)
        tl.text("cap2")
        tl.enter("axis", 0.6, also=("turn",))
        tl.hold(0.8, name="look-axis")
        tl.move("qturn", 3.8, to=1.0)
        tl.hold(0.8, name="landed")
        tl.leave("axis", 0.5, also=("turn",))
        tl.leave("cap2", 0.3)
        tl.text("cap3")
        tl.enter("planet", 0.6)
        tl.hold(1.0, name="read3")
        tl.leave("cap3", 0.3)
        tl.text("cap4", also=("lam",))
        tl.hold(0.6, name="read4")
        tl.leave("cap4", 0.3)
        tl.text("cap5")
        tl.enter("drop", 0.7)
        tl.hold(1.0, name="read5")
        tl.leave("cap5", 0.3)
        tl.text("cap6")
        tl.enter("skyaxes", 2.0)
        tl.enter("skystar", 0.6)
        tl.hold(0.6, name="read6")
        tl.leave("cap6", 0.3)
        tl.run("phase", 7.5, to=1.0)
        tl.text("cap7")
        tl.hold(3.0, name="close")
        return tl.at_fps(FPS)

    # -- derived from the plan only ----------------------------------------------
    def _precompute(self):
        n = self.plan.n_frames
        v = self.plan.value
        self.egrow = np.array([v(k, "egrow") for k in range(n)])
        vec = np.stack([self.egrow * self.ex, self.egrow * self.ey], -1)
        self.ellipses = (
            np.asarray(plane_ellipses(jnp.asarray(vec[:, 0]), jnp.asarray(vec[:, 1])))
            * self.a
        )
        self.vec = vec
        self.phase = np.array([v(k, "phase") for k in range(n)])
        self.lam = 2.0 * np.pi * self.phase  # n (t - t0) over one period
        self.plane_xy = stored_plane_position(self.orbit, self.lam)  # in units of a
        self.pose = np.stack([self._pose(k) for k in range(n)])
        self.sky_pos = (
            self.plane_xy[:, :1] * self.final[0] + self.plane_xy[:, 1:] * self.final[1]
        ) * self.a  # (east, north, away) in AU, planet at the final pose
        self.arcsec = self.sky_pos[:, :2] / DIST_PC
        self.started = self.phase > 0.0

    def _pose(self, k):
        return turn_by(self.q_axis, self.plan.value(k, "qturn") * self.q_angle, START)

    def planet_track(self):
        """Planet positions (AU) and offsets (arcsec) per frame, with times."""
        t_d = self.phase * self.period + float(self.orbit.epoch_d)
        return t_d, self.sky_pos, self.arcsec

    def draw(self, k):
        """Set every artist from the plan values of frame ``k``."""
        v = self.plan.value
        axes = self.pose[k]
        e_grow = self.egrow[k] + 0.0 * (v(k, "egrow") + v(k, "phase"))
        e_now = e_grow * self.e
        self.plane.ellipse_xy = self.ellipses[k]
        self.plane.set_axes(axes, grow={n: v(k, n) for n in "fgh"})
        ev = self.vec[k, 0] * axes[0] + self.vec[k, 1] * axes[1]
        self.evec.update(1.0, tail=(0.0, 0.0), head=tuple(VIEW.project(ev * self.a)))
        if e_now > 1e-6:
            tip = VIEW.project(ev * self.a)
            direction = tip / max(np.hypot(*tip), 1e-9)
            self.evec_label.set_position(tuple(tip + 0.16 * direction))
            peri = (1.0 - e_now) * (ev / np.linalg.norm(ev)) * self.a
            self.peri.set_data(*VIEW.project(peri)[:, None])
        pos = self.pose_free_position(k, axes)
        self.planet.set_data(*VIEW.project(pos)[:, None])
        foot = np.array([pos[0], pos[1], 0.0])
        self.drop.set_data(*VIEW.project(np.array([pos, foot])).T)
        self.foot.set_data(*VIEW.project(foot)[:, None])
        upto = np.nonzero(self.started[: k + 1])[0]
        first = 0 if self.started[0] else (upto[0] - 1 if len(upto) else 0)
        track = self.sky_pos[first : k + 1]
        feet = np.concatenate([track[:, :2], np.zeros((len(track), 1))], axis=1)
        self.shadow.set_data(*VIEW.project(feet).T)
        arc = self.arcsec[first : k + 1]
        self.sky_track.set_data(*arc.T)
        self.sky_planet.set_data(*self.arcsec[k][:, None])
        self.sky_build.update(v(k, "skyaxes"))
        self.lam_readout.update(self.phase[k])
        self.turn_readout.update(v(k, "qturn"))
        levels = {
            "sky": v(k, "sky"),
            "disk": v(k, "disk"),
            "orbit": v(k, "orbit"),
            "evec": float(e_now > 1e-6) * min(1.0, 6.0 * e_grow),
            "peri": float(e_now > 1e-6) * min(1.0, e_now / 0.12),
            "axis": v(k, "axis"),
            "planet": v(k, "planet"),
            "drop": v(k, "drop"),
            "skystar": v(k, "skystar"),
            "lam": v(k, "lam"),
            "turn": v(k, "turn"),
        }
        for n in "fgh":
            levels[f"arrow_{n}"] = min(1.0, 8.0 * v(k, n))
            levels[f"label_{n}"] = v(k, n)
        for key in self.captions:
            levels[key] = v(k, key)
        self.stage.weigh(levels)

    def pose_free_position(self, k, axes):
        """Planet in the sky frame, carried by this frame's plane axes."""
        return (self.plane_xy[k, 0] * axes[0] + self.plane_xy[k, 1] * axes[1]) * self.a

    # -- the independent gates ---------------------------------------------------
    def gate(self):
        """Positions and offsets equal the library's; the turn lands on plane_basis."""
        t_d, pos, arc = self.planet_track()
        library_pos = np.asarray(self.orbit.at(jnp.asarray(t_d))[0])
        library_arc = np.stack(
            [
                np.asarray(c)
                for c in self.orbit.offsets_arcsec(jnp.asarray(t_d), DIST_PC)
            ],
            -1,
        )
        drawn = np.stack(
            [self.pose_free_position(k, self.pose[k]) for k in range(len(t_d))]
        )
        last = self.plan.n_frames - 1
        basis = np.asarray(self.orbit.plane_basis())
        return {
            "position_vs_at_AU": float(np.abs(pos - library_pos).max()),
            "offset_vs_offsets_arcsec": float(np.abs(arc - library_arc).max()),
            "last_frame_vs_at_AU": float(np.abs(drawn[last] - library_pos[last]).max()),
            "pose_vs_plane_basis_AU": float(
                np.abs(self.pose[last][:2].T - basis).max()
            ),
            "pose_vs_quat_axes": float(np.abs(self.pose[last] - self.final).max()),
        }


def build():
    """Return the figure and the frame function."""
    clip = Clip()
    return clip.fig, clip.draw, clip
