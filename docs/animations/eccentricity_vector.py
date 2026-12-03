"""Clip: the eccentricity vector passes through zero smoothly; (e, omega) jumps by pi.

Medium gate: a sweep whose tracked mark cannot be matched across a strip
(ground 4, S3: a sign reversal). The vector is carried through the origin in
one straight motion; the mark in the (e, omega) rectangle jumps at e = 0, an
event a row of stills cannot show happening. The page's static figure of the
vector and its ellipse is the still.

Motion contract. During a move only the quantities it names change: the
vector grows (length, then ellipse and periapsis marker), turns (direction),
or slides through the origin. The ellipse is always orbix's own
``FrameOrbit.plane_coordinates`` for the current (ex, ey). The (e, omega)
rectangle's axes are built first and never rescale. The one discontinuity is
the declared cut of the (e, omega) mark at e = 0.
"""

import textwrap

import eyepiece as ep
import jax.numpy as jnp
import numpy as np

from .common import COLORS, FPS, ink, new_figure, plane_ellipses

LEN_MAX = 0.4
THETA0 = np.deg2rad(35.0)
THETA1 = np.deg2rad(105.0)


def wrap(text, width=60):
    """Break a caption into lines that fit the frame."""
    return textwrap.fill(text, width=width)


CAPTIONS = {
    "cap0": "At $e=0$ the orbit is a circle around the star.",
    "cap1": (
        "The eccentricity vector points from the star to periapsis. Its length is $e$."
    ),
    "cap2": "Turn the vector: the ellipse and periapsis turn with it.",
    "cap3": "Now carry it straight toward the origin.",
    "cap4": "At the origin $e=0$: a circle, with no periapsis to point at.",
    "cap5": "In $(e,\\omega)$ the mark jumps by $\\pi$ in $\\omega$ and keeps going.",
    "cap6": "Carry the vector out the other side: nothing in the orbit jumped.",
    "cap7": (
        "The vector moves along one straight line; $(e,\\omega)$ cannot. orbix stores "
        "the vector."
    ),
}
ALT = (
    "Animation. Left, an orbit plane with the star, the f axis in cyan pointing right "
    "and the g axis in "
    "pink pointing up, and a circle around the star. Right, an empty rectangle with e "
    "on the horizontal "
    "axis and the periapsis angle omega, from 0 to 2 pi, on the vertical axis. A "
    "purple eccentricity "
    "vector grows from the star: its length is e, it points to periapsis, and the "
    "circle becomes an "
    "ellipse while a purple dot traces the same state in the rectangle. The vector "
    "turns, and the "
    "ellipse and dot follow. The vector is then carried in a straight line toward the "
    "star: the "
    "ellipse relaxes to a circle at e = 0, where the periapsis marker disappears, and "
    "in the rectangle "
    "the dot jumps by pi in omega, joined to its old place by a dashed line. The "
    "vector continues out "
    "the other side, the ellipse grows the other way round, and the dot rises again "
    "at the new omega. "
    "The clip ends with the straight path of the vector on the left and the jump on "
    "the right."
)


class Clip:
    """Scene, plan and draw of the eccentricity-vector clip."""

    def __init__(self):
        """Build the scene, the stage and the plan."""
        self.fig = new_figure()
        fig = self.fig
        # Left: the orbit plane.
        w, h = fig.get_size_inches() * np.array([0.52, 0.76])
        self.left = fig.add_axes((0.02, 0.15, 0.52, 0.76))
        half = 1.55
        self.left.set_xlim(-half * w / h, half * w / h)
        self.left.set_ylim(-half, half)
        self.left.set_aspect("equal", adjustable="box")
        self.left.axis("off")
        L = self.left
        self.star = L.plot(
            [0],
            [0],
            "*",
            color=COLORS["star"],
            ms=22,
            mec="black",
            mew=0.6,
            zorder=8,
            ls="none",
        )[0]
        self.axis_arrows = {}
        self.axis_labels = {}
        for name, tip, lab in (
            ("f", (1.45, 0.0), (1.62, 0.0)),
            ("g", (0.0, 1.15), (0.0, 1.34)),
        ):
            self.axis_arrows[name] = ep.motion.arrow(
                (0.0, 0.0),
                tip,
                ax=L,
                color=COLORS[name],
                lw=2.6,
                head_size=1.0,
                zorder=4,
                grow="scaled",
            )
            self.axis_labels[name] = L.text(
                *lab,
                f"${name}$",
                color=COLORS[name],
                fontsize=24,
                ha="center",
                va="center",
            )
        (self.ellipse,) = L.plot([], [], color=ink(0.85), lw=2.6, zorder=3)
        (self.tip_trace,) = L.plot([], [], ":", color=COLORS["e"], lw=2.4, zorder=5)
        self.vector = ep.motion.arrow(
            (0.0, 0.0),
            (0.0, 0.0),
            ax=L,
            color=COLORS["e"],
            lw=4.0,
            head_size=1.3,
            zorder=7,
            grow="scaled",
        )
        self.vector_label = L.text(
            0,
            0,
            "$\\vec{e}$",
            color=COLORS["e"],
            fontsize=26,
            ha="center",
            va="center",
            zorder=9,
        )
        (self.peri,) = L.plot([], [], "o", color="black", ms=9, zorder=8, ls="none")
        self.peri_label = L.text(
            0,
            0,
            "periapsis",
            color=ink(1.0),
            fontsize=22,
            ha="center",
            va="center",
            zorder=9,
        )
        self.e_text = L.text(
            -half * w / h + 0.1,
            -1.2,
            "",
            color=COLORS["e"],
            fontsize=29,
            ha="left",
            va="center",
        )
        self.left_title = L.text(
            -half * w / h + 0.1,
            1.5,
            "in the orbit plane",
            color=ink(1.0),
            fontsize=25,
            ha="left",
            va="center",
        )

        # Right: the (e, omega) rectangle.
        R = fig.add_axes((0.62, 0.30, 0.35, 0.52))
        self.right = R
        R.set(
            xlim=(0.0, 0.5),
            ylim=(0.0, 2.0 * np.pi),
            xticks=[0.0, 0.2, 0.4],
            yticks=[0.0, np.pi, 2.0 * np.pi],
        )
        R.set_yticklabels(["0", "$\\pi$", "$2\\pi$"])
        R.set_xticklabels(["", "0.2", "0.4"])
        R.set_xlabel("eccentricity $e$", fontsize=24)
        R.set_ylabel("angle of periapsis $\\omega$", fontsize=24)
        R.set_title("the same path in $(e,\\omega)$", fontsize=25)
        R.tick_params(labelsize=21)
        for side in ("top", "right"):
            R.spines[side].set_visible(False)
        (self.path,) = R.plot([], [], color=COLORS["e"], lw=3.0, zorder=3)
        (self.dot,) = R.plot(
            [],
            [],
            "o",
            color=COLORS["e"],
            ms=12,
            mec="black",
            mew=0.6,
            zorder=6,
            ls="none",
        )
        (self.connector,) = R.plot(
            [0.0, 0.0], [THETA1, THETA1 + np.pi], "--", color=ink(1.0), lw=2.2, zorder=4
        )
        self.jump_label = R.text(
            0.012,
            THETA1 + np.pi / 2,
            "jumps by $\\pi$",
            color=ink(1.0),
            fontsize=24,
            ha="left",
            va="center",
        )
        fig.canvas.draw()
        self.build_axes = ep.motion.build_axes(R, axis="both", label=True, title=True)

        # Captions.
        self.captions = {
            key: self.fig.text(
                0.5,
                0.02,
                wrap(text),
                ha="center",
                va="bottom",
                fontsize=25,
                color=ink(1.0),
                linespacing=1.15,
            )
            for key, text in CAPTIONS.items()
        }
        groups = {
            "frame": [
                self.star,
                self.axis_arrows["f"].artists["arrow"],
                self.axis_arrows["g"].artists["arrow"],
                *self.axis_labels.values(),
                self.left_title,
            ],
            "circle": [self.ellipse],
            "trace": [self.tip_trace, self.path],
            "dot": [self.dot],
            "peri": [self.peri],
            "plabel": [self.peri_label],
            "vector": [self.vector.artists["arrow"]],
            "vlabel": [self.vector_label],
            "etext": [self.e_text],
            "connector": [self.connector, self.jump_label],
        }
        groups.update({key: [t] for key, t in self.captions.items()})
        self.stage = ep.motion.Stage(groups)

        self.plan = self._plan()
        self._precompute()

    def _plan(self):
        knobs = {"grow": 0.0, "turn": 0.0, "slide": 0.0, "slide2": 0.0, "side": 0}
        tl = ep.clock.Timeline(knobs, tempo=ep.clock.Tempo(factor=1.0, settle_s=0.5))
        tl.hold(0.4, name="open")
        tl.enter("frame", 1.0)
        tl.enter("circle", 1.0)
        tl.enter("axes", 2.4)
        tl.text("cap0")
        tl.hold(1.6, name="read0")
        tl.leave("cap0", 0.3)
        tl.text("cap1", also=("etext",))
        tl.hold(1.2, name="read1")
        tl.move("grow", 3.4, to=1.0)
        tl.hold(1.2, name="value-grow")
        tl.leave("cap1", 0.3)
        tl.text("cap2")
        tl.hold(0.8, name="read2")
        tl.move("turn", 3.2, to=1.0)
        tl.hold(1.0, name="value-turn")
        tl.leave("cap2", 0.3)
        tl.text("cap3")
        tl.hold(0.8, name="read3")
        tl.move("slide", 3.4, to=1.0)
        tl.leave("cap3", 0.3)
        tl.text("cap4")
        tl.hold(2.0, name="read4")
        tl.leave("cap4", 0.3)
        tl.cut("jump", to={"side": 1})
        tl.enter("connector", 0.5)
        tl.text("cap5")
        tl.hold(2.2, name="read5")
        tl.leave("cap5", 0.3)
        tl.text("cap6")
        tl.move("slide2", 3.4, to=1.0)
        tl.hold(1.0, name="value-out")
        tl.leave("cap6", 0.3)
        tl.text("cap7")
        tl.hold(4.0, name="close")
        return tl.at_fps(FPS)

    # -- the state at each frame, derived from the plan only ---------------------
    def state(self, k):
        """Signed length ``s`` along the direction, its angle, and the side."""
        v = self.plan.value
        if v(k, "slide2") > 0.0:
            s = -LEN_MAX * v(k, "slide2")
            theta = THETA1
        elif v(k, "slide") > 0.0:
            s = LEN_MAX * (1.0 - v(k, "slide"))
            theta = THETA1
        elif v(k, "turn") > 0.0:
            s = LEN_MAX
            theta = THETA0 + (THETA1 - THETA0) * v(k, "turn")
        else:
            s = LEN_MAX * v(k, "grow")
            theta = THETA0
        if v(k, "slide") >= 1.0 and v(k, "slide2") <= 0.0:
            s, theta = 0.0, THETA1
        return s, theta

    def _precompute(self):
        n = self.plan.n_frames
        s_all, th_all = np.zeros(n), np.zeros(n)
        for k in range(n):
            s_all[k], th_all[k] = self.state(k)
        self.vec = np.stack(
            [s_all * np.cos(th_all), s_all * np.sin(th_all)], -1
        )  # (ex, ey) per frame
        self.e = np.abs(s_all)
        side = np.array([self.plan.value(k, "side") for k in range(n)])
        # omega is the direction of the vector: theta on the + side, theta + pi after
        # the sign flip.
        omega = np.where(side > 0.5, th_all + np.pi, th_all)
        self.omega = omega
        self.ellipses = np.asarray(
            plane_ellipses(jnp.asarray(self.vec[:, 0]), jnp.asarray(self.vec[:, 1]))
        )
        grow_started = np.array([self.plan.value(k, "grow") > 0 for k in range(n)])
        self.started = grow_started
        # Path in (e, omega): gap at the declared cut.
        cut_frames = np.nonzero(np.diff(side) > 0.5)[0] + 1
        self.cut_frames = cut_frames

    def draw(self, k):
        """Set every artist from the plan values of frame ``k``."""
        v = self.plan.value
        s, theta = self.state(k)
        ex, ey = s * np.cos(theta), s * np.sin(theta)
        e = abs(s)
        omega = theta + np.pi * v(k, "side")
        # Left panel.
        self.ellipse.set_data(*self.ellipses[k].T)
        self.vector.update(1.0, tail=(0.0, 0.0), head=(ex, ey))
        if e > 1e-6:
            normal = np.array([-ey, ex]) / e  # left of the direction of travel
            self.vector_label.set_position((ex + 0.3 * normal[0], ey + 0.3 * normal[1]))
        self.tip_trace.set_data(*self.vec[: k + 1].T)
        if e > 1e-6:
            d = np.array([ex, ey]) / e
            peri = (1.0 - e) * d
            self.peri.set_data([peri[0]], [peri[1]])
            beyond = peri + 0.3 * d
            self.peri_label.set_position((beyond[0], beyond[1]))
        # Peri marker fades in with e and out as e reaches zero.
        peri_level = min(1.0, e / 0.12)
        self.e_text.set_text(f"$e={e:.2f}$")
        # Right panel.
        trace_e = self.e[: k + 1].copy()
        trace_w = self.omega[: k + 1].copy()
        trace_e = np.where(self.started[: k + 1], trace_e, np.nan)
        # Break the line at the cut: insert a NaN in place of the first post-cut sample.
        for c in self.cut_frames:
            if c <= k:
                trace_w[c] = np.nan
        self.path.set_data(trace_e, trace_w)
        shown = v(k, "grow") > 0.0
        self.dot.set_data([e], [omega] if shown else [np.nan])
        self.build_axes.update(v(k, "axes"))
        # Stage.
        levels = {
            "frame": v(k, "frame"),
            "circle": v(k, "circle"),
            "trace": v(k, "frame") * float(shown),
            "dot": float(shown) * v(k, "axes"),
            "peri": peri_level * v(k, "frame") * float(e > 1e-6),
            "plabel": v(k, "frame")
            * float(e > 1e-6)
            * min(1.0, max(0.0, (e - 0.12) / 0.08)),
            "vector": float(e > 1e-6) * v(k, "frame"),
            "vlabel": float(e > 1e-6)
            * v(k, "frame")
            * min(1.0, max(0.0, (e - 0.12) / 0.08)),
            "etext": v(k, "etext"),
            "connector": v(k, "connector"),
        }
        for key in self.captions:
            levels[key] = v(k, key)
        self.stage.weigh(levels)


def build():
    """Return the figure and the frame function."""
    clip = Clip()
    return clip.fig, clip.draw, clip
