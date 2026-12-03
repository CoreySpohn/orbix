"""Clip: three familiar turns, then one quaternion turn, carry the axes to the sky.

Medium gate: the viewpoint is fixed, but the claim is a path. The plane axes
f, g, h turn about three named axes in order, and the same end layout is then
reached by one turn about one axis; a strip of four stills hides which turn
carries which axis and that the final pose is shared. Ground 3 (live walk
through, read silently with reading holds); the page carries the four-panel
still of the same turns, so it reads without the video.

Motion contract. Each turn moves only f, g, h, the disk and the ellipse
(rigidly, as one body), the traces of the three arrow tips and the angle
readout. The sky frame, the star, the rotation axis, the step column and the
ghost arrows stay still while a turn plays; the axis appears before the turn
and the readout counts with it. The camera never moves.
"""

import eyepiece as ep
import numpy as np

from .common import (
    COLORS,
    FPS,
    START,
    VIEW,
    Column,
    PlaneParts,
    SceneAxes,
    ink,
    new_figure,
    plane_axes_of,
    readout_pair,
    single_turn,
    sky_frame,
    turn_by,
    turn_list,
    walk_orbit,
)

ROW_Y = [0.95, 0.81, 0.67, 0.53, 0.39, 0.17]
TURN_S = 3.2
QUAT_S = 4.2

ROWS = [
    ("Start: face-on", "$f$ north, $g$ east, $h$ toward you"),
    ("Turn 1: $u=\\omega+M_0$", "about the line of sight"),
    ("Turn 2: $i$", "about the line of nodes"),
    ("Turn 3: $\\Omega$", "about the line of sight"),
    (
        "Again from the start:",
        "one quaternion turn about one axis\nfaint arrows: end of the three turns",
    ),
    ("Same $f$, $g$, $h$", ""),
]
ALT = (
    "Animation. A star sits at the center of a gray disk seen face-on, with three "
    "arrows from it: f "
    "pointing north in cyan, g pointing east in pink and h pointing toward the "
    "observer in purple, "
    "and an ellipse in the disk. Three turns play one at a time with a dashed axis "
    "drawn first and an "
    "angle readout counting: u = omega + M0 about the line of sight, the inclination "
    "about the line "
    "of nodes, then the node longitude about the line of sight; each finished step "
    "dims in the list "
    "beside the scene. The layout then returns to the start, faint arrows mark where "
    "the three turns "
    "ended, and one turn about one new dashed axis, with its rotation angle counting, "
    "carries the "
    "same f, g and h onto exactly those faint arrows. The clip ends on the final "
    "layout and the "
    "four stored numbers of the quaternion."
)


class Clip:
    """Scene, plan and draw of the quaternion clip."""

    def __init__(self):
        """Build the scene, the stage and the plan."""
        self.orbit = walk_orbit()
        self.final = plane_axes_of(self.orbit)
        self.turns = turn_list()
        self.q_axis, self.q_angle, self.q_turn = single_turn(self.orbit)
        self.fig = new_figure()
        self.scene = SceneAxes(self.fig, (0.01, 0.03, 0.60, 0.94), half=1.5)
        ax = self.scene.ax
        self.sky = sky_frame(self.scene)
        times = float(self.orbit.epoch_d) + float(self.orbit.period_d) * np.linspace(
            0.0, 1.0, 200
        )
        ellipse_xy = np.asarray(
            self.orbit.plane_coordinates(np.asarray(times))[0]
        ) * float(self.orbit.a_AU)
        self.plane = PlaneParts(self.scene, ellipse_xy)

        # Rotation axes: one dashed line per phase, only the current one is drawn.
        self.axis_line = ax.plot([], [], "--", color=ink(1.0), lw=2.4, zorder=7)[0]
        self.axis_label = ax.text(
            0, 0, "", color=ink(1.0), fontsize=20, ha="center", va="center", zorder=9
        )
        self.traces = {
            n: ax.plot([], [], ":", color=COLORS[n], lw=2.6, zorder=4)[0] for n in "fgh"
        }
        # Faint arrows at the end of the three turns.
        self.ghost = {}
        for k, n in enumerate("fgh"):
            self.ghost[n] = self.scene.arrow(
                self.final[k] * 0.85,
                color=COLORS[n],
                lw=2.0,
                head_size=0.9,
                zorder=5,
                arrow_kw={"alpha": 0.55},
            )

        self.readouts = {
            "ro1": readout_pair(ax, (-1.62, -1.3), "$u=$\u2002", "$^\\circ$"),
            "ro2": readout_pair(ax, (-1.62, -1.3), "$i=$\u2002", "$^\\circ$"),
            "ro3": readout_pair(ax, (-1.62, -1.3), "$\\Omega=$\u2002", "$^\\circ$"),
            "roq": readout_pair(
                ax, (-1.62, -1.3), "turn angle $\\theta=$\u2002", "$^\\circ$"
            ),
        }
        for key, (_, _, deg) in zip(("ro1", "ro2", "ro3"), self.turns, strict=True):
            self.readouts[key].set(float(deg))
        self.readouts["roq"].set(float(np.rad2deg(self.q_angle)))

        quat = np.asarray(self.orbit.quat)
        rows = list(ROWS)
        numbers = ",\\ ".join(f"{c:.3f}" for c in quat)
        rows[5] = (rows[5][0], f"stored quat $=(w,x,y,z)$\n$({numbers})$")
        self.column = Column(self.fig, (0.63, 0.04, 0.36, 0.92), rows, ys=ROW_Y)

        # Stage groups.
        groups = {
            "sky": self.sky,
            "disk": [self.plane.disk],
            "orbit": [self.plane.ellipse],
            "axis": [self.axis_line, self.axis_label],
            "trace": list(self.traces.values()),
            "ghost": [r.artists["arrow"] for r in self.ghost.values()],
        }
        for n in "fgh":
            groups[f"arrow_{n}"] = [self.plane.arrows[n].artists["arrow"]]
            groups[f"label_{n}"] = [self.plane.labels[n]]
        for key, ro in self.readouts.items():
            groups[key] = list(ro.artists["text"])
        groups.update(self.column.groups)
        self.stage = ep.motion.Stage(groups)

        self.plan = self._plan()
        self.moves = {}
        self.k_last = self.plan.n_frames - 1

    # -- the clock ---------------------------------------------------------------
    def _plan(self):
        knobs = {
            "turn1": 0.0,
            "turn2": 0.0,
            "turn3": 0.0,
            "qturn": 0.0,
            "mode": 0,
            "phase": 0,
            "layout": 1.0,
        }
        tl = ep.clock.Timeline(knobs, tempo=ep.clock.Tempo(factor=1.0, settle_s=0.5))
        tl.hold(0.4, name="open")
        tl.enter("sky", 0.8)
        tl.settle()
        tl.enter("plane", 0.8)
        tl.enter("orbit", 1.2)
        tl.text("row0")
        tl.enter("f", 0.7)
        tl.enter("g", 0.7)
        tl.enter("h", 0.7)
        tl.hold(1.2, name="read-start")
        for j in (1, 2, 3):
            tl.text(f"row{j}", also=(f"done{j - 1}",))
            tl.cut(f"phase{j}", to={"phase": j})
            tl.enter(f"axis{j}", 0.6, also=(f"ro{j}", f"tr{j}"))
            tl.hold(0.7, name=f"look{j}")
            tl.move(f"turn{j}", TURN_S, to=1.0)
            tl.hold(0.9, name=f"value{j}")
            tl.leave(f"axis{j}", 0.5, also=(f"ro{j}", f"tr{j}"))
        tl.text("row4", also=("done3",))
        tl.leave("layout", 0.6)
        tl.cut("to-quat", to={"mode": 1})
        tl.cut("phase4", to={"phase": 4})
        tl.enter("layout", 0.8)
        tl.enter("ghost", 0.8)
        tl.enter("axis4", 0.6, also=("roq", "tr4"))
        tl.hold(1.0, name="lookq")
        tl.move("qturn", QUAT_S, to=1.0)
        tl.hold(1.2, name="landq")
        tl.text("row5", also=("done4",))
        tl.hold(3.0, name="close")
        return tl.at_fps(FPS)

    # -- one frame ---------------------------------------------------------------
    def pose(self, k):
        """Plane axes (rows f, g, h) and the active path samples for frame ``k``."""
        v = self.plan.value
        if v(k, "mode") < 0.5:
            s = [v(k, "turn1"), v(k, "turn2"), v(k, "turn3")]
            axes = START.copy()
            for (axis, ang, _), sj in zip(self.turns, s, strict=True):
                axes = turn_by(axis, sj * ang, axes)
            phase = int(v(k, "phase"))
            return axes, phase
        return turn_by(self.q_axis, v(k, "qturn") * self.q_angle, START), 4

    def trace_for(self, k, phase):
        """Tip paths of f, g, h for the turn in progress, up to its present progress."""
        v = self.plan.value
        if phase == 4:
            axis, ang, s = self.q_axis, self.q_angle, v(k, "qturn")
            base = START
        else:
            base = START.copy()
            for axis_j, ang_j, _ in self.turns[: phase - 1]:
                base = turn_by(axis_j, ang_j, base)
            axis, ang, _ = self.turns[phase - 1]
            s = v(k, f"turn{phase}")
        steps = np.linspace(0.0, s, 28)
        tips = np.stack(
            [turn_by(axis, t * ang, base) * 0.85 for t in steps]
        )  # (steps, 3 axes, 3)
        return VIEW.project(tips)

    def draw(self, k):
        """Set every artist from the plan values of frame ``k``."""
        v = self.plan.value
        axes, phase = self.pose(k)
        layout = v(k, "layout")
        grow = {n: v(k, n) for n in "fgh"}
        self.plane.set_axes(axes, grow=grow)

        phase_for_axis = max(phase, 1)
        if phase_for_axis == 4:
            a_vec = self.q_axis
            name = "$\\hat n$"
        else:
            a_vec = self.turns[phase_for_axis - 1][0]
            name = ""
        pts = VIEW.project(np.array([-1.35 * a_vec, 1.35 * a_vec]))
        self.axis_line.set_data(*pts.T)
        label_xy = VIEW.project(1.55 * a_vec)
        self.axis_label.set_position(tuple(label_xy))
        self.axis_label.set_text(name)

        if phase >= 1:
            tr = self.trace_for(k, phase)
            for idx, n in enumerate("fgh"):
                self.traces[n].set_data(*tr[:, idx, :].T)

        levels = {
            "sky": v(k, "sky"),
            "disk": v(k, "plane") * layout,
            "orbit": v(k, "orbit") * layout,
            "axis": max(v(k, f"axis{j}") for j in (1, 2, 3, 4)),
            "trace": max(v(k, f"tr{j}") for j in (1, 2, 3, 4)),
            "ghost": v(k, "ghost") * 0.9,
        }
        for n in "fgh":
            levels[f"arrow_{n}"] = min(1.0, 8.0 * grow[n]) * layout
            levels[f"label_{n}"] = grow[n] * layout
        for key in self.readouts:
            levels[key] = v(k, key)
        for i in range(6):
            dim = v(k, f"done{i}") if i < 5 else 0.0
            levels[f"row{i}"] = (v(k, f"row{i}"), 1.0 - 0.5 * dim)
        self.stage.weigh(levels)

        # Readout counts with its turn.
        for j in (1, 2, 3):
            self.readouts[f"ro{j}"].update(v(k, f"turn{j}"))
        self.readouts["roq"].update(v(k, "qturn"))

    def waivers(self):
        """Transient pass of the h label over its own tip trace while the turn plays."""
        return [
            ep.testing.Waive(
                "on-marks",
                self.plane.labels["h"],
                "the label rides the arrow tip, so it crosses the dotted trace of "
                "its own tip for a few frames mid-turn",
            )
        ]

    def end_state(self):
        """Final f, g, h of the three turns and of the quaternion turn, for the gate."""
        three = START.copy()
        for axis, ang, _ in self.turns:
            three = turn_by(axis, ang, three)
        one = turn_by(self.q_axis, self.q_angle, START)
        return three, one, self.final


def build():
    """Return the figure and the frame function."""
    clip = Clip()
    return clip.fig, clip.draw, clip
