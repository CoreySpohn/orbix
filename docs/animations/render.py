"""Render the orbit-representation clips to ``docs/_static/animations/``.

Run by hand (never by the Sphinx build)::

    python -m docs.animations.render [clip ...] [--sheets DIR] [--skip-check]

Each clip writes ``<name>.mp4`` and ``<name>-poster.png``. Before encoding, the
clip must pass ``eyepiece.testing.assert_clip`` and the independent gates below.
"""

import argparse
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")

import eyepiece as ep

from orbix.system import FrameOrbit

from . import assembled_orbit, eccentricity_vector, quaternion_turns
from .common import DPI, FPS

OUT = Path(__file__).resolve().parents[1] / "_static" / "animations"
CLIPS = {
    "quaternion-turns": quaternion_turns,
    "eccentricity-vector": eccentricity_vector,
    "assembled-orbit": assembled_orbit,
}
TOL = 1e-9


def gate_quaternion(clip):
    """Three turns, one turn and orbix all end on the same f, g, h."""
    three, one, final = clip.end_state()
    basis = np.asarray(clip.orbit.plane_basis())  # columns f, g (east, north, away)
    out = {
        "three_vs_one_turn": float(np.abs(three - one).max()),
        "three_vs_orbix_axes": float(np.abs(three - final).max()),
        "fg_vs_plane_basis": float(np.abs(three[:2].T - basis).max()),
        "axis_unit": abs(float(np.linalg.norm(clip.q_axis)) - 1.0),
    }
    return out


def gate_eccentricity(clip):
    """The ellipse follows the vector through e=0 and omega jumps by pi there."""
    n = clip.plan.n_frames
    k = n - 1
    ex, ey = clip.vec[k]
    e = float(np.hypot(ex, ey))
    # The clip measures the vector in (f, g) with f north; orbix measures omega
    # from east toward north.
    omega = float(np.pi / 2 - np.arctan2(ey, ex))
    ref = FrameOrbit.from_classical(
        a_AU=1.0,
        e=e,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=omega,
        M0_rad=0.0,
        mu_AU3_per_d2=1.0,
        epoch_d=0.0,
    )
    t = float(ref.period_d) * np.linspace(0.0, 1.0, 4000, endpoint=False)
    xy = np.asarray(ref.at(jnp.asarray(t))[0])[:, :2]
    pts = np.asarray(clip.ellipses[k])
    ref_xy = xy
    d = np.sqrt(((pts[:, None, :] - ref_xy[None, :, :]) ** 2).sum(-1)).min(1)
    jumps = np.diff(clip.omega)
    cuts = clip.cut_frames
    jump_at_cut = (
        float(abs(abs(jumps[cuts[0] - 1]) - np.pi)) if len(cuts) else float("nan")
    )
    smooth = np.delete(np.abs(jumps), cuts - 1)
    return {
        "ellipse_vs_orbix_curve": float(d.max()),
        "omega_jump_minus_pi": jump_at_cut,
        "max_omega_step_off_cut": float(smooth.max()),
        "e_at_cut": float(clip.e[cuts[0]]) if len(cuts) else float("nan"),
    }


def gate_assembled(clip):
    """Planet positions and offsets equal the library's."""
    return clip.gate()


GATES = {
    "quaternion-turns": (
        gate_quaternion,
        {
            "three_vs_one_turn": TOL,
            "three_vs_orbix_axes": TOL,
            "fg_vs_plane_basis": TOL,
            "axis_unit": TOL,
        },
    ),
    "eccentricity-vector": (
        gate_eccentricity,
        {
            "ellipse_vs_orbix_curve": 2e-3,
            "omega_jump_minus_pi": 1e-6,
            "e_at_cut": 1e-9,
            "max_omega_step_off_cut": 0.2,
        },
    ),
    "assembled-orbit": (
        gate_assembled,
        {
            "position_vs_at_AU": TOL,
            "offset_vs_offsets_arcsec": TOL,
            "last_frame_vs_at_AU": TOL,
            "pose_vs_plane_basis_AU": TOL,
            "pose_vs_quat_axes": TOL,
        },
    ),
}


def render(name, sheets=None, check=True):
    """Check, gate, encode and poster one clip."""
    module = CLIPS[name]
    fig, draw, clip = module.build()
    waive = tuple(clip.waivers()) if hasattr(clip, "waivers") else ()
    if check:
        ep.testing.assert_clip(fig, draw, clip.plan, waive=waive)
    gate, limits = GATES[name]
    values = gate(clip)
    for key, limit in limits.items():
        status = "ok" if values[key] <= limit else "FAIL"
        print(f"  gate {key} = {values[key]:.3g} (limit {limit:g}) {status}")
        if values[key] > limit:
            raise SystemExit(f"gate {key} failed for {name}")
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / f"{name}.mp4"
    n = clip.plan.n_frames
    ep.render.animate(fig, lambda f, k: draw(k), n, fps=FPS).save(str(mp4), dpi=DPI)
    poster_k = int(getattr(clip, "poster_frame", n - 1))
    ep.render.render_poster(
        lambda: (fig, lambda f, k: draw(k)),
        n,
        poster_k,
        OUT / f"{name}-poster.png",
        dpi=DPI,
    )
    print(f"  {name}: {n / FPS:.1f} s, {mp4.stat().st_size / 1e6:.2f} MB")
    if sheets:
        ep.testing.review_sheet(Path(sheets) / f"{name}.png", str(mp4), plan=clip.plan)


def main(argv=None):
    """Render the named clips (all by default)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="*", default=list(CLIPS))
    parser.add_argument("--sheets", default=None)
    parser.add_argument("--skip-check", action="store_true")
    args = parser.parse_args(argv)
    for name in args.clips:
        print(name)
        render(name, args.sheets, check=not args.skip_check)


if __name__ == "__main__":
    sys.exit(main())
