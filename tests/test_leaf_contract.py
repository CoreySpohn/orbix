"""Construction turns host values into strong working-precision leaves."""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import canonical

from orbix.system.core import Body, SkyFrame


def _working():
    return canonical(jnp.ones(())).dtype


def test_python_numbers_become_strong_working_precision_leaves():
    """A Python mass becomes a strong working-precision array."""
    body = Body(1.0)
    assert body.mass_Msun.dtype == _working()
    assert not body.mass_Msun.weak_type


def test_numpy_values_take_the_working_precision():
    """NumPy float32 scalars are widened to the working precision."""
    frame = SkyFrame(
        np.float32(10.0),
        ra_deg=np.float32(1.0),
        dec_deg=np.float32(2.0),
    )
    assert frame.dist_pc.dtype == _working()
    assert frame.ra_deg.dtype == _working()
    assert frame.dec_deg.dtype == _working()
