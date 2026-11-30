"""Test doubles for code that consumes orbix.

:class:`FixedObserver` holds an observer at one barycentric position, so a
consumer's test can state the parallax it expects by hand. A test of the seam
itself uses a real trajectory (:class:`orbix.observatory.GeocentricObserver` or
:class:`orbix.observatory.L2HaloObserver`).
"""

import equinox as eqx
import jax.numpy as jnp
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array, ArrayLike

from orbix.observatory.observer import AbstractObserver

__all__ = ["FixedObserver"]


class FixedObserver(AbstractObserver):
    """An observer held at one barycentric ICRS position at every time.

    Covers every time, like the analytic observers.

    Attributes:
        at_AU: Barycentric ICRS position [AU], shape ``(3,)``.

    Example:
        >>> import jax.numpy as jnp
        >>> from hwoutils.epoch import Epoch
        >>> observer = FixedObserver(jnp.array([0.0, 1.0, 0.0]))
        >>> observer.position_AU(Epoch(2451545.0), jnp.zeros(2)).shape
        (2, 3)
    """

    at_AU: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse a position that is not one 3-vector.

        Raises:
            ValueError: If ``at_AU`` does not have shape ``(3,)``.
        """
        if self.at_AU.shape != (3,):
            raise ValueError(f"at_AU must have shape (3,); got {self.at_AU.shape}")

    def position_AU(self, epoch: Epoch, time_d: ArrayLike) -> Array:
        """The fixed barycentric ICRS position [AU] at every time.

        Args:
            epoch: Day zero of ``time_d``; unused, the position does not move.
            time_d: Days from ``epoch``; any shape.

        Returns:
            Position [AU], shape ``time_d.shape + (3,)``, barycentric ICRS.
        """
        return jnp.broadcast_to(self.at_AU, (*jnp.shape(time_d), 3))
