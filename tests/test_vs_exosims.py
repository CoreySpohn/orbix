"""Planets and a telescope at L2 where EXOSIMS puts them.

The numbers of EXOSIMS 3.7.0alpha lie in ``reference/exosims.json``, with the commit
that they came from; ``reference/make_exosims_numbers.py`` wrote them. So these tests
need no EXOSIMS and always run.

EXOSIMS takes the planets from the ephemeris DE432s of JPL. orbix takes them from mean
elements (Vallado 2013), which leave out how the planets pull on each other. For the
halo both codes read one table, and what differs is where the Earth is.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from hwoutils.epoch import Epoch

from orbix.observatory import L2HaloObserver
from orbix.observatory.solar_system import (
    OBLIQUITY_J2000_DEG,
    planet_position_ecliptic,
)

EXOSIMS = json.loads((Path(__file__).parent / "reference" / "exosims.json").read_text())
MJD = Epoch(2400000.5, 0.0, scale="tai")  # time_d is then the MJD itself


@pytest.fixture(scope="module")
def telescope():
    """The halo orbit of EXOSIMS, from the same day on."""
    return L2HaloObserver.from_default(EXOSIMS["equinox_mjd_tai"], halo_start_day=0.0)


# The largest distance [AU] between these mean elements and DE432s over 2000 to 2050,
# every week, rounded up.
@pytest.mark.parametrize(
    "body, farthest_AU",
    [
        ("Mercury", 6e-5),
        ("Venus", 1.3e-4),
        ("Earth", 2e-4),
        ("Mars", 1.1e-3),
        ("Jupiter", 2e-2),
        ("Saturn", 6e-2),
    ],
)
@pytest.mark.parametrize("day", range(4))
def test_planet_ecliptic(body, farthest_AU, day):
    """Fails if a digit of an element, the frame or the direction of motion is wrong."""
    own = planet_position_ecliptic(body, MJD, EXOSIMS["planets_mjd_tai"][day])
    distance = np.linalg.norm(own - np.array(EXOSIMS["planets_AU"][body][day]))
    assert distance < farthest_AU


@pytest.mark.parametrize("day", range(6))
def test_halo_ecliptic(telescope, day):
    """Fails if the halo is mirrored, runs backward or starts on another day.

    The telescope strays up to 5.6e-3 AU from the line between Sun and Earth. Both codes
    read its places there from one table, and carry them with an Earth that is right to
    2e-4 AU, as above.
    """
    own = telescope.position_ecliptic_AU(MJD, EXOSIMS["halo_mjd_tai"][day])
    assert np.linalg.norm(own - np.array(EXOSIMS["halo_AU"][day])) < 2e-4


def test_halo_period(telescope):
    """Both codes read the period of one table, so only rounding is allowed."""
    np.testing.assert_allclose(
        telescope.period_yr, EXOSIMS["halo_period_yr"], rtol=1e-14
    )


def test_orbit_distance_from_sun(telescope):
    """The Earth is 0.983 to 1.017 AU from the Sun and L2 0.010 AU farther out."""
    distance = [
        np.linalg.norm(telescope.position_ecliptic_AU(MJD, day))
        for day in EXOSIMS["halo_mjd_tai"]
    ]
    assert 0.99 < min(distance) and max(distance) < 1.03


def test_obliquity_j2000():
    """EXOSIMS writes the obliquity with six digits behind the point, in degrees."""
    np.testing.assert_allclose(
        OBLIQUITY_J2000_DEG, EXOSIMS["obliquity_j2000_deg"], rtol=0, atol=5.1e-7
    )
