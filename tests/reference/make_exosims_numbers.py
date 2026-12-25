"""Write ``exosims.json``: where EXOSIMS puts the planets and a telescope at L2.

This is the only file here that calls EXOSIMS (https://github.com/dsavransky/EXOSIMS,
BSD 3-Clause license). ``test_vs_exosims.py`` reads the numbers and needs no EXOSIMS::

    git -C EXOSIMS archive <commit> | tar -x -C src
    pip install ./src
    python make_exosims_numbers.py --commit <commit>

EXOSIMS takes the planets from the ephemeris DE432s of JPL, which it fetches from
https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de432s.bsp. All vectors
are heliocentric and ecliptic, in AU, x to z.
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.time import Time
from EXOSIMS.Observatory.ObservatoryL2Halo import ObservatoryL2Halo
from EXOSIMS.util.get_dirs import get_downloads_dir

BODIES = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn"]
PLANET_MJD = [51544.5, 55000.0, 58000.0, 60000.0]
HALO_MJD = [60575.25, 60600.0, 60650.0, 60700.0, 60750.0, 60800.0]
EQUINOX_MJD = 60575.25


def main():
    """Ask EXOSIMS for every number and write the file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--commit", required=True, help="of the EXOSIMS that runs")
    commit = parser.parse_args().commit
    observatory = ObservatoryL2Halo(equinox=EQUINOX_MJD, haloStartTime=0)
    if not observatory.havejplephem:
        raise RuntimeError("EXOSIMS did not find jplephem and used mean elements")
    kernel = Path(get_downloads_dir()) / "de432s.bsp"
    days = Time(np.array(PLANET_MJD), format="mjd", scale="tai")
    planets = {
        body: observatory.solarSystem_body_position(days, body, eclip=True)
        .to_value(u.AU)
        .tolist()
        for body in BODIES
    }
    days = Time(np.array(HALO_MJD), format="mjd", scale="tai")
    text = {
        "source": {
            "made_by": "tests/reference/make_exosims_numbers.py",
            "exosims": version("EXOSIMS"),
            "exosims_commit": commit,
            "ephemeris": "de432s.bsp",
            "ephemeris_sha256": hashlib.sha256(kernel.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "astropy": version("astropy"),
            "jplephem": version("jplephem"),
        },
        "equinox_mjd_tai": EQUINOX_MJD,
        "planets_mjd_tai": PLANET_MJD,
        "planets_AU": planets,
        "halo_mjd_tai": HALO_MJD,
        "halo_AU": observatory.orbit(days, eclip=True).to_value(u.AU).tolist(),
        "halo_period_yr": float(observatory.period_halo),
        "obliquity_j2000_deg": float(observatory.obe(0.0)),
    }
    path = Path(__file__).with_name("exosims.json")
    path.write_text(json.dumps(text, indent=1) + "\n")


if __name__ == "__main__":
    main()
