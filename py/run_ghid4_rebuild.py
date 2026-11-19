#!/usr/bin/env python3
"""gh_id=4 check with freshly integrated orbit libraries (see ghid_check.py).

Best near-spherical and best compact point; the observations as in gh_id=3 (symmetry 't',
paired bootstrap noise of the doubled copy), model Targets (KinemDatasetGH) symmetry 'a', the
symmetry of the axisymmetric potential (Q36); the libraries are integrated anew with the IC seed
of the selected rows and not stored. History under gh_id=4.
Run from py/:  python run_ghid4_rebuild.py --int-times 100,300,600,1000 --dry-run
"""
import sys

from ghid_check import main

if __name__ == '__main__':
    sys.exit(main('rebuild', gh_id=4))
