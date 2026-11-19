#!/usr/bin/env python3
"""gh_id=2 check with freshly integrated orbit libraries (see ghid_check.py).

Best near-spherical and best compact point; observational Target and model Targets
(KinemDatasetGH) symmetry 'n', paired bootstrap noise of the doubled copy; the libraries are
integrated anew with the IC seed of the selected rows and not stored. History under gh_id=2.
Run from py/:  python run_ghid2_rebuild.py --dry-run
"""
import sys

from ghid_check import main

if __name__ == '__main__':
    sys.exit(main('rebuild'))
