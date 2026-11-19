#!/usr/bin/env python3
"""gh_id=3 check on existing orbit libraries (see ghid_check.py).

Best near-spherical and best compact point; the observations are binned as in gh_id=0
(symmetry 't'), only the bootstrap noise of the doubled copy is the negative of the
original's (Q35 alone); model Targets 't'. The stored libraries are loaded (integration is
blocked), a gh_id=0 control runs on the same library. History under gh_id=3.
Run from py/:  python run_ghid3_reuse.py --dry-run
"""
import sys

from ghid_check import main

if __name__ == '__main__':
    sys.exit(main('reuse', gh_id=3))
