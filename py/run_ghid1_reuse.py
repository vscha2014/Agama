#!/usr/bin/env python3
"""gh_id=1 check on existing orbit libraries (see ghid_check.py).

Best near-spherical and best compact point; observational Target symmetry 'n' with paired
bootstrap noise of the doubled copy, model Targets 't'; the stored libraries are loaded
(integration is blocked), a gh_id=0 control runs on the same library. History under gh_id=1.
Run from py/:  python run_ghid1_reuse.py --dry-run
"""
import sys

from ghid_check import main

if __name__ == '__main__':
    sys.exit(main('reuse'))
