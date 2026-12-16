"""The driver of zkprobe/chain_c (`python3 -m zkprobe.chain_c.bench`) with more verifier
repetitions.  The driver times the C-helper verifier 3 times per row (`verify_reps=3`, not a
command-line option); this wrapper only raises that default and passes every argument
through unchanged, so that min and median are taken over VERIFY_REPS (default 7) runs.
The numpy verifier stays at one run per row, as in the driver.

    python3 bench/final_runs/chain_c_headline.py <the driver's arguments>
"""
import functools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import zkprobe.chain_c.bench as B                              # noqa: E402

B.run_one = functools.partial(B.run_one, verify_reps=int(os.environ.get("VERIFY_REPS", "7")))

if __name__ == "__main__":
    B.main(sys.argv[1:])
