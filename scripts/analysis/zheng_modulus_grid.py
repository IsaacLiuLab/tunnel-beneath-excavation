"""Responses of Zheng et al. (2010) Test A (Case 1) at alpha = 1 over a grid of soil moduli, full slip.

Used by the parameter intervals (zheng_intervals.py) and by the derivation of alpha and E from the earth pressure alone
("Consistency across stages and response types", zheng_pressure_only.py). For each modulus the eleven responses of Case 1 (pressure a0 and a2 and moment
amplitude at section A, convergence at sections D and E for four stages) are computed for the base unloading and for
the wall friction with beta = 1. Grid: 17 moduli from 30 to 300 MPa, equally spaced in log E, rounded to 0.1 MPa.

Input: data/cases/case01_zheng_test_A.json, data/measured/zheng2010_testA_*.csv.
Output: results/zheng_modulus_grid.json (E in kPa, responses as in results/case01_zheng_test_a.json).
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tunnel_excavation import io
from tunnel_excavation import centrifuge_records as cr

MODULI = np.round(np.geomspace(30e3, 300e3, 17), -2)
WORKERS = 8


def responses(task):
    """Eleven responses of one load part ("base" or "wall") for one modulus."""
    Es, part = task
    return cr.zheng_groups(io.load_case(1), float(Es), part)["values"]


def main():
    t_start = time.time()
    tasks = [(Es, part) for Es in MODULI for part in ("wall", "base")]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        values = dict(zip(tasks, pool.map(responses, tasks)))
    meas = cr.zheng_measured()
    out = dict(E_kPa=MODULI, names=list(cr.ZHENG_NAMES), measured=meas["values"],
               base=[values[(E, "base")] for E in MODULI], wall=[values[(E, "wall")] for E in MODULI],
               note="responses at alpha = 1, full slip; base unloading and wall friction with beta = 1",
               runtime_s=time.time() - t_start)
    io.save_results("zheng_modulus_grid", out)
    print(f"{len(MODULI)} moduli, runtime {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
