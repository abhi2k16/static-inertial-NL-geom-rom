"""Cost of one cubic force fit at panel sizes (static_rule.md Section 4 fit, unchanged: monomials of degrees 2 and 3, columns scaled to unit RMS,
ridge 1e-8 by augmentation, numpy lstsq), with synthetic data of the right shape (time and memory do not depend on the values).

    python time_fit.py <r>   -> prints terms, samples, augmented matrix GB, fit CPU/wall seconds, peak working set GB; single-thread BLAS
"""
import os
import sys
import time

for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import psutil

import rom as R


def main(r):
    poly = R.Polynomial(np.ones(r), (2, 3))
    n = 2 * poly.n_terms
    rng = np.random.default_rng(1)
    q = 2 * rng.random((n, r)) - 1
    theta = rng.standard_normal((n, r))
    c, w = time.process_time(), time.perf_counter()
    poly.fit(q, theta, 1e-8)
    cpu, wall = time.process_time() - c, time.perf_counter() - w
    peak = psutil.Process().memory_info().peak_wset / 1e9
    print(f"r={r} terms={poly.n_terms} samples={n} augmented={(n + poly.n_terms) * poly.n_terms * 8 / 1e9:.2f} GB "
          f"fit_cpu={cpu:.0f} s wall={wall:.0f} s peak_working_set={peak:.2f} GB", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
