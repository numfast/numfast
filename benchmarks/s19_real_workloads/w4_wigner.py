# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""W4: Wigner quasiprobability distribution of a Kerr state - applied science.

A full workflow from a physical state to its phase-space portrait:

  1. state      coherent state |alpha> in a 40-dimensional Fock space and
                Kerr evolution exp(-i (pi/2) n^2) -> density matrix rho
  2. tables     the Clenshaw recurrence tables of the Wigner kernel
  3. grid       the 129 x 129 phase-space window
  4. pack       f32 cast + upload of rho/tables and the uniform parameters
  5. compute    the whole grid in ONE WGSL kernel via nf.kernel - the
                substantial part: nx*ny*M*M Clenshaw steps
  6. download   the f32 result back to the host
  7. oracle     an independent NumPy implementation of the analytic
                Fock-basis formula, and qutip.wigner (the domain library)
                when qutip is importable

    python w4_wigner.py --grid 129 --repeats 5
    python w4_wigner.py --grid 33 --repeats 1 --no-qutip   # CI smoke

Every run prints one JSON document. The state is a mathematically defined
physical input (no random sampling), so the same numbers come out anywhere.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import median_iqr, ms, now, peak_rss_mb, rss_mb  # noqa: E402

N = 40            # Fock-space dimension of the demo state
ALPHA = 2.0       # coherent-state amplitude
CHI_T = math.pi / 2
LIM = 5.0         # phase-space half-window
TOL_K = 2e-6      # f32 kernel vs f64 oracle (the demo's declared gate)


def build_state():
    """Coherent state alpha in N Fock states, then Kerr exp(-i chi n^2)."""
    amp = np.empty(N)
    mag = math.exp(-(ALPHA * ALPHA) / 2)
    for n in range(N):
        amp[n] = mag
        mag *= ALPHA / math.sqrt(n + 1)
    phases = -CHI_T * np.arange(N, dtype=np.float64) ** 2
    psi = amp * np.exp(1j * phases)
    return psi, np.outer(psi, psi.conj())


def build_tables():
    """The demo's Clenshaw tables (tabA, tabB, tabS)."""
    a = np.zeros((N, N))
    b = np.zeros((N, N))
    s = np.zeros(N)
    for L in range(N):
        s[L] = 1.0 / math.sqrt(L + 1)
        for k in range(1, N):
            a[L, k] = math.sqrt(((k - 1) * (L + k - 1)) / ((L + k) * k))
            b[L, k] = 1.0 / math.sqrt((L + k) * k)
    return a, b, s


def oracle_direct(rho, xvec):
    """Independent NumPy oracle: the analytic Fock-basis Wigner formula.

    W(x,p) = sum_n rho_nn T_nn + 2 Re sum_{n>m} rho_nm conj(T_nm),
    T_nm = (-1)^m sqrt(2^(n-m) m!/n!) (x+ip)^(n-m) e^(-r^2) L_m^(n-m)(2r^2)/pi
    (n >= m). This is a different algorithm from the kernel's Clenshaw
    recurrence: same answer, different arithmetic.
    """
    from scipy.special import eval_genlaguerre
    X, Y = np.meshgrid(xvec, xvec)
    R2 = X * X + Y * Y
    Z = X + 1j * Y
    E = np.exp(-R2)
    out = np.zeros_like(R2)
    rho = np.asarray(rho)
    for n in range(rho.shape[0]):
        for m in range(n + 1):
            if rho[n, m] == 0 and rho[m, n] == 0:
                continue
            c = ((-1) ** m * math.sqrt(2.0 ** (n - m)
                                      * math.factorial(m) / math.factorial(n)))
            T = c * Z ** (n - m) * E * eval_genlaguerre(m, n - m, 2 * R2) / math.pi
            if n == m:
                out += rho[n, m].real * T.real
            else:
                # the double sum visits (n,m) and (m,n): one pair, both terms
                out += (rho[n, m] * np.conj(T) + rho[m, n] * T).real
    return out


def reorder_bindings(wgsl):
    """Move the uniform to the last binding (the NumFast kernel contract)."""
    mapping = {"rhoRe": 0, "rhoIm": 1, "tabA": 2, "tabB": 3, "tabS": 4,
               "outW": 5, "P": 6}

    def repl(m):
        return f"@binding({mapping[m.group(2)]}) var<{m.group(1)}> {m.group(2)}"

    out = re.sub(r"@binding\(\d+\) var<([^>]*?)>\s*(\w+)", repl, wgsl)
    strip = lambda s: re.sub(r"@binding\(\d+\)", "@binding(N)", s)
    assert strip(out) == strip(wgsl), "reorder changed the shader beyond bindings"
    return out


def run(grid, repeats, use_qutip):
    import numfast as nf

    t_start = now()  # one interval: run start -> first result downloaded
    out = {"grid": grid, "N": N, "alpha": ALPHA, "chi": "pi/2", "lim": LIM,
           "repeats": repeats}
    t_init = now()
    nf.get_kernel()
    out["init_ms"] = ms(t_init)

    t0 = now()
    psi, rho = build_state()
    out["state_ms"] = ms(t0)

    t0 = now()
    tab_a, tab_b, tab_s = build_tables()
    out["tables_ms"] = ms(t0)

    t0 = now()
    dx = (2 * LIM) / (grid - 1)
    xvec = -LIM + dx * np.arange(grid, dtype=np.float64)
    out["grid_ms"] = ms(t0)

    # The first tensor creation brings up the GPU device; time it apart so
    # "pack" does not silently contain a one-time device start.
    t0 = now()
    probe = nf.tensor(np.zeros(4, dtype=np.float32))
    out["gpu_init_ms"] = ms(t0)
    del probe

    # pack: f32 cast + upload
    t0 = now()
    t_rho_re = nf.tensor(rho.real.astype(np.float32))
    t_rho_im = nf.tensor(rho.imag.astype(np.float32))
    t_a = nf.tensor(tab_a.astype(np.float32))
    t_b = nf.tensor(tab_b.astype(np.float32))
    t_s = nf.tensor(tab_s.astype(np.float32))
    tout = nf.tensor(None, length=grid * grid)
    uni = np.zeros(12, dtype=np.uint32)
    uni[:4] = [N, grid, grid, 0]
    uni[4:] = np.frombuffer(struct.pack(
        "<8f", -LIM, dx, -LIM, dx, math.sqrt(2.0), 1.0 / math.pi, 0.0, 0.0),
        dtype=np.uint32)
    t_uni = nf.tensor(uni, dtype="u32", usage=["uniform", "copyDst"])
    out["pack_ms"] = ms(t0)

    # The kernel path must be the real WebGPU tensor backend, never a
    # host-side imitation.
    backend = nf.get_kernel().alias["tensor_backend"]()
    out["tensor_backend"] = backend
    assert backend == "webgpu", f"tensor backend is {backend}, not webgpu"

    wgsl = reorder_bindings((HERE / "wigner_kernel.wgsl").read_text(
        encoding="utf-8"))

    t0 = now()
    kern = nf.kernel(wgsl)
    out["kernel_compile_ms"] = ms(t0)

    dispatch_args = dict(inputs=[t_rho_re, t_rho_im, t_a, t_b, t_s], output=tout,
                         uniforms=[t_uni],
                         dispatch=((grid, grid, 1), (8, 8, 1)))

    # cold: the first dispatch pays the shader compile; the first download
    # pays the queue drain + transfer. Both are one-time, reported apart.
    t0 = now()
    kern.run(**dispatch_args)
    out["kernel_cold_ms"] = ms(t0)
    t0 = now()
    got = tout.download().reshape(grid, grid).astype(np.float64)
    out["download_cold_ms"] = ms(t0)
    out["e2e_wall_ms"] = ms(t_start)

    # warmup: untimed dispatches + downloads, so the timed repeats see a
    # steady-state device and queue
    for _ in range(2):
        kern.run(**dispatch_args)
        tout.download()

    # timed repeats: submission, download (queue drain + transfer) and the
    # full interval are recorded separately; the full interval is the real
    # GPU work, the submission alone is not
    disp, down, comp = [], [], []
    for _ in range(repeats):
        t0 = now()
        kern.run(**dispatch_args)
        t1 = now()
        got = tout.download().reshape(grid, grid).astype(np.float64)
        t2 = now()
        disp.append((t1 - t0) * 1000.0)
        down.append((t2 - t1) * 1000.0)
        comp.append((t2 - t0) * 1000.0)
    for name, vals in (("dispatch", disp), ("download", down),
                       ("compute", comp)):
        med, iqr, lo, hi = median_iqr(vals)
        out[f"kernel_{name}_ms"] = med
        out[f"kernel_{name}_iqr"] = iqr
        out[f"kernel_{name}_repeats"] = vals

    t0 = now()
    want = oracle_direct(rho, xvec)
    out["oracle_direct_ms"] = ms(t0)
    diff = np.abs(got - want)
    out["oracle_direct"] = {
        "max_abs": float(diff.max()),
        "outside_tol": int((diff > TOL_K).sum()),
        "tol": TOL_K,
    }

    if use_qutip:
        try:
            import qutip as qt
        except ImportError:
            out["oracle_qutip"] = {"skipped": "qutip not installed"}
            use_qutip = False
    if use_qutip:
        t0 = now()
        Wq = qt.wigner(qt.Qobj(rho), xvec, xvec)
        out["oracle_qutip_ms"] = ms(t0)
        dq = np.abs(got - Wq)
        out["oracle_qutip"] = {
            "version": qt.__version__,
            "max_abs": float(dq.max()),
            "outside_tol": int((dq > TOL_K).sum()),
        }
        out["qutip_vs_direct_max_abs"] = float(np.abs(Wq - want).max())
    else:
        out["oracle_qutip"] = None

    out["sum_of_stage_medians_ms"] = (
        out["init_ms"] + out["gpu_init_ms"] + out["state_ms"]
        + out["tables_ms"] + out["grid_ms"] + out["pack_ms"]
        + out["kernel_compile_ms"] + out["kernel_compute_ms"])
    out["sum_of_stage_medians_warm_ms"] = (
        out["state_ms"] + out["tables_ms"] + out["grid_ms"]
        + out["pack_ms"] + out["kernel_compute_ms"])
    out["compute_warm_ms"] = out["kernel_compute_ms"]
    out["peak_rss_mb"] = peak_rss_mb()
    out["rss_mb"] = rss_mb()
    out["versions"] = {"python": sys.version.split()[0],
                       "numpy": np.__version__}
    try:
        import scipy
        out["versions"]["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        import wgpu
        out["versions"]["wgpu"] = getattr(wgpu, "__version__", "?")
    except ImportError:
        pass
    if use_qutip:
        out["versions"]["qutip"] = qt.__version__
    out["correct"] = (out["oracle_direct"]["outside_tol"] == 0
                      and (out["oracle_qutip"] is None
                           or out["oracle_qutip"]["outside_tol"] == 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", type=int, default=129)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-qutip", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run(args.grid, args.repeats, not args.no_qutip)
    text = json.dumps(res)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n",
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
