# Progress

## Current phase: 2 COMPLETE — ready to begin Phase 3

---

## Phase 1 — PDE Solver (COMPLETE)

**Status:** All 5 tests passed.

Key numbers:
- Operator residual: 3×10⁻¹³
- Integral conservation error: 3% (threshold: 5%)
- Batch solve agreement: 4×10⁻¹⁶

Files: `environment/pde.py`, `environment/sensing.py`, `tests/test_pde.py`

---

## Phase 2 — EnKF Oracle (COMPLETE)

**Status:** All three checks passed on seed=123, n=1000, N=500, r=2.0.

Key numbers:
- Check 1 (1D vs analytic KF): mean error 0.117σ, var rel err 0.108 (thresholds: 3σ, 40%)
- Check 2 (coverage ECE): 0.0122 (threshold: 0.05)
  - Per-alpha empirical coverage: 0.519 / 0.707 / 0.891 / 0.935 / 0.979 at α=0.5/0.7/0.9/0.95/0.99
- Check 3 (monotonicity): 0 violations (threshold: ≤3)
  - Mean entropy trajectory: 0.47 → −2.51 → −3.98 → −5.29 nats at t=0,9,19,29

Oracle configuration (locked):
- Reflecting BCs for x* ∈ [0,1]² (3-iteration loop, method-of-images)
- Multiplicative inflation r=2.0 on x* spatial components only (not log_alpha)
- r chosen by held-out grid search: seed=99, n=400 episodes (never seen in diagnostic)
- Adjoint trick: L^T ψ = w(p_t) once per step; h = −α(ψ·G(x*))
- Separable Gaussian: F = G1d @ ψ.reshape(N,N) @ G1d.T per step (~0.5 ms)

Files: `oracle/enkf.py`, `oracle/diagnose_enkf.py`, `tests/test_enkf.py`

---

## Phase 3 — Dataset Generation (NOT STARTED)

**Current blocker:** None. Awaiting go-ahead from supervisor.

**Exact next action on resume:**
```
.venv/bin/python environment/data_gen.py data
```
This runs `generate_and_cache_all('data')` which produces:
- `data/train.h5` — 10,000 episodes (seed=0)
- `data/val.h5`   —  2,000 episodes (seed=100000)
- `data/test.h5`  —  2,000 episodes (seed=200000)

After generation: confirm file sizes, report generation rate (eps/s), spot-check 10 episodes manually (check positions in [0,1]², observations finite, log_alpha in reasonable range).

Files to verify after generation: `environment/data_gen.py`

---

## Phase 4 — Model Training (NOT STARTED)

Files written but not executed: `model/encoder.py`, `model/decoder.py`, `model/source_head.py`, `model/filter_model.py`, `model/training.py`

Dev run first: 2,000 episodes, 5 epochs, N_dev=100. Check no KL collapse.

---

## Phase 5 — Evaluation (NOT STARTED)

Files written but not executed: `evaluation/metrics.py`, `evaluation/plots.py`, `evaluation/evaluate.py`

---

## Supervisor notes

- Inflation factor r=2.0 was derived from a held-out set (seed=99, n=400) that is disjoint from both the diagnostic set (seed=42, n=300) and the final validation set (seed=123, n=1000). This chain-of-custody is clean.
- Hard clipping was replaced with reflecting BCs before r was tuned — the two fixes are not confounded.
- All code for Phases 3–5 was written in the same session as Phase 2 but has not been run.
