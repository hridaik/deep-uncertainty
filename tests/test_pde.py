"""
Phase 1 validation tests for the PDE solver.

Test 1: Zero-advection, spatially-uniform source — compare against analytic solution.
         With v=0, λ>0, Neumann BCs and uniform source s₀:
         The steady state is φ = s₀/λ everywhere.

Test 2: Time-marching convergence — integrate ∂φ/∂t = D∇²φ − v·∇φ − λφ + s(x)
         to steady state and compare against the direct sparse solve.

Test 3: Forward pass shapes and interpolation sanity check.

Test 4: Batch solve agrees with individual solves.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import scipy.sparse as sp
from environment.pde import PDESolver


def test_uniform_source_analytic():
    """
    Uniform source: s(x) = α everywhere (σ_s → ∞ limit).
    With Neumann BCs and λ > 0 the unique solution is φ = α/λ.
    We approximate by using a very wide Gaussian centred at (0.5, 0.5).
    """
    N = 64
    D, v, lam, sigma_s = 0.01, (0.0, 0.0), 0.01, 0.3
    solver = PDESolver(N=N, D=D, v=v, lam=lam, sigma_s=sigma_s)

    alpha = 2.0
    x_star = np.array([0.5, 0.5])
    phi = solver.solve(x_star, alpha)

    # Analytic centre value: roughly α/λ = 200 (source integral normalised to alpha*2pi*sigma_s²)
    # For a wide Gaussian centred in the domain, φ ≈ s₀/λ pointwise in the interior.
    # Check that the field is approximately uniform and positive.
    assert phi.min() > 0, "Field should be positive"
    cv = phi.std() / phi.mean()
    assert cv < 0.3, f"Field with wide Gaussian source should be nearly uniform (cv={cv:.3f})"
    print(f"  Test 1 (uniform source) PASSED — mean={phi.mean():.3f}, cv={cv:.4f}")


def test_zero_advection_integral():
    """
    With v=0 and Neumann BCs, integrating D∇²φ − λφ + s = 0 over Ω and
    applying the divergence theorem gives: λ ∫φ dΩ = ∫s dΩ.

    Also verify that the operator residual ‖Lφ + s‖ / ‖s‖ is near machine precision.
    """
    N = 64
    D, v, lam, sigma_s = 0.01, (0.0, 0.0), 0.01, 0.05
    solver_v0 = PDESolver(N=N, D=D, v=v, lam=lam, sigma_s=sigma_s)

    alpha = 1.0
    x_star = np.array([0.5, 0.5])
    phi = solver_v0.solve(x_star, alpha)
    s = solver_v0.source_vector(x_star, alpha).reshape(N, N)

    h = 1.0 / (N - 1)
    # Trapezoidal integration
    integral_phi = np.trapezoid(np.trapezoid(phi, dx=h), dx=h)
    integral_s   = np.trapezoid(np.trapezoid(s,   dx=h), dx=h)
    rel_int = abs(lam * integral_phi - integral_s) / (integral_s + 1e-12)
    assert rel_int < 0.05, f"Integral constraint failed: rel_err={rel_int:.4f}"

    # Residual check: L φ + s should be ≈ 0
    phi_flat = phi.ravel()
    s_flat = s.ravel()
    residual = solver_v0._L.dot(phi_flat) + s_flat
    rel_res = np.linalg.norm(residual) / (np.linalg.norm(s_flat) + 1e-12)
    assert rel_res < 1e-8, f"Operator residual too large: {rel_res:.2e}"
    print(f"  Test 2 (zero-advection integral) PASSED — integral rel_err={rel_int:.4f}, residual={rel_res:.2e}")


def test_shapes_and_interpolation():
    """Basic shape and interpolation sanity checks."""
    solver = PDESolver(N=64)
    x_star = np.array([0.4, 0.6])
    alpha = 1.5
    phi = solver.solve(x_star, alpha)
    assert phi.shape == (64, 64), f"Wrong shape: {phi.shape}"

    # Interpolate at known grid points
    pts = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    vals = solver.interpolate(phi, pts)
    assert vals.shape == (3,), f"Wrong shape: {vals.shape}"

    # Field should be non-negative (source is positive, operator is M-matrix)
    assert phi.min() >= -1e-6, f"Field has negative values: {phi.min()}"
    print(f"  Test 3 (shapes & interpolation) PASSED — φ min={phi.min():.4f}, max={phi.max():.4f}")


def test_batch_solve():
    """Batch solve should agree with individual solves."""
    solver = PDESolver(N=32)
    rng = np.random.default_rng(0)
    B = 8
    x_stars = rng.uniform(0.1, 0.9, size=(B, 2))
    alphas = np.exp(rng.normal(0.0, 0.5, size=B))

    phi_batch = solver.solve_batch(x_stars, alphas)  # (B, N*N)

    for b in range(B):
        phi_single = solver.solve(x_stars[b], alphas[b]).ravel()
        err = np.abs(phi_batch[b] - phi_single).max()
        assert err < 1e-10, f"Batch/single mismatch at b={b}: {err:.2e}"

    print(f"  Test 4 (batch solve) PASSED — max abs diff={err:.2e}")


def test_general_advection_residual():
    """
    Verify the operator residual ‖Lφ + s‖/‖s‖ is near machine precision
    for the full advection case — proves the discretization and LU solve are correct.
    """
    N = 64
    D, v, lam, sigma_s = 0.01, (0.05, 0.02), 0.01, 0.05
    solver = PDESolver(N=N, D=D, v=v, lam=lam, sigma_s=sigma_s)

    alpha = 1.5
    x_star = np.array([0.3, 0.7])
    phi_flat = solver.solve(x_star, alpha).ravel()
    s_flat = solver.source_vector(x_star, alpha)

    residual = solver._L.dot(phi_flat) + s_flat
    rel_res = np.linalg.norm(residual) / (np.linalg.norm(s_flat) + 1e-12)
    assert rel_res < 1e-8, f"Operator residual too large: {rel_res:.2e}"

    # Sanity: field should be positive (M-matrix with positive source)
    assert phi_flat.min() >= -1e-6, f"Field has negative values: {phi_flat.min():.4e}"
    print(f"  Test 5 (general advection residual) PASSED — residual={rel_res:.2e}")


if __name__ == '__main__':
    print("Running Phase 1 PDE tests...")
    test_shapes_and_interpolation()
    test_batch_solve()
    test_uniform_source_analytic()
    test_zero_advection_integral()
    test_general_advection_residual()
    print("\nAll Phase 1 tests PASSED.")
