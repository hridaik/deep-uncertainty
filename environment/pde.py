"""Steady-state PDE solver for 2D diffusion-advection-decay."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


class PDESolver:
    """
    Solves D∇²φ − v·∇φ − λφ + s(x) = 0 on [0,1]² with Neumann BCs.

    Operator L is built and LU-factored once; per-episode cost is one back-solve.
    """

    def __init__(self, N=64, D=0.01, v=(0.05, 0.02), lam=0.01, sigma_s=0.05):
        self.N = N
        self.D = D
        self.v = np.array(v, dtype=np.float64)
        self.lam = lam
        self.sigma_s = sigma_s
        self.h = 1.0 / (N - 1)

        # Grid coordinates
        lin = np.linspace(0.0, 1.0, N)
        self.xs, self.ys = np.meshgrid(lin, lin)  # shape (N, N); xs[i,j]=x_j, ys[i,j]=y_i
        self.grid_xy = np.stack([self.xs, self.ys], axis=-1)  # (N, N, 2)

        self._L = self._build_operator()
        self._lu = splu(self._L.tocsc())
        self._G1d = self._build_1d_gaussian()  # (N, N) separable kernel

    def _build_1d_gaussian(self):
        """
        G1d[i,j] = exp(-(x_i - x_j)² / 2σ²) — (N,N) factor for separable evaluation.

        Separability: G(x,y; x*,y*) = G1d(x,x*) * G1d(y,y*)
        So ψ·G(x*) = G1d @ ψ.reshape(N,N) @ G1d.T  evaluated at (x*, y*) indices.
        This turns per-member Gaussian eval from O(N×n_grid) to O(N²) matmuls per step.
        """
        lin = np.linspace(0.0, 1.0, self.N)
        d = lin[:, None] - lin[None, :]  # (N, N)
        return np.exp(-d**2 / (2.0 * self.sigma_s**2))

    def _build_operator(self):
        N, h, D = self.N, self.h, self.D
        vx, vy = self.v
        lam = self.lam
        n = N * N

        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(r)
            cols.append(c)
            vals.append(v)

        inv_h2 = 1.0 / h**2
        inv_h = 1.0 / h

        for i in range(N):
            for j in range(N):
                k = i * N + j

                # --- Laplacian: D * (φ_{i-1,j} + φ_{i+1,j} + φ_{i,j-1} + φ_{i,j+1} - 4φ_{i,j}) / h²
                # Neumann BC: ghost cell = adjacent interior cell => reflection
                diag = -4.0 * D * inv_h2 - lam

                # y-direction neighbours (i ± 1)
                if i > 0:
                    add(k, (i - 1) * N + j, D * inv_h2)
                else:
                    diag += D * inv_h2   # ghost φ_{-1,j} = φ_{0,j}

                if i < N - 1:
                    add(k, (i + 1) * N + j, D * inv_h2)
                else:
                    diag += D * inv_h2   # ghost φ_{N,j} = φ_{N-1,j}

                # x-direction neighbours (j ± 1)
                if j > 0:
                    add(k, i * N + (j - 1), D * inv_h2)
                else:
                    diag += D * inv_h2

                if j < N - 1:
                    add(k, i * N + (j + 1), D * inv_h2)
                else:
                    diag += D * inv_h2

                # --- Advection: -v · ∇φ  (upwind)
                # x-component: -vx * ∂φ/∂x
                if vx > 0:
                    # backward difference: (φ_{i,j} - φ_{i,j-1}) / h
                    if j > 0:
                        diag -= vx * inv_h
                        add(k, i * N + (j - 1), vx * inv_h)
                    # else: Neumann => ∂φ/∂x=0 at boundary, term vanishes
                elif vx < 0:
                    # forward difference: (φ_{i,j+1} - φ_{i,j}) / h
                    if j < N - 1:
                        diag += vx * inv_h
                        add(k, i * N + (j + 1), -vx * inv_h)

                # y-component: -vy * ∂φ/∂y
                if vy > 0:
                    if i > 0:
                        diag -= vy * inv_h
                        add(k, (i - 1) * N + j, vy * inv_h)
                elif vy < 0:
                    if i < N - 1:
                        diag += vy * inv_h
                        add(k, (i + 1) * N + j, -vy * inv_h)

                add(k, k, diag)

        L = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n))
        return L.tocsr()

    def source_vector(self, x_star, alpha):
        """Build RHS vector s(θ) = α exp(-‖x - x*‖² / 2σ²)."""
        dx = self.xs - x_star[0]
        dy = self.ys - x_star[1]
        s = alpha * np.exp(-(dx**2 + dy**2) / (2.0 * self.sigma_s**2))
        return s.ravel()

    def solve(self, x_star, alpha):
        """Return field φ as (N, N) array given source parameters."""
        s = self.source_vector(x_star, alpha)
        # Lφ = -s
        phi_flat = self._lu.solve(-s)
        return phi_flat.reshape(self.N, self.N)

    def solve_batch(self, x_stars, alphas):
        """
        Solve for a batch of source parameters using vectorized back-solve.

        x_stars: (B, 2), alphas: (B,) -> returns (B, N*N)
        """
        B = len(alphas)
        dx = self.xs[None, :, :] - x_stars[:, 0, None, None]  # (B, N, N)
        dy = self.ys[None, :, :] - x_stars[:, 1, None, None]
        s_batch = alphas[:, None, None] * np.exp(-(dx**2 + dy**2) / (2.0 * self.sigma_s**2))
        S = -s_batch.reshape(B, self.N * self.N).T  # (n, B)
        return self._lu.solve(S).T  # (B, n)

    def adjoint_solve(self, point: np.ndarray) -> np.ndarray:
        """
        Adjoint trick: solve L^T ψ = w(p_t) once, then
          h(θ) = φ(p_t; θ) = ψ · s(θ)  for ALL ensemble members simultaneously.

        w(p_t) is the bilinear-interpolation weight vector (4 nonzero entries).
        Returns ψ of shape (N*N,).
        """
        N, h = self.N, self.h
        x, y = point[0], point[1]

        xg = np.clip(x / h, 0.0, N - 1 - 1e-9)
        yg = np.clip(y / h, 0.0, N - 1 - 1e-9)
        j0, i0 = int(xg), int(yg)
        j1, i1 = min(j0 + 1, N - 1), min(i0 + 1, N - 1)
        tx, ty = xg - j0, yg - i0

        w = np.zeros(N * N)
        w[i0 * N + j0] += (1 - ty) * (1 - tx)
        w[i0 * N + j1] += (1 - ty) * tx
        w[i1 * N + j0] += ty * (1 - tx)
        w[i1 * N + j1] += ty * tx

        return self._lu.solve(w, trans='T')

    def source_response_batch(self, psi: np.ndarray, x_stars: np.ndarray,
                              alphas: np.ndarray) -> np.ndarray:
        """
        h_i = −α_i * (ψ · G(x*_i)) for all i using the separable Gaussian trick.

        Per step:
          F = G1d @ ψ.reshape(N,N) @ G1d.T   [two N×N matmuls — ≪1 ms]
          Then bilinear interpolate F at each x*_i to get ψ·G(x*_i).

        psi:     (n_grid,)
        x_stars: (B, 2)
        alphas:  (B,)
        Returns: h (B,)
        """
        N = self.N
        # F[iy, ix] = Σ_{jy,jx} G1d[iy,jy] * ψ[jy,jx] * G1d[ix,jx]
        #           = (G1d @ ψ.reshape(N,N) @ G1d.T)[iy, ix]
        F = self._G1d @ psi.reshape(N, N) @ self._G1d.T  # (N, N)

        # Bilinear interpolate F at each x*_i
        h_size = self.h
        xg = np.clip(x_stars[:, 0] / h_size, 0.0, N - 1 - 1e-9)
        yg = np.clip(x_stars[:, 1] / h_size, 0.0, N - 1 - 1e-9)
        j0 = xg.astype(int); j1 = np.minimum(j0 + 1, N - 1)
        i0 = yg.astype(int); i1 = np.minimum(i0 + 1, N - 1)
        tx = xg - j0; ty = yg - i0

        dot_vals = (
            (1 - ty) * ((1 - tx) * F[i0, j0] + tx * F[i0, j1])
            + ty     * ((1 - tx) * F[i1, j0] + tx * F[i1, j1])
        )  # (B,)

        # Lφ = -s  →  h = w·φ = −ψ·s
        return -alphas * dot_vals

    def interpolate(self, phi, points):
        """
        Bilinear interpolation of phi (N,N) at points (M,2) in [0,1]².
        Returns (M,) values.
        """
        N, h = self.N, self.h
        x = points[:, 0]
        y = points[:, 1]

        # Map to grid indices
        xg = np.clip(x / h, 0.0, N - 1 - 1e-9)
        yg = np.clip(y / h, 0.0, N - 1 - 1e-9)

        j0 = xg.astype(int)
        i0 = yg.astype(int)
        j1 = np.minimum(j0 + 1, N - 1)
        i1 = np.minimum(i0 + 1, N - 1)

        tx = xg - j0
        ty = yg - i0

        return (
            (1 - ty) * ((1 - tx) * phi[i0, j0] + tx * phi[i0, j1])
            + ty * ((1 - tx) * phi[i1, j0] + tx * phi[i1, j1])
        )
