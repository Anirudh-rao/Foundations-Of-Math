# Exploring Math with PyTorch and JAX

A hands-on, code-first curriculum for exploring mathematics from foundational tensor mechanics to advanced signal processing, calculus, and numerical simulation using **PyTorch** and **JAX**.

---

## Course Overview

This course pairs PyTorch's imperative, object-oriented tensor model with JAX's functional, composable transformations (`jit`, `vmap`, `grad`) across seven core modules and three guided capstone projects.

### Prerequisites
- Basic Python programming
- Familiarity with high-school/undergraduate algebra and calculus
- Python environment with `torch`, `jax`, and `numpy` installed

---

## Syllabus

### 1. Basics to JAX and PyTorch
- **1.1 Tensors vs. Arrays:** Mutable object-oriented `torch.Tensor` vs. immutable functional `jax.numpy.ndarray` (dtypes, strides, views vs. copies).
- **1.2 Broadcasting & Vectorization:** Implicit shape expansion (`torch.broadcast_shapes`, `jnp.broadcast_shapes`) and automatic batching with `jax.vmap` / `torch.vmap`.
- **1.3 Einstein Summation (`einsum`):** Contractions, traces, outer products, and batched bilinear forms via `torch.einsum` and `jnp.einsum`.
- **1.4 PRNG & Compilation:** Stateful `torch.Generator` vs. splittable `jax.random.PRNGKey`; eager execution, `torch.compile`, and `jax.jit` with asynchronous dispatch.

### 2. Linear Algebra — Basics to Advanced
- **2.1 Vector Spaces & Norms:** Inner products, orthogonality, $L_1$, $L_2$, $L_\infty$, Frobenius, and nuclear norms.
- **2.2 Linear Systems & Conditioning:** Direct solvers (`linalg.solve`), least squares (`linalg.lstsq`), condition numbers, and Tikhonov regularization.
- **2.3 Matrix Decompositions:** LU, QR, Cholesky, eigendecomposition (`eigh`, `eig`), and Singular Value Decomposition (SVD).
- **2.4 Subspaces, Low-Rank & Conditioning:** Gram-Schmidt orthogonalization, projections, truncated SVD, and numerical stability in low-precision formats.

### 3. Matrices and Vectors
- **3.1 Indexing, Slicing & Layouts:** Row/column-major intuition, memory-aligned blocking, and safe out-of-place updates (`.at[...].set(...)` in JAX).
- **3.2 Special Structured Matrices:** Toeplitz, circulant, Vandermonde, diagonal, sparse/block-sparse, and symmetric positive definite (SPD) matrices.
- **3.3 Kronecker & Tensor Products:** Outer products, Kronecker products, CP/Tucker decomposition primitives, and multi-axis reshaping.
- **3.4 Batched Bilinear & Quadratic Forms:** Computing $x^T A x$ and batched Gram matrices without materializing oversized intermediate tensors.

### 4. Probability and Statistics
- **4.1 Distributions & Sampling:** `torch.distributions` and `jax.scipy.stats`, log-probabilities, and differentiable reparameterization.
- **4.2 Estimators & Divergence Metrics:** Maximum likelihood, moments, Shannon entropy, cross-entropy, KL/JS divergence, and mutual information.
- **4.3 Monte Carlo & MCMC:** Importance sampling, Metropolis-Hastings, and Hamiltonian Monte Carlo (HMC) using autodiff gradients.
- **4.4 Kernels & Gaussian Processes:** RBF/Matérn covariance matrices, Cholesky marginal likelihood, and uncertainty calibration.

### 5. Calculus — Basics to Advanced
- **5.1 Forward vs. Reverse-Mode AD:** Computational graphs (`torch.autograd`) vs. functional transforms (`jax.grad`, `jax.jvp`, `jax.vjp`).
- **5.2 Higher-Order Derivatives:** Jacobians (`jacrev`, `jacfwd`), Hessians, and Hessian-vector products (HVPs) for curvature analysis.
- **5.3 Vector Calculus Operators:** Gradients, divergence, curl, and the Laplacian on discrete grids and meshes.
- **5.4 Differential Geometry & Implicit Diff:** Metric tensors, Christoffel symbols, geodesics, and differentiating through fixed points/solvers.

### 6. Advanced Concepts
- **6.1 Signal Processing & Fourier Transforms:** 1D/2D/ND DFT/FFT (`torch.fft`, `jnp.fft`), `fftshift`, windowing (Hann, Hamming, Blackman), and convolution theorem.
- **6.2 Time-Frequency & Wavelets:** STFT, spectrograms, mel-filterbanks, phase reconstruction, and continuous/discrete wavelet transforms.
- **6.3 Spectral Methods & Numerical Optimization:** Pseudo-spectral derivatives, gradient descent, Adam, L-BFGS, Newton-Raphson, and constrained projection.
- **6.4 Information-Theoretic & Low-Bit Math:** Quantization grids, clipping/STE approximations, and error-bound analysis across precisions.

### 7. Simulation Using JAX and PyTorch
- **7.1 Discrete & N-Body Dynamics:** Vectorized gravitational or particle-mesh steppers with energy/momentum conservation checks.
- **7.2 ODE Integrators:** Euler, RK4, symplectic integrators, and adjoint sensitivity gradients through trajectories.
- **7.3 PDE Solvers:** Finite-difference grids, spectral PDE solvers, and Physics-Informed Neural Networks (PINNs).
- **7.4 Stochastic & Hardware-in-the-Loop Sim:** Monte Carlo noise injection, fixed-point quantization sweeps, and latency/memory-footprint profiling.

---

## Guided Capstone Projects

- **Project A — Compute & Linear Algebra:** Build a batched PCA + truncated SVD compressor and benchmark `torch.compile` vs. `jax.jit` across shapes and dtypes.
- **Project B — Calculus & Simulation:** Implement a symplectic N-body/ODE simulator and a 2D Heat/Wave PDE solver comparing finite-difference, spectral, and PINN formulations.
- **Project C — Signal Processing & Differentiable Math:** Build a differentiable FFT/STFT equalizer and spectral denoiser that optimizes filter responses against a target spectrogram.

---

## Quick Setup

```bash
pip install torch jax numpy
```

For GPU/accelerator support, install the platform-specific builds from the official [PyTorch](https://pytorch.org/) and [JAX](https://jax.readthedocs.io/) documentation.