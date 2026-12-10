## Module 1: Foundations & Tensor Mechanics

* **1.1 Tensors vs. Arrays:** Understanding `torch.Tensor` (mutable, object-oriented) vs. `jax.numpy.ndarray` (immutable, functional).
* **1.2 Broadcasting & Vectorization:** Replacing loops with implicit shape expansion (`torch.broadcast_shapes`) and `jax.vmap` for automatic batching.
* **1.3 Einstein Summation (`einsum`):** Expressing complex multi-dimensional contractions, traces, and outer products cleanly in both `torch.einsum` and `jnp.einsum`.
* **1.4 Pseudo-Random Number Generation (PRNG):** Stateful RNG in PyTorch (`torch.Generator`) vs. explicit, splittable keys in JAX (`jax.random.PRNGKey`).
* **Project:** Build a vectorized, batched N-body gravitational simulator from scratch in both libraries without using a single `for` loop.

## Module 2: Computational Linear Algebra

* **2.1 Matrix Multiplication & Norms:** $L_1, L_2$, Frobenius, and nuclear norms (`torch.linalg.norm`, `jnp.linalg.norm`).
* **2.2 Solving Linear Systems:** Direct solvers (`linalg.solve`), least squares (`linalg.lstsq`), and condition numbers.
* **2.3 Matrix Decompositions:** Eigenvalue decomposition (`eigh`, `eig`), Singular Value Decomposition (`svd`), QR, and Cholesky factorization.
* **2.4 Low-Rank Approximations & Projections:** Orthogonal projections, Gram-Schmidt orthogonalization, and subspace tracking.
* **Project:** Implement Principal Component Analysis (PCA) and image compression via truncated SVD, comparing execution speeds using `torch.compile` and `jax.jit`.

## Module 3: Calculus, Autodiff & Differential Geometry

* **3.1 Forward vs. Reverse-Mode Autodiff:** Computational graphs (`torch.autograd`) vs. functional transformations (`jax.grad`, `jax.jvp`, `jax.vjp`).
* **3.2 Higher-Order Derivatives:** Computing Jacobians (`jacrev`, `jacfwd`) and Hessians (`hessian`) efficiently, and Hessian-vector products (HVPs).
* **3.3 Vector Calculus Operators:** Implementing gradients, divergence, curl, and the Laplacian operator on scalar and vector fields.
* **3.4 Differential Geometry Basics:** Metric tensors, Christoffel symbols, and geodesic paths on curved manifolds using nested autodiff.
* **Project:** Build an automatic curvature analyzer that computes Gaussian and mean curvature for arbitrary parametric 3D surfaces.

## Module 4: Numerical Optimization & Dynamics

* **4.1 Unconstrained Optimization:** Implementing Gradient Descent, Momentum, Adam, and L-BFGS manually using pure tensor updates and JAX `optax` patterns.
* **4.2 Second-Order & Constrained Methods:** Newton-Raphson, Conjugate Gradient, and Lagrange multipliers / projected gradient descent.
* **4.3 Ordinary Differential Equations (ODEs):** Euler, Runge-Kutta (RK4), and adaptive step-size solvers; differentiating through ODEs via the adjoint sensitivity method.
* **4.4 Partial Differential Equations (PDEs):** Finite difference methods and Physics-Informed Neural Networks (PINNs) using autodiff to enforce PDE residuals.
* **Project:** Solve the 2D Navier-Stokes or Heat Equation on a grid, comparing a finite-difference solver against an autodiff-based PINN.

## Module 5: Probability, Statistics & Information Theory

* **5.1 Distributions & Sampling:** Working with `torch.distributions` and `jax.scipy.stats`; the reparameterization trick for differentiable sampling.
* **5.2 Monte Carlo Methods:** Importance sampling, Markov Chain Monte Carlo (MCMC), and Hamiltonian Monte Carlo (HMC) using `jax.grad` for leapfrog integration.
* **5.3 Information Theory:** Shannon entropy, Cross-Entropy, KL Divergence, Jensen-Shannon Divergence, and Mutual Information estimation.
* **5.4 Kernel Methods & Gaussian Processes:** RBF/Matérn kernels, Cholesky-based GP regression, and Maximum Marginal Likelihood optimization.
* **Project:** Implement a Hamiltonian Monte Carlo (HMC) sampler from scratch to infer parameters of a Bayesian hierarchical model.

## Module 6: Signal Processing & Fourier Analysis

* **6.1 Discrete Fourier Transform (DFT) & FFT:** Complex tensors (`complex64`/`complex128`), 1D/2D/ND Fast Fourier Transforms (`torch.fft`, `jnp.fft`), and frequency shifting (`fftshift`).
* **6.2 Convolution & Filtering:** The Convolution Theorem (multiplication in frequency domain), FIR/IIR filters, and windowing functions (Hann, Hamming, Blackman).
* **6.3 Time-Frequency Analysis:** Short-Time Fourier Transform (STFT), spectrograms, mel-filterbanks, and phase reconstruction (Griffin-Lim algorithm).
* **6.4 Spectral PDE Solvers & Wavelets:** Solving periodic PDEs in Fourier space (pseudo-spectral methods) and Continuous/Discrete Wavelet Transforms.
* **Project:** Build a differentiable audio synthesizer and spectral equalizer, using gradient descent to match the spectrogram of a target sound.

---
Generated using Gemeni🙂
