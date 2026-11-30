# Simulating the Stochastic Heat Equation

This tutorial demonstrates how to simulate the one-dimensional stochastic heat equation with additive space-time white noise using `spdepy`.

## Mathematical Formulation

Consider the stochastic heat equation

$$
du(t,x) = \theta \Delta u(t,x)\,dt + \sigma\,dW^Q(t,x),
$$

where $x \in (0,\pi)$, $t \in [0,1]$, and:

- $u(t,x)$ is the solution at time $t$ and spatial position $x$.
- $\Delta = \frac{\partial^2}{\partial x^2}$ is the one-dimensional Laplacian.
- $\theta > 0$ is the diffusivity parameter.
- $\sigma \geq 0$ is the noise amplitude.
- $W^Q$ represents Wiener noise with spatial covariance operator $Q$.

We impose homogeneous Dirichlet boundary conditions,

$$
u(t,0) = u(t,\pi) = 0,
$$

and a zero initial condition,

$$
u(0,x) = 0.
$$

For this example, we choose $\theta = 1$, $\sigma = 1$, and spatially white noise.

## Numerical Approach

The Laplacian with homogeneous Dirichlet boundary conditions on $(0,\pi)$ has orthonormal eigenfunctions

$$
e_k(x) = \sqrt{\frac{2}{\pi}}\sin(kx)
$$

with corresponding eigenvalues

$$
\lambda_k = -k^2,
\qquad k=1,2,\ldots.
$$

Using a spectral Galerkin approximation, we represent the solution by retaining the first $N$ eigenfunctions:

$$
u_N(t,x) = \sum_{k=1}^{N} X_k(t)e_k(x).
$$

Assuming the covariance operator is diagonal in this eigenbasis, with $Qe_k=q_ke_k$, the resulting spectral coefficients satisfy

$$
dX_k(t) = -\theta k^2X_k(t)\,dt + \sigma\sqrt{q_k}\,d\beta_k(t),
$$

where $\beta_k$ are independent standard Brownian motions.

For spatially white noise, $q_k=1$ for every mode. In the infinite-dimensional setting, this corresponds to cylindrical Wiener noise rather than an $L^2$-valued Wiener process.

Each spectral coefficient follows an Ornstein–Uhlenbeck process, whose exact temporal transition over an increment $h>0$ is

$$
X_k(t+h) = e^{-\theta k^2h}X_k(t) + \sigma\sqrt{\frac{q_k(1-e^{-2\theta k^2h})}{2\theta k^2}}Z_k,
$$

where $Z_k$ are independent standard normal random variables, sampled independently for each time increment.

This allows us to simulate the truncated system exactly at the sampled times, up to floating-point numerical error.

## Implementation

### 1. Import the Libraries and Specify Parameters

```python
import numpy as np
import spdepy as spde
from matplotlib import pyplot as plt

NUM_MODES = 50
THETA = 1.0
SIGMA = 1.0
DT = 0.01
FINAL_TIME = 1.0
NUM_X = 201
SEED = 42
```

We retain 50 spectral modes, simulate over the temporal interval $[0,1]$ with a requested sampling interval of $0.01$, and reconstruct the solution at 201 spatial points.

### 2. Define the Domain and Differential Operator

```python
domain = spde.Interval(left=0, right=np.pi)
boundary_conditions = spde.Dirichlet()

laplacian = spde.Laplacian(
    domain=domain,
    boundary_conditions=boundary_conditions,
)
```

The `Interval` object specifies the spatial domain, while `Dirichlet` specifies homogeneous Dirichlet boundary conditions by default.

The `Laplacian` object represents the differential operator and provides its associated orthonormal sine eigenbasis.

### 3. Define the Stochastic Forcing

```python
covariance = spde.SpectralCovariance(
    basis=laplacian.eigenbasis,
    eigenvalues=lambda k: 1.0,
)

noise = spde.SpectralWienerNoise(
    covariance=covariance,
)
```

The covariance eigenvalues are specified through a callable that maps each positive integer mode index $k$ to its covariance eigenvalue $q_k$.

Choosing $q_k=1$ produces spatially white noise. The covariance eigenvalues determine the distribution of stochastic forcing across spatial modes and are distinct from the eigenvalues of the Laplacian.

### 4. Construct the Model and Simulator

```python
model = spde.LinearSpectralModel(
    operator=laplacian,
    noise=noise,
    num_modes=NUM_MODES,
    theta=THETA,
    sigma=SIGMA,
)

temporal_solver = spde.ExactLinear(model=model)
simulator = spde.Simulator(integrator=temporal_solver)
```

The `LinearSpectralModel` combines the differential operator, stochastic forcing, model parameters, and spectral truncation level into a finite-dimensional stochastic system.

The `ExactLinear` integrator implements the exact temporal transition of this system, while `Simulator` manages the temporal grid and successive integration steps.

### 5. Simulate the Solution

```python
initial_condition = np.zeros(NUM_MODES)
rng = np.random.default_rng(SEED)

result = simulator.simulate(
    initial_condition=initial_condition,
    rng=rng,
    t_span=(0.0, FINAL_TIME),
    dt=DT,
)
```

Setting every initial spectral coefficient to zero corresponds to the initial condition $u(0,x)=0$.

The simulator returns a `SimulationResult` object containing the simulated spectral coefficients and their associated sampling times.

### 6. Visualize the Solution

```python
spatial_points = np.linspace(domain.left, domain.right, NUM_X)

spde.plot_heatmap(result=result, xs=spatial_points)
plt.show()
```

The heatmap reconstructs the solution at the specified spatial points and displays its spatiotemporal evolution.

The horizontal axis represents spatial position $x$, the vertical axis represents time $t$, and the color represents the solution value $u_N(t,x)$.

## Interpreting the Solution

![Simulated stochastic heat equation](../assets/stochastic_heat.png)

The heatmap displays a single realization of the stochastic heat equation. Several qualitative properties can be observed:

- The solution starts from zero.
- The spatial boundaries remain zero, up to floating-point numerical error.
- Stochastic forcing produces fluctuations throughout the interior of the domain.
- The Laplacian suppresses high-frequency spatial modes.
- Lower-frequency modes generally persist over longer timescales.

The characteristic relaxation time of the $k\!$ th spectral mode is

$$
\tau_k = \frac{1}{\theta k^2},
$$

and its stationary variance is

$$
\operatorname{Var}_{\infty}(X_k) = \frac{\sigma^2q_k}{2\theta k^2}.
$$

Higher-frequency modes therefore decay faster and, for spatially white noise, have smaller stationary variances. Consequently, the solution exhibits spatial correlation even though the stochastic forcing is spatially white.

## Numerical Considerations

Three parameters control different aspects of the numerical representation:

- `NUM_MODES` controls the spectral truncation level. Increasing it allows the approximation to represent finer spatial structures.
- `DT` controls the temporal sampling interval. Decreasing it resolves finer temporal fluctuations but does not improve the exact transition distribution of the truncated system.
- `NUM_X` controls the spatial evaluation resolution. Increasing it provides a more finely sampled representation of the same truncated solution without introducing additional spectral modes.

Although exact temporal integration eliminates time-discretization error at the sampled times for the truncated system, spatial truncation error remains.

## Running the Example

The complete executable script is available at [`examples/01_stochastic_heat.py`](../../examples/01_stochastic_heat.py).

From the repository root, run:

```bash
uv run python examples/01_stochastic_heat.py
```
