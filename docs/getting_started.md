# Getting Started

This guide introduces the installation, simulation workflow, and result interfaces of `spdepy` through the one-dimensional stochastic heat equation.

## Requirements

- Python 3.11 or later
- NumPy
- SciPy
- Matplotlib

The required dependencies are installed automatically when installing `spdepy`.

## Installation

### Using pip

```bash
pip install spdepy
```

### Using uv

To add `spdepy` to an existing project:

```bash
uv add spdepy
```

### Installing from Source

To work with the latest development version locally, clone the repository and synchronize its dependencies:

```bash
git clone https://github.com/igoeldc/spdepy.git
cd spdepy
uv sync
```

### Verifying the Installation

```python
import spdepy as spde

print(spde.__version__)
```

## Your First SPDE Simulation

Consider the stochastic heat equation

$$
du(t,x)=\theta\Delta u(t,x)\,dt+\sigma\,dW(t,x)
$$

on the interval $[0,\pi]$, with homogeneous Dirichlet boundary conditions, zero initial conditions, and additive space-time white noise.

The following example constructs, simulates, and visualizes the solution.

```python
import numpy as np
from matplotlib import pyplot as plt

import spdepy as spde

domain = spde.Interval(left=0, right=np.pi)
boundary_conditions = spde.Dirichlet()

laplacian = spde.Laplacian(
    domain=domain,
    boundary_conditions=boundary_conditions,
)

covariance = spde.SpectralCovariance(
    basis=laplacian.eigenbasis,
    eigenvalues=lambda k: 1.0,
)

noise = spde.SpectralWienerNoise(covariance=covariance)

model = spde.LinearSpectralModel(
    operator=laplacian,
    noise=noise,
    num_modes=50,
    theta=1.0,
    sigma=1.0,
)

temporal_solver = spde.ExactLinear(model=model)
simulator = spde.Simulator(integrator=temporal_solver)

result = simulator.simulate(
    initial_condition=np.zeros(50),
    rng=np.random.default_rng(42),
    t_span=(0.0, 1.0),
    dt=0.01,
)

spatial_points = np.linspace(domain.left, domain.right, 201)

spde.plot_heatmap(
    result=result,
    xs=spatial_points,
)

plt.show()
```

![Simulated stochastic heat equation](assets/stochastic_heat.png)

For a detailed explanation of this example, see [Simulating the Stochastic Heat Equation](tutorials/stochastic_heat.md).

## Simulation Workflow

The simulation workflow in `spdepy` separates the mathematical components of an SPDE from its numerical integration and visualization.

| Component | Purpose |
|---|---|
| `Interval` | Defines the spatial domain. |
| `Dirichlet` | Specifies boundary conditions. |
| `Laplacian` | Defines the spatial differential operator. |
| `SineBasis` | Represents the orthonormal spatial eigenbasis. |
| `SpectralCovariance` | Specifies the covariance eigenvalues of the stochastic forcing. |
| `SpectralWienerNoise` | Represents the stochastic forcing. |
| `LinearSpectralModel` | Constructs the finite-dimensional spectral model. |
| `ExactLinear` | Computes exact temporal transitions of the linear model. |
| `Simulator` | Simulates the model over a temporal grid. |
| `SimulationResult` | Stores and reconstructs the simulated solution. |

In this example, Laplacian constructs the associated SineBasis automatically, accessible through laplacian.eigenbasis.

This separation allows individual mathematical and numerical components to be configured independently within the supported model assumptions.

## Accessing Simulation Results

The simulation result contains the stored temporal points and spectral coefficients.

```python
times = result.times
coefficients = result.coeffs
```

The solution can be reconstructed at arbitrary spatial evaluation points within the domain.

```python
solution = result.reconstruct(spatial_points)
```

Individual spatial snapshots and temporal trajectories can also be extracted.

```python
snapshot = result.snapshot(
    time_index=-1,
    xs=spatial_points,
)

trajectory = result.trajectory(
    x=domain.midpoint,
)
```

The corresponding array shapes are:

| Quantity | Shape |
|---|---|
| Temporal points | `(num_times,)` |
| Spectral coefficients | `(num_times, num_modes)` |
| Reconstructed solution | `(num_times, num_x)` |
| Spatial snapshot | `(num_x,)` |
| Temporal trajectory | `(num_times,)` |

## Reproducibility

Stochastic simulations require an explicit NumPy random number generator.

```python
rng = np.random.default_rng(42)
```

Initializing separate generators with the same seed allows simulations to be compared using identical underlying Gaussian samples when their sampling configurations agree.

Reusing a generator across successive simulations advances its state and produces distinct noise realizations.

## Tutorials

The following tutorials introduce the main features of `spdepy`:

1. [Simulating the Stochastic Heat Equation](tutorials/stochastic_heat.md)
2. [Specifying Initial Conditions](tutorials/initial_conditions.md)
3. [Specifying Spatial Covariance](tutorials/spatial_covariance.md)
4. [Visualizing SPDE Solutions](tutorials/visualization.md)
5. [Validating SPDE Simulations](tutorials/analytical_validation.md)

Executable Python examples accompanying these tutorials are available in the [`examples`](../examples/) directory.

<!-- For the mathematical formulation, numerical methods, and analytical properties underlying the library, see [Mathematical Foundations](mathematical_foundations.md). -->
