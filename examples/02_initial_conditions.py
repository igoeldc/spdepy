"""Compare initial condition representations for the stochastic heat equation.

Demonstrates zero, spectral, and callable initial conditions under identical stochastic forcing.
"""

import numpy as np
from matplotlib import pyplot as plt

import spdepy as spde

# Simulation parameters
NUM_MODES = 50  # Number of retained spectral modes
THETA = 1.0  # Diffusivity
SIGMA = 1.0  # Noise amplitude
DT = 0.01  # Temporal sampling interval
FINAL_TIME = 1.0  # Final simulation time
NUM_X = 201  # Number of spatial evaluation points
SEED = 42  # Random seed for reproducibility

# Define the spatial domain [0, pi] and homogeneous Dirichlet boundary conditions
domain = spde.Interval(left=0, right=np.pi)
boundary_conditions = spde.Dirichlet()

# Construct the Laplacian and its associated orthonormal sine eigenbasis
laplacian = spde.Laplacian(domain=domain, boundary_conditions=boundary_conditions)

# Specify spatially white noise through covariance eigenvalues q_k = 1 for every spectral mode k
covariance = spde.SpectralCovariance(basis=laplacian.eigenbasis, eigenvalues=lambda k: 1.0)

# Construct the spectral representation of the stochastic forcing
noise = spde.SpectralWienerNoise(covariance=covariance)

# Construct the finite-dimensional spectral approximation of du = theta * Laplacian(u) dt + sigma * dW
model = spde.LinearSpectralModel(operator=laplacian, noise=noise, num_modes=NUM_MODES, theta=THETA, sigma=SIGMA)

# Use exact temporal transitions for the linear modal SDEs
# These introduce no time-discretization error at the sampled times for the truncated system
temporal_solver = spde.ExactLinear(model=model)
simulator = spde.Simulator(integrator=temporal_solver)

# Initial Condition 1: Set all initial spectral coefficients to zero, corresponding to u(0, x) = 0
initial_zero = np.zeros(NUM_MODES)

# Initial condition 2: Specify u(0, x) = sin(x) + 0.5 * sin(3x) in spectral coordinates
initial_spectral = np.zeros(NUM_MODES)
initial_spectral[0] = np.sqrt(np.pi / 2)
initial_spectral[2] = 0.5 * np.sqrt(np.pi / 2)


# Initial condition 3: Specify the same nonzero initial condition as a callable in physical space
def initial_callable(x: float) -> float:
    return float(np.sin(x) + 0.5 * np.sin(3 * x))


# Simulate each initial condition using identical stochastic forcing
result_zero = simulator.simulate(
    initial_condition=initial_zero,
    rng=np.random.default_rng(SEED),
    t_span=(0.0, FINAL_TIME),
    dt=DT,
)

result_spectral = simulator.simulate(
    initial_condition=initial_spectral,
    rng=np.random.default_rng(SEED),
    t_span=(0.0, FINAL_TIME),
    dt=DT,
)

result_callable = simulator.simulate(
    initial_condition=initial_callable,
    rng=np.random.default_rng(SEED),
    t_span=(0.0, FINAL_TIME),
    dt=DT,
)

# Verify that the spectral and callable initial conditions produce equivalent trajectories
np.testing.assert_allclose(
    result_spectral.coeffs,
    result_callable.coeffs,
    rtol=1e-10,
    atol=1e-10,
)

# Define spatial points at which the solution is reconstructed
# This grid is independent of the spectral truncation level
spatial_points = np.linspace(domain.left, domain.right, NUM_X)

# Reconstruct all three solutions to determine common color limits
solutions = [
    result_zero.reconstruct(spatial_points),
    result_spectral.reconstruct(spatial_points),
    result_callable.reconstruct(spatial_points),
]

vmin = min(solution.min() for solution in solutions)
vmax = max(solution.max() for solution in solutions)

# Visualize the solutions using a common color scale
fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    sharex=True,
    sharey=True,
    layout="constrained",
)

results = [result_zero, result_spectral, result_callable]
titles = ["Zero", "Spectral", "Callable"]

for ax, result, title in zip(axes, results, titles):
    spde.plot_heatmap(
        result=result,
        xs=spatial_points,
        ax=ax,
        colorbar=False,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(f"{title} initial condition")

fig.colorbar(
    axes[0].collections[0],
    ax=axes,
    label=r"$u(t,x)$",
)

plt.show()
