"""Investigate the effect of spatial covariance on the stochastic heat equation.

Compares spatially white noise and two spatially colored noise structures under identical underlying Brownian forcing.
"""

import numpy as np
from matplotlib import pyplot as plt

import spdepy as spde

# Simulation parameters
NUM_MODES = 50
THETA = 1.0
SIGMA = 1.0
DT = 0.01
FINAL_TIME = 1.0
NUM_X = 201
SEED = 42

# Construct the spatial domain, boundary conditions, and Laplacian
domain = spde.Interval(left=0, right=np.pi)
boundary_conditions = spde.Dirichlet()
laplacian = spde.Laplacian(domain=domain, boundary_conditions=boundary_conditions)


# Define covariance eigenvalue functions with different spectral decay rates
def white_covariance(k: int) -> float:
    return 1.0


def colored_covariance(k: int) -> float:
    return 1.0 / k**2


def smooth_covariance(k: int) -> float:
    return 1.0 / k**4


covariance_functions = [
    white_covariance,
    colored_covariance,
    smooth_covariance,
]

titles = [
    r"$q_k = 1$",
    r"$q_k = k^{-2}$",
    r"$q_k = k^{-4}$",
]

# Use zero initial conditions for every covariance structure
initial_condition = np.zeros(NUM_MODES)

# Construct and simulate a separate model for each covariance structure
results = []

for eigenvalues in covariance_functions:
    covariance = spde.SpectralCovariance(
        basis=laplacian.eigenbasis,
        eigenvalues=eigenvalues,
    )

    noise = spde.SpectralWienerNoise(covariance=covariance)

    model = spde.LinearSpectralModel(
        operator=laplacian,
        noise=noise,
        num_modes=NUM_MODES,
        theta=THETA,
        sigma=SIGMA,
    )

    temporal_solver = spde.ExactLinear(model=model)
    simulator = spde.Simulator(integrator=temporal_solver)

    # Reinitialize the generator to couple the simulations through the same Gaussian samples
    rng = np.random.default_rng(SEED)

    result = simulator.simulate(
        initial_condition=initial_condition,
        rng=rng,
        t_span=(0.0, FINAL_TIME),
        dt=DT,
    )

    results.append(result)

# Reconstruct the solutions on a common spatial grid
spatial_points = np.linspace(domain.left, domain.right, NUM_X)

solutions = [result.reconstruct(spatial_points) for result in results]

# Determine common color limits for a meaningful visual comparison
vmin = min(solution.min() for solution in solutions)
vmax = max(solution.max() for solution in solutions)

# Visualize the effect of covariance decay on the solution
fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    sharex=True,
    sharey=True,
    layout="constrained",
)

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
    ax.set_title(title)

fig.colorbar(
    axes[0].collections[0],
    ax=axes,
    label=r"$u(t,x)$",
)

plt.show()
