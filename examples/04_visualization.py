"""Visualize different representations of a stochastic heat equation solution.

Demonstrates heatmaps, spatial snapshots, temporal trajectories, and three-dimensional surfaces.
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

# Construct the stochastic heat equation model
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
    num_modes=NUM_MODES,
    theta=THETA,
    sigma=SIGMA,
)

# Simulate a single realization of the stochastic heat equation
temporal_solver = spde.ExactLinear(model=model)
simulator = spde.Simulator(integrator=temporal_solver)

result = simulator.simulate(
    initial_condition=np.zeros(NUM_MODES),
    rng=np.random.default_rng(SEED),
    t_span=(0.0, FINAL_TIME),
    dt=DT,
)

# Define spatial evaluation points
spatial_points = np.linspace(domain.left, domain.right, NUM_X)

# Select a temporal index and spatial location for the cross-sectional plots
time_index = result.num_times // 2
time = result.times[time_index]
location = domain.midpoint

# Use common color limits for the heatmap and surface
solution = result.reconstruct(spatial_points)
vmin = solution.min()
vmax = solution.max()

# Construct a figure containing both two-dimensional and three-dimensional axes
fig = plt.figure(
    figsize=(14, 10),
    layout="constrained",
)

ax_heatmap = fig.add_subplot(2, 2, 1)
ax_snapshot = fig.add_subplot(2, 2, 2)
ax_trajectory = fig.add_subplot(2, 2, 3)
ax_surface = fig.add_subplot(2, 2, 4, projection="3d")

# Visualize the complete spatiotemporal solution
spde.plot_heatmap(
    result=result,
    xs=spatial_points,
    ax=ax_heatmap,
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
)

# Mark the time and spatial location used for the cross-sectional plots
ax_heatmap.axhline(
    time,
    color="white",
    linestyle="--",
    label=rf"$t={time:.2f}$",
)

ax_heatmap.axvline(
    location,
    color="black",
    linestyle="--",
    label=rf"$x={location:.2f}$",
)

ax_heatmap.legend()

# Visualize the spatial profile at the selected time
spde.plot_snapshot(
    result=result,
    time_index=time_index,
    xs=spatial_points,
    ax=ax_snapshot,
)

ax_snapshot.axvline(
    location,
    color="black",
    linestyle="--",
)

# Visualize the temporal evolution at the selected spatial location
spde.plot_trajectory(
    result=result,
    x=location,
    ax=ax_trajectory,
)

ax_trajectory.axvline(
    time,
    color="black",
    linestyle="--",
)

# Visualize the complete solution as a three-dimensional surface
spde.plot_surface(
    result=result,
    xs=spatial_points,
    ax=ax_surface,
    cmap="viridis",
    vmin=vmin,
    vmax=vmax,
)

plt.show()
