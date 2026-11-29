"""Simulate the one-dimensional stochastic heat equation.

The equation is driven by additive space-time white noise, with homogeneous Dirichlet boundary conditions and zero initial conditions.
"""

import numpy as np
from matplotlib import pyplot as plt

import spdepy as spde

# Simulation parameters
NUM_MODES = 50      # Number of retained spectral modes
THETA = 1.0         # Diffusivity
SIGMA = 1.0         # Noise amplitude
DT = 0.01           # Temporal sampling interval
FINAL_TIME = 1.0    # Final simulation time
NUM_X = 201         # Number of spatial evaluation points
SEED = 42           # Random seed for reproducibility

# Define the spatial domain [0, pi] and homogeneous Dirichlet boundary conditions
domain = spde.Interval(a=0, b=np.pi)
boundary_conditions = spde.Dirichlet()

# Construct the Laplacian and its associated orthonormal sine eigenbasis
laplacian = spde.Laplacian(domain=domain, boundary_conditions=boundary_conditions)

# Specify spatially white noise through covariance eigenvalues q_k = 1 for every spectral mode k
covariance = spde.SpectralCovariance(
    basis=laplacian.eigenbasis, eigenvalues=lambda k: 1.0
)

# Construct the spectral representation of the stochastic forcing
noise = spde.SpectralWienerNoise(covariance=covariance)

# Construct the finite-dimensional spectral approximation of du = theta * Laplacian(u) dt + sigma * dW
model = spde.LinearSpectralModel(
    operator=laplacian, noise=noise, num_modes=NUM_MODES, theta=THETA, sigma=SIGMA
)

# Use exact temporal transitions for the linear modal SDEs
# These introduce no time-discretization error at the sampled times for the truncated system
temporal_solver = spde.ExactLinear(model=model)
simulator = spde.Simulator(integrator=temporal_solver)

# Set all initial spectral coefficients to zero, corresponding to u(0, x) = 0
initial_condition = np.zeros(NUM_MODES)

# Initialize a random number generator for reproducibility
rng = np.random.default_rng(SEED)

# Simulate a single realization of the stochastic heat equation
result = simulator.simulate(
    initial_condition=initial_condition, rng=rng, t_span=(0.0, FINAL_TIME), dt=DT
)

# Define spatial points at which the solution is reconstructed
# This grid is independent of the spectral truncation level
spatial_points = np.linspace(domain.a, domain.b, NUM_X)

# Visualize the reconstructed spatiotemporal solution
spde.plot_heatmap(result=result, xs=spatial_points)
plt.show()
