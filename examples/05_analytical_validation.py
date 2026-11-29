"""Validate numerical solutions against analytical results.

Compares the deterministic heat equation against its exact solution and estimates the moments of stochastic spectral coefficients through repeated simulations.
"""

import numpy as np
from matplotlib import pyplot as plt

import spdepy as spde

# Simulation parameters
NUM_MODES = 10
THETA = 1.0
SIGMA = 1.0
DT = 0.02
FINAL_TIME = 1.0
NUM_X = 201
NUM_PATHS = 2000
SEED = 42

# Construct the spatial domain, boundary conditions, and Laplacian
domain = spde.Interval(a=0, b=np.pi)
boundary_conditions = spde.Dirichlet()

laplacian = spde.Laplacian(
    domain=domain,
    boundary_conditions=boundary_conditions,
)

# Construct spatially white stochastic forcing
covariance = spde.SpectralCovariance(
    basis=laplacian.eigenbasis,
    eigenvalues=lambda k: 1.0,
)

noise = spde.SpectralWienerNoise(covariance=covariance)

# Specify u(0, x) = sin(x) + 0.5 * sin(3x) in spectral coordinates
initial_condition = np.zeros(NUM_MODES)
initial_condition[0] = np.sqrt(np.pi / 2)
initial_condition[2] = 0.5 * np.sqrt(np.pi / 2)

# Construct a deterministic model by setting the noise amplitude to zero
deterministic_model = spde.LinearSpectralModel(
    operator=laplacian,
    noise=noise,
    num_modes=NUM_MODES,
    theta=THETA,
    sigma=0.0,
)

deterministic_solver = spde.ExactLinear(
    model=deterministic_model,
)

deterministic_simulator = spde.Simulator(
    integrator=deterministic_solver,
)

# Simulate the deterministic heat equation
deterministic_result = deterministic_simulator.simulate(
    initial_condition=initial_condition,
    rng=np.random.default_rng(SEED),
    t_span=(0.0, FINAL_TIME),
    dt=DT,
)

times = deterministic_result.times
spatial_points = np.linspace(domain.a, domain.b, NUM_X)

# Reconstruct the numerical solution
numerical_solution = deterministic_result.reconstruct(
    spatial_points,
)

# Evaluate the exact deterministic solution on the same grid
analytical_solution = np.exp(-THETA * times[:, None]) * np.sin(
    spatial_points[None, :]
) + 0.5 * np.exp(-9 * THETA * times[:, None]) * np.sin(3 * spatial_points[None, :])

# Verify agreement with the analytical solution
np.testing.assert_allclose(
    numerical_solution,
    analytical_solution,
    rtol=1e-10,
    atol=1e-10,
)

max_error = np.max(np.abs(numerical_solution - analytical_solution))

print(f"Maximum deterministic absolute error: {max_error:.6e}")

# Construct the corresponding stochastic model
stochastic_model = spde.LinearSpectralModel(
    operator=laplacian,
    noise=noise,
    num_modes=NUM_MODES,
    theta=THETA,
    sigma=SIGMA,
)

stochastic_solver = spde.ExactLinear(
    model=stochastic_model,
)

stochastic_simulator = spde.Simulator(
    integrator=stochastic_solver,
)

# Store the spectral coefficients of independent simulated paths
sample_coefficients = np.empty(
    (NUM_PATHS, times.size, NUM_MODES),
)

# Advance one generator across simulations to obtain distinct noise realizations
rng = np.random.default_rng(SEED)

for i in range(NUM_PATHS):
    result = stochastic_simulator.simulate(
        initial_condition=initial_condition,
        rng=rng,
        times=times,
    )

    sample_coefficients[i] = result.coeffs

# Estimate the mean and variance of each spectral coefficient
empirical_mean = np.mean(
    sample_coefficients,
    axis=0,
)

empirical_variance = np.var(
    sample_coefficients,
    axis=0,
    ddof=1,
)

# Compute the analytical moments of the modal Ornstein-Uhlenbeck processes
mode_indices = np.arange(1, NUM_MODES + 1, dtype=float)
decay_rates = THETA * mode_indices**2

analytical_mean = initial_condition[None, :] * np.exp(
    -times[:, None] * decay_rates[None, :]
)

analytical_variance = (
    SIGMA**2
    * -np.expm1(-2 * times[:, None] * decay_rates[None, :])
    / (2 * decay_rates[None, :])
)

# Estimate the standard errors of the empirical moment estimators
mean_standard_error = np.sqrt(analytical_variance / NUM_PATHS)

variance_standard_error = analytical_variance * np.sqrt(2 / (NUM_PATHS - 1))

# Select representative modes for the moment comparisons
selected_modes = [1, 3]

# Compare the deterministic solution and stochastic moments
fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 9),
    layout="constrained",
)

ax_deterministic = axes[0, 0]
ax_mean = axes[0, 1]
ax_variance = axes[1, 0]
ax_spectrum = axes[1, 1]

# Compare deterministic spatial profiles at the final time
ax_deterministic.plot(
    spatial_points,
    analytical_solution[-1],
    label="Analytical",
)

ax_deterministic.plot(
    spatial_points,
    numerical_solution[-1],
    linestyle="--",
    label="Numerical",
)

ax_deterministic.set_title(f"Deterministic solution at t={times[-1]:.2f}")
ax_deterministic.set_xlabel("x")
ax_deterministic.set_ylabel(r"$u(t,x)$")
ax_deterministic.legend()

# Compare empirical and analytical modal moments over time
for mode in selected_modes:
    index = mode - 1

    # Plot the analytical mean and use its color for the empirical estimate
    (mean_line,) = ax_mean.plot(
        times,
        analytical_mean[:, index],
        label=f"Analytical, k={mode}",
    )

    mean_color = mean_line.get_color()

    ax_mean.plot(
        times,
        empirical_mean[:, index],
        linestyle="--",
        color=mean_color,
        label=f"Empirical, k={mode}",
    )

    # Display pointwise reference bands based on two standard errors
    ax_mean.fill_between(
        times,
        analytical_mean[:, index] - 2 * mean_standard_error[:, index],
        analytical_mean[:, index] + 2 * mean_standard_error[:, index],
        color=mean_color,
        alpha=0.15,
    )

    # Plot the analytical variance and its empirical estimate
    (variance_line,) = ax_variance.plot(
        times,
        analytical_variance[:, index],
        label=f"Analytical, k={mode}",
    )

    variance_color = variance_line.get_color()

    ax_variance.plot(
        times,
        empirical_variance[:, index],
        linestyle="--",
        color=variance_color,
        label=f"Empirical, k={mode}",
    )

    ax_variance.fill_between(
        times,
        analytical_variance[:, index] - 2 * variance_standard_error[:, index],
        analytical_variance[:, index] + 2 * variance_standard_error[:, index],
        color=variance_color,
        alpha=0.15,
    )

ax_mean.set_title("Modal means")
ax_mean.set_xlabel("t")
ax_mean.set_ylabel(r"$\mathbb{E}[X_k(t)]$")
ax_mean.legend()

ax_variance.set_title("Modal variances")
ax_variance.set_xlabel("t")
ax_variance.set_ylabel(r"$\mathrm{Var}[X_k(t)]$")
ax_variance.legend()

# Compare the modal variance spectrum at the final time
ax_spectrum.loglog(
    mode_indices,
    analytical_variance[-1],
    marker="o",
    label="Analytical",
)

ax_spectrum.loglog(
    mode_indices,
    empirical_variance[-1],
    marker="x",
    linestyle="--",
    label="Empirical",
)

ax_spectrum.set_title(f"Modal variance spectrum at t={times[-1]:.2f}")
ax_spectrum.set_xlabel("Mode index k")
ax_spectrum.set_ylabel(r"$\mathrm{Var}[X_k(t)]$")
ax_spectrum.legend()

plt.show()
