# Validating SPDE Simulations

This tutorial demonstrates how analytical solutions and statistical moments can be used to validate numerical simulations of the stochastic heat equation.

## Deterministic Validation

Consider the stochastic heat equation

$$
du(t,x)=\theta\Delta u(t,x)\,dt+\sigma\,dW(t,x)
$$

on $[0,\pi]$ with homogeneous Dirichlet boundary conditions.

Setting $\sigma=0$ reduces the equation to the deterministic heat equation.

$$
\frac{\partial u}{\partial t}=\theta\Delta u.
$$

For the initial condition

$$
u_0(x)=\sin(x)+\frac12\sin(3x),
$$

the exact solution is

$$
u(t,x)=e^{-\theta t}\sin(x)+\frac12e^{-9\theta t}\sin(3x).
$$

The corresponding deterministic model can be constructed by setting the noise amplitude to zero.

```python
deterministic_model = spde.LinearSpectralModel(
    operator=laplacian,
    noise=noise,
    num_modes=NUM_MODES,
    theta=THETA,
    sigma=0.0,
)
```

After simulation, reconstruct the numerical solution and evaluate the analytical solution on the same spatial and temporal grids.

```python
times = deterministic_result.times

numerical_solution = deterministic_result.reconstruct(
    spatial_points,
)

analytical_solution = np.exp(-THETA * times[:, None]) * np.sin(
    spatial_points[None, :]
) + 0.5 * np.exp(-9 * THETA * times[:, None]) * np.sin(3 * spatial_points[None, :])
```

The two solutions can be compared numerically.

```python
np.testing.assert_allclose(
    numerical_solution,
    analytical_solution,
    rtol=1e-10,
    atol=1e-10,
)
```

Because the initial condition contains only two spectral modes, retaining at least three modes captures the deterministic solution exactly in mathematical arithmetic. The exact temporal integrator introduces no temporal discretization error at the sampled times.

Any remaining numerical differences arise from floating-point arithmetic.

## Stochastic Validation

When $\sigma>0$, individual solution trajectories depend on the realization of the stochastic forcing. Statistical validation instead compares properties of simulated trajectories against their analytical distributions.

For spatially white noise, the spectral coefficients satisfy independent Ornstein-Uhlenbeck equations.

$$
dX_k(t)=-\theta k^2X_k(t)\,dt+\sigma\,d\beta_k(t).
$$

For deterministic initial coefficients, the analytical mean is

$$
\mathbb{E}[X_k(t)]
=
X_k(0)e^{-\theta k^2t},
$$

and the analytical variance is

$$
\operatorname{Var}[X_k(t)]
=
\frac{\sigma^2}{2\theta k^2}
\left(1-e^{-2\theta k^2t}\right).
$$

These expressions provide analytical benchmarks for the simulated spectral coefficients.

## Repeated Simulations

Generate multiple independent realizations of the stochastic heat equation.

```python
sample_coefficients = np.empty(
    (NUM_PATHS, times.size, NUM_MODES),
)

rng = np.random.default_rng(SEED)

for i in range(NUM_PATHS):
    result = stochastic_simulator.simulate(
        initial_condition=initial_condition,
        rng=rng,
        times=times,
    )

    sample_coefficients[i] = result.coeffs
```

Unlike comparisons under identical stochastic forcing, the random number generator is not reset between simulations. Each simulation consumes new Gaussian samples.

The resulting array has shape `(num_paths, num_times, num_modes)`.

## Empirical Moments

For $M$ independent simulated paths, the empirical mean is

$$
\widehat{\mu}_k(t)
=
\frac{1}{M}\sum_{j=1}^{M}X_k^{(j)}(t),
$$

and the unbiased sample variance is

$$
\widehat{v}_k(t)
=
\frac{1}{M-1}
\sum_{j=1}^{M}
\left(X_k^{(j)}(t)-\widehat{\mu}_k(t)\right)^2.
$$

These quantities can be calculated across the simulation ensemble using NumPy.

```python
empirical_mean = np.mean(
    sample_coefficients,
    axis=0,
)

empirical_variance = np.var(
    sample_coefficients,
    axis=0,
    ddof=1,
)
```

## Sampling Uncertainty

Empirical moments differ from their analytical counterparts because they are estimated from finitely many simulated paths.

Writing $v_k(t)=\operatorname{Var}[X_k(t)]$, the standard error of the empirical mean is

$$
\operatorname{SE}(\widehat{\mu}_k(t))
=
\sqrt{\frac{v_k(t)}{M}}.
$$

Since the spectral coefficients are Gaussian, the standard error of the unbiased sample variance is

$$
\operatorname{SE}(\widehat{v}_k(t))
=
v_k(t)\sqrt{\frac{2}{M-1}}.
$$

Both standard errors decrease at a rate of $\mathcal{O}(M^{-1/2})$.

Increasing the number of simulated paths reduces statistical estimation uncertainty but does not reduce spatial truncation error.

## Comparing Numerical and Analytical Results

![Deterministic and stochastic analytical validation](../assets/analytical_validation.png)

The deterministic numerical solution should coincide with the analytical solution up to floating-point error.

The empirical modal means and variances should fluctuate around their analytical counterparts. The shaded regions represent pointwise reference bands extending two standard errors on either side of the analytical moments.

These bands describe the expected scale of sampling fluctuations. They are not simultaneous confidence bands, and the empirical curves are not required to remain entirely within them.

The modal variance spectrum provides an additional comparison across spatial modes at the final simulation time.

Agreement with these analytical benchmarks provides evidence of correct numerical and statistical behavior for the chosen model, but does not establish correctness for every possible SPDE.

## Running the Example

The complete example is available in [`examples/05_analytical_validation.py`](../../examples/05_analytical_validation.py).

From the repository root, run:

```bash
uv run python examples/05_analytical_validation.py
```
