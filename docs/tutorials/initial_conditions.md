# Specifying Initial Conditions

This tutorial demonstrates how to specify initial conditions in `spdepy` and compare solutions under identical stochastic forcing. We use the model introduced in [Simulating the Stochastic Heat Equation](stochastic_heat.md).

## Initial Condition Representations

The initial condition $u_0(x)=u(0,x)$ determines the starting state of the SPDE. In a spectral approximation, it is represented by the coefficients

$$
X_k(0)=\langle u_0,e_k\rangle_{L^2}.
$$

`spdepy` accepts initial conditions as spectral coefficient arrays or callable functions.

### Zero Initial Condition

For $u_0(x)=0$, all spectral coefficients are zero.

```python
initial_zero = np.zeros(NUM_MODES)
```

### Spectral Initial Condition

Consider the nonzero initial condition

$$
u_0(x)=\sin(x)+\frac12\sin(3x).
$$

On the domain $[0,\pi]$, the orthonormal sine eigenfunctions are

$$
e_k(x)=\sqrt{\frac{2}{\pi}}\sin(kx).
$$

Consequently,

$$
u_0(x)=\sqrt{\frac{\pi}{2}}e_1(x)+\frac12\sqrt{\frac{\pi}{2}}e_3(x).
$$

We can specify the corresponding spectral coefficients directly.

```python
initial_spectral = np.zeros(NUM_MODES)
initial_spectral[0] = np.sqrt(np.pi / 2)
initial_spectral[2] = 0.5 * np.sqrt(np.pi / 2)
```

Note that mathematical mode indices start at 1, while NumPy array indices start at 0.

### Callable Initial Condition

Alternatively, the same initial condition can be specified as a function in physical space.

```python
def initial_callable(x: float) -> float:
    return float(np.sin(x) + 0.5 * np.sin(3 * x))
```

The simulator automatically projects the callable onto the retained eigenfunctions through numerical integration.

## Simulating Under Identical Stochastic Forcing

To isolate the effect of the initial conditions, initialize a separate random number generator with the same seed for each simulation.

```python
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
```

Reusing a single generator without resetting its state would produce different stochastic forcing for each simulation.

## Comparing the Solutions

![Comparison of initial conditions](../assets/initial_conditions.png)

All three heatmaps use the same spatial grid, temporal grid, colormap, and color limits.

The spectral and callable solutions are visually indistinguishable because they represent the same initial condition and receive identical stochastic forcing.

Their numerical equivalence can be verified directly through their spectral coefficients.

```python
np.testing.assert_allclose(
    result_spectral.coeffs,
    result_callable.coeffs,
    rtol=1e-10,
    atol=1e-10,
)
```

Small numerical differences may arise from numerical integration and floating-point arithmetic.

## Effect of the Initial Condition

Because the stochastic heat equation is linear and the simulations receive identical stochastic forcing, subtracting the zero-initial-condition solution from the nonzero-initial-condition solution eliminates the stochastic contribution.

For the chosen initial condition,

$$
u_{\mathrm{spectral}}(t,x)-u_{\mathrm{zero}}(t,x)
=
e^{-\theta t}\sin(x)
+
\frac12e^{-9\theta t}\sin(3x).
$$

The third mode decays nine times faster than the first mode in terms of its exponential decay rate. As time increases, the influence of the initial condition diminishes.

## Running the Example

The complete example is available in [`examples/02_initial_conditions.py`](../../examples/02_initial_conditions.py).

From the repository root, run:

```bash
uv run python examples/02_initial_conditions.py
```
