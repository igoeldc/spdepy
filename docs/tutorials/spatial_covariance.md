# Specifying Spatial Covariance

This tutorial demonstrates how the spatial covariance of stochastic forcing affects the solution of the stochastic heat equation. We use the model introduced in [Simulating the Stochastic Heat Equation](stochastic_heat.md).

## Spectral Covariance

Let $Q$ be a covariance operator that is diagonal with respect to the orthonormal eigenbasis of the Laplacian.

$$
Qe_k=q_ke_k,
\qquad q_k\geq 0.
$$

The corresponding stochastic forcing can be represented formally as

$$
W^Q(t,x)=\sum_{k=1}^{\infty}\sqrt{q_k}\beta_k(t)e_k(x),
$$

where $\beta_k$ are independent standard Brownian motions.

The covariance eigenvalues $q_k$ determine the strength of the stochastic forcing in each spatial mode.

## Covariance Structures

We compare three covariance eigenvalue sequences:

| Noise structure | Covariance eigenvalues |
|---|---|
| Spatially white | $q_k=1$ |
| Spatially colored | $q_k=k^{-2}$ |
| Spatially colored with faster spectral decay | $q_k=k^{-4}$ |

These sequences can be specified using callable functions.

```python
def white_covariance(k: int) -> float:
    return 1.0


def colored_covariance(k: int) -> float:
    return 1.0 / k**2


def smooth_covariance(k: int) -> float:
    return 1.0 / k**4
```

Each function maps a positive integer mode index to a nonnegative covariance eigenvalue.

## Constructing the Stochastic Forcing

A covariance operator and its associated stochastic forcing can be constructed as follows:

```python
covariance = spde.SpectralCovariance(
    basis=laplacian.eigenbasis,
    eigenvalues=colored_covariance,
)

noise = spde.SpectralWienerNoise(covariance=covariance)
```

The same procedure applies to each covariance structure.

Each simulation uses zero initial conditions and a random number generator initialized with the same seed. This couples the simulations through identical underlying Gaussian samples while allowing the covariance structure to change their amplitudes.

## Comparing the Solutions

![Comparison of spatial covariance structures](../assets/spatial_covariance.png)

Faster covariance eigenvalue decay suppresses the contribution of higher-frequency spatial modes, resulting in smoother spatial solutions.

For the stochastic heat equation on $[0,\pi]$ with zero initial conditions, the variance of the $k$th spectral coefficient is

$$
\operatorname{Var}[X_k(t)]
=
\frac{\sigma^2q_k}{2\theta k^2}
\left(1-e^{-2\theta k^2t}\right).
$$

As $t\to\infty$, the variance approaches

$$
\operatorname{Var}[X_k(\infty)]
=
\frac{\sigma^2q_k}{2\theta k^2}.
$$

The resulting stationary modal variance decay rates are:

| Covariance eigenvalues | Stationary modal variance |
|---|---|
| $q_k=1$ | $\mathcal{O}(k^{-2})$ |
| $q_k=k^{-2}$ | $\mathcal{O}(k^{-4})$ |
| $q_k=k^{-4}$ | $\mathcal{O}(k^{-6})$ |

Both the Laplacian and the covariance operator contribute to the suppression of high-frequency modes.

## Mathematical Considerations

A covariance operator is trace-class if

$$
\operatorname{Tr}(Q)=\sum_{k=1}^{\infty}q_k<\infty.
$$

The sequences $q_k=k^{-2}$ and $q_k=k^{-4}$ satisfy this condition and define $L^2$-valued $Q$-Wiener processes. The spatially white case $q_k=1$ instead corresponds to cylindrical Wiener noise.

All three structures can be represented through finite-dimensional spectral truncations.

The chosen covariance sequences have identical first-mode eigenvalues, but different total noise intensities. Therefore, this comparison does not isolate spatial regularity while preserving total forcing intensity.

## Running the Example

The complete example is available in [`examples/03_spatial_covariance.py`](../../examples/03_spatial_covariance.py).

From the repository root, run:

```bash
uv run python examples/03_spatial_covariance.py
```
