
# spdepy

A Python library for simulation, numerical methods, statistical inference, and filtering for stochastic partial differential equations.

[![PyPI](https://img.shields.io/pypi/v/spdepy)](https://pypi.org/project/spdepy/)
[![Python](https://img.shields.io/pypi/pyversions/spdepy)](https://pypi.org/project/spdepy/)

## Overview

`spdepy` aims to provide a unified, mathematically grounded framework for the numerical and statistical study of stochastic partial differential equations (SPDEs).

The library is designed for students, researchers, and practitioners, with an emphasis on mathematical transparency, modularity, reproducibility, and numerical accuracy.

## Features

The current implementation provides:

- One-dimensional bounded spatial domains and homogeneous Dirichlet boundary conditions.
- Spectral Galerkin approximation of the stochastic heat equation.
- Configurable spectral covariance and additive Gaussian stochastic forcing.
- Exact temporal integration of diagonal linear stochastic systems.
- Uniform and nonuniform temporal grids.
- Spectral and callable initial conditions.
- Spatiotemporal solution reconstruction and visualization.
- Numerical and statistical validation against analytical benchmarks.

![Visualization of stochastic heat equation solutions](https://raw.githubusercontent.com/igoeldc/spdepy/main/docs/assets/visualization.png)

## Installation

`spdepy` requires Python 3.11 or later.

```bash
pip install spdepy
```

For detailed installation instructions and your first simulation, see the [Getting Started](https://github.com/igoeldc/spdepy/blob/main/docs/getting_started.md) guide.

## Documentation

- [Getting Started](https://github.com/igoeldc/spdepy/blob/main/docs/getting_started.md): Installation, simulation workflow, and accessing numerical results.
<!-- - [Mathematical Foundations](https://github.com/igoeldc/spdepy/blob/main/docs/mathematical_foundations.md): Mathematical formulation, numerical methods, statistical properties, and approximation errors. -->

### Tutorials

1. [Simulating the Stochastic Heat Equation](https://github.com/igoeldc/spdepy/blob/main/docs/tutorials/stochastic_heat.md)
2. [Specifying Initial Conditions](https://github.com/igoeldc/spdepy/blob/main/docs/tutorials/initial_conditions.md)
3. [Specifying Spatial Covariance](https://github.com/igoeldc/spdepy/blob/main/docs/tutorials/spatial_covariance.md)
4. [Visualizing SPDE Solutions](https://github.com/igoeldc/spdepy/blob/main/docs/tutorials/visualization.md)
5. [Validating SPDE Simulations](https://github.com/igoeldc/spdepy/blob/main/docs/tutorials/analytical_validation.md)

Executable Python examples are available in the [`examples`](https://github.com/igoeldc/spdepy/tree/main/examples) directory.

## Development Roadmap

Planned areas of development include:

- General linear SPDEs.
- Additional spatial operators and boundary conditions.
- General covariance structures and stochastic forcing.
- Additional spatial and temporal discretization methods.
- Monte Carlo simulation and numerical convergence analysis.
- Statistical inference and parameter estimation.
- State-space models, filtering, and smoothing.
- Nonlinear SPDEs and multiplicative noise.
- Higher-dimensional spatial domains.

The library is in early development, and its public API may evolve between releases.

## Contributing

Contributions, bug reports, mathematical corrections, and suggestions are welcome.

Please use [GitHub Issues](https://github.com/igoeldc/spdepy/issues) to report problems or discuss proposed features.
