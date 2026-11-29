"""Numerical and statistical tools for stochastic partial differential equations."""

from importlib.metadata import version as _version

from spdepy.basis import SineBasis
from spdepy.boundaries import Dirichlet
from spdepy.covariance import SpectralCovariance
from spdepy.domains import Interval
from spdepy.models import LinearSpectralModel
from spdepy.noise import SpectralWienerNoise
from spdepy.operators import Laplacian
from spdepy.results import SimulationResult
from spdepy.simulation import Simulator
from spdepy.temporal import ExactLinear
from spdepy.visualization import (
    plot_heatmap,
    plot_snapshot,
    plot_surface,
    plot_trajectory,
)

__all__ = [
    "Dirichlet",
    "ExactLinear",
    "Interval",
    "Laplacian",
    "LinearSpectralModel",
    "SimulationResult",
    "Simulator",
    "SineBasis",
    "SpectralCovariance",
    "SpectralWienerNoise",
    "plot_heatmap",
    "plot_snapshot",
    "plot_surface",
    "plot_trajectory",
]

__version__ = _version("spdepy")
