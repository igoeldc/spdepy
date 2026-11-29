import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from mpl_toolkits.mplot3d import Axes3D
from numpy.typing import ArrayLike

from spdepy._validation import valid_real, valid_real_array, valid_type
from spdepy.results import SimulationResult


def _valid_inc_array(name: str, value: ArrayLike) -> np.ndarray:
    value = valid_real_array(name, value, ndim=1, allow_empty=False)
    if not np.all(value[1:] > value[:-1]):
        raise ValueError(f"Invalid value: {name} must be strictly increasing")

    return value


def plot_snapshot(
    result: SimulationResult,
    time_index: int,
    xs: ArrayLike,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """Plot a snapshot of the solution at a specific time index."""
    result = valid_type("result", result, SimulationResult)
    xs = _valid_inc_array("xs", xs)
    if ax is not None:
        valid_type("ax", ax, Axes)
    solution = result.snapshot(time_index, xs)
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(xs, solution, **kwargs)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u(t,x)$")
    ax.set_title(rf"Snapshot at $t = {result.times[time_index]}$")

    return ax


def plot_trajectory(
    result: SimulationResult, x: float, ax: Axes | None = None, **kwargs
) -> Axes:
    """Plot the trajectory of the solution at a specific spatial point."""
    result = valid_type("result", result, SimulationResult)
    x = valid_real("x", x)
    if ax is not None:
        valid_type("ax", ax, Axes)
    trajectory = result.trajectory(x)
    if ax is None:
        _, ax = plt.subplots()
    ax.plot(result.times, trajectory, **kwargs)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$u(t,x)$")
    ax.set_title(rf"Trajectory at $x = {x}$")

    return ax


def plot_heatmap(
    result: SimulationResult,
    xs: ArrayLike,
    ax: Axes | None = None,
    *,
    colorbar: bool = True,
    **kwargs,
) -> Axes:
    """Plot a heatmap of the solution over time and space."""
    kwargs.setdefault("shading", "auto")
    colorbar = valid_type("colorbar", colorbar, bool)
    result = valid_type("result", result, SimulationResult)
    xs = _valid_inc_array("xs", xs)
    if result.num_times < 2:
        raise ValueError(
            "Invalid value: result must have at least 2 time points to create a heatmap"
        )
    if xs.size < 2:
        raise ValueError(
            "Invalid value: xs must have at least 2 spatial points to create a heatmap"
        )
    if ax is not None:
        valid_type("ax", ax, Axes)
    solutions = result.reconstruct(xs)
    if ax is None:
        _, ax = plt.subplots()
    c = ax.pcolormesh(xs, result.times, solutions, **kwargs)
    if colorbar:
        fig = ax.get_figure()
        if not isinstance(fig, (Figure, SubFigure)):
            raise ValueError(
                "Invalid value: ax must be part of a figure to add a colorbar"
            )
        fig.colorbar(c, ax=ax, label=r"$u(t,x)$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    ax.set_title("Heatmap of the solution")

    return ax


def plot_surface(
    result: SimulationResult,
    xs: ArrayLike,
    ax: Axes3D | None = None,
    *,
    colorbar: bool = True,
    **kwargs,
) -> Axes3D:
    """Plot a surface plot of the solution."""
    kwargs.setdefault("cmap", "viridis")
    colorbar = valid_type("colorbar", colorbar, bool)
    result = valid_type("result", result, SimulationResult)
    xs = _valid_inc_array("xs", xs)
    if result.num_times < 2:
        raise ValueError(
            "Invalid value: result must have at least 2 time points to create a surface plot"
        )
    if xs.size < 2:
        raise ValueError(
            "Invalid value: xs must have at least 2 spatial points to create a surface plot"
        )
    if ax is not None:
        valid_type("ax", ax, Axes3D)
    solutions = result.reconstruct(xs)
    X, T = np.meshgrid(xs, result.times)
    if "rstride" not in kwargs and "cstride" not in kwargs:
        kwargs.setdefault("rcount", result.num_times)
        kwargs.setdefault("ccount", xs.size)
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
    c = ax.plot_surface(X, T, solutions, **kwargs)
    if colorbar:
        fig = ax.get_figure()
        if not isinstance(fig, (Figure, SubFigure)):
            raise ValueError(
                "Invalid value: ax must be part of a figure to add a colorbar"
            )
        fig.colorbar(c, ax=ax, label=r"$u(t,x)$")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    ax.set_zlabel(r"$u(t,x)$")
    ax.set_title("Surface plot of the solution")

    return ax
