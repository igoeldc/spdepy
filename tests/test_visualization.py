import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure, SubFigure
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.testing import assert_allclose, assert_array_equal

from spdepy.basis import SineBasis
from spdepy.boundaries import Dirichlet
from spdepy.covariance import SpectralCovariance
from spdepy.domains import Interval
from spdepy.models import LinearSpectralModel
from spdepy.noise import SpectralWienerNoise
from spdepy.operators import Laplacian
from spdepy.results import SimulationResult
from spdepy.visualization import (
    plot_heatmap,
    plot_snapshot,
    plot_surface,
    plot_trajectory,
)


def _assert_allclose(
    actual,
    expected,
    *,
    rtol: float = 1e-7,
    atol: float = 0.0,
) -> None:
    assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )


def make_result(
    left=0.0,
    right=np.pi,
    num_modes=3,
    times=None,
):
    if times is None:
        times = [0.0, 0.1, 0.4, 1.0]

    domain = Interval(left, right)
    basis = SineBasis(domain)
    operator = Laplacian(domain, Dirichlet())
    covariance = SpectralCovariance(basis, lambda k: 1.0)
    noise = SpectralWienerNoise(covariance)
    model = LinearSpectralModel(operator, noise, num_modes, 1.0, 1.0)

    rng = np.random.default_rng(42)
    coeffs = rng.standard_normal((len(times), num_modes))

    return SimulationResult(model, times, coeffs)


@pytest.fixture
def result():
    return make_result()


@pytest.fixture
def xs():
    return np.array([0.0, 0.1, 0.5, 1.5, np.pi])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def ax():
    _, ax = plt.subplots()
    return ax


@pytest.fixture
def ax3d():
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")

    assert isinstance(ax, Axes3D)

    return ax


def analytical_solution(result, xs):
    xs = np.asarray(xs, dtype=np.float64)
    left, right = result.domain.bounds
    length = right - left

    expected = np.zeros((result.num_times, xs.size))

    for k in range(1, result.num_modes + 1):
        phi = np.sqrt(2 / length) * np.sin(k * np.pi * (xs - left) / length)
        expected += result.coeffs[:, k - 1, None] * phi[None, :]

    return expected


@pytest.mark.parametrize(
    "function, args, axes_type",
    [
        (plot_snapshot, (0, [0.0, 1.0]), Axes),
        (plot_trajectory, (0.5,), Axes),
        (plot_heatmap, ([0.0, 1.0],), Axes),
        (plot_surface, ([0.0, 1.0],), Axes3D),
    ],
)
def test_return_type(result, function, args, axes_type):
    actual = function(result, *args)

    assert isinstance(actual, axes_type)


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
def test_creates_one_figure(result, function, args):
    before = len(plt.get_fignums())

    function(result, *args)

    assert len(plt.get_fignums()) == before + 1


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
    ],
)
def test_reuses_supplied_axes(result, ax, function, args):
    before = set(plt.get_fignums())

    actual = function(result, *args, ax=ax)

    assert actual is ax
    assert set(plt.get_fignums()) == before


def test_surface_reuses_supplied_axes(result, xs, ax3d):
    before = set(plt.get_fignums())

    actual = plot_surface(result, xs, ax=ax3d)

    assert actual is ax3d
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
@pytest.mark.parametrize(
    "invalid_result",
    [None, True, 1, 1.0, "result", [], {}, object()],
)
def test_invalid_result(function, args, invalid_result):
    before = set(plt.get_fignums())

    with pytest.raises(TypeError):
        function(invalid_result, *args)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
@pytest.mark.parametrize(
    "invalid_ax",
    [True, 1, 1.0, "axes", [], {}, object()],
)
def test_invalid_axes(result, function, args, invalid_ax):
    before = set(plt.get_fignums())

    with pytest.raises(TypeError):
        function(result, *args, ax=invalid_ax)

    assert set(plt.get_fignums()) == before


def test_surface_rejects_2d_axes(result, xs, ax):
    with pytest.raises(TypeError):
        plot_surface(result, xs, ax=ax)

    assert len(ax.collections) == 0


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
def test_does_not_show(result, function, args, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Plotting must not call plt.show()")

    monkeypatch.setattr(plt, "show", forbidden)

    function(result, *args)


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
def test_does_not_save(result, function, args, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Plotting must not save figures")

    monkeypatch.setattr(plt, "savefig", forbidden)
    monkeypatch.setattr(Figure, "savefig", forbidden)

    function(result, *args)


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
def test_does_not_modify_result(result, function, args):
    times = result.times.copy()
    coeffs = result.coeffs.copy()

    function(result, *args)

    assert_array_equal(result.times, times)
    assert_array_equal(result.coeffs, coeffs)


@pytest.mark.parametrize(
    "function",
    [plot_snapshot, plot_heatmap, plot_surface],
)
@pytest.mark.parametrize(
    "invalid_xs",
    [
        [],
        (),
        0.5,
        [[0.0, 1.0]],
        [[0.0], [1.0]],
        [1.0, 0.0],
        [0.0, 1.0, 0.5],
        [0.0, 0.0],
        [0.0, 1.0, 1.0],
        [-0.1, 1.0],
        [0.0, np.pi + 0.1],
        [0.0, np.nan],
        [0.0, np.inf],
        [-np.inf, 0.0],
        np.array([2, 1], dtype=np.uint64),
    ],
)
def test_invalid_spatial_values(result, function, invalid_xs):
    before = set(plt.get_fignums())

    args = (0, invalid_xs) if function is plot_snapshot else (invalid_xs,)

    with pytest.raises(ValueError):
        function(result, *args)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function",
    [plot_snapshot, plot_heatmap, plot_surface],
)
@pytest.mark.parametrize(
    "invalid_xs",
    [
        None,
        True,
        "coordinates",
        [False, True],
        [0.0, True],
        [0.0, "1"],
        [0.0, 1j],
        np.array([0, 1], dtype=object),
        np.array([0, 1], dtype=complex),
    ],
)
def test_invalid_spatial_types(result, function, invalid_xs):
    before = set(plt.get_fignums())

    args = (0, invalid_xs) if function is plot_snapshot else (invalid_xs,)

    with pytest.raises(TypeError):
        function(result, *args)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function",
    [plot_snapshot, plot_heatmap, plot_surface],
)
def test_does_not_modify_coordinates(result, xs, function):
    original = xs.copy()

    if function is plot_snapshot:
        function(result, 0, xs)
    else:
        function(result, xs)

    assert_array_equal(xs, original)


@pytest.mark.parametrize(
    "function",
    [plot_snapshot, plot_heatmap, plot_surface],
)
@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_coordinate_containers(result, function, container):
    xs = container([0.0, 0.5, 1.0])

    if function is plot_snapshot:
        function(result, 0, xs)
    else:
        function(result, xs)


@pytest.mark.parametrize(
    "function",
    [plot_snapshot, plot_heatmap, plot_surface],
)
def test_read_only_coordinates(result, xs, function):
    xs.setflags(write=False)

    if function is plot_snapshot:
        function(result, 0, xs)
    else:
        function(result, xs)

    assert not xs.flags.writeable


@pytest.mark.parametrize(
    "index",
    [0, 1, 2, 3, -1, -2, -3, -4, np.int64(1)],
)
def test_snapshot_data(result, xs, index):
    ax = plot_snapshot(result, index, xs)

    assert len(ax.lines) == 1

    line = ax.lines[0]
    expected = analytical_solution(result, xs)[index]

    assert_array_equal(line.get_xdata(), xs)
    _assert_allclose(line.get_ydata(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, np.pi),
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 5.0),
        (-6.0, -2.0),
        (0.0, 0.001),
    ],
)
@pytest.mark.parametrize("num_modes", [1, 3, 10])
def test_snapshot_arbitrary_domains(left, right, num_modes):
    result = make_result(left, right, num_modes)
    xs = np.linspace(left, right, 51)

    ax = plot_snapshot(result, 1, xs)
    expected = analytical_solution(result, xs)[1]

    assert_array_equal(ax.lines[0].get_xdata(), xs)
    _assert_allclose(
        ax.lines[0].get_ydata(),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_snapshot_labels(result, xs):
    ax = plot_snapshot(result, 2, xs)

    assert ax.get_xlabel() == r"$x$"
    assert ax.get_ylabel() == r"$u(t,x)$"
    assert ax.get_title() == rf"Snapshot at $t = {result.times[2]}$"


def test_snapshot_negative_index_title(result, xs):
    ax = plot_snapshot(result, -1, xs)

    assert ax.get_title() == rf"Snapshot at $t = {result.times[-1]}$"


def test_snapshot_single_coordinate(result):
    ax = plot_snapshot(result, 0, [0.5])

    assert_array_equal(ax.lines[0].get_xdata(), [0.5])
    _assert_allclose(
        ax.lines[0].get_ydata(),
        analytical_solution(result, [0.5])[0],
    )


def test_snapshot_single_time():
    result = make_result(times=[2.0])
    xs = np.linspace(0, np.pi, 10)

    ax = plot_snapshot(result, 0, xs)

    _assert_allclose(
        ax.lines[0].get_ydata(),
        analytical_solution(result, xs)[0],
    )


@pytest.mark.parametrize(
    "index",
    [4, 5, 100, -5, -100, np.int64(4)],
)
def test_snapshot_invalid_index_values(result, xs, index):
    before = set(plt.get_fignums())

    with pytest.raises(IndexError):
        plot_snapshot(result, index, xs)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "index",
    [
        None,
        True,
        False,
        np.bool_(True),
        1.0,
        "1",
        1j,
        [1],
        np.array(1),
        slice(None),
    ],
)
def test_snapshot_invalid_index_types(result, xs, index):
    before = set(plt.get_fignums())

    with pytest.raises(TypeError):
        plot_snapshot(result, index, xs)

    assert set(plt.get_fignums()) == before


def test_snapshot_keyword_arguments(result, xs):
    ax = plot_snapshot(
        result,
        0,
        xs,
        color="red",
        linewidth=2.5,
        linestyle="--",
        marker="o",
        alpha=0.5,
        label="snapshot",
    )

    line = ax.lines[0]

    assert line.get_color() == "red"
    assert line.get_linewidth() == 2.5
    assert line.get_linestyle() == "--"
    assert line.get_marker() == "o"
    assert line.get_alpha() == 0.5
    assert line.get_label() == "snapshot"


def test_multiple_snapshots(result, xs, ax):
    plot_snapshot(result, 0, xs, ax=ax)
    plot_snapshot(result, 1, xs, ax=ax)

    assert len(ax.lines) == 2

    expected = analytical_solution(result, xs)

    _assert_allclose(ax.lines[0].get_ydata(), expected[0])
    _assert_allclose(ax.lines[1].get_ydata(), expected[1])


@pytest.mark.parametrize(
    "x",
    [
        0,
        1,
        0.1,
        0.5,
        np.pi / 2,
        np.pi,
        np.float32(0.5),
        np.float64(0.5),
        np.int64(1),
    ],
)
def test_trajectory_data(result, x):
    ax = plot_trajectory(result, x)

    assert len(ax.lines) == 1

    line = ax.lines[0]
    expected = analytical_solution(result, [x])[:, 0]

    assert_array_equal(line.get_xdata(), result.times)
    _assert_allclose(line.get_ydata(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, np.pi),
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 5.0),
        (-6.0, -2.0),
        (0.0, 0.001),
    ],
)
@pytest.mark.parametrize("num_modes", [1, 3, 10])
def test_trajectory_arbitrary_domains(left, right, num_modes):
    result = make_result(left, right, num_modes)
    x = left + (right - left) / 3

    ax = plot_trajectory(result, x)
    expected = analytical_solution(result, [x])[:, 0]

    assert_array_equal(ax.lines[0].get_xdata(), result.times)
    _assert_allclose(
        ax.lines[0].get_ydata(),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_trajectory_labels(result):
    ax = plot_trajectory(result, 0.5)

    assert ax.get_xlabel() == r"$t$"
    assert ax.get_ylabel() == r"$u(t,x)$"
    assert ax.get_title() == r"Trajectory at $x = 0.5$"


def test_trajectory_single_time():
    result = make_result(times=[2.0])
    ax = plot_trajectory(result, 0.5)

    assert_array_equal(ax.lines[0].get_xdata(), [2.0])
    _assert_allclose(
        ax.lines[0].get_ydata(),
        analytical_solution(result, [0.5])[:, 0],
    )


def test_trajectory_nonuniform_times():
    times = [-2.0, -1.5, 0.0, 0.01, 3.0]
    result = make_result(times=times)

    ax = plot_trajectory(result, 0.5)

    assert_array_equal(ax.lines[0].get_xdata(), times)


@pytest.mark.parametrize(
    "x",
    [-1.0, np.pi + 0.1, np.nan, np.inf, -np.inf],
)
def test_trajectory_invalid_coordinate_values(result, x):
    before = set(plt.get_fignums())

    with pytest.raises(ValueError):
        plot_trajectory(result, x)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "x",
    [
        None,
        True,
        False,
        np.bool_(True),
        "0.5",
        1j,
        [],
        [0.5],
        (0.5,),
        np.array(0.5),
        np.array([0.5]),
    ],
)
def test_trajectory_invalid_coordinate_types(result, x):
    before = set(plt.get_fignums())

    with pytest.raises(TypeError):
        plot_trajectory(result, x)

    assert set(plt.get_fignums()) == before


def test_trajectory_keyword_arguments(result):
    ax = plot_trajectory(
        result,
        0.5,
        color="blue",
        linewidth=3.0,
        linestyle=":",
        marker="x",
        alpha=0.7,
        label="trajectory",
    )

    line = ax.lines[0]

    assert line.get_color() == "blue"
    assert line.get_linewidth() == 3.0
    assert line.get_linestyle() == ":"
    assert line.get_marker() == "x"
    assert line.get_alpha() == 0.7
    assert line.get_label() == "trajectory"


def test_multiple_trajectories(result, ax):
    plot_trajectory(result, 0.5, ax=ax)
    plot_trajectory(result, 1.0, ax=ax)

    assert len(ax.lines) == 2

    expected = analytical_solution(result, [0.5, 1.0])

    _assert_allclose(ax.lines[0].get_ydata(), expected[:, 0])
    _assert_allclose(ax.lines[1].get_ydata(), expected[:, 1])


@pytest.mark.parametrize(
    "function",
    [plot_heatmap, plot_surface],
)
def test_requires_two_spatial_points(result, function):
    before = set(plt.get_fignums())

    with pytest.raises(ValueError):
        function(result, [0.5])

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function",
    [plot_heatmap, plot_surface],
)
def test_requires_two_temporal_points(function):
    result = make_result(times=[0.0])
    before = set(plt.get_fignums())

    with pytest.raises(ValueError):
        function(result, [0.0, 1.0])

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function",
    [plot_heatmap, plot_surface],
)
@pytest.mark.parametrize(
    "invalid_colorbar",
    [None, 0, 1, 1.0, "True", [], {}, np.bool_(True)],
)
def test_invalid_colorbar(result, xs, function, invalid_colorbar):
    before = set(plt.get_fignums())

    with pytest.raises(TypeError):
        function(result, xs, colorbar=invalid_colorbar)

    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize(
    "function",
    [plot_heatmap, plot_surface],
)
def test_colorbar_is_keyword_only(result, xs, function):
    with pytest.raises(TypeError):
        function(result, xs, None, False)


@pytest.mark.parametrize(
    "function",
    [plot_heatmap, plot_surface],
)
def test_default_colorbar(result, xs, function):
    ax = function(result, xs)
    fig = ax.get_figure()

    assert isinstance(fig, (Figure, SubFigure))
    assert len(fig.axes) == 2
    assert fig.axes[1].get_ylabel() == r"$u(t,x)$"


@pytest.mark.parametrize(
    "function",
    [plot_heatmap, plot_surface],
)
@pytest.mark.parametrize("colorbar", [True, False])
def test_colorbar_option(result, xs, function, colorbar):
    ax = function(result, xs, colorbar=colorbar)
    fig = ax.get_figure()

    assert isinstance(fig, (Figure, SubFigure))
    assert len(fig.axes) == 1 + int(colorbar)

    if colorbar:
        assert fig.axes[1].get_ylabel() == r"$u(t,x)$"


@pytest.mark.parametrize(
    "function, projection",
    [
        (plot_heatmap, None),
        (plot_surface, "3d"),
    ],
)
def test_colorbar_uses_correct_figure(result, xs, function, projection):
    fig = plt.figure()
    ax = fig.add_subplot(projection=projection)

    unrelated_fig = plt.figure()
    unrelated_fig.add_subplot()

    function(result, xs, ax=ax)

    assert len(fig.axes) == 2
    assert len(unrelated_fig.axes) == 1


@pytest.mark.parametrize(
    "function, projection",
    [
        (plot_heatmap, None),
        (plot_surface, "3d"),
    ],
)
def test_colorbar_with_subfigure(result, xs, function, projection):
    fig = plt.figure()
    subfig = fig.subfigures()

    assert isinstance(subfig, SubFigure)

    ax = subfig.add_subplot(projection=projection)

    actual = function(result, xs, ax=ax)

    assert actual is ax
    assert len(subfig.axes) == 2


def test_heatmap_artist(result, xs):
    ax = plot_heatmap(result, xs, colorbar=False)

    assert len(ax.collections) == 1
    assert isinstance(ax.collections[0], QuadMesh)


def test_heatmap_data(result, xs):
    ax = plot_heatmap(result, xs, colorbar=False)
    mesh = ax.collections[0]

    assert isinstance(mesh, QuadMesh)

    values = mesh.get_array()

    assert values is not None

    actual = np.asarray(values, dtype=np.float64).reshape(result.num_times, xs.size)

    expected = analytical_solution(result, xs)

    _assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, np.pi),
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 5.0),
        (-6.0, -2.0),
        (0.0, 0.001),
    ],
)
@pytest.mark.parametrize("num_modes", [1, 3, 10])
def test_heatmap_arbitrary_domains(left, right, num_modes):
    result = make_result(left, right, num_modes)
    xs = np.linspace(left, right, 21)

    ax = plot_heatmap(result, xs, colorbar=False)
    mesh = ax.collections[0]

    assert isinstance(mesh, QuadMesh)

    values = mesh.get_array()

    assert values is not None

    actual = np.asarray(values, dtype=np.float64).reshape(result.num_times, xs.size)

    expected = analytical_solution(result, xs)

    _assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_heatmap_labels(result, xs):
    ax = plot_heatmap(result, xs)

    assert ax.get_xlabel() == r"$x$"
    assert ax.get_ylabel() == r"$t$"
    assert ax.get_title() == "Heatmap of the solution"


def test_heatmap_nonuniform_coordinates(result, xs):
    ax = plot_heatmap(result, xs, colorbar=False)
    mesh = ax.collections[0]

    assert isinstance(mesh, QuadMesh)

    coordinates = np.asarray(mesh.get_coordinates(), dtype=np.float64)

    x_edges = np.concatenate(
        (
            [xs[0] - (xs[1] - xs[0]) / 2],
            (xs[:-1] + xs[1:]) / 2,
            [xs[-1] + (xs[-1] - xs[-2]) / 2],
        )
    )

    times = result.times

    t_edges = np.concatenate(
        (
            [times[0] - (times[1] - times[0]) / 2],
            (times[:-1] + times[1:]) / 2,
            [times[-1] + (times[-1] - times[-2]) / 2],
        )
    )

    expected_x, expected_t = np.meshgrid(x_edges, t_edges)

    _assert_allclose(coordinates[..., 0], expected_x)
    _assert_allclose(coordinates[..., 1], expected_t)


@pytest.mark.parametrize(
    "shading",
    ["auto", "nearest", "gouraud"],
)
def test_heatmap_shading(result, xs, shading):
    ax = plot_heatmap(
        result,
        xs,
        shading=shading,
        colorbar=False,
    )

    assert isinstance(ax.collections[0], QuadMesh)


def test_heatmap_keyword_arguments(result, xs):
    ax = plot_heatmap(
        result,
        xs,
        cmap="plasma",
        vmin=-5.0,
        vmax=5.0,
        alpha=0.6,
        colorbar=False,
    )

    mesh = ax.collections[0]

    assert isinstance(mesh, QuadMesh)
    assert mesh.get_cmap().name == "plasma"
    assert mesh.get_clim() == (-5.0, 5.0)
    assert mesh.get_alpha() == 0.6


def test_heatmap_minimum_grid():
    result = make_result(times=[0.0, 1.0])
    xs = [0.0, 1.0]

    ax = plot_heatmap(result, xs, colorbar=False)
    mesh = ax.collections[0]

    assert isinstance(mesh, QuadMesh)

    values = mesh.get_array()

    assert values is not None

    actual = np.asarray(values, dtype=np.float64).reshape(2, 2)

    _assert_allclose(actual, analytical_solution(result, xs))


def test_heatmap_uses_reconstruct(result, xs, monkeypatch):
    original = SimulationResult.reconstruct
    calls = []

    def wrapped(self, coordinates):
        calls.append(np.asarray(coordinates).copy())
        return original(self, coordinates)

    monkeypatch.setattr(SimulationResult, "reconstruct", wrapped)

    plot_heatmap(result, xs)

    assert len(calls) == 1
    assert_array_equal(calls[0], xs)


def test_surface_artist(result, xs):
    ax = plot_surface(result, xs, colorbar=False)

    assert isinstance(ax, Axes3D)
    assert len(ax.collections) == 1
    assert isinstance(ax.collections[0], Poly3DCollection)


def test_surface_labels(result, xs):
    ax = plot_surface(result, xs)

    assert ax.get_xlabel() == r"$x$"
    assert ax.get_ylabel() == r"$t$"
    assert ax.get_zlabel() == r"$u(t,x)$"
    assert ax.get_title() == "Surface plot of the solution"


def test_surface_default_colormap(result, xs):
    ax = plot_surface(result, xs, colorbar=False)
    surface = ax.collections[0]

    assert isinstance(surface, Poly3DCollection)
    assert surface.get_cmap().name == "viridis"


def test_surface_keyword_arguments(result, xs):
    ax = plot_surface(
        result,
        xs,
        cmap="plasma",
        vmin=-5.0,
        vmax=5.0,
        alpha=0.6,
        colorbar=False,
    )

    surface = ax.collections[0]

    assert isinstance(surface, Poly3DCollection)
    assert surface.get_cmap().name == "plasma"
    assert surface.get_clim() == (-5.0, 5.0)
    assert surface.get_alpha() == 0.6


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, np.pi),
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 5.0),
        (-6.0, -2.0),
        (0.0, 0.001),
    ],
)
@pytest.mark.parametrize("num_modes", [1, 3, 10])
def test_surface_coordinates_and_data(left, right, num_modes, ax3d, monkeypatch):
    result = make_result(left, right, num_modes)
    xs = np.linspace(left, right, 21)
    calls = []

    original = ax3d.plot_surface

    def wrapped(X, T, Z, **kwargs):
        calls.append((X.copy(), T.copy(), Z.copy()))
        return original(X, T, Z, **kwargs)

    monkeypatch.setattr(ax3d, "plot_surface", wrapped)

    plot_surface(result, xs, ax=ax3d, colorbar=False)

    assert len(calls) == 1

    X, T, Z = calls[0]
    expected_x, expected_t = np.meshgrid(xs, result.times)

    assert X.shape == (result.num_times, xs.size)
    assert T.shape == X.shape
    assert Z.shape == X.shape

    assert_array_equal(X, expected_x)
    assert_array_equal(T, expected_t)
    _assert_allclose(
        Z,
        analytical_solution(result, xs),
        rtol=1e-12,
        atol=1e-12,
    )


def test_surface_nonuniform_coordinates(result, xs, ax3d, monkeypatch):
    calls = []
    original = ax3d.plot_surface

    def wrapped(X, T, Z, **kwargs):
        calls.append((X.copy(), T.copy(), Z.copy()))
        return original(X, T, Z, **kwargs)

    monkeypatch.setattr(ax3d, "plot_surface", wrapped)

    plot_surface(result, xs, ax=ax3d, colorbar=False)

    X, T, Z = calls[0]

    for i in range(result.num_times):
        assert_array_equal(X[i, :], xs)

    for j in range(xs.size):
        assert_array_equal(T[:, j], result.times)

    _assert_allclose(Z, analytical_solution(result, xs))


def test_surface_minimum_grid():
    result = make_result(times=[0.0, 1.0])

    ax = plot_surface(result, [0.0, 1.0], colorbar=False)

    assert isinstance(ax.collections[0], Poly3DCollection)


@pytest.mark.parametrize(
    "sampling, expected",
    [
        ({}, {"rcount": 61, "ccount": 71}),
        (
            {"rcount": 10},
            {"rcount": 10, "ccount": 71},
        ),
        (
            {"ccount": 20},
            {"rcount": 61, "ccount": 20},
        ),
        (
            {"rcount": 10, "ccount": 20},
            {"rcount": 10, "ccount": 20},
        ),
        ({"rstride": 2}, {"rstride": 2}),
        ({"cstride": 3}, {"cstride": 3}),
        (
            {"rstride": 2, "cstride": 3},
            {"rstride": 2, "cstride": 3},
        ),
    ],
)
def test_surface_sampling_arguments(ax3d, monkeypatch, sampling, expected):
    result = make_result(times=np.linspace(0, 1, 61))
    xs = np.linspace(0, np.pi, 71)
    calls = []

    original = ax3d.plot_surface

    def wrapped(X, T, Z, **kwargs):
        calls.append(kwargs.copy())
        return original(X, T, Z, **kwargs)

    monkeypatch.setattr(ax3d, "plot_surface", wrapped)

    plot_surface(
        result,
        xs,
        ax=ax3d,
        colorbar=False,
        **sampling,
    )

    assert len(calls) == 1

    actual = {key: value for key, value in calls[0].items() if key in {"rcount", "ccount", "rstride", "cstride"}}

    assert actual == expected


def test_surface_full_resolution():
    result = make_result(times=np.linspace(0, 1, 61))
    xs = np.linspace(0, np.pi, 71)

    ax = plot_surface(result, xs, colorbar=False)
    surface = ax.collections[0]

    assert isinstance(surface, Poly3DCollection)

    expected_faces = (result.num_times - 1) * (xs.size - 1)
    values = surface.get_array()

    assert values is not None
    assert np.asarray(values).size == expected_faces


def test_surface_stride_downsampling():
    result = make_result(times=np.linspace(0, 1, 11))
    xs = np.linspace(0, np.pi, 21)

    ax = plot_surface(
        result,
        xs,
        rstride=2,
        cstride=4,
        colorbar=False,
    )

    surface = ax.collections[0]

    assert isinstance(surface, Poly3DCollection)

    values = surface.get_array()

    assert values is not None
    assert np.asarray(values).size == 25


def test_surface_uses_reconstruct(result, xs, monkeypatch):
    original = SimulationResult.reconstruct
    calls = []

    def wrapped(self, coordinates):
        calls.append(np.asarray(coordinates).copy())
        return original(self, coordinates)

    monkeypatch.setattr(SimulationResult, "reconstruct", wrapped)

    plot_surface(result, xs)

    assert len(calls) == 1
    assert_array_equal(calls[0], xs)


@pytest.mark.parametrize(
    "function, args",
    [
        (plot_snapshot, (0, [0.0, 1.0])),
        (plot_trajectory, (0.5,)),
        (plot_heatmap, ([0.0, 1.0],)),
        (plot_surface, ([0.0, 1.0],)),
    ],
)
def test_headless_rendering(result, function, args):
    ax = function(result, *args)
    fig = ax.get_figure()

    assert isinstance(fig, Figure)

    fig.canvas.draw()

    assert fig.canvas.get_width_height()[0] > 0
    assert fig.canvas.get_width_height()[1] > 0


def test_combined_figure(result, xs):
    fig = plt.figure()

    snapshot_ax = fig.add_subplot(2, 2, 1)
    trajectory_ax = fig.add_subplot(2, 2, 2)
    heatmap_ax = fig.add_subplot(2, 2, 3)
    surface_ax = fig.add_subplot(2, 2, 4, projection="3d")

    assert isinstance(surface_ax, Axes3D)

    assert plot_snapshot(result, 0, xs, ax=snapshot_ax) is snapshot_ax

    assert plot_trajectory(result, 0.5, ax=trajectory_ax) is trajectory_ax

    assert plot_heatmap(result, xs, ax=heatmap_ax, colorbar=False) is heatmap_ax

    assert plot_surface(result, xs, ax=surface_ax, colorbar=False) is surface_ax

    assert len(fig.axes) == 4

    fig.canvas.draw()
