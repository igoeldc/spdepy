import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from spdepy.basis import SineBasis
from spdepy.boundaries import Dirichlet
from spdepy.covariance import SpectralCovariance
from spdepy.domains import Interval
from spdepy.models import LinearSpectralModel
from spdepy.noise import SpectralWienerNoise
from spdepy.operators import Laplacian
from spdepy.results import SimulationResult


def make_model(left=0.0, right=np.pi, num_modes=3):
    domain = Interval(left, right)
    basis = SineBasis(domain)
    operator = Laplacian(domain, Dirichlet())
    covariance = SpectralCovariance(basis, lambda k: 1.0)
    noise = SpectralWienerNoise(covariance)
    return LinearSpectralModel(operator, noise, num_modes, 1.0, 1.0)


@pytest.fixture
def model():
    return make_model()


@pytest.fixture
def times():
    return np.array([0.0, 0.1, 0.5, 1.0])


@pytest.fixture
def coeffs():
    return np.array(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [-1.0, 0.0, 2.0],
            [0.0, -2.0, 1.0],
        ]
    )


@pytest.fixture
def result(model, times, coeffs):
    return SimulationResult(model, times, coeffs)


def test_model_property(result, model):
    assert result.model is model


def test_domain_property(result, model):
    assert result.domain is model.domain


def test_eigenbasis_property(result, model):
    assert result.eigenbasis is model.eigenbasis


def test_num_modes(result):
    assert result.num_modes == 3


def test_num_times(result):
    assert result.num_times == 4


def test_num_steps(result):
    assert result.num_steps == 3


def test_t_span(result):
    assert result.t_span == (0.0, 1.0)


def test_times_property(result, times):
    assert_array_equal(result.times, times)
    assert result.times.dtype == np.float64


def test_coeffs_property(result, coeffs):
    assert_array_equal(result.coeffs, coeffs)
    assert result.coeffs.dtype == np.float64


@pytest.mark.parametrize(
    "attribute",
    [
        "model",
        "domain",
        "eigenbasis",
        "num_modes",
        "num_times",
        "num_steps",
        "t_span",
        "times",
        "coeffs",
    ],
)
def test_read_only_properties(result, attribute):
    with pytest.raises(AttributeError):
        setattr(result, attribute, None)


@pytest.mark.parametrize(
    "invalid_model",
    [None, True, 1, 1.0, "model", [], {}, object()],
)
def test_invalid_model(invalid_model, times, coeffs):
    with pytest.raises(TypeError):
        SimulationResult(invalid_model, times, coeffs)


@pytest.mark.parametrize(
    "times",
    [
        [],
        (),
        [0.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0, 0.5],
        [np.nan],
        [np.inf],
        [-np.inf],
        [[0.0, 1.0]],
        0.0,
    ],
)
def test_invalid_time_values(model, times, coeffs):
    with pytest.raises(ValueError):
        SimulationResult(model, times, coeffs)


@pytest.mark.parametrize(
    "times",
    [
        None,
        True,
        "times",
        [False, True],
        [0.0, True],
        [0.0, "1"],
        [0.0, 1j],
        np.array([0, 1], dtype=object),
        np.array([0, 1], dtype=complex),
    ],
)
def test_invalid_time_types(model, times, coeffs):
    with pytest.raises(TypeError):
        SimulationResult(model, times, coeffs)


def test_nonfinite_time_difference(model):
    largest = np.finfo(np.float64).max

    with np.errstate(over="ignore"), pytest.raises(ValueError):
        SimulationResult(
            model,
            [-largest, largest],
            np.zeros((2, model.num_modes)),
        )


@pytest.mark.parametrize(
    "coeffs",
    [
        [],
        np.zeros(3),
        np.zeros((3, 3)),
        np.zeros((5, 3)),
        np.zeros((4, 2)),
        np.zeros((4, 4)),
        np.zeros((4, 3, 1)),
        np.full((4, 3), np.nan),
        np.full((4, 3), np.inf),
        np.full((4, 3), -np.inf),
        1.0,
    ],
)
def test_invalid_coefficient_values(model, times, coeffs):
    with pytest.raises(ValueError):
        SimulationResult(model, times, coeffs)


@pytest.mark.parametrize(
    "coeffs",
    [
        None,
        True,
        "coefficients",
        np.ones((4, 3), dtype=bool),
        np.ones((4, 3), dtype=complex),
        np.ones((4, 3), dtype=object),
        [[1, 2, True]] * 4,
        [[1, 2, "3"]] * 4,
        [[1, 2, 1j]] * 4,
    ],
)
def test_invalid_coefficient_types(model, times, coeffs):
    with pytest.raises(TypeError):
        SimulationResult(model, times, coeffs)


@pytest.mark.parametrize(
    "dtype",
    [np.int32, np.int64, np.float32, np.float64],
)
def test_numeric_input_dtypes(model, times, coeffs, dtype):
    input_times = np.arange(len(times), dtype=dtype)
    input_coeffs = coeffs.astype(dtype)

    result = SimulationResult(model, input_times, input_coeffs)

    assert result.times.dtype == np.float64
    assert result.coeffs.dtype == np.float64
    assert_array_equal(result.times, input_times)
    assert_array_equal(result.coeffs, input_coeffs)


@pytest.mark.parametrize("container", [list, tuple])
def test_sequence_inputs(model, times, coeffs, container):
    result = SimulationResult(
        model,
        container(times.tolist()),
        container(container(row) for row in coeffs.tolist()),
    )

    assert_array_equal(result.times, times)
    assert_array_equal(result.coeffs, coeffs)


@pytest.mark.parametrize("time", [-10.0, 0.0, 10.0])
def test_single_time(model, time):
    coeffs = np.ones((1, model.num_modes))
    result = SimulationResult(model, [time], coeffs)

    assert result.num_times == 1
    assert result.num_steps == 0
    assert result.t_span == (time, time)
    assert result.coeffs.shape == (1, model.num_modes)


def test_negative_times(model, coeffs):
    times = [-3.0, -2.0, -1.0, 0.0]
    result = SimulationResult(model, times, coeffs)

    assert_array_equal(result.times, times)
    assert result.t_span == (-3.0, 0.0)


def test_small_positive_time_difference(model):
    times = [0.0, 1e-20]
    coeffs = np.zeros((2, model.num_modes))

    result = SimulationResult(model, times, coeffs)

    assert_array_equal(result.times, times)


def test_constructor_does_not_modify_inputs(model, times, coeffs):
    original_times = times.copy()
    original_coeffs = coeffs.copy()

    SimulationResult(model, times, coeffs)

    assert_array_equal(times, original_times)
    assert_array_equal(coeffs, original_coeffs)
    assert times.flags.writeable
    assert coeffs.flags.writeable


def test_defensive_copies(model, times, coeffs):
    original_times = times.copy()
    original_coeffs = coeffs.copy()

    result = SimulationResult(model, times, coeffs)

    times[:] = -1.0
    coeffs[:] = 0.0

    assert_array_equal(result.times, original_times)
    assert_array_equal(result.coeffs, original_coeffs)


def test_no_input_memory_aliasing(result, times, coeffs):
    assert not np.shares_memory(result.times, times)
    assert not np.shares_memory(result.coeffs, coeffs)


def test_read_only_inputs(model, times, coeffs):
    times.setflags(write=False)
    coeffs.setflags(write=False)

    result = SimulationResult(model, times, coeffs)

    assert_array_equal(result.times, times)
    assert_array_equal(result.coeffs, coeffs)


@pytest.mark.parametrize("attribute", ["times", "coeffs"])
def test_arrays_are_read_only(result, attribute):
    array = getattr(result, attribute)

    assert not array.flags.writeable

    with pytest.raises(ValueError):
        array[...] = 0.0


@pytest.mark.parametrize("attribute", ["times", "coeffs"])
def test_cannot_enable_writing(result, attribute):
    array = getattr(result, attribute)

    with pytest.raises(ValueError):
        array.setflags(write=True)


@pytest.mark.parametrize("attribute", ["times", "coeffs"])
def test_independent_view_metadata(result, attribute):
    first = getattr(result, attribute)
    second = getattr(result, attribute)

    assert first is not second
    assert np.shares_memory(first, second)


def test_independent_results(model, times, coeffs):
    first = SimulationResult(model, times, coeffs)
    second = SimulationResult(model, times, coeffs)

    assert not np.shares_memory(first.times, second.times)
    assert not np.shares_memory(first.coeffs, second.coeffs)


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
@pytest.mark.parametrize("num_times", [1, 2, 10])
@pytest.mark.parametrize("num_points", [1, 5, 100])
def test_analytical_reconstruction(left, right, num_modes, num_times, num_points):
    model = make_model(left, right, num_modes)
    times = np.linspace(0, 1, num_times)
    rng = np.random.default_rng(42)
    coeffs = rng.standard_normal((num_times, num_modes))
    xs = np.linspace(left, right, num_points)

    result = SimulationResult(model, times, coeffs)
    actual = result.reconstruct(xs)

    expected = np.zeros((num_times, num_points))

    for k in range(1, num_modes + 1):
        phi = np.sqrt(2 / (right - left)) * np.sin(k * np.pi * (xs - left) / (right - left))
        expected += coeffs[:, k - 1, None] * phi[None, :]

    assert actual.shape == (num_times, num_points)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", [1, 2, 3])
def test_single_mode_reconstruction(model, times, mode):
    coeffs = np.zeros((len(times), model.num_modes))
    amplitudes = np.arange(1, len(times) + 1, dtype=float)
    coeffs[:, mode - 1] = amplitudes

    result = SimulationResult(model, times, coeffs)
    xs = np.linspace(0, np.pi, 101)

    expected = amplitudes[:, None] * np.sqrt(2 / np.pi) * np.sin(mode * xs)[None, :]

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_zero_reconstruction(model, times):
    coeffs = np.zeros((len(times), model.num_modes))
    result = SimulationResult(model, times, coeffs)

    xs = np.linspace(0, np.pi, 20)

    assert_array_equal(
        result.reconstruct(xs),
        np.zeros((len(times), len(xs))),
    )


def test_boundary_reconstruction(result):
    actual = result.reconstruct(result.domain.bounds)

    assert_allclose(actual, 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "xs",
    [
        [0.5],
        [0.1, 0.5, 1.0],
        (0.1, 0.5, 1.0),
        np.array([0, 1, 2], dtype=np.int32),
        np.array([0, 1, 2], dtype=np.float32),
        np.linspace(0, np.pi, 100),
    ],
)
def test_valid_reconstruction_coordinates(result, xs):
    actual = result.reconstruct(xs)

    assert actual.shape == (result.num_times, len(xs))
    assert actual.dtype == np.float64


def test_empty_reconstruction(result):
    actual = result.reconstruct([])

    assert actual.shape == (result.num_times, 0)


def test_duplicate_coordinates(result):
    actual = result.reconstruct([0.5, 1.0, 0.5])

    assert_array_equal(actual[:, 0], actual[:, 2])


def test_unordered_coordinates(result):
    xs = np.array([0.1, 0.5, 1.0])
    permutation = [2, 0, 1]

    expected = result.reconstruct(xs)[:, permutation]
    actual = result.reconstruct(xs[permutation])

    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "xs",
    [
        -1.0,
        0.5,
        [-0.1],
        [np.pi + 0.1],
        [0.0, np.pi + 0.1],
        [np.nan],
        [np.inf],
        [-np.inf],
        [[0.0, 1.0]],
        [[0.0], [1.0]],
    ],
)
def test_invalid_reconstruction_coordinate_values(result, xs):
    with pytest.raises(ValueError):
        result.reconstruct(xs)


@pytest.mark.parametrize(
    "xs",
    [
        None,
        True,
        "coordinates",
        [True],
        [0.0, True],
        [0.0, "1"],
        [0.0, 1j],
        np.array([0, 1], dtype=object),
    ],
)
def test_invalid_reconstruction_coordinate_types(result, xs):
    with pytest.raises(TypeError):
        result.reconstruct(xs)


@pytest.mark.parametrize(
    "index",
    [
        0,
        1,
        2,
        3,
        -1,
        -2,
        -3,
        -4,
        np.int32(1),
        np.int64(-1),
        np.uint64(2),
    ],
)
def test_snapshot(result, index):
    xs = np.linspace(0, np.pi, 51)

    actual = result.snapshot(index, xs)
    expected = result.reconstruct(xs)[int(index)]

    assert actual.shape == (len(xs),)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "index",
    [4, 5, 100, -5, -100, np.int64(4), np.uint64(100)],
)
def test_snapshot_out_of_bounds(result, index):
    with pytest.raises(IndexError):
        result.snapshot(index, [0.5])


@pytest.mark.parametrize(
    "index",
    [
        None,
        True,
        False,
        np.bool_(True),
        1.0,
        np.float64(1.0),
        "1",
        1j,
        [1],
        np.array([1]),
        np.array(1),
        slice(None),
    ],
)
def test_snapshot_invalid_index_types(result, index):
    with pytest.raises(TypeError):
        result.snapshot(index, [0.5])


def test_empty_snapshot(result):
    assert result.snapshot(0, []).shape == (0,)


@pytest.mark.parametrize(
    "xs",
    [[-1.0], [np.pi + 1.0], [np.nan], 0.5, [[0.5]]],
)
def test_snapshot_invalid_coordinate_values(result, xs):
    with pytest.raises(ValueError):
        result.snapshot(0, xs)


@pytest.mark.parametrize(
    "xs",
    [None, True, "0.5", [True], [1j], ["0.5"]],
)
def test_snapshot_invalid_coordinate_types(result, xs):
    with pytest.raises(TypeError):
        result.snapshot(0, xs)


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
def test_trajectory(result, x):
    actual = result.trajectory(x)
    expected = result.reconstruct([x])[:, 0]

    assert actual.shape == (result.num_times,)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "x",
    [-1.0, np.pi + 0.1, np.nan, np.inf, -np.inf],
)
def test_trajectory_invalid_coordinate_values(result, x):
    with pytest.raises(ValueError):
        result.trajectory(x)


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
    with pytest.raises(TypeError):
        result.trajectory(x)


@pytest.mark.parametrize("num_modes", [1, 3, 10])
def test_single_time_reconstruction_shapes(num_modes):
    model = make_model(num_modes=num_modes)
    result = SimulationResult(
        model,
        [0.0],
        np.ones((1, num_modes)),
    )

    xs = np.linspace(0, np.pi, 10)

    assert result.reconstruct(xs).shape == (1, 10)
    assert result.snapshot(0, xs).shape == (10,)
    assert result.snapshot(-1, xs).shape == (10,)
    assert result.trajectory(0.5).shape == (1,)


def test_single_mode_single_point_single_time():
    model = make_model(num_modes=1)
    result = SimulationResult(model, [0.0], [[2.0]])

    expected = 2 * np.sqrt(2 / np.pi)

    assert_allclose(
        result.reconstruct([np.pi / 2]),
        [[expected]],
    )
    assert_allclose(
        result.snapshot(0, [np.pi / 2]),
        [expected],
    )
    assert_allclose(
        result.trajectory(np.pi / 2),
        [expected],
    )


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, np.pi),
        (-1.0, 1.0),
        (1.0, 5.0),
        (0.0, 0.001),
    ],
)
@pytest.mark.parametrize("num_modes", [1, 3, 10])
def test_reconstruction_consistency(left, right, num_modes):
    model = make_model(left, right, num_modes)
    times = np.linspace(0, 1, 10)
    xs = np.linspace(left, right, 20)

    rng = np.random.default_rng(42)
    coeffs = rng.standard_normal((len(times), num_modes))

    result = SimulationResult(model, times, coeffs)
    reconstructed = result.reconstruct(xs)

    snapshots = np.stack([result.snapshot(i, xs) for i in range(result.num_times)])

    trajectories = np.column_stack([result.trajectory(x) for x in xs])

    assert_allclose(snapshots, reconstructed, rtol=1e-12, atol=1e-12)
    assert_allclose(trajectories, reconstructed, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "method, args",
    [
        ("reconstruct", ([0.1, 0.5, 1.0],)),
        ("snapshot", (0, [0.1, 0.5, 1.0])),
        ("trajectory", (0.5,)),
    ],
)
def test_reconstructed_arrays_are_independent(result, method, args):
    original_coeffs = result.coeffs.copy()
    original_times = result.times.copy()

    first = getattr(result, method)(*args)
    second = getattr(result, method)(*args)
    expected = second.copy()

    assert first.flags.writeable
    assert not np.shares_memory(first, result.coeffs)
    assert not np.shares_memory(first, second)

    first[...] = 0.0

    assert_array_equal(second, expected)
    assert_array_equal(result.coeffs, original_coeffs)
    assert_array_equal(result.times, original_times)


def test_reconstruction_does_not_modify_coordinates(result):
    xs = np.linspace(0, np.pi, 20)
    original = xs.copy()

    result.reconstruct(xs)
    result.snapshot(0, xs)

    assert_array_equal(xs, original)


def test_read_only_coordinates(result):
    xs = np.linspace(0, np.pi, 20)
    xs.setflags(write=False)

    actual = result.reconstruct(xs)

    assert actual.shape == (result.num_times, len(xs))


def test_snapshot_does_not_reconstruct_entire_solution(result, monkeypatch):
    def forbidden_reconstruction(*args, **kwargs):
        pytest.fail("Full reconstruction should not be called")

    monkeypatch.setattr(
        SimulationResult,
        "reconstruct",
        forbidden_reconstruction,
    )

    actual = result.snapshot(0, [0.5])

    assert actual.shape == (1,)
