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
from spdepy.simulation import Simulator
from spdepy.temporal import ExactLinear

DOMAINS = [
    (0.0, np.pi),
    (0.0, 1.0),
    (-1.0, 1.0),
    (1.0, 5.0),
    (-6.0, -2.0),
    (0.0, 0.001),
]

RTOL = 1e-10
ATOL = 1e-10
NUM_PATHS = 5000
NUM_STANDARD_ERRORS = 6.0


def make_simulator(
    left=0.0,
    right=np.pi,
    num_modes=5,
    theta=1.0,
    sigma=0.0,
    eigenvalues=lambda k: 1.0,
):
    domain = Interval(left, right)
    basis = SineBasis(domain)
    operator = Laplacian(domain, Dirichlet())
    covariance = SpectralCovariance(basis, eigenvalues)
    noise = SpectralWienerNoise(covariance)
    model = LinearSpectralModel(operator, noise, num_modes, theta, sigma)

    return Simulator(ExactLinear(model))


def analytical_eigenfunction(k, xs, left, right):
    xs = np.asarray(xs, dtype=float)
    length = right - left

    return np.sqrt(2 / length) * np.sin(k * np.pi * (xs - left) / length)


def analytical_eigenvalue(k, left, right):
    return -((k * np.pi / (right - left)) ** 2)


def analytical_coefficients(initial_coeffs, times, left, right, theta):
    initial_coeffs = np.asarray(initial_coeffs, dtype=float)
    times = np.asarray(times, dtype=float)
    elapsed = times - times[0]

    ks = np.arange(1, initial_coeffs.size + 1)
    eigenvalues = -((ks * np.pi / (right - left)) ** 2)

    return initial_coeffs[None, :] * np.exp(theta * elapsed[:, None] * eigenvalues[None, :])


def analytical_solution(initial_coeffs, times, xs, left, right, theta):
    initial_coeffs = np.asarray(initial_coeffs, dtype=float)
    times = np.asarray(times, dtype=float)
    xs = np.asarray(xs, dtype=float)

    elapsed = times - times[0]
    solution = np.zeros((times.size, xs.size))

    for k, coefficient in enumerate(initial_coeffs, start=1):
        eigenvalue = analytical_eigenvalue(k, left, right)
        eigenfunction = analytical_eigenfunction(k, xs, left, right)

        solution += coefficient * np.exp(theta * eigenvalue * elapsed[:, None]) * eigenfunction[None, :]

    return solution


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("mode", [1, 2, 5])
@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("amplitude", [-2.0, 1.0, 3.0])
def test_deterministic_single_eigenmode(left, right, mode, theta, amplitude):
    simulator = make_simulator(left, right, num_modes=5, theta=theta)

    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    initial_coeffs = np.zeros(5)
    initial_coeffs[mode - 1] = amplitude

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    eigenvalue = analytical_eigenvalue(mode, left, right)
    eigenfunction = analytical_eigenfunction(mode, xs, left, right)

    expected = amplitude * np.exp(theta * eigenvalue * times[:, None]) * eigenfunction[None, :]

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 3, 5, 10, 20])
@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
def test_deterministic_multiple_eigenmodes(left, right, num_modes, theta):
    simulator = make_simulator(left, right, num_modes=num_modes, theta=theta)

    rng = np.random.default_rng(42)
    initial_coeffs = rng.standard_normal(num_modes)

    times = np.linspace(0, 1, 31) * (right - left) ** 2
    xs = np.linspace(left, right, 151)

    result = simulator.simulate(
        initial_coeffs,
        rng,
        times=times,
    )

    expected_coeffs = analytical_coefficients(initial_coeffs, times, left, right, theta)

    expected_solution = analytical_solution(initial_coeffs, times, xs, left, right, theta)

    assert_allclose(
        result.coeffs,
        expected_coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        result.reconstruct(xs),
        expected_solution,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("mode", [1, 2, 5])
@pytest.mark.parametrize("theta", [0.5, 1.0, 2.0])
def test_callable_single_eigenmode(left, right, mode, theta):
    simulator = make_simulator(left, right, num_modes=5, theta=theta)

    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    def initial_condition(x):
        return float(analytical_eigenfunction(mode, x, left, right))

    result = simulator.simulate(
        initial_condition,
        np.random.default_rng(42),
        times=times,
    )

    initial_coeffs = np.zeros(5)
    initial_coeffs[mode - 1] = 1.0

    expected_coeffs = analytical_coefficients(initial_coeffs, times, left, right, theta)

    expected_solution = analytical_solution(initial_coeffs, times, xs, left, right, theta)

    assert_allclose(
        result.coeffs,
        expected_coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        result.reconstruct(xs),
        expected_solution,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [3, 5, 10])
def test_callable_multiple_eigenmodes(left, right, num_modes):
    simulator = make_simulator(left, right, num_modes=num_modes)

    rng = np.random.default_rng(42)
    initial_coeffs = rng.standard_normal(num_modes)

    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    def initial_condition(x):
        return float(
            sum(
                coefficient * analytical_eigenfunction(k, x, left, right)
                for k, coefficient in enumerate(initial_coeffs, start=1)
            )
        )

    result = simulator.simulate(
        initial_condition,
        rng,
        times=times,
    )

    expected = analytical_solution(initial_coeffs, times, xs, left, right, 1.0)

    assert_allclose(
        result.coeffs[0],
        initial_coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 5, 10])
def test_deterministic_zero_initial_condition(left, right, num_modes):
    simulator = make_simulator(left, right, num_modes=num_modes)

    times = np.linspace(0, 1, 21)
    xs = np.linspace(left, right, 101)

    result = simulator.simulate(
        np.zeros(num_modes),
        np.random.default_rng(42),
        times=times,
    )

    assert_array_equal(
        result.coeffs,
        np.zeros((times.size, num_modes)),
    )

    assert_array_equal(
        result.reconstruct(xs),
        np.zeros((times.size, xs.size)),
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
def test_deterministic_nonuniform_time_grid(left, right, theta):
    simulator = make_simulator(left, right, theta=theta)

    initial_coeffs = np.array([1.0, -2.0, 0.5, 3.0, -1.0])

    times = np.array([0.0, 1e-8, 1e-5, 0.001, 0.01, 0.2, 0.21, 1.0]) * (right - left) ** 2

    xs = np.linspace(left, right, 101)

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    expected = analytical_solution(initial_coeffs, times, xs, left, right, theta)

    assert_array_equal(result.times, times)

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("start_time", [-10.0, -1.0, 0.0, 5.0, 100.0])
def test_deterministic_nonzero_initial_time(start_time):
    left, right = 0.0, np.pi
    simulator = make_simulator(left, right)

    initial_coeffs = np.array([1.0, 2.0, -1.0, 0.5, 3.0])
    times = start_time + np.linspace(0, 1, 21)
    xs = np.linspace(left, right, 101)

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    expected = analytical_solution(initial_coeffs, times, xs, left, right, 1.0)

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 5, 20])
def test_deterministic_boundary_conditions(left, right, num_modes):
    simulator = make_simulator(left, right, num_modes=num_modes)

    rng = np.random.default_rng(42)
    initial_coeffs = rng.standard_normal(num_modes)
    times = np.linspace(0, 1, 21) * (right - left) ** 2

    result = simulator.simulate(
        initial_coeffs,
        rng,
        times=times,
    )

    assert_allclose(
        result.reconstruct([left, right]),
        np.zeros((times.size, 2)),
        rtol=0,
        atol=ATOL,
    )

    assert_allclose(
        result.trajectory(left),
        np.zeros(times.size),
        rtol=0,
        atol=ATOL,
    )

    assert_allclose(
        result.trajectory(right),
        np.zeros(times.size),
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 5, 10])
@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
def test_deterministic_energy_dissipation(left, right, num_modes, theta):
    simulator = make_simulator(left, right, num_modes=num_modes, theta=theta)

    rng = np.random.default_rng(42)
    initial_coeffs = rng.standard_normal(num_modes)
    times = np.linspace(0, 1, 101) * (right - left) ** 2

    result = simulator.simulate(
        initial_coeffs,
        rng,
        times=times,
    )

    actual_energy = np.sum(result.coeffs**2, axis=1)

    expected_energy = np.zeros(times.size)

    for k, coefficient in enumerate(initial_coeffs, start=1):
        eigenvalue = analytical_eigenvalue(k, left, right)

        expected_energy += coefficient**2 * np.exp(2 * theta * eigenvalue * times)

    assert_allclose(
        actual_energy,
        expected_energy,
        rtol=RTOL,
        atol=ATOL,
    )

    assert np.all(np.diff(actual_energy) <= 0)


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 5, 10])
def test_deterministic_spatial_energy(left, right, num_modes):
    simulator = make_simulator(left, right, num_modes=num_modes)

    rng = np.random.default_rng(42)
    initial_coeffs = rng.standard_normal(num_modes)

    times = np.linspace(0, 0.1, 11) * (right - left) ** 2
    xs = np.linspace(left, right, 2001)

    result = simulator.simulate(
        initial_coeffs,
        rng,
        times=times,
    )

    solution = result.reconstruct(xs)

    actual_energy = np.trapezoid(
        solution**2,
        x=xs,
        axis=1,
    )

    expected_coeffs = analytical_coefficients(initial_coeffs, times, left, right, 1.0)

    expected_energy = np.sum(expected_coeffs**2, axis=1)

    assert_allclose(
        actual_energy,
        expected_energy,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 3, 5, 10])
def test_spectral_truncation_excludes_higher_modes(left, right, num_modes):
    simulator = make_simulator(left, right, num_modes=num_modes)

    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    def initial_condition(x):
        return float(analytical_eigenfunction(num_modes + 1, x, left, right))

    result = simulator.simulate(
        initial_condition,
        np.random.default_rng(42),
        times=times,
    )

    assert_allclose(
        result.coeffs,
        np.zeros((times.size, num_modes)),
        rtol=0,
        atol=ATOL,
    )

    assert_allclose(
        result.reconstruct(xs),
        np.zeros((times.size, xs.size)),
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 3, 5, 10])
def test_spectral_truncation_retains_lower_modes(left, right, num_modes):
    simulator = make_simulator(left, right, num_modes=num_modes)

    rng = np.random.default_rng(42)
    all_coeffs = rng.standard_normal(num_modes + 5)

    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    def initial_condition(x):
        return float(
            sum(
                coefficient * analytical_eigenfunction(k, x, left, right)
                for k, coefficient in enumerate(all_coeffs, start=1)
            )
        )

    result = simulator.simulate(
        initial_condition,
        rng,
        times=times,
    )

    retained_coeffs = all_coeffs[:num_modes]

    expected = analytical_solution(retained_coeffs, times, xs, left, right, 1.0)

    assert_allclose(
        result.coeffs[0],
        retained_coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_modes", [1, 3, 5, 10])
def test_spectral_truncation_consistency(left, right, num_modes):
    small_simulator = make_simulator(left, right, num_modes=num_modes)

    large_simulator = make_simulator(left, right, num_modes=num_modes + 5)

    rng = np.random.default_rng(42)
    initial_coeffs = rng.standard_normal(num_modes + 5)

    times = np.linspace(0, 1, 21) * (right - left) ** 2

    small_result = small_simulator.simulate(
        initial_coeffs[:num_modes],
        rng,
        times=times,
    )

    large_result = large_simulator.simulate(
        initial_coeffs,
        rng,
        times=times,
    )

    assert_allclose(
        small_result.coeffs,
        large_result.coeffs[:, :num_modes],
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("refinement", [2, 5, 10])
@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
def test_deterministic_temporal_refinement(left, right, refinement, theta):
    simulator = make_simulator(left, right, theta=theta)

    initial_coeffs = np.array([1.0, -2.0, 3.0, -1.0, 0.5])
    final_time = (right - left) ** 2

    coarse_times = np.linspace(0, final_time, 11)
    fine_times = np.linspace(0, final_time, 10 * refinement + 1)

    xs = np.linspace(left, right, 101)

    coarse = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=coarse_times,
    )

    fine = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=fine_times,
    )

    assert_allclose(
        coarse.times,
        fine.times[::refinement],
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        coarse.coeffs,
        fine.coeffs[::refinement],
        rtol=RTOL,
        atol=ATOL,
    )

    assert_allclose(
        coarse.reconstruct(xs),
        fine.reconstruct(xs)[::refinement],
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("num_steps", [1, 10, 100])
def test_deterministic_fixed_step_count(left, right, num_steps):
    simulator = make_simulator(left, right)

    initial_coeffs = np.array([1.0, -2.0, 0.5, 3.0, -1.0])
    final_time = (right - left) ** 2
    xs = np.linspace(left, right, 101)

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        t_span=(0.0, final_time),
        num_steps=num_steps,
    )

    expected_times = np.linspace(0, final_time, num_steps + 1)

    expected = analytical_solution(initial_coeffs, expected_times, xs, left, right, 1.0)

    assert_array_equal(result.times, expected_times)

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("dt", [0.01, 0.1, 0.3, 0.7, 1.0, 2.0])
def test_deterministic_fixed_time_step(dt):
    left, right = 0.0, np.pi
    simulator = make_simulator(left, right)

    initial_coeffs = np.array([1.0, -2.0, 0.5, 3.0, -1.0])
    xs = np.linspace(left, right, 101)

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        t_span=(0.0, 1.0),
        dt=dt,
    )

    expected = analytical_solution(initial_coeffs, result.times, xs, left, right, 1.0)

    assert result.times[0] == 0.0
    assert result.times[-1] == 1.0

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
@pytest.mark.parametrize("theta", [0.1, 1.0, 5.0])
def test_deterministic_superposition(left, right, theta):
    simulator = make_simulator(left, right, theta=theta)

    rng = np.random.default_rng(42)

    initial_1 = rng.standard_normal(5)
    initial_2 = rng.standard_normal(5)

    alpha = 2.5
    beta = -1.5

    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    result_1 = simulator.simulate(initial_1, rng, times=times)

    result_2 = simulator.simulate(initial_2, rng, times=times)

    combined = simulator.simulate(
        alpha * initial_1 + beta * initial_2,
        rng,
        times=times,
    )

    expected = alpha * result_1.reconstruct(xs) + beta * result_2.reconstruct(xs)

    assert_allclose(
        combined.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("left, right", DOMAINS)
def test_deterministic_higher_modes_decay_faster(left, right):
    num_modes = 10
    simulator = make_simulator(left, right, num_modes=num_modes)

    times = np.array([0.0, 0.01]) * (right - left) ** 2

    result = simulator.simulate(
        np.ones(num_modes),
        np.random.default_rng(42),
        times=times,
    )

    final_coeffs = result.coeffs[-1]

    assert np.all(final_coeffs > 0)
    assert np.all(final_coeffs < 1)
    assert np.all(np.diff(final_coeffs) < 0)


@pytest.mark.parametrize("left, right", DOMAINS)
def test_deterministic_long_time_decay(left, right):
    simulator = make_simulator(left, right)

    initial_coeffs = np.array([1.0, -2.0, 3.0, -1.0, 0.5])

    times = np.array([0.0, 10.0]) * (right - left) ** 2
    xs = np.linspace(left, right, 101)

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    assert_allclose(
        result.coeffs[-1],
        np.zeros(5),
        rtol=0,
        atol=ATOL,
    )

    assert_allclose(
        result.snapshot(-1, xs),
        np.zeros(xs.size),
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize("seed", [0, 1, 42, 100, 12345])
def test_deterministic_independence_from_seed(seed):
    simulator = make_simulator()

    initial_coeffs = np.array([1.0, -2.0, 3.0, -1.0, 0.5])
    times = np.linspace(0, 1, 21)

    reference = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    actual = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(seed),
        times=times,
    )

    assert_array_equal(actual.coeffs, reference.coeffs)


@pytest.mark.parametrize("left, right", DOMAINS)
def test_deterministic_result_interfaces(left, right):
    simulator = make_simulator(left, right)

    initial_coeffs = np.array([1.0, -2.0, 3.0, -1.0, 0.5])
    times = np.linspace(0, 1, 21) * (right - left) ** 2
    xs = np.linspace(left, right, 31)

    result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    expected = analytical_solution(initial_coeffs, times, xs, left, right, 1.0)

    assert_allclose(
        result.reconstruct(xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )

    for i in range(times.size):
        assert_allclose(
            result.snapshot(i, xs),
            expected[i, :],
            rtol=RTOL,
            atol=ATOL,
        )

    for j, x in enumerate(xs):
        assert_allclose(
            result.trajectory(float(x)),
            expected[:, j],
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.parametrize("left, right", DOMAINS)
def test_deterministic_spatial_rescaling(left, right):
    reference_simulator = make_simulator(0.0, np.pi)

    physical_simulator = make_simulator(left, right)

    initial_coeffs = np.array([1.0, -2.0, 3.0, -1.0, 0.5])

    reference_times = np.linspace(0, 1, 21)
    reference_xs = np.linspace(0, np.pi, 101)

    length = right - left

    physical_times = reference_times * (length / np.pi) ** 2
    physical_xs = left + length * reference_xs / np.pi
    physical_xs[0] = left
    physical_xs[-1] = right

    reference = reference_simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=reference_times,
    )

    physical = physical_simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=physical_times,
    )

    assert_allclose(
        physical.coeffs,
        reference.coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    expected = np.sqrt(np.pi / length) * reference.reconstruct(reference_xs)

    assert_allclose(
        physical.reconstruct(physical_xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


def analytical_modal_moments(initial_coeffs, times, left, right, theta, sigma, eigenvalues):
    initial_coeffs = np.asarray(initial_coeffs, dtype=float)
    times = np.asarray(times, dtype=float)

    elapsed = times - times[0]
    ks = np.arange(1, initial_coeffs.size + 1)

    rates = theta * (ks * np.pi / (right - left)) ** 2

    q = np.array(
        [eigenvalues(int(k)) for k in ks],
        dtype=float,
    )

    means = initial_coeffs[None, :] * np.exp(-elapsed[:, None] * rates[None, :])

    stationary_variances = sigma**2 * q / (2 * rates)

    variances = stationary_variances[None, :] * (-np.expm1(-2 * elapsed[:, None] * rates[None, :]))

    return means, variances


def analytical_basis_matrix(xs, left, right, num_modes):
    return np.column_stack([analytical_eigenfunction(k, xs, left, right) for k in range(1, num_modes + 1)])


def sample_paths(
    simulator,
    initial_coeffs,
    times,
    num_paths=NUM_PATHS,
    seed=42,
    xs=None,
):
    rng = np.random.default_rng(seed)

    modal_paths = np.empty(
        (
            num_paths,
            len(times),
            simulator.num_modes,
        )
    )

    spatial_paths = None if xs is None else np.empty((num_paths, len(times), len(xs)))

    for i in range(num_paths):
        result = simulator.simulate(
            initial_coeffs,
            rng,
            times=times,
        )

        modal_paths[i] = result.coeffs

        if spatial_paths is not None:
            spatial_paths[i] = result.reconstruct(xs)

    return modal_paths, spatial_paths


def assert_statistical_agreement(actual, expected, standard_error):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    standard_error = np.asarray(standard_error)

    assert np.all(np.isfinite(actual))
    assert np.all(np.isfinite(expected))
    assert np.all(np.isfinite(standard_error))
    assert np.all(standard_error >= 0)

    difference = np.abs(actual - expected)

    threshold = NUM_STANDARD_ERRORS * standard_error + ATOL + RTOL * np.abs(expected)

    assert np.all(difference <= threshold), (
        f"Actual: {actual}\nExpected: {expected}\nDifference: {difference}\nThreshold: {threshold}"
    )


def assert_gaussian_means(samples, expected_means, variances):
    num_paths = samples.shape[0]

    actual_means = np.mean(samples, axis=0)

    standard_error = np.sqrt(variances / num_paths)

    assert_statistical_agreement(
        actual_means,
        expected_means,
        standard_error,
    )


def assert_gaussian_variances(samples, expected_variances):
    num_paths = samples.shape[0]

    actual_variances = np.var(
        samples,
        axis=0,
        ddof=1,
    )

    standard_error = expected_variances * np.sqrt(2 / (num_paths - 1))

    assert_statistical_agreement(
        actual_variances,
        expected_variances,
        standard_error,
    )


def assert_gaussian_covariance(samples, expected_covariance):
    num_paths = samples.shape[0]

    actual_covariance = np.atleast_2d(np.cov(samples, rowvar=False, ddof=1))

    variances = np.diag(expected_covariance)

    standard_error = np.sqrt((np.outer(variances, variances) + expected_covariance**2) / (num_paths - 1))

    assert_statistical_agreement(
        actual_covariance,
        expected_covariance,
        standard_error,
    )


def white_noise(k):
    return 1.0


def colored_noise(k):
    return 1.0 / k**2


def finite_rank_noise(k):
    return 1.0 if k <= 2 else 0.0


def nonmonotonic_noise(k):
    return float((k % 3) + 1)


NOISE_MODELS = [
    white_noise,
    colored_noise,
    finite_rank_noise,
    nonmonotonic_noise,
]


@pytest.fixture(scope="module", params=NOISE_MODELS)
def transient_ensemble(request):
    eigenvalues = request.param

    left, right = 0.0, np.pi
    theta = 0.7
    sigma = 1.3
    num_modes = 5

    initial_coeffs = np.array([1.0, -0.5, 2.0, -1.0, 0.25])

    times = np.array([0.0, 0.01, 0.1, 0.4, 1.0])

    xs = np.array([left, 0.2, 0.7, 1.3, 2.1, right])

    simulator = make_simulator(
        left,
        right,
        num_modes=num_modes,
        theta=theta,
        sigma=sigma,
        eigenvalues=eigenvalues,
    )

    modal_paths, spatial_paths = sample_paths(
        simulator,
        initial_coeffs,
        times,
        xs=xs,
    )

    means, variances = analytical_modal_moments(
        initial_coeffs,
        times,
        left,
        right,
        theta,
        sigma,
        eigenvalues,
    )

    basis = analytical_basis_matrix(xs, left, right, num_modes)

    rates = theta * (np.arange(1, num_modes + 1) * np.pi / (right - left)) ** 2

    return {
        "modal_paths": modal_paths,
        "spatial_paths": spatial_paths,
        "means": means,
        "variances": variances,
        "basis": basis,
        "times": times,
        "xs": xs,
        "rates": rates,
        "initial_coeffs": initial_coeffs,
    }


def test_stochastic_initial_condition(transient_ensemble):
    data = transient_ensemble

    paths = data["modal_paths"]
    initial_coeffs = data["initial_coeffs"]

    expected = np.broadcast_to(
        initial_coeffs,
        paths[:, 0, :].shape,
    )

    assert_array_equal(paths[:, 0, :], expected)


def test_stochastic_transient_modal_means(transient_ensemble):
    data = transient_ensemble

    assert_gaussian_means(
        data["modal_paths"],
        data["means"],
        data["variances"],
    )


def test_stochastic_transient_modal_variances(
    transient_ensemble,
):
    data = transient_ensemble

    assert_gaussian_variances(
        data["modal_paths"],
        data["variances"],
    )


@pytest.mark.parametrize("time_index", [1, 2, 3, 4])
def test_stochastic_cross_mode_covariance(transient_ensemble, time_index):
    data = transient_ensemble

    samples = data["modal_paths"][:, time_index, :]

    expected = np.diag(data["variances"][time_index])

    assert_gaussian_covariance(samples, expected)


@pytest.mark.parametrize("mode_index", [0, 1, 2, 3, 4])
def test_stochastic_temporal_covariance(transient_ensemble, mode_index):
    data = transient_ensemble

    times = data["times"]
    rate = data["rates"][mode_index]
    variances = data["variances"][:, mode_index]

    expected = np.empty((times.size, times.size))

    for i in range(times.size):
        for j in range(times.size):
            earlier = min(i, j)

            expected[i, j] = variances[earlier] * np.exp(-rate * abs(times[i] - times[j]))

    samples = data["modal_paths"][:, :, mode_index]

    assert_gaussian_covariance(samples, expected)


@pytest.mark.parametrize("time_index", [1, 2, 3, 4])
def test_stochastic_gaussian_third_moment(transient_ensemble, time_index):
    data = transient_ensemble

    samples = data["modal_paths"][:, time_index, :]
    means = data["means"][time_index]
    variances = data["variances"][time_index]

    active = variances > 0

    standardized = (samples[:, active] - means[active]) / np.sqrt(variances[active])

    actual = np.mean(standardized**3, axis=0)

    expected = np.zeros(np.count_nonzero(active))

    standard_error = np.sqrt(15 / samples.shape[0])

    assert_statistical_agreement(
        actual,
        expected,
        standard_error,
    )


@pytest.mark.parametrize("time_index", [1, 2, 3, 4])
def test_stochastic_gaussian_fourth_moment(transient_ensemble, time_index):
    data = transient_ensemble

    samples = data["modal_paths"][:, time_index, :]
    means = data["means"][time_index]
    variances = data["variances"][time_index]

    active = variances > 0

    standardized = (samples[:, active] - means[active]) / np.sqrt(variances[active])

    actual = np.mean(standardized**4, axis=0)

    expected = np.full(
        np.count_nonzero(active),
        3.0,
    )

    standard_error = np.sqrt(96 / samples.shape[0])

    assert_statistical_agreement(
        actual,
        expected,
        standard_error,
    )


def test_stochastic_spatial_means(transient_ensemble):
    data = transient_ensemble

    basis = data["basis"]

    expected_means = data["means"] @ basis.T

    expected_variances = data["variances"] @ (basis**2).T

    assert_gaussian_means(
        data["spatial_paths"],
        expected_means,
        expected_variances,
    )


def test_stochastic_spatial_variances(transient_ensemble):
    data = transient_ensemble

    expected_variances = data["variances"] @ (data["basis"] ** 2).T

    assert_gaussian_variances(
        data["spatial_paths"],
        expected_variances,
    )


@pytest.mark.parametrize("time_index", [1, 2, 3, 4])
def test_stochastic_spatial_covariance(transient_ensemble, time_index):
    data = transient_ensemble

    basis = data["basis"]

    expected_covariance = basis @ np.diag(data["variances"][time_index]) @ basis.T

    samples = data["spatial_paths"][:, time_index, :]

    assert_gaussian_covariance(
        samples,
        expected_covariance,
    )


@pytest.mark.parametrize(
    "earlier_index, later_index",
    [(1, 2), (1, 4), (2, 3), (3, 4)],
)
def test_stochastic_spatiotemporal_covariance(
    transient_ensemble,
    earlier_index,
    later_index,
):
    data = transient_ensemble

    basis = data["basis"]
    times = data["times"]
    rates = data["rates"]

    elapsed = times[later_index] - times[earlier_index]

    earlier_variances = data["variances"][earlier_index]
    later_variances = data["variances"][later_index]

    modal_cross_covariance = earlier_variances * np.exp(-rates * elapsed)

    earlier_covariance = basis @ np.diag(earlier_variances) @ basis.T

    later_covariance = basis @ np.diag(later_variances) @ basis.T

    cross_covariance = basis @ np.diag(modal_cross_covariance) @ basis.T

    expected = np.block(
        [
            [earlier_covariance, cross_covariance],
            [cross_covariance.T, later_covariance],
        ]
    )

    samples = np.concatenate(
        [
            data["spatial_paths"][:, earlier_index, :],
            data["spatial_paths"][:, later_index, :],
        ],
        axis=1,
    )

    assert_gaussian_covariance(samples, expected)


def test_stochastic_boundary_conditions(transient_ensemble):
    paths = transient_ensemble["spatial_paths"]

    assert_allclose(
        paths[:, :, 0],
        0.0,
        rtol=0,
        atol=ATOL,
    )

    assert_allclose(
        paths[:, :, -1],
        0.0,
        rtol=0,
        atol=ATOL,
    )


def test_stochastic_expected_energy(transient_ensemble):
    data = transient_ensemble

    paths = data["modal_paths"]
    means = data["means"]
    variances = data["variances"]

    actual = np.mean(
        np.sum(paths**2, axis=2),
        axis=0,
    )

    expected = np.sum(
        means**2 + variances,
        axis=1,
    )

    energy_variance = np.sum(
        2 * variances**2 + 4 * means**2 * variances,
        axis=1,
    )

    standard_error = np.sqrt(energy_variance / paths.shape[0])

    assert_statistical_agreement(
        actual,
        expected,
        standard_error,
    )


def test_stochastic_unforced_modes(transient_ensemble):
    data = transient_ensemble

    inactive = data["variances"][-1] == 0

    if not np.any(inactive):
        return

    actual = data["modal_paths"][:, :, inactive]

    expected = np.broadcast_to(
        data["means"][:, inactive],
        actual.shape,
    )

    assert_allclose(
        actual,
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, np.pi),
        (0.0, 1.0),
        (-2.0, 3.0),
        (0.0, 0.001),
    ],
)
@pytest.mark.parametrize(
    "theta, sigma",
    [
        (0.2, 0.5),
        (1.0, 1.0),
        (3.0, 2.0),
    ],
)
def test_stochastic_domain_and_parameter_scaling(left, right, theta, sigma):
    num_modes = 3

    simulator = make_simulator(
        left,
        right,
        num_modes=num_modes,
        theta=theta,
        sigma=sigma,
        eigenvalues=colored_noise,
    )

    initial_coeffs = np.array([1.0, -2.0, 0.5])

    times = np.array([0.0, 0.01, 0.1, 0.5]) * (right - left) ** 2

    xs = np.linspace(left, right, 5)

    modal_paths, spatial_paths = sample_paths(
        simulator,
        initial_coeffs,
        times,
        xs=xs,
    )

    means, variances = analytical_modal_moments(
        initial_coeffs,
        times,
        left,
        right,
        theta,
        sigma,
        colored_noise,
    )

    basis = analytical_basis_matrix(xs, left, right, num_modes)

    assert_gaussian_means(
        modal_paths,
        means,
        variances,
    )

    assert_gaussian_variances(
        modal_paths,
        variances,
    )

    assert_gaussian_means(
        spatial_paths,
        means @ basis.T,
        variances @ (basis**2).T,
    )

    assert_gaussian_variances(
        spatial_paths,
        variances @ (basis**2).T,
    )


@pytest.mark.parametrize("eigenvalues", NOISE_MODELS)
@pytest.mark.parametrize("theta", [0.5, 2.0])
def test_stochastic_long_time_stationary_limit(eigenvalues, theta):
    left, right = 0.0, np.pi
    sigma = 1.5
    num_modes = 5

    simulator = make_simulator(
        left,
        right,
        num_modes=num_modes,
        theta=theta,
        sigma=sigma,
        eigenvalues=eigenvalues,
    )

    rates = theta * (np.arange(1, num_modes + 1) * np.pi / (right - left)) ** 2

    q = np.array([eigenvalues(k) for k in range(1, num_modes + 1)])

    stationary_variances = sigma**2 * q / (2 * rates)

    final_time = 30 / rates[0]

    times = np.array([0.0, final_time])

    initial_coeffs = np.array([2.0, -1.0, 0.5, 3.0, -2.0])

    xs = np.linspace(left, right, 7)

    modal_paths, spatial_paths = sample_paths(
        simulator,
        initial_coeffs,
        times,
        xs=xs,
    )

    assert spatial_paths is not None

    final_modal_samples = modal_paths[:, -1, :]
    final_spatial_samples = spatial_paths[:, -1, :]

    basis = analytical_basis_matrix(xs, left, right, num_modes)

    spatial_covariance = basis @ np.diag(stationary_variances) @ basis.T

    assert_gaussian_means(
        final_modal_samples,
        np.zeros(num_modes),
        stationary_variances,
    )

    assert_gaussian_covariance(
        final_modal_samples,
        np.diag(stationary_variances),
    )

    assert_gaussian_means(
        final_spatial_samples,
        np.zeros(xs.size),
        np.diag(spatial_covariance),
    )

    assert_gaussian_covariance(
        final_spatial_samples,
        spatial_covariance,
    )


@pytest.fixture(scope="module", params=NOISE_MODELS)
def stationary_ensemble(request):
    eigenvalues = request.param

    left, right = 0.0, np.pi
    theta = 0.8
    sigma = 1.2
    num_modes = 4

    simulator = make_simulator(
        left,
        right,
        num_modes=num_modes,
        theta=theta,
        sigma=sigma,
        eigenvalues=eigenvalues,
    )

    rates = theta * (np.arange(1, num_modes + 1) * np.pi / (right - left)) ** 2

    q = np.array([eigenvalues(k) for k in range(1, num_modes + 1)])

    variances = sigma**2 * q / (2 * rates)

    times = np.array([0.0, 0.05, 0.2, 0.5, 1.0])

    rng = np.random.default_rng(12345)

    paths = np.empty((NUM_PATHS, times.size, num_modes))

    for i in range(NUM_PATHS):
        initial_coeffs = np.sqrt(variances) * rng.standard_normal(num_modes)

        result = simulator.simulate(
            initial_coeffs,
            rng,
            times=times,
        )

        paths[i] = result.coeffs

    return {
        "paths": paths,
        "times": times,
        "rates": rates,
        "variances": variances,
    }


def test_stochastic_stationary_means(stationary_ensemble):
    data = stationary_ensemble

    expected_variances = np.broadcast_to(
        data["variances"],
        data["paths"].shape[1:],
    )

    assert_gaussian_means(
        data["paths"],
        np.zeros(data["paths"].shape[1:]),
        expected_variances,
    )


def test_stochastic_stationary_variances(
    stationary_ensemble,
):
    data = stationary_ensemble

    expected_variances = np.broadcast_to(
        data["variances"],
        data["paths"].shape[1:],
    )

    assert_gaussian_variances(
        data["paths"],
        expected_variances,
    )


@pytest.mark.parametrize("time_index", [0, 1, 2, 3, 4])
def test_stochastic_stationary_cross_mode_covariance(stationary_ensemble, time_index):
    data = stationary_ensemble

    assert_gaussian_covariance(
        data["paths"][:, time_index, :],
        np.diag(data["variances"]),
    )


@pytest.mark.parametrize("mode_index", [0, 1, 2, 3])
def test_stochastic_stationary_autocovariance(stationary_ensemble, mode_index):
    data = stationary_ensemble

    times = data["times"]
    rate = data["rates"][mode_index]
    variance = data["variances"][mode_index]

    time_differences = np.abs(times[:, None] - times[None, :])

    expected = variance * np.exp(-rate * time_differences)

    assert_gaussian_covariance(
        data["paths"][:, :, mode_index],
        expected,
    )


def test_stochastic_stationary_expected_energy(
    stationary_ensemble,
):
    data = stationary_ensemble

    paths = data["paths"]
    variances = data["variances"]

    actual = np.mean(
        np.sum(paths**2, axis=2),
        axis=0,
    )

    expected = np.sum(variances)

    standard_error = np.sqrt(2 * np.sum(variances**2) / paths.shape[0])

    assert_statistical_agreement(
        actual,
        expected,
        standard_error,
    )


@pytest.mark.parametrize("refinement", [2, 5])
@pytest.mark.parametrize(
    "eigenvalues",
    [white_noise, colored_noise],
)
def test_stochastic_temporal_refinement(refinement, eigenvalues):
    left, right = 0.0, np.pi
    theta = 0.7
    sigma = 1.2
    num_modes = 3

    simulator = make_simulator(
        left,
        right,
        num_modes=num_modes,
        theta=theta,
        sigma=sigma,
        eigenvalues=eigenvalues,
    )

    initial_coeffs = np.array([1.0, -0.5, 2.0])

    coarse_times = np.linspace(0, 1, 5)

    fine_times = np.linspace(0, 1, 4 * refinement + 1)

    coarse_paths, _ = sample_paths(
        simulator,
        initial_coeffs,
        coarse_times,
        seed=42,
    )

    fine_paths, _ = sample_paths(
        simulator,
        initial_coeffs,
        fine_times,
        seed=12345,
    )

    fine_paths = fine_paths[:, ::refinement, :]

    means, variances = analytical_modal_moments(
        initial_coeffs,
        coarse_times,
        left,
        right,
        theta,
        sigma,
        eigenvalues,
    )

    assert_gaussian_means(
        coarse_paths,
        means,
        variances,
    )

    assert_gaussian_means(
        fine_paths,
        means,
        variances,
    )

    assert_gaussian_variances(
        coarse_paths,
        variances,
    )

    assert_gaussian_variances(
        fine_paths,
        variances,
    )

    mean_difference = np.mean(coarse_paths, axis=0) - np.mean(fine_paths, axis=0)

    mean_standard_error = np.sqrt(2 * variances / NUM_PATHS)

    assert_statistical_agreement(
        mean_difference,
        np.zeros_like(means),
        mean_standard_error,
    )

    variance_difference = np.var(coarse_paths, axis=0, ddof=1) - np.var(fine_paths, axis=0, ddof=1)

    variance_standard_error = 2 * variances / np.sqrt(NUM_PATHS - 1)

    assert_statistical_agreement(
        variance_difference,
        np.zeros_like(variances),
        variance_standard_error,
    )

    rates = theta * (np.arange(1, num_modes + 1) * np.pi / (right - left)) ** 2

    for k in range(num_modes):
        expected_covariance = np.empty((coarse_times.size, coarse_times.size))

        for i in range(coarse_times.size):
            for j in range(coarse_times.size):
                expected_covariance[i, j] = variances[min(i, j), k] * np.exp(
                    -rates[k] * abs(coarse_times[i] - coarse_times[j])
                )

        assert_gaussian_covariance(
            coarse_paths[:, :, k],
            expected_covariance,
        )

        assert_gaussian_covariance(
            fine_paths[:, :, k],
            expected_covariance,
        )


@pytest.mark.parametrize("eigenvalues", NOISE_MODELS)
def test_stochastic_callable_initial_condition(eigenvalues):
    left, right = -1.0, 2.0
    theta = 0.9
    sigma = 1.1
    num_modes = 3

    simulator = make_simulator(
        left,
        right,
        num_modes=num_modes,
        theta=theta,
        sigma=sigma,
        eigenvalues=eigenvalues,
    )

    initial_coeffs = np.array([1.0, -0.5, 2.0])

    def initial_condition(x):
        return float(
            sum(
                coefficient * analytical_eigenfunction(k, x, left, right)
                for k, coefficient in enumerate(initial_coeffs, start=1)
            )
        )

    times = np.array([0.0, 0.1, 0.5])
    rng = np.random.default_rng(42)

    callable_result = simulator.simulate(
        initial_condition,
        rng,
        times=times,
    )

    spectral_result = simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    assert_allclose(
        callable_result.coeffs,
        spectral_result.coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    xs = np.linspace(left, right, 101)

    assert_allclose(
        callable_result.reconstruct(xs),
        spectral_result.reconstruct(xs),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("sigma", [0.5, 2.0, 5.0])
def test_stochastic_noise_amplitude_scaling(sigma):
    reference_simulator = make_simulator(sigma=1.0)
    scaled_simulator = make_simulator(sigma=sigma)

    initial_coeffs = np.zeros(5)

    times = np.array([0.0, 0.01, 0.1, 0.4, 1.0])

    reference = reference_simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    scaled = scaled_simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=times,
    )

    assert_allclose(
        scaled.coeffs,
        sigma * reference.coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    xs = np.linspace(0, np.pi, 101)

    assert_allclose(
        scaled.reconstruct(xs),
        sigma * reference.reconstruct(xs),
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize("eigenvalues", NOISE_MODELS)
def test_stochastic_initial_condition_superposition(
    eigenvalues,
):
    simulator = make_simulator(
        sigma=1.0,
        eigenvalues=eigenvalues,
    )

    initial_1 = np.array([1.0, -2.0, 0.5, 3.0, -1.0])

    initial_2 = np.array([-0.5, 1.0, 2.0, -1.0, 0.25])

    times = np.array([0.0, 0.01, 0.1, 0.4, 1.0])

    result_1 = simulator.simulate(
        initial_1,
        np.random.default_rng(42),
        times=times,
    )

    result_2 = simulator.simulate(
        initial_2,
        np.random.default_rng(42),
        times=times,
    )

    expected_difference = analytical_coefficients(
        initial_1 - initial_2,
        times,
        0.0,
        np.pi,
        1.0,
    )

    assert_allclose(
        result_1.coeffs - result_2.coeffs,
        expected_difference,
        rtol=RTOL,
        atol=ATOL,
    )


@pytest.mark.parametrize(
    "left, right",
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 5.0),
        (0.0, 0.001),
    ],
)
def test_stochastic_spatial_rescaling(left, right):
    length = right - left

    reference_simulator = make_simulator(
        0.0,
        np.pi,
        sigma=1.0,
        eigenvalues=colored_noise,
    )

    physical_simulator = make_simulator(
        left,
        right,
        sigma=np.pi / length,
        eigenvalues=colored_noise,
    )

    initial_coeffs = np.array([1.0, -2.0, 3.0, -1.0, 0.5])

    reference_times = np.linspace(0, 1, 21)

    physical_times = reference_times * (length / np.pi) ** 2

    reference_xs = np.linspace(0, np.pi, 101)

    physical_xs = left + length * reference_xs / np.pi

    physical_xs[0] = left
    physical_xs[-1] = right

    reference = reference_simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=reference_times,
    )

    physical = physical_simulator.simulate(
        initial_coeffs,
        np.random.default_rng(42),
        times=physical_times,
    )

    assert_allclose(
        physical.coeffs,
        reference.coeffs,
        rtol=RTOL,
        atol=ATOL,
    )

    expected = np.sqrt(np.pi / length) * reference.reconstruct(reference_xs)

    assert_allclose(
        physical.reconstruct(physical_xs),
        expected,
        rtol=RTOL,
        atol=ATOL,
    )
