from importlib import import_module
from importlib.metadata import version

import pytest

import spdepy

PUBLIC_API = {
    "basis": ["SineBasis"],
    "boundaries": ["Dirichlet"],
    "covariance": ["SpectralCovariance"],
    "domains": ["Interval"],
    "models": ["LinearSpectralModel"],
    "noise": ["SpectralWienerNoise"],
    "operators": ["Laplacian"],
    "results": ["SimulationResult"],
    "simulation": ["Simulator"],
    "temporal": ["ExactLinear"],
    "visualization": [
        "plot_heatmap",
        "plot_snapshot",
        "plot_surface",
        "plot_trajectory",
    ],
}

PUBLIC_NAMES = [name for names in PUBLIC_API.values() for name in names]

PUBLIC_IMPORTS = [
    (module, name) for module, names in PUBLIC_API.items() for name in names
]


def test_all_exports():
    assert set(spdepy.__all__) == set(PUBLIC_NAMES)


def test_all_has_no_duplicates():
    assert len(spdepy.__all__) == len(set(spdepy.__all__))


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_public_attribute_exists(name):
    assert hasattr(spdepy, name)


@pytest.mark.parametrize("module, name", PUBLIC_IMPORTS)
def test_public_import_identity(module, name):
    submodule = import_module(f"spdepy.{module}")

    assert getattr(spdepy, name) is getattr(submodule, name)


@pytest.mark.parametrize("name", PUBLIC_NAMES)
def test_public_attribute_callable(name):
    assert callable(getattr(spdepy, name))


def test_version_type():
    assert isinstance(spdepy.__version__, str)


def test_version_not_empty():
    assert spdepy.__version__


def test_version_matches_metadata():
    assert spdepy.__version__ == version("spdepy")
