"""Shared fixtures for the MINT tests.

The tests are organized as one file per source module. What they share lives
here: a fixed random seed, the lattices (loaded once per session), a small beam
sample, and a stand-in for a placed simulation made of hand-picked rays.
"""

import warnings

import matplotlib

matplotlib.use("Agg")  # mint.plot_tools imports pyplot, and no test needs a window

import gvar  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import vector  # noqa: E402

import mint  # noqa: E402

SEED = 12345

#: The warning MINT raises when a lattice covers only part of the machine. It
#: is expected for the default interaction-region lattice.
PARTIAL_LATTICE_WARNING = "The lattice covers only"


def seed_everything(seed=SEED):
    """Seed both random streams MINT draws from.

    Lattice placement uses the legacy global numpy stream, and vegas draws from
    gvar's generator, so both must be seeded for a reproducible sample.
    """
    np.random.seed(seed)
    gvar.ranseed(seed)


@pytest.fixture(autouse=True)
def _seeded():
    """Every test starts from the same random state, whatever ran before it."""
    seed_everything()


@pytest.fixture(scope="session")
def reseed():
    """``reseed()``: for module-scoped fixtures, which the per-test seed does not reach."""
    return seed_everything


@pytest.fixture(scope="session")
def load_lattice():
    """``load_lattice(name)``: a shipped lattice, built once per session.

    Building a lattice from its TWISS table takes of order 1 s. The lattices
    are shared, so tests must not modify them.
    """
    cache = {}

    def _load(name):
        if name not in cache:
            cache[name] = mint.lattices.load(name)
        return cache[name]

    return _load


@pytest.fixture(scope="session")
def ring(load_lattice):
    """The default lattice: the 10 TeV hybrid interaction region, v06."""
    return load_lattice(mint.beams.DEFAULT_LATTICE)


@pytest.fixture(scope="session")
def beam(ring):
    """A small mu+ beam sample on the default lattice: (ring, sim, injections_per_year)."""
    seed_everything()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=PARTIAL_LATTICE_WARNING)
        return mint.beams.standard_beam("numubar", n_evals=5e4, ring=ring)


class RaySim:
    """The attributes of a placed ``MuDecaySimulator`` that the geometry reads.

    Built from explicit rays, so that chords, columns, and rates can be
    compared with closed-form answers. ``origin`` and ``direction`` are a
    single 3-vector or a (3, N) array, and directions are normalized here.
    """

    def __init__(self, nuflavor, E, origin, direction, w=1.0, t=0.0):
        E = np.atleast_1d(np.asarray(E, float))
        origin = np.asarray(origin, float).reshape(3, -1) * np.ones((3, E.size))
        direction = np.asarray(direction, float).reshape(3, -1) * np.ones((3, E.size))
        direction = direction / np.linalg.norm(direction, axis=0)
        self.nuflavor = nuflavor
        self.sample_size = E.size
        self.pnu = vector.array({"E": E, "px": E * direction[0],
                                 "py": E * direction[1], "pz": E * direction[2]})
        self.pos = vector.array({"x": origin[0], "y": origin[1], "z": origin[2]})
        self.weights = (np.asarray(w, float) * np.ones(E.size))[:, None]
        self.mutimes_to_bunchx = np.asarray(t, float) * np.ones(E.size)


@pytest.fixture
def ray_sim():
    """``ray_sim(nuflavor, E, origin, direction, w=1, t=0)``: see :class:`RaySim`."""
    return RaySim


@pytest.fixture
def uproot():
    """uproot, or skip: reading and writing ROOT files needs the ``[genie]`` extra."""
    return pytest.importorskip("uproot")
