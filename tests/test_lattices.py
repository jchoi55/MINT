"""Lattices: the registry, the shipped rings, and the builders
(mint.lattices, mint.lattice_tools).

Lattices set every flux. The checks on the shipped rings would catch a
truncated or mislabeled TWISS file, and the checks on the builders use orbits
whose geometry is known in closed form.
"""

import gzip
import os
import shutil

import numpy as np
import pytest

import mint
from mint import const
from mint import lattice_tools as lt

SHIPPED = sorted(mint.lattices.available())


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def test_registry_points_to_packaged_files():
    assert mint.beams.DEFAULT_LATTICE in SHIPPED
    for name in SHIPPED:
        assert os.path.exists(mint.lattices.path(name)), name
        assert mint.lattices.available()[name], f"{name} has no description"


def test_unknown_lattice_is_rejected():
    with pytest.raises(KeyError, match="Unknown lattice"):
        mint.lattices.load("not-a-lattice")


def test_overrides_reach_the_lattice():
    r = mint.lattices.load("mc_10tev_hybrid_v06", Nmu_per_bunch=1.5e12, n_elements=20_000)
    assert r.Nmu_per_bunch == pytest.approx(1.5e12)
    assert r.finj == mint.lattices.REGISTRY["mc_10tev_hybrid_v06"]["finj"]


def test_from_tfs_defaults_to_one_muon_per_bunch():
    """A user lattice with no beam parameters is normalized per muon."""
    path = mint.lattices.path("mc_10tev_IR_v09")
    r = mint.lattices.from_tfs(path, emittance_RMS=1e-9, n_elements=20_000)
    assert (r.Nmu_per_bunch, r.finj, r.bunch_multiplicity, r.duty_factor) == (1, 1, 1, 1)
    assert r.name == "twiss_IR_v09"
    assert not hasattr(r, "total_circumference")


# ---------------------------------------------------------------------------
# Reading TWISS tables
# ---------------------------------------------------------------------------

def test_read_tfs_matches_the_loaded_lattice(ring):
    df = mint.lattices.read_tfs("mc_10tev_hybrid_v06")
    assert len(df) > 100
    assert {"S", "BETX", "BETY", "ALFX", "ALFY"} <= set(df.columns)
    assert df["S"].max() == pytest.approx(float(ring.s(1)) / const.m_to_cm, rel=1e-3)


def test_compressed_and_plain_tfs_read_identically(tmp_path):
    src = mint.lattices.path("mc_3tev_v1.2")
    assert src.endswith(".gz"), "the full rings are stored compressed"
    plain = tmp_path / "ring.tfs"
    with gzip.open(src, "rb") as fi, open(plain, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    a = mint.lattices.read_tfs(src)
    b = mint.lattices.read_tfs(str(plain))
    assert list(a.columns) == list(b.columns)
    assert np.array_equal(a["S"].to_numpy(), b["S"].to_numpy())
    assert np.array_equal(a["BETX"].to_numpy(), b["BETX"].to_numpy())


# ---------------------------------------------------------------------------
# The shipped lattices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_lattice_gives_a_physical_beam(load_lattice, name):
    r = load_lattice(name)
    u = np.linspace(0, 1, 500, endpoint=False)
    assert float(r.s(1)) > 0
    assert np.all(r.betx(u) > 0) and np.all(r.bety(u) > 0)
    for envelope in (r.beamsize_x, r.beamsize_y, r.beamdiv_x, r.beamdiv_y):
        assert np.all(np.isfinite(envelope(u))) and np.all(envelope(u) > 0)
    p0 = float(r.beam_p0(0.0))
    assert 1.0 < p0 < 1e5, f"{name}: implausible beam momentum {p0} GeV"


def test_the_two_collider_energies_are_distinct(load_lattice):
    """The 3 TeV and 10 TeV rings must not be the same machine under two names."""
    three = load_lattice("mc_3tev_v1.2")
    ten = load_lattice("mc_10tev_ring_v06")
    assert float(three.beam_p0(0.0)) == pytest.approx(1500.0, rel=0.02)
    assert float(ten.beam_p0(0.0)) == pytest.approx(5000.0, rel=0.02)
    assert float(three.s(1)) < float(ten.s(1))


def test_full_rings_close_and_ir_lattices_declare_the_machine(load_lattice):
    """A full ring returns to its starting point. A lattice of the interaction
    region alone does not, and must carry the circumference of the machine."""
    for name in ("mc_3tev_v1.2", "mc_10tev_ring_v06"):
        r = load_lattice(name)
        gap = np.hypot(r.x(1.0) - r.x(0.0), r.z(1.0) - r.z(0.0))
        assert gap < 1e-3 * float(r.s(1)), name
        assert getattr(r, "total_circumference", None) is None
    for name in ("mc_10tev_hybrid_v06", "mc_10tev_IR_v09"):
        r = load_lattice(name)
        assert r.total_circumference > float(r.s(1)), name


# ---------------------------------------------------------------------------
# Orbit of the default lattice
# ---------------------------------------------------------------------------

def test_arclength_starts_at_zero_and_increases(ring):
    s = ring.s(np.linspace(0, 1, 2000))
    assert s[0] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(s) > 0)


def test_inv_s_inverts_s(ring):
    u = np.linspace(0.01, 0.99, 200)
    assert np.allclose(ring.inv_s(ring.s(u)), u, atol=1e-4)


def test_orbit_is_continuous(ring):
    """Consecutive orbit points are never further apart than the arc between them."""
    u = np.linspace(0, 1, 4000)
    p = np.array([ring.x(u), ring.y(u), ring.z(u)])
    step = np.linalg.norm(np.diff(p, axis=1), axis=0)
    ds = np.diff(ring.s(u))
    assert np.all(step <= ds * (1 + 1e-6) + 1e-6)


def test_orbit_passes_through_the_ip_at_the_origin(ring):
    u = np.linspace(0, 1, 20001)
    r = np.sqrt(ring.x(u) ** 2 + ring.y(u) ** 2 + ring.z(u) ** 2)
    assert r.min() < 10.0, "the detectors are placed relative to the origin [cm]"


def test_tangent_is_a_unit_vector(ring):
    u = np.linspace(0, 1, 500, endpoint=False)
    t = np.asarray(ring.tangent(u))
    assert np.allclose(np.linalg.norm(t, axis=0), 1.0, atol=1e-6)


def test_beam_momentum_is_the_design_energy(ring):
    p = ring.beam_p0(np.linspace(0, 1, 100))
    assert np.allclose(p, 5000.0, rtol=0.02)
    assert np.ptp(p) / np.mean(p) < 1e-6, "a storage ring does not accelerate"


# ---------------------------------------------------------------------------
# Optics of the default lattice
# ---------------------------------------------------------------------------

def test_courant_snyder_envelopes(ring):
    """sigma^2 = eps beta, plus the dispersive term in the horizontal plane.

    The vertical plane of a flat ring is pure betatron, so it must hold to
    interpolation accuracy. The horizontal plane also carries
    (D sigma_delta)^2, which makes eps beta a lower bound.

    Both are checked away from the low-beta IP. There beta swings by orders of
    magnitude between adjacent TWISS rows, and sigma and beta (separate
    interpolants built from the same grid) stop agreeing pointwise.
    """
    u = np.linspace(0, 1, 5000, endpoint=False)
    eps = ring.emittance_RMS
    betx, bety = ring.betx(u), ring.bety(u)
    away_from_ip = (betx > 1.0) & (bety > 1.0)          # beta in meters
    assert away_from_ip.mean() > 0.95, "the IP mask should exclude only a sliver"

    sig_x = ring.beamsize_x(u) / const.m_to_cm
    assert np.all(sig_x[away_from_ip] ** 2 >= eps * betx[away_from_ip] * (1 - 2e-3))

    sig_y = ring.beamsize_y(u) / const.m_to_cm
    assert np.allclose(sig_y[away_from_ip] ** 2, eps * bety[away_from_ip], rtol=2e-3)


def test_correlation_matches_alpha(ring):
    """<u u'> = -eps alpha."""
    u = np.linspace(0, 1, 500, endpoint=False)
    assert np.allclose(ring.cov_x_xp(u), -ring.emittance_RMS * ring.alfx(u), rtol=1e-6)


def test_divergence_is_small_everywhere(ring):
    """A TeV beam is collimated to milliradians or better."""
    u = np.linspace(0, 1, 2000, endpoint=False)
    for divergence in (ring.beamdiv_x, ring.beamdiv_y):
        d = np.abs(divergence(u))
        assert np.all(np.isfinite(d)) and np.all(d < 1e-2)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def test_straight_lattice_runs_along_z_and_ramps_the_momentum():
    lat = lt.create_straight_lattice(total_length=200e2, p0_injected=1.0, p0_ejected=5.0)
    u = np.linspace(0, 1, 11)
    assert float(lat.s(1)) == pytest.approx(200e2)
    assert np.allclose(lat.z(u), (u - 0.5) * 200e2)
    assert np.allclose(lat.x(u), 0) and np.allclose(lat.y(u), 0)
    assert np.allclose(lat.tangent(u), np.array([[0.0], [0.0], [1.0]]))
    assert np.allclose(lat.beam_p0(u), 1.0 + 4.0 * u)
    assert np.allclose(lat.dpdx(u), 4.0 / 200e2)


def test_lattice_from_vertices_of_a_circle():
    """A circle of radius R: length 2 pi R, and a tangent normal to the radius."""
    R = 500.0
    phi = np.linspace(0, 2 * np.pi, 2001)
    x, z = R * (1 - np.cos(phi)), R * np.sin(phi)      # starts at the origin along +z
    lat = lt.Lattice(beam_p0=1.0, **lt.create_lattice_dict_from_vertices((x, 0 * x, z)))
    assert float(lat.s(1)) == pytest.approx(2 * np.pi * R, rel=1e-5)

    u = np.linspace(0.01, 0.99, 300)
    t = np.asarray(lat.tangent(u))
    assert np.allclose(np.linalg.norm(t, axis=0), 1.0, atol=1e-6)
    radial = np.array([lat.x(u) - R, lat.y(u), lat.z(u)]) / R
    assert np.allclose(np.sum(t * radial, axis=0), 0.0, atol=1e-2)
    assert np.allclose(lat.inv_s(lat.s(u)), u, atol=1e-9)
    # planar (x, y) vertices are accepted too, and wrong shapes are not
    assert "z" in lt.create_lattice_dict_from_vertices((x, 0 * x))
    with pytest.raises(ValueError, match="length 2 or 3"):
        lt.create_lattice_dict_from_vertices((x,))


def _orbit():
    return lt.create_lattice_dict_from_vertices((np.zeros(3), np.zeros(3), np.arange(3.0)))


def test_lattice_needs_its_orbit_functions():
    orbit = _orbit()
    del orbit["inv_s"]
    with pytest.raises(ValueError, match="inv_s"):
        lt.Lattice(beam_p0=1.0, **orbit)


def test_scalar_beam_parameters_become_functions_of_position():
    lat = lt.Lattice(beam_p0=3.0, beamsize=0.5, beamdiv=1e-4, beamsize_z=0.2, **_orbit())
    assert lat.beam_p0(0.3) == 3.0
    assert lat.beamsize_x(0.3) == lat.beamsize_y(0.3) == 0.5
    assert lat.beamdiv_x(0.3) == lat.beamdiv_y(0.3) == 1e-4
    assert lat.beamsize_z(0.3) == 0.2
    assert lat.beamdiv_z(0.3) == 0, "unspecified parameters default to an ideal beam"
    assert (lat.Nmu_per_bunch, lat.finj, lat.name) == (1, 1, "unnamed")


@pytest.mark.parametrize("partial", [{"beamsize_x": 0.5}, {"beamdiv_y": 1e-4}])
def test_half_specified_beam_envelope_is_rejected(partial):
    with pytest.raises(ValueError, match="Inconsistent"):
        lt.Lattice(beam_p0=1.0, **partial, **_orbit())
