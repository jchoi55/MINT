"""The benchmark forward detector (mint.detectors).

The detector turns a flux into a rate through its aperture and its column
densities. Both are checked against the numbers quoted for the benchmark and
against single rays whose path through the module stack is known.
"""

import numpy as np
import pytest

import mint
from mint import const
from mint import detector_tools as dt
from mint.detectors import DECAY_KINDS, SIGNAL_KINDS

SIGMA = 1e-36       # a flat test cross section [cm^2]: thin-target limit everywhere


def _flat(E):
    return SIGMA * np.ones_like(E)


@pytest.fixture(scope="module")
def det():
    return mint.detectors.benchmark


@pytest.fixture
def axial(ray_sim):
    """One neutrino of weight 5 on the axis, from the IP toward the +z detector."""
    return ray_sim("numu", 100.0, (0, 0, 0), (0, 0, 1), w=5.0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def test_default_detector_is_the_benchmark_at_5_km(det):
    assert det.name == mint.detectors.DEFAULT == "benchmark_5km"
    assert det.dist == 5e5


@pytest.mark.parametrize("name", mint.detectors.available())
def test_every_registered_detector_builds(name):
    built = mint.detectors.load(name)
    assert built.nucleon_column() > 0
    assert name in repr(built)


def test_overrides_and_unknown_names():
    wide = mint.detectors.load("benchmark_5km", n_sigma=3.0)
    assert wide.radius == pytest.approx(mint.detectors.benchmark.radius * 3.0 / 2.5)
    with pytest.raises(KeyError, match="unknown detector"):
        mint.detectors.load("not-a-detector")


# ---------------------------------------------------------------------------
# Aperture
# ---------------------------------------------------------------------------

def test_aperture_is_the_spot_size_plus_the_acceptance_cone(det):
    """R(z) = n_sigma L sqrt(sigma_div^2 + 1/gamma^2) + z tan(theta_acc)."""
    spot = det.dist * np.hypot(det.sigma_div, const.m_mu / det.E_beam)
    assert det.sigma_spot == pytest.approx(spot, rel=1e-6)
    assert det.radius == pytest.approx(det.n_sigma * spot, rel=1e-6)
    z = np.linspace(0, det.length, 50)
    assert np.allclose(det.aperture(z), det.radius + z * np.tan(det.theta_acc))
    assert det.radius_back == pytest.approx(float(det.aperture(det.length)))


def test_spot_size_scales_with_distance(det):
    near = mint.detectors.load("benchmark_1km")
    assert near.radius == pytest.approx(det.radius / 5, rel=1e-9)


def test_vertex_tracker_is_capped_in_radius(det):
    """Silicon area is the cost driver: 24 planes of 50 cm radius are 18.8 m^2."""
    assert det.vertex_radius == det.r_vertex_max == 50.0
    assert det.silicon_area == pytest.approx(24 * np.pi * 0.5**2)


# ---------------------------------------------------------------------------
# Module stack and columns
# ---------------------------------------------------------------------------

def test_modules_are_ordered_and_do_not_overlap(det):
    """Overlapping volumes would double-count material."""
    mods = sorted(det.modules, key=lambda m: m.z0)
    for a, b in zip(mods, mods[1:]):
        assert a.z1 <= b.z0 + 1e-6, f"{a.name} overlaps {b.name}"
    assert all(m.thickness > 0 for m in det.modules)
    assert mods[0].z0 == 0.0 and mods[-1].z1 == det.length


def test_signal_column_is_the_quoted_value(det):
    """43 g/cm^2 in the vertex tracker and the argon: the number the rates use."""
    assert det.nucleon_column() * const.m_proton_in_g == pytest.approx(43.0, abs=1.0)
    assert det.column(kinds=SIGNAL_KINDS) == pytest.approx(43.0, abs=1.0)
    assert det.signal_column() == det.nucleon_column()


def test_signal_volume_is_a_small_part_of_the_detector(det):
    kinds = {m.kind for m in det.modules}
    assert set(SIGNAL_KINDS) < kinds and set(DECAY_KINDS) < set(SIGNAL_KINDS)
    everything = det.nucleon_column(kinds=tuple(kinds))
    assert det.nucleon_column(kinds=DECAY_KINDS) < det.nucleon_column() < 0.05 * everything
    signal = {v.name for v in det.signal_volumes()}
    assert signal and signal < {v.name for v in det.volumes(kinds=None)}
    assert {v.name for v in det.fiducial_volumes()} < signal


def test_columns_add_up_over_module_kinds(det):
    kinds = {m.kind for m in det.modules}
    assert sum(det.column(kinds=(k,)) for k in kinds) == pytest.approx(det.column(), rel=1e-12)


def test_column_table_accounts_for_the_whole_detector(det):
    """The printed material budget must sum to the computed totals."""
    rows = det.column_table()
    assert sum(r["column [g/cm2]"] for r in rows) == pytest.approx(det.column(), rel=1e-12)
    assert sum(r["X0"] for r in rows) == pytest.approx(det.radiation_lengths(), rel=1e-12)
    assert sum(r["lambda_I"] for r in rows) == pytest.approx(det.interaction_lengths(), rel=1e-12)
    assert sum(r["material [cm]"] for r in rows) == pytest.approx(
        sum(m.thickness for m in det.modules))


def test_calorimeter_contains_showers_and_the_tracker_does_not(det):
    assert det.radiation_lengths(kinds=("absorber",)) > 25
    assert det.interaction_lengths(kinds=("absorber",)) > 8
    assert det.radiation_lengths(kinds=SIGNAL_KINDS) < 3
    assert det.electron_column() / det.nucleon_column() == pytest.approx(0.46, abs=0.02)


def test_gas_column_follows_the_pressure(det):
    dense = mint.detectors.load("benchmark_5km", tpc_pressure_bar=10.0)
    assert dense.nucleon_column(kinds=DECAY_KINDS) == pytest.approx(
        2 * det.nucleon_column(kinds=DECAY_KINDS))
    assert dense.fiducial_length == det.fiducial_length == 4 * 950.0


def test_volume_stack_is_built_from_the_modules(det):
    stack = det.detector()
    assert isinstance(stack, dt.VolumeStack)
    assert len(stack.volumes) == len(det.volumes(kinds=None)) >= len(det.modules)
    tpc = det.volume()
    assert (tpc.z0, tpc.z1) == (det.dist + det.Z_TPC0, det.dist + det.Z_TPC1)


def test_density_painted_on_a_grid_matches_the_modules(det):
    z = det.dist + np.array([-10.0, 250.0, 1500.0, 1500.0])
    r = np.array([0.0, 10.0, 10.0, 1e4])
    rho = det.fill_density(z, r, np.zeros(4))
    assert np.allclose(rho, [0.0, det.vertex_mat.density, det.gas.density, 0.0])


# ---------------------------------------------------------------------------
# Single rays through the detector
# ---------------------------------------------------------------------------

def test_axial_ray_crosses_every_signal_module(det, axial):
    E, w, chord = det.flux_with_chords(axial)
    assert chord[0] == pytest.approx((det.Z_VTX1 - det.Z_VTX0) + det.fiducial_length)
    assert (E[0], w[0]) == (100.0, 5.0)
    assert det.flux_with_chords(axial, kinds=DECAY_KINDS)[2][0] == pytest.approx(
        det.fiducial_length)
    assert det.flux_with_chords(axial, kinds=None)[2][0] == pytest.approx(
        sum(m.thickness for m in det.modules))


def test_axial_ray_rate_is_flux_times_signal_column_times_sigma(det, axial):
    rates = det.signal_interactions(axial, exposure=2.0, xsec=_flat)
    assert rates["total"] == pytest.approx(5.0 * 2.0 * SIGMA * det.nucleon_column(), rel=1e-9)
    assert set(rates) == {v.name for v in det.signal_volumes()} | {"total"}
    gas_only = det.signal_interactions(axial, exposure=2.0, xsec=_flat, kinds=DECAY_KINDS)
    assert gas_only["total"] == pytest.approx(
        5.0 * 2.0 * SIGMA * det.nucleon_column(kinds=DECAY_KINDS), rel=1e-9)


def test_ray_outside_the_vertex_tracker_sees_only_the_gas(det, ray_sim):
    r = 0.5 * (det.r_vertex_max + det.radius)
    sim = ray_sim("numu", 100.0, (r, 0, 0), (0, 0, 1))
    rates = det.signal_interactions(sim, xsec=_flat)
    assert rates["vertex tracker"] == 0.0
    assert rates["total"] == pytest.approx(SIGMA * det.nucleon_column(kinds=DECAY_KINDS), rel=1e-9)


def test_upstream_detector_is_the_mirror_image(det, axial, ray_sim):
    """The mu- beam points at -z. ``sign=-1`` mirrors the geometry, not the beam."""
    backward = ray_sim("numu", 100.0, (0, 0, 0), (0, 0, -1), w=5.0)
    assert det.signal_interactions(backward, sign=-1, xsec=_flat)["total"] == pytest.approx(
        det.signal_interactions(axial, sign=+1, xsec=_flat)["total"], rel=1e-12)
    assert det.signal_interactions(axial, sign=-1, xsec=_flat)["total"] == 0.0
    assert len(det.face_flux(backward, sign=-1)[0]) == 1
    assert len(det.face_flux(axial, sign=-1)[0]) == 0


def test_face_selection_cuts_on_radius_and_energy(det, ray_sim):
    x = np.array([0.0, 0.99, 1.01]) * det.radius
    sim = ray_sim("numu", [50.0, 100.0, 200.0], [x, 0 * x, 0 * x], (0, 0, 1), w=[1.0, 2.0, 4.0])
    E, w, rx, ry, tx, ty = det.face_rays(sim, exposure=10.0)
    assert list(E) == [50.0, 100.0] and list(w) == [10.0, 20.0]
    assert np.allclose(rx, x[:2]) and np.all(ry == 0) and np.all(tx == 0)
    assert list(det.face_flux(sim, E_min=60.0)[0]) == [100.0]


def test_inclined_ray_reaches_the_face_displaced(det, ray_sim):
    sim = ray_sim("numu", 100.0, (0, 0, 0), (1e-4, 0, 1))
    _, _, rx, _, tx, _ = det.face_rays(sim)
    assert tx[0] == pytest.approx(1e-4) and rx[0] == pytest.approx(1e-4 * det.dist)


def test_flux_through_the_face_is_part_of_the_emitted_sample(det, beam):
    _, sim, ipy = beam
    E, w = det.face_flux(sim, exposure=ipy)
    assert 0 < w.sum() < sim.weights.sum() * ipy
    assert E.min() > 0 and E.max() < 5100.0


# ---------------------------------------------------------------------------
# Surroundings
# ---------------------------------------------------------------------------

def test_rock_runs_from_its_start_to_the_gap_in_front_of_the_face(det):
    assert det.rock_length() == pytest.approx(det.dist - det.gap - det.rock_start)
    assert det.rock_length(dist=1e5) < det.rock_length(dist=5e5)
    assert det.rock_length(dist=det.rock_start) == 0.0
    assert mint.detectors.load("benchmark_250m").rock_length() == 0.0


def test_rock_nucleon_column_is_density_times_thickness(det):
    """4.74 km of standard rock: 1.26e6 g/cm^2, or 7.6e29 nucleons/cm^2."""
    assert det.rock_nucleon_column() == det.rock.N * det.rock_length()
    assert det.rock_nucleon_column() * const.m_proton_in_g == pytest.approx(1.26e6, rel=0.01)
    assert det.rock_nucleon_column(dist=1e5) == det.rock.N * det.rock_length(dist=1e5)
    assert det.rock_nucleon_column(dist=det.rock_start) == 0.0
    line = mint.beamline.Beamline(det)
    assert line.columns()["rock"][1] == pytest.approx(det.rock_nucleon_column(), rel=1e-12)


def test_rock_column_is_a_deprecated_name_for_the_thickness(det):
    """It was always a length. Code that multiplies it by the nucleon density
    keeps its result, and is told which of the two unambiguous names to use."""
    with pytest.warns(DeprecationWarning, match="rock_nucleon_column"):
        thickness = det.rock_column
    assert thickness == det.rock_length()
    assert det.rock.N * thickness == det.rock_nucleon_column()


def test_cc_correction_is_the_column_weighted_average_of_the_targets(det):
    """Graphite is isoscalar and argon (Z/A = 0.45) is not, so the signal
    volume sits between the two: above 1 for neutrinos, below for antineutrinos."""
    E = np.array([1000.0])
    argon_nu = mint.xsecs.cc_nonisoscalar_correction(E, "numu", 18, 40)
    argon_nubar = mint.xsecs.cc_nonisoscalar_correction(E, "numubar", 18, 40)
    assert 1.0 < det.cc_correction(E, "numu")[0] < argon_nu[0]
    assert argon_nubar[0] < det.cc_correction(E, "numubar")[0] < 1.0
    assert det.cc_correction(E, "numu", kinds=DECAY_KINDS)[0] == pytest.approx(argon_nu[0])
