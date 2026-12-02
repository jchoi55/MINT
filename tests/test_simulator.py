"""The event generator and the standard beam setups (mint.MuC, mint.beams).

Most checks run on a straight lattice with a constant beam momentum, where the
number of decays, the neutrino energies, and the decay times have closed-form
answers. The rest run on the default ring and pin the normalization that every
rate in the package inherits.
"""

import numpy as np
import pytest

import mint
from mint import const
from mint import lattice_tools as lt
from mint.MuC import MuDecaySimulator

# Expected for the default lattice, which covers the interaction region only.
PARTIAL_LATTICE_WARNING = "The lattice covers only"

pytestmark = pytest.mark.filterwarnings(f"ignore:{PARTIAL_LATTICE_WARNING}")

P0 = 1000.0                                   # beam momentum [GeV]
E_MU = np.hypot(P0, const.m_mu)
GAMMA, BETA = E_MU / const.m_mu, P0 / E_MU
LENGTH = 100e2                                # straight-section length [cm]
SIGMA_X, SIGMA_XP, SIGMA_DELTA, SIGMA_Z = 0.5, 1e-4, 1e-3, 0.2


# ---------------------------------------------------------------------------
# Fixtures: one rest-frame sample, placed on a straight lattice as needed
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def straight():
    """A 100 m straight along +z, centered on the origin, with no beam envelope."""
    return lt.create_straight_lattice(total_length=LENGTH, p0_injected=P0, p0_ejected=P0)


@pytest.fixture(scope="module")
def straight_with_beam():
    """The same straight with constant beam sizes, divergences, and momentum spread."""
    return lt.create_straight_lattice(
        total_length=LENGTH, p0_injected=P0, p0_ejected=P0, beamsize=SIGMA_X,
        beamdiv=SIGMA_XP, beamdiv_z=SIGMA_DELTA, beamsize_z=SIGMA_Z)


@pytest.fixture(scope="module")
def saved_sample(tmp_path_factory, reseed):
    """Path to a saved rest-frame nu_mu sample (mu-, unpolarized, NLO)."""
    reseed()
    sim = MuDecaySimulator(muon_polarization=0.0, nuflavor="numu", n_evals=2e4)
    sim.decay_muons()
    path = tmp_path_factory.mktemp("events") / "numu.npz"
    sim.save_events(path)
    return path


@pytest.fixture
def placed(saved_sample, straight):
    """The saved sample on the straight, one pass, ideal orbit (no beam dynamics)."""
    sim = MuDecaySimulator.load_events(saved_sample, lattice=straight, cycles=1,
                                       beam_dynamics=False)
    return sim.place_muons_on_lattice()


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def test_decays_per_muon_on_a_straight(placed):
    """One muon crossing a length L decays with probability 1 - exp(-L / gamma c tau)."""
    expected = -np.expm1(-LENGTH / (GAMMA * BETA * const.c_LIGHT * const.tau0_mu))
    assert placed.weights.sum() == pytest.approx(expected, rel=1e-5)


def test_muon_survival_is_included(beam):
    """Total decay weight is N_mu x (1 - exp(-T / gamma tau)) x lattice share.

    Muons are sampled uniformly along the store, so the survival factor has to
    come in through the weights. If it went missing, every rate in the package
    would be about 17% high.
    """
    ring, sim, _ = beam
    C, C_machine = float(ring.s(1)), ring.total_circumference
    turns = const.c_LIGHT / (ring.finj * C_machine)
    gamma = ring.beam_p0(0.0) / const.m_mu
    n_lambda = turns * C_machine / (gamma * const.c_LIGHT * const.tau0_mu)
    expected = ring.Nmu_per_bunch * (1 - np.exp(-n_lambda)) * C / C_machine
    # 1% covers the MC statistics of this small sample.
    assert sim.weights.sum() == pytest.approx(expected, rel=1e-2)


def test_muons_per_year_matches_machine_parameters(ring):
    ipy = mint.beams.injections_per_year(ring)
    assert ring.Nmu_per_bunch * ipy == pytest.approx(1.0e20, rel=0.05)


def test_bunch_crossings_per_year(beam):
    """5996 turns per injection and 3.01e11 bunch crossings per year.

    These convert between rates per year and rates per bunch crossing.
    """
    _, sim, ipy = beam
    assert sim.cycles == pytest.approx(5996, rel=1e-3)
    assert sim.cycles * ipy == pytest.approx(3.01e11, rel=5e-3)


def test_placement_is_idempotent(placed):
    """Placing twice must not stack the exposure and survival factors."""
    once = placed.weights.sum()
    placed.place_muons_on_lattice()
    assert placed.weights.sum() == pytest.approx(once, rel=1e-5)


def test_partial_lattice_warns_about_its_coverage(beam):
    ring, sim, _ = beam
    with pytest.warns(UserWarning, match=PARTIAL_LATTICE_WARNING):
        sim.reweighted_copy().place_muons_on_lattice(lattice=ring)


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------

def test_lab_energy_is_the_boosted_rest_frame_energy(placed):
    """E_nu = gamma E* (1 + beta cos theta*) for a beam with no divergence."""
    E_rest = 0.5 * const.m_mu * placed.x_CM
    expected = GAMMA * E_rest * (1 + BETA * placed.costheta_CM)
    assert np.allclose(placed.pnu.E, expected, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("flavor, fraction", [("numu", 0.35), ("numubar", 0.35),
                                              ("nue", 0.30), ("nuebar", 0.30)])
def test_mean_neutrino_energy_fraction(placed, flavor, fraction):
    """<E_nu> / E_mu = 7/20 for nu_mu and 3/10 for nu_e, for unpolarized muons."""
    sim = placed.reweighted_copy(nuflavor=flavor).place_muons_on_lattice()
    mean = np.average(sim.pnu.E, weights=sim.weights[:, 0])
    assert mean / E_MU == pytest.approx(fraction, rel=5e-3)


def test_neutrino_energies_respect_the_beam_endpoint(beam):
    ring, sim, _ = beam
    E = np.asarray(sim.pnu["E"])
    assert E.min() >= 0
    assert E.max() < 1.05 * ring.beam_p0(0.0)


def test_without_beam_dynamics_muons_follow_the_ideal_orbit(placed):
    assert np.all(placed.pos.x == 0) and np.all(placed.pos.y == 0)
    assert np.abs(placed.pos.z).max() <= LENGTH / 2
    assert np.all(placed.pmu.px == 0) and np.all(placed.pmu.py == 0)
    assert np.allclose(placed.pmu.pz, P0)


def test_decays_are_uniform_along_the_straight(placed):
    """Over 100 m at 1 TeV the survival factor is flat to 2e-5."""
    z = np.asarray(placed.pos.z)
    assert z.mean() == pytest.approx(0.0, abs=0.02 * LENGTH)
    assert z.std() == pytest.approx(LENGTH / np.sqrt(12), rel=0.03)


def test_counter_clockwise_beam_travels_backward(placed):
    sim = placed.reweighted_copy().place_muons_on_lattice(direction="counter-clockwise")
    assert np.allclose(sim.pmu.pz, -P0)
    assert np.average(sim.pnu.pz, weights=sim.weights[:, 0]) < 0
    assert np.abs(sim.pos.z).max() <= LENGTH / 2


def test_decay_time_is_measured_from_the_ip_crossing(placed):
    """The IP is the orbit point at the origin: t = z / v, negative upstream of it.

    For the counter-rotating bunch the same position is reached at the
    opposite time.
    """
    z = np.asarray(placed.pos.z)
    assert np.allclose(placed.mutimes_to_bunchx, z / placed.vmu, rtol=1e-9, atol=1e-15)
    other = placed.reweighted_copy().place_muons_on_lattice(direction="counter-clockwise")
    z = np.asarray(other.pos.z)
    assert np.allclose(other.mutimes_to_bunchx, -z / other.vmu, rtol=1e-9, atol=1e-15)


# ---------------------------------------------------------------------------
# Beam dynamics
# ---------------------------------------------------------------------------

def test_beam_dynamics_reproduce_the_lattice_envelopes(saved_sample, straight_with_beam):
    sim = MuDecaySimulator.load_events(saved_sample, lattice=straight_with_beam, cycles=1)
    sim.place_muons_on_lattice()
    assert np.std(sim.pos.x) == pytest.approx(SIGMA_X, rel=0.03)
    assert np.std(sim.pos.y) == pytest.approx(SIGMA_X, rel=0.03)
    assert np.std(sim.pmu.px / sim.pmu.pz) == pytest.approx(SIGMA_XP, rel=0.03)
    assert np.std(sim.pmu.py / sim.pmu.pz) == pytest.approx(SIGMA_XP, rel=0.03)
    assert np.std(sim.pmu.p) / P0 == pytest.approx(SIGMA_DELTA, rel=0.03)
    # the bunch length smears the time relative to the crossing by sigma_z / v
    smear = sim.mutimes_to_bunchx - np.asarray(sim.pos.z) / sim.vmu
    assert np.std(smear) == pytest.approx(SIGMA_Z / const.c_LIGHT, rel=0.03)


@pytest.mark.parametrize("n_sigma", [2.0, 5.0])
def test_aperture_collimates_the_transverse_profile(saved_sample, straight_with_beam, n_sigma):
    sim = MuDecaySimulator.load_events(saved_sample, lattice=straight_with_beam, cycles=1,
                                       aperture_nsigma=n_sigma)
    sim.place_muons_on_lattice()
    r = np.hypot(sim.pos.x, sim.pos.y) / SIGMA_X
    assert r.max() <= n_sigma
    assert r.max() > 0.9 * min(n_sigma, 4.0), "the profile should fill the aperture"


def test_no_aperture_keeps_the_gaussian_tail(saved_sample, straight_with_beam):
    sim = MuDecaySimulator.load_events(saved_sample, lattice=straight_with_beam, cycles=1,
                                       aperture_nsigma=None)
    sim.place_muons_on_lattice()
    r = np.hypot(sim.pos.x, sim.pos.y) / SIGMA_X
    # a 2D Gaussian keeps exp(-9/2) = 1.1% of its sample beyond 3 sigma
    assert np.mean(r > 3.0) == pytest.approx(np.exp(-4.5), rel=0.25)


# ---------------------------------------------------------------------------
# Reweighting and persistence
# ---------------------------------------------------------------------------

def test_reweighting_preserves_the_sample(beam):
    """A reweighted copy is the same phase-space points with different weights."""
    _, sim, _ = beam
    other = sim.reweighted_copy(nuflavor="nue")
    assert other.x_CM is sim.x_CM and other.costheta_CM is sim.costheta_CM
    assert other.weights_decay.shape == sim.weights_decay.shape
    assert not np.allclose(other.weights_decay, sim.weights_decay)
    assert other.weights_decay.sum() == pytest.approx(1.0)
    assert sim.weights_decay.sum() == pytest.approx(1.0), "the original is untouched"


@pytest.mark.parametrize("flavor, charge", [("numu", -1), ("nuebar", -1), ("nutau", -1),
                                            ("numubar", +1), ("nue", +1), ("nutaubar", +1)])
def test_flavor_sets_the_muon_charge(placed, flavor, charge):
    assert MuDecaySimulator(0.0, nuflavor=flavor).muon_charge == charge
    assert placed.reweighted_copy(nuflavor=flavor).muon_charge == charge


@pytest.mark.parametrize("flavor, asymmetry", [("numu", +1 / 9), ("nue", -1 / 3)])
@pytest.mark.parametrize("polarization", [-1.0, +1.0])
def test_polarization_tilts_the_emission_angle(placed, flavor, asymmetry, polarization):
    """<cos theta*> = q P / 9 for nu_mu and -q P / 3 for nu_e, at leading order."""
    sim = placed.reweighted_copy(nuflavor=flavor, muon_polarization=polarization)
    mean = np.average(sim.costheta_CM, weights=sim.weights_decay[:, 0])
    assert mean == pytest.approx(sim.muon_charge * polarization * asymmetry, abs=5e-3)
    # the energy spectrum, integrated over angle, does not depend on polarization
    unpolarized = placed.reweighted_copy(nuflavor=flavor)
    assert np.average(sim.x_CM, weights=sim.weights_decay[:, 0]) == pytest.approx(
        np.average(unpolarized.x_CM, weights=unpolarized.weights_decay[:, 0]), rel=2e-3)


def test_switching_off_nlo_changes_the_weights(placed):
    lo = placed.reweighted_copy(NLO=False)
    assert lo.NLO is False and placed.NLO is True
    moved = np.abs(lo.weights_decay - placed.weights_decay).sum()
    assert 1e-4 < moved < 2e-2, "an O(alpha) reshuffling of unit total weight"


def test_save_and_load_round_trip(saved_sample, reseed):
    """A reloaded sample is the generated one: same events, weights, and settings."""
    reseed()
    sim = MuDecaySimulator(muon_polarization=0.0, nuflavor="numu", n_evals=2e4)
    sim.decay_muons()
    back = MuDecaySimulator.load_events(saved_sample)
    assert (back.nuflavor, back.muon_charge, back.NLO) == ("numu", -1, True)
    assert back.muon_polarization == 0.0 and back.sample_size == sim.sample_size
    assert np.array_equal(back.x_CM, sim.x_CM)
    assert np.array_equal(back.weights_decay, sim.weights_decay)
    for component in ("E", "px", "py", "pz"):
        assert np.allclose(getattr(back.pnu_restframe, component),
                           getattr(sim.pnu_restframe, component), rtol=1e-12, atol=1e-15)


def test_a_sample_is_needed_before_reweighting_or_saving(tmp_path):
    sim = MuDecaySimulator(0.0, nuflavor="numu")
    with pytest.raises(RuntimeError, match="decay_muons"):
        sim.reweighted_copy(nuflavor="nue")
    with pytest.raises(RuntimeError, match="decay_muons"):
        sim.save_events(tmp_path / "empty.npz")


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError, match="muon_polarization"):
        MuDecaySimulator(muon_polarization=1.5)
    with pytest.raises(ValueError, match="lattice must be provided"):
        MuDecaySimulator(muon_polarization=0.0, cycles="full_injection")


# ---------------------------------------------------------------------------
# Flux through a disk
# ---------------------------------------------------------------------------

def test_a_wide_disk_downstream_collects_the_whole_beam(placed):
    """A 10 m disk at 1 km subtends 10 mrad, against a 0.1 mrad decay cone."""
    edges, flux = placed.get_flux_at_generic_location(
        det_location=[0.0, 0.0, 1e5], det_radius=1e3, ebins=20)
    assert edges.size == flux.size + 1
    collected = (flux * np.diff(edges)).sum() * np.pi * 1e3**2
    assert collected == pytest.approx(placed.weights.sum(), rel=1e-2)
    assert collected < placed.weights.sum()
    _, per_bin = placed.get_flux_at_generic_location(
        det_location=[0.0, 0.0, 1e5], det_radius=1e3, ebins=20, per_cm2=False)
    assert np.allclose(per_bin, flux * np.pi * 1e3**2)


def test_disk_location_must_be_a_point(placed):
    with pytest.raises(ValueError, match="length 3"):
        placed.get_flux_at_generic_location(det_location=[0.0, 1e5])


@pytest.mark.parametrize("ebins", [20, np.linspace(0.0, 1000.0, 21), list(range(0, 1001, 50))])
def test_a_disk_outside_the_beam_sees_zero_flux_on_the_requested_bins(placed, ebins):
    """No acceptance is a spectrum of zeros, not a scalar and not an error."""
    edges, flux = placed.get_flux_at_generic_location(
        det_location=[1e7, 0.0, 0.0], det_radius=1.0, ebins=ebins)
    assert edges.shape == (21,) and flux.shape == (20,)
    assert np.all(flux == 0) and np.all(np.diff(edges) > 0)
    if not np.isscalar(ebins):
        assert np.array_equal(edges, ebins)


def test_a_sample_of_zero_weight_gives_zero_flux(placed):
    placed.weights[:] = 0.0
    edges, flux = placed.get_flux_at_generic_location(ebins=np.linspace(0.0, 1000.0, 21))
    assert edges.shape == (21,) and np.array_equal(flux, np.zeros(20))


def test_a_number_of_bins_spans_the_requested_energy_range(placed):
    kwargs = dict(det_location=[0.0, 0.0, 1e5], det_radius=1e3, ebins=10)
    edges, flux = placed.get_flux_at_generic_location(E_range=(100.0, 600.0), **kwargs)
    assert np.allclose(edges, np.linspace(100.0, 600.0, 11))
    E, w = np.asarray(placed.pnu.E), placed.weights[:, 0]
    inside = (E > 100.0) & (E < 600.0)
    assert (flux * np.diff(edges)).sum() * np.pi * 1e3**2 == pytest.approx(
        w[inside].sum(), rel=1e-2)
    # without a range, the bins span the accepted energies
    edges, _ = placed.get_flux_at_generic_location(**kwargs)
    assert edges[0] < 10.0 and edges[-1] > 900.0


# ---------------------------------------------------------------------------
# The standard beams
# ---------------------------------------------------------------------------

def test_both_beams_gives_four_flavors_in_two_directions():
    """mu+ flavors travel along +z at the IP, mu- flavors along -z, and each
    muon decay yields one neutrino of each flavor of its beam."""
    ring, sims, ipy = mint.beams.both_beams(n_evals=5e3)
    assert set(sims) == {"numubar", "nue", "numu", "nuebar"}
    assert ipy == mint.beams.injections_per_year(ring)
    totals = []
    for flavor, sim in sims.items():
        mu_plus = flavor in mint.beams.MU_PLUS_FLAVORS
        assert sim.muon_charge == (+1 if mu_plus else -1)
        near_ip = np.abs(np.asarray(sim.pos.z)) < 100e2
        assert near_ip.sum() > 10
        assert np.all(np.sign(np.asarray(sim.pmu.pz)[near_ip]) == (+1 if mu_plus else -1))
        totals.append(sim.weights.sum())
    assert np.ptp(totals) / np.mean(totals) < 0.05


# ---------------------------------------------------------------------------
# Leaving out part of the lattice (remove_ring_fraction)
# ---------------------------------------------------------------------------

DECAY_LENGTH = GAMMA * BETA * const.c_LIGHT * const.tau0_mu     # [cm]


def _decays_between(s0, s1):
    """Probability that a muon decays between path lengths s0 and s1 [cm]."""
    return np.exp(-s0 / DECAY_LENGTH) - np.exp(-s1 / DECAY_LENGTH)


def _on_straight(saved_sample, straight, **kwargs):
    sim = MuDecaySimulator.load_events(saved_sample, lattice=straight, beam_dynamics=False,
                                       **kwargs)
    return sim.place_muons_on_lattice()


def test_removed_span_holds_no_decays_and_the_rest_keeps_its_rate(saved_sample, straight):
    """Removing the central half leaves the outer quarters, each with the
    number of decays it has in the full simulation."""
    sim = _on_straight(saved_sample, straight, cycles=1, remove_ring_fraction=0.5)
    z = np.asarray(sim.pos.z)
    assert np.all(np.abs(z) >= 0.25 * LENGTH) and np.all(np.abs(z) <= 0.5 * LENGTH)
    assert np.mean(z < 0) == pytest.approx(0.5, abs=0.02), "both kept arcs are populated"
    expected = _decays_between(0, LENGTH / 4) + _decays_between(3 * LENGTH / 4, LENGTH)
    assert sim.weights.sum() == pytest.approx(expected, rel=1e-5)

    full = _on_straight(saved_sample, straight, cycles=1)
    kept = np.abs(np.asarray(full.pos.z)) >= 0.25 * LENGTH
    assert sim.weights.sum() == pytest.approx(full.weights[kept].sum(), rel=0.02)


def test_removed_span_can_be_given_explicitly(saved_sample, straight):
    """(0, 0.9) keeps the last 10% of the straight, where z > 0.4 L."""
    sim = _on_straight(saved_sample, straight, cycles=1, remove_ring_fraction=(0.0, 0.9))
    z = np.asarray(sim.pos.z)
    assert z.min() >= 0.4 * LENGTH and z.max() <= 0.5 * LENGTH
    assert sim.weights.sum() == pytest.approx(_decays_between(0.9 * LENGTH, LENGTH), rel=1e-5)
    # decay times stay tied to the decay positions
    assert np.allclose(sim.mutimes_to_bunchx, z / sim.vmu, rtol=1e-9, atol=1e-15)
    assert np.allclose(sim.mutimes, (z + 0.5 * LENGTH) / sim.vmu, rtol=1e-9)


def test_removed_span_with_a_fractional_number_of_turns(saved_sample, straight):
    """2.5 turns with the central half removed: two full turns, then the first
    quarter of the third, which ends before its second kept arc."""
    sim = _on_straight(saved_sample, straight, cycles=2.5, remove_ring_fraction=0.5)
    L = LENGTH
    kept_path = [(0, L / 4), (3 * L / 4, L), (L, 5 * L / 4), (7 * L / 4, 2 * L),
                 (2 * L, 9 * L / 4)]
    expected = sum(_decays_between(a, b) for a, b in kept_path)
    assert sim.weights.sum() == pytest.approx(expected, rel=1e-5)
    assert np.all(np.abs(np.asarray(sim.pos.z)) >= 0.25 * L)
    last_turn = sim.s_muon >= 2 * L
    assert np.all(sim.s_muon[last_turn] <= 9 * L / 4)
    assert last_turn.mean() == pytest.approx(1 / 5, abs=0.02)


def test_removed_span_works_on_a_lattice_that_covers_part_of_the_machine(saved_sample, ring):
    """On the default lattice, keeping 20% of the arc keeps 20% of the decays."""
    kwargs = dict(lattice=ring, cycles="full_injection")
    full = MuDecaySimulator.load_events(saved_sample, **kwargs).place_muons_on_lattice()
    part = MuDecaySimulator.load_events(saved_sample, remove_ring_fraction=(0.1, 0.9), **kwargs)
    part.place_muons_on_lattice()
    C = float(ring.s(1))
    assert np.all((part.s_in_turn <= 0.1 * C) | (part.s_in_turn > 0.9 * C))
    assert part.weights.sum() == pytest.approx(0.2 * full.weights.sum(), rel=0.02)


@pytest.mark.parametrize("bad", [1.0, -0.1, (0.6, 0.4), (0.0, 1.0), (0.2, 0.5, 0.8), (-0.1, 0.5)])
def test_removed_span_must_leave_part_of_the_lattice(bad):
    with pytest.raises(ValueError, match="remove_ring_fraction"):
        MuDecaySimulator(0.0, nuflavor="numu", remove_ring_fraction=bad)


def test_removing_every_covered_decay_is_an_error(saved_sample, straight):
    """0.4 of a pass never leaves the removed first half."""
    sim = MuDecaySimulator.load_events(saved_sample, lattice=straight, cycles=0.4,
                                       remove_ring_fraction=(0.0, 0.5))
    with pytest.raises(ValueError, match="removes every decay"):
        sim.place_muons_on_lattice()


def test_nothing_removed_is_the_default_span():
    assert MuDecaySimulator(0.0).remove_ring_fraction == [0.5, 0.5]
    assert MuDecaySimulator(0.0, remove_ring_fraction=None).remove_ring_fraction == [0.5, 0.5]
    assert MuDecaySimulator(0.0, remove_ring_fraction=0.5).remove_ring_fraction == [0.25, 0.75]
    assert MuDecaySimulator(0.0, remove_ring_fraction=(0.1, 0.9)).remove_ring_fraction == [0.1, 0.9]
