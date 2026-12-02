"""Neutrino cross sections (mint.xsecs).

Cross sections set every rate in the package. The checks here anchor the
absolute scale to measurements, compare closed-form totals with numerical
integrals, and test kinematic thresholds, so that a missing factor shows up as
a failure and not as a plausible number.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from mint import const, xsecs

# The shipped tables start near 50 GeV and return zero below, so the grid
# stays inside their support.
E_GRID = np.geomspace(100.0, 5000.0, 15)
FLAVORS = ("numu", "numubar", "nue", "nuebar")


# ---------------------------------------------------------------------------
# Deep-inelastic scattering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flavor, sigma_over_E", [("numu", 0.677e-38), ("numubar", 0.334e-38)])
def test_cc_scale_matches_the_measured_world_average(flavor, sigma_over_E):
    """sigma_CC / E on an isoscalar nucleon, against the PDG averages for
    30 GeV to 200 GeV: 0.677e-38 (nu) and 0.334e-38 (nubar) cm^2 / GeV."""
    assert xsecs.sigma_CC(100.0, flavor) / 100.0 == pytest.approx(sigma_over_E, rel=0.10)


@pytest.mark.parametrize("flavor", FLAVORS)
def test_cc_is_positive_and_increasing(flavor):
    s = xsecs.sigma_CC(E_GRID, flavor)
    assert np.all(s > 0)
    assert np.all(np.diff(s) > 0)


def test_cc_grows_slower_than_linearly_at_tev_energies():
    """The W propagator bends sigma / E down, by less than a factor of 3 up to 5 TeV."""
    r = xsecs.sigma_CC(E_GRID, "numu") / E_GRID
    assert np.all(np.diff(r[E_GRID > 300.0]) < 0)
    assert r.max() / r.min() < 3.0


def test_antineutrino_cc_is_about_half_of_neutrino_cc():
    r = xsecs.sigma_CC(E_GRID, "numubar") / xsecs.sigma_CC(E_GRID, "numu")
    assert np.all((r > 0.45) & (r < 0.70))
    assert np.all(np.diff(r) > 0), "the two converge as the sea takes over"


def test_cc_does_not_depend_on_the_lepton_flavor():
    """The tables are for massless leptons: nu_e and nu_mu are the same function."""
    assert np.array_equal(xsecs.sigma_CC(E_GRID, "numu"), xsecs.sigma_CC(E_GRID, "nue"))
    assert np.array_equal(xsecs.sigma_CC(E_GRID, "numubar"), xsecs.sigma_CC(E_GRID, "nuebar"))


def test_heavy_quark_fractions():
    """Charm is 5% to 20% of CC at these energies, and bottom is below 1e-3 of charm."""
    for flavor in ("numu", "numubar"):
        frac = xsecs.sigma_charm_CC(E_GRID, flavor) / xsecs.sigma_CC(E_GRID, flavor)
        assert np.all((frac > 0.05) & (frac < 0.20))
    assert np.all(xsecs.sigma_bottom_CC_nu(E_GRID) < 1e-3 * xsecs.sigma_charm_CC_nu(E_GRID))


def test_nc_is_a_third_of_cc():
    for nc, cc in ((xsecs.sigma_NC_nu, "numu"), (xsecs.sigma_NC_nubar, "numubar")):
        r = nc(E_GRID) / xsecs.sigma_CC(E_GRID, cc)
        assert np.all((r > 0.25) & (r < 0.40))


@pytest.mark.parametrize("flavor", FLAVORS)
def test_total_is_cc_plus_nc(flavor):
    nc = xsecs.sigma_NC_nubar if flavor.endswith("bar") else xsecs.sigma_NC_nu
    assert np.allclose(xsecs.total_xsecs[flavor](E_GRID),
                       xsecs.sigma_CC(E_GRID, flavor) + nc(E_GRID), rtol=1e-12)


def test_scalar_and_array_inputs_agree():
    for flavor in FLAVORS:
        assert xsecs.sigma_CC(1000.0, flavor) == pytest.approx(
            xsecs.sigma_CC(np.array([1000.0]), flavor)[0], rel=1e-12)


@pytest.mark.parametrize("bad", ["nutau_bar_typo", "numubarr", "nu_mu", "zzz"])
def test_unknown_flavor_is_rejected(bad):
    """A typo must raise, not return the neutrino branch."""
    with pytest.raises(ValueError, match="unknown neutrino flavor"):
        xsecs.sigma_CC(1000.0, bad)
    with pytest.raises(ValueError, match="unknown neutrino flavor"):
        xsecs.sigma_charm_CC(1000.0, bad)


# ---------------------------------------------------------------------------
# Tau neutrinos and non-isoscalar targets
# ---------------------------------------------------------------------------

def test_tau_threshold_factor():
    """Zero below E = m_tau^2 / (2 m_N) = 1.7 GeV, rising to 1 at high energy."""
    threshold = const.m_tau**2 / (2 * const.m_avg)
    assert threshold == pytest.approx(1.68, abs=0.02)
    E = np.geomspace(0.5, 1e4, 60)
    f = xsecs.tau_threshold_factor(E)
    assert np.all(f[E <= threshold] == 0.0)
    assert np.all(np.diff(f) >= 0) and f[-1] == pytest.approx(1.0, abs=1e-3)


def test_nutau_cc_is_threshold_suppressed():
    lo, hi = 100.0, 4000.0
    r_lo = xsecs.sigma_nutau_CC(lo) / xsecs.sigma_CC(lo, "numu")
    r_hi = xsecs.sigma_nutau_CC(hi) / xsecs.sigma_CC(hi, "numu")
    assert r_lo < r_hi < 1.0
    assert xsecs.sigma_nutaubar_CC(hi) / xsecs.sigma_CC(hi, "numubar") == pytest.approx(r_hi)


def test_nonisoscalar_correction():
    """Exactly 1 for Z = A/2. A neutron-rich target has more d quarks, which
    raises nu CC and lowers nubar CC: 5% each way for tungsten."""
    assert np.allclose(xsecs.cc_nonisoscalar_correction(E_GRID, "numu", 6, 12), 1.0, rtol=1e-12)
    nu = xsecs.cc_nonisoscalar_correction(E_GRID, "numu", 74, 184)
    nubar = xsecs.cc_nonisoscalar_correction(E_GRID, "numubar", 74, 184)
    assert np.all((nu > 1.03) & (nu < 1.08))
    assert np.all((nubar > 0.93) & (nubar < 0.98))
    assert xsecs.cc_nonisoscalar_correction(1.0, "numu", 74, 184) == 1.0, "below the tables"


# ---------------------------------------------------------------------------
# Scattering on electrons
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flavor", FLAVORS)
def test_nue_elastic_total_is_the_integral_of_the_differential(flavor):
    E = 50.0
    y_max = 2 * E / (2 * E + const.m_e)
    integral = quad(lambda y: xsecs.nue_elastic_dsigma_dy(y, E, flavor), 0.0, y_max)[0]
    assert xsecs.nue_elastic_sigma(E, flavor) == pytest.approx(integral, rel=1e-9)


def test_nue_elastic_recoil_windows_add_up():
    E, T = 50.0, 10.0
    for flavor in FLAVORS:
        below = xsecs.nue_elastic_sigma(E, flavor, Te_max=T)
        above = xsecs.nue_elastic_sigma(E, flavor, Te_min=T)
        assert 0 < above < xsecs.nue_elastic_sigma(E, flavor)
        assert below + above == pytest.approx(xsecs.nue_elastic_sigma(E, flavor), rel=1e-12)


def test_nue_elastic_flavor_ordering():
    """nu_e e > nubar_e e > nu_mu e > nubar_mu e. Only nu_e has the W exchange,
    and sigma / E = 0.93e-41 cm^2 / GeV for it."""
    s = {flavor: xsecs.nue_elastic_sigma(50.0, flavor) for flavor in FLAVORS}
    assert s["nue"] > s["nuebar"] > s["numu"] > s["numubar"] > 0
    assert s["nue"] / 50.0 == pytest.approx(0.93e-41, rel=0.03)
    assert xsecs.nue_elastic_sigma(50.0, "nutau") == s["numu"]


def test_nue_elastic_differential_vanishes_outside_the_physical_range():
    y = np.array([-0.1, 0.5, 1.1])
    d = xsecs.nue_elastic_dsigma_dy(y, 50.0, "numu")
    assert d[0] == 0 and d[2] == 0 and d[1] > 0


def test_inverse_muon_decay_threshold_and_channels():
    """nu_mu e -> mu nu_e opens at E = (m_mu^2 - m_e^2) / (2 m_e) = 10.9 GeV.
    Lepton number allows it for nu_mu and nubar_e only."""
    threshold = (const.m_mu**2 - const.m_e**2) / (2 * const.m_e)
    assert threshold == pytest.approx(10.92, abs=0.01)
    E = np.array([0.99 * threshold, 1.01 * threshold, 1000.0])
    for flavor in ("numu", "nuebar"):
        s = xsecs.inverse_lepton_decay_sigma(E, flavor, "m")
        assert s[0] == 0.0 and 0.0 < s[1] < s[2]
    for flavor in ("nue", "numubar"):
        assert np.all(xsecs.inverse_lepton_decay_sigma(E, flavor, "m") == 0.0)
    # the tau channel needs s > m_tau^2, i.e. E > 3.1 PeV
    assert np.all(xsecs.inverse_lepton_decay_sigma(E, "numu", "t") == 0.0)


def test_inverse_muon_decay_approaches_its_high_energy_limit():
    """sigma -> 2 m_e G_F^2 E / pi far above threshold."""
    E = 5000.0
    limit = 2 * const.m_e * const.Gf**2 * E / np.pi * const.invGeV2_to_cm2
    assert xsecs.inverse_lepton_decay_sigma(np.array([E]), "numu", "m")[0] == pytest.approx(
        limit, rel=0.01)


# ---------------------------------------------------------------------------
# The per-channel table
# ---------------------------------------------------------------------------

def test_channel_table_scales_electron_channels_by_z_over_a():
    E = np.array([200.0, 2000.0])
    table = xsecs.get_cross_sections(E, "numu", Z=18, A=40)
    assert np.allclose(table["numu_total"], xsecs.total_xsecs["numu"](E))
    assert np.allclose(table["numu_CC_light"] + table["numu_CC_charm"] + table["numu_CC_bottom"],
                       xsecs.sigma_CC(E, "numu"))
    assert np.allclose(table["numu_ES_e"], xsecs.nue_elastic_sigma(E, "numu") * 18 / 40)
    assert np.allclose(table["numu_invdecay_mu"],
                       xsecs.inverse_lepton_decay_sigma(E, "numu", "m") * 18 / 40)
    assert np.all(table["numu_resonant_rho-"] == 0), "resonances need a nubar_e"
    assert all(np.all(np.asarray(v) >= 0) for v in table.values())


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="unknown backend"):
        xsecs.use_backend("not-a-backend")
    assert xsecs.current_backend() == "alfonso"


@pytest.fixture
def ct18():
    """Switch to the CT18 backend for one test. Skips without the ``parton``
    package or the CT18NNLO grids it downloads."""
    pytest.importorskip("parton")
    try:
        xsecs.use_backend("ct18")
    except (OSError, ValueError) as exc:
        pytest.skip(f"CT18NNLO tables unavailable: {exc}")
    yield
    xsecs.use_backend("alfonso")


def test_backends_agree_within_modeling_spread(ct18):
    """LO with CT18NNLO against the NNLO tables: 10% expected, 50% is a bug."""
    E = np.geomspace(100, 3000, 6)
    lo = xsecs.sigma_CC(E, "numu")
    xsecs.use_backend("alfonso")
    assert np.all(np.abs(lo / xsecs.sigma_CC(E, "numu") - 1) < 0.5)


def test_backend_switching_is_reversible(ct18):
    assert xsecs.current_backend() == "ct18"
    with_ct18 = xsecs.sigma_CC(1000.0, "numu")
    xsecs.use_backend("alfonso")
    tabulated = xsecs.sigma_CC(1000.0, "numu")
    assert tabulated != with_ct18
    xsecs.use_backend("ct18")
    xsecs.use_backend("alfonso")
    assert xsecs.sigma_CC(1000.0, "numu") == tabulated


def test_tabulated_nc_agrees_with_the_ct18_calculation(ct18):
    """The tabulated backend takes NC = 0.335 (nu) and 0.36 (nubar) times its
    light-quark CC. Those factors were calibrated on the CT18 backend, which
    computes NC from the chiral couplings, so the two must agree at 1 TeV to
    5 TeV. They do to 4%."""
    E = np.geomspace(1000.0, 5000.0, 5)
    computed = {"nu": xsecs.sigma_NC_nu(E), "nubar": xsecs.sigma_NC_nubar(E)}
    xsecs.use_backend("alfonso")
    assert np.allclose(xsecs.sigma_NC_nu(E), computed["nu"], rtol=0.06)
    assert np.allclose(xsecs.sigma_NC_nubar(E), computed["nubar"], rtol=0.06)
