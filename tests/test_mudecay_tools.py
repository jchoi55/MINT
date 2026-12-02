"""Muon decay spectra and the rest-frame generator (mint.mudecay_tools).

The neutrino spectra of muon decay are the input to every flux. Their
integrals are known in closed form, so most checks here are exact, not
statistical.
"""

import numpy as np
import pytest
from scipy.integrate import quad

from mint import const
from mint import mudecay_tools as md

FLAVORS = ("numu", "numubar", "nue", "nuebar")
X = np.linspace(0.01, 0.99, 50)
COSTHETA = np.linspace(-1.0, 1.0, 21)


def _integral(f):
    return quad(f, 0.0, 1.0, limit=200)[0]


# ---------------------------------------------------------------------------
# Leading-order (Michel) spectra
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("F", [md.Fnumu0, md.Fnue0])
def test_michel_spectra_are_normalized(F):
    """Each spectrum integrates to 1/2, so that the 2 from the angle gives 1."""
    assert _integral(F) == pytest.approx(0.5, rel=1e-10)


@pytest.mark.parametrize("F, mean_x", [(md.Fnumu0, 7 / 10), (md.Fnue0, 6 / 10)])
def test_mean_energy_fractions(F, mean_x):
    """<x> = 7/10 for nu_mu and 6/10 for nu_e, with x = 2 E_nu / m_mu."""
    assert _integral(lambda x: x * F(x)) / _integral(F) == pytest.approx(mean_x, rel=1e-10)


@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("charge", [+1, -1])
@pytest.mark.parametrize("polarization", [-1.0, 0.0, 0.4, 1.0])
def test_lo_rate_is_non_negative(flavor, charge, polarization):
    """A differential rate cannot be negative anywhere in (x, cos theta)."""
    x, c = np.meshgrid(X, COSTHETA)
    rate = md.mudecay_matrix_element_sqr(x, c, polarization, charge, flavor, NLO=False)
    assert np.all(rate >= -1e-12)


# ---------------------------------------------------------------------------
# Radiative corrections
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("F1", [md.Fnumu1, md.Fnue1])
def test_nlo_spectra_reproduce_the_total_width(F1):
    """Gamma = Gamma_0 [1 - alpha/(2 pi) (pi^2 - 25/4)], whichever neutrino is observed.

    The O(alpha) spectra of nu_mu and nu_e differ, but both must integrate to
    the same correction to the muon lifetime.
    """
    assert _integral(F1) == pytest.approx(0.5 * (np.pi**2 - 25 / 4), rel=1e-8)


def test_nlo_is_a_small_correction():
    x, c = np.meshgrid(X, COSTHETA)
    for flavor in ("numu", "nue"):
        lo = md.mudecay_matrix_element_sqr(x, c, 0.0, -1, flavor, NLO=False)
        nlo = md.mudecay_matrix_element_sqr(x, c, 0.0, -1, flavor, NLO=True)
        assert not np.allclose(nlo, lo, rtol=1e-6)
        assert np.all(np.abs(nlo - lo) < 0.05 * lo.max())


def test_spence_function_is_the_dilogarithm():
    assert md.L_Spence(0.0) == pytest.approx(0.0, abs=1e-14)
    assert md.L_Spence(1.0) == pytest.approx(np.pi**2 / 6)


# ---------------------------------------------------------------------------
# Polarization and charge
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flavor", FLAVORS)
@pytest.mark.parametrize("NLO", [False, True])
def test_polarization_does_not_change_the_rate(flavor, NLO):
    """Polarization only moves neutrinos between the forward and backward
    hemispheres, so the angle-integrated spectrum is that of an unpolarized muon.
    Flavor and polarization reweighting rely on this."""
    x, c = np.meshgrid(X, COSTHETA)
    forward = md.mudecay_matrix_element_sqr(x, c, 0.8, +1, flavor, NLO=NLO)
    backward = md.mudecay_matrix_element_sqr(x, -c, 0.8, +1, flavor, NLO=NLO)
    unpolarized = md.mudecay_matrix_element_sqr(x, c, 0.0, +1, flavor, NLO=NLO)
    assert np.allclose(forward + backward, 2 * unpolarized, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("pair", [("numu", "numubar"), ("nuebar", "nue")])
def test_cp_conjugate_decays_mirror_the_angular_distribution(pair):
    """mu- and mu+ of the same polarization emit with opposite asymmetry."""
    from_mu_minus, from_mu_plus = pair
    x, c = np.meshgrid(X, COSTHETA)
    a = md.mudecay_matrix_element_sqr(x, c, 0.6, -1, from_mu_minus)
    b = md.mudecay_matrix_element_sqr(x, -c, 0.6, +1, from_mu_plus)
    assert np.allclose(a, b, rtol=1e-12)


def test_exotic_nutau_channel_follows_the_lo_nue_spectrum():
    x, c = np.meshgrid(X, COSTHETA)
    exotic = md.mudecay_matrix_element_sqr(x, c, 0.5, +1, "nutaubar", NLO=True)
    nue_lo = md.mudecay_matrix_element_sqr(x, c, 0.5, +1, "nue", NLO=False)
    assert np.allclose(exotic, nue_lo)


def test_unknown_flavor_is_rejected():
    with pytest.raises(ValueError, match="not recognized"):
        md.mudecay_matrix_element_sqr(0.5, 0.0, 0.0, +1, "zzz")


# ---------------------------------------------------------------------------
# The rest-frame event generator
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def events(reseed):
    reseed()
    engine = md.GeneratorEngine(nuflavor="numu", muon_polarization=0.0, muon_charge=-1,
                                NEVAL=1e4, NEVAL_warmup=1e3)
    return engine.get_events()


def test_generated_events_cover_the_physical_phase_space(events):
    x, c, w = events["x_CM"], events["costheta_CM"], events["w_flux"]
    assert x.size == c.size == w.size > 1000
    assert np.all((x > 0) & (x < 1))
    assert np.all((c > -1) & (c < 1))
    assert np.all(w >= 0) and w.sum() > 0


def test_generated_momenta_match_the_sampled_variables(events):
    """The muon is at rest, and the neutrino is massless with E = x m_mu / 2."""
    pmu, pnu = events["P_decay_mu"], events["P_decay_nu"]
    assert np.allclose(pmu.E, const.m_mu) and np.allclose(pmu.p, 0.0)
    assert np.allclose(pnu.E, 0.5 * const.m_mu * events["x_CM"])
    assert np.allclose(pnu.p, pnu.E)
    assert np.allclose(pnu.pz, pnu.E * events["costheta_CM"])


def test_generated_sample_reproduces_the_michel_mean(events):
    """Weighted <x> of the nu_mu sample is 7/10, up to O(alpha) and statistics."""
    mean_x = np.average(events["x_CM"], weights=events["w_flux"])
    assert mean_x == pytest.approx(0.7, rel=5e-3)
    mean_c = np.average(events["costheta_CM"], weights=events["w_flux"])
    assert mean_c == pytest.approx(0.0, abs=0.01)


def test_unknown_decay_model_is_rejected():
    with pytest.raises(ValueError, match="not recognized"):
        md.GeneratorEngine(mudecay_model="not-a-model").get_events()
