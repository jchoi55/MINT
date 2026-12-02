"""Materials, ray-traced volumes, and interaction generation (mint.detector_tools).

Ray-tracing errors are quiet. A chord that comes out too short lowers a rate
and raises nothing. These tests pin the geometry and the attenuation law
against cases with closed-form answers.
"""

import numpy as np
import pytest

from mint import const
from mint import detector_tools as dt
from mint import xsecs

PURE = ["Si", "Fe", "Al", "W", "Cu", "standard_rock", "GAr_5bar", "GAr_10bar", "graphite"]
COMPOSITE = ["Air", "hcal_CLICdet", "ecal_CLICdet"]


def _rays(*pairs):
    """(3, N) origins and unit directions from (origin, direction) pairs."""
    o = np.array([p[0] for p in pairs], float).T
    d = np.array([p[1] for p in pairs], float).T
    return o, d / np.linalg.norm(d, axis=0)


def _random_rays(n, scale, seed=0):
    rng = np.random.default_rng(seed)
    o = rng.uniform(-scale, scale, (3, n))
    d = rng.normal(size=(3, n))
    return o, d / np.linalg.norm(d, axis=0)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", PURE)
def test_nucleon_density_carries_the_mass_density(name):
    """N is the NUCLEON density, so N m_p reproduces rho up to the 1% of binding
    energy. Confusing it with the nuclei density would be off by a factor A."""
    m = getattr(dt, name)
    assert m.N * const.m_proton_in_g == pytest.approx(m.density, rel=0.015)
    assert m.e == pytest.approx(m.N * m.Z / m.A, rel=1e-12)
    assert 0 < m.Z <= m.A


@pytest.mark.parametrize("name", COMPOSITE)
def test_composite_densities_are_sums_over_components(name):
    m = getattr(dt, name)
    assert m.density == pytest.approx(sum(c.density * f for c, f in m.components))
    assert m.N == pytest.approx(sum(c.N * f for c, f in m.components))
    assert m.N * const.m_proton_in_g == pytest.approx(m.density, rel=0.015)


def test_air_is_air():
    assert dt.Air.density == pytest.approx(1.225e-3, rel=1e-3)
    assert dt.radiation_length(dt.Air) == pytest.approx(36.6, rel=0.02)   # PDG, g/cm^2


def test_gas_density_follows_the_pressure():
    assert dt.GAr_10bar.N / dt.GAr_5bar.N == pytest.approx(2.0, rel=0.02)
    twice = dt.GAr_5bar.scaled(2.0)
    assert twice.density == pytest.approx(2 * dt.GAr_5bar.density)
    assert twice.N == pytest.approx(2 * dt.GAr_5bar.N)
    assert (twice.Z, twice.A, twice.X0) == (dt.GAr_5bar.Z, dt.GAr_5bar.A, dt.GAr_5bar.X0)


def test_dominant_nucleus_of_a_mixture_is_one_of_its_nuclei():
    """The Z and A of a mixture are volume-fraction sums and are not a nucleus.

    Thin graphite foils and silicon in air average to Z < 1. Dividing the
    nucleon density by that A once inflated a nuclei density by 21x.
    """
    mix = dt.CompositMaterial([[dt.graphite, 0.04], [dt.Si, 0.003]])
    assert mix.Z < 1 and mix.A < 1
    nucleus = dt.dominant_nucleus(mix)
    assert nucleus is dt.graphite
    assert dt.nuclei_density(mix) == pytest.approx(mix.N / 12)
    assert dt.nuclei_density(mix) < mix.N


def test_a_pure_material_is_its_own_nucleus():
    assert dt.dominant_nucleus(dt.W) is dt.W
    assert dt.nuclei_density(dt.W) == pytest.approx(dt.W.N / 184)


def test_unknown_material_lengths_are_nan_not_zero():
    assert np.isnan(dt.radiation_length(dt.WSi2))
    assert np.isnan(dt.interaction_length(dt.WSi2))
    assert dt.interaction_length(dt.Fe) == pytest.approx(132.1)


# ---------------------------------------------------------------------------
# Cylinder
# ---------------------------------------------------------------------------

R, L = 100.0, 500.0


@pytest.fixture
def cylinder():
    return dt.CylinderVolume(dt.GAr_5bar, radius=R, length=L, center=(0, 0, 1e4))


def test_cylinder_axial_chord_is_its_length(cylinder):
    t_entry, chord = cylinder.intersect(*_rays(((0, 0, 0), (0, 0, 1))))
    assert chord[0] == pytest.approx(L, rel=1e-12)
    assert t_entry[0] == pytest.approx(1e4 - L / 2, rel=1e-12)


def test_cylinder_oblique_chord_through_the_end_faces(cylinder):
    """A ray through the center at angle theta leaves by the end faces: L / cos(theta)."""
    tan = 0.1
    _, chord = cylinder.intersect(*_rays(((-1e4 * tan, 0, 0), (tan, 0, 1))))
    assert chord[0] == pytest.approx(L * np.hypot(1, tan), rel=1e-10)


def test_cylinder_transverse_chord_depends_on_the_impact_parameter(cylinder):
    b = np.array([0.0, 60.0, 99.0, 101.0])
    o = np.array([np.full(4, -1e3), b, np.full(4, 1e4)])
    d = np.array([np.ones(4), np.zeros(4), np.zeros(4)])
    _, chord = cylinder.intersect(o, d)
    expected = 2 * np.sqrt(np.clip(R**2 - b**2, 0, None))
    assert np.allclose(chord, expected, rtol=1e-10)
    assert chord[3] == 0.0


def test_cylinder_ray_from_inside_keeps_only_the_path_ahead(cylinder):
    t_entry, chord = cylinder.intersect(*_rays(((0, 0, 1e4 + 100), (0, 0, 1))))
    assert t_entry[0] == 0.0
    assert chord[0] == pytest.approx(L / 2 - 100)


def test_cylinder_is_missed_by_rays_pointing_away_or_passing_outside(cylinder):
    _, chord = cylinder.intersect(*_rays(((0, 0, 0), (0, 0, -1)),
                                         ((R + 1, 0, 0), (0, 0, 1)),
                                         ((0, 0, 0), (1, 0, 0))))
    assert np.all(chord == 0.0)


# ---------------------------------------------------------------------------
# Tube
# ---------------------------------------------------------------------------

@pytest.fixture
def tube():
    return dt.TubeVolume(dt.W, r_in=2.0, r_out=4.0, length=100.0, center=(0, 0, 50.0))


def test_tube_bore_is_empty_and_its_wall_is_not(tube):
    """An on-axis ray sees no material. That is the point of a beam pipe."""
    o, d = _rays(((0, 0, -1e3), (0, 0, 1)), ((3, 0, -1e3), (0, 0, 1)), ((5, 0, -1e3), (0, 0, 1)))
    _, chord = tube.intersect(o, d)
    assert np.allclose(chord, [0.0, 100.0, 0.0])


def test_tube_crossed_sideways_counts_both_walls(tube):
    _, chord = tube.intersect(*_rays(((-50, 0, 50), (1, 0, 0))))
    assert chord[0] == pytest.approx(2 * (4.0 - 2.0))


def test_tube_contains_only_its_wall(tube):
    inside = tube.contains(np.array([0.0, 3.0, 3.0, 5.0]), 0.0, np.array([50.0, 50.0, 150.0, 50.0]))
    assert list(inside) == [False, True, False, False]


def test_tube_needs_an_outer_radius_beyond_the_inner(tube):
    with pytest.raises(ValueError, match="r_out > r_in"):
        dt.TubeVolume(dt.W, r_in=4.0, r_out=2.0, length=10.0)


# ---------------------------------------------------------------------------
# Cone
# ---------------------------------------------------------------------------

def test_cone_axial_chord_spans_z0_to_z1():
    cone = dt.ConeVolume(dt.GAr_5bar, z0=1e4, z1=1e4 + 300.0, r0=50.0, r1=80.0)
    t_entry, chord = cone.intersect(*_rays(((0, 0, 0), (0, 0, 1))))
    assert chord[0] == pytest.approx(300.0, rel=1e-9)
    assert t_entry[0] == pytest.approx(1e4, rel=1e-9)


def test_cone_parallel_ray_enters_where_the_cone_reaches_it():
    """R(z) = 10 + z / 10 reaches a ray at r = 60 halfway along a 1000 cm cone."""
    cone = dt.ConeVolume(dt.GAr_5bar, z0=0.0, z1=1000.0, r0=10.0, r1=110.0)
    t_entry, chord = cone.intersect(*_rays(((60, 0, -100), (0, 0, 1)), ((120, 0, -100), (0, 0, 1))))
    assert chord[0] == pytest.approx(500.0, rel=1e-9)
    assert t_entry[0] == pytest.approx(600.0, rel=1e-9)
    assert chord[1] == 0.0


def test_cone_with_equal_radii_is_a_cylinder():
    """Two independent intersection algorithms must agree on random rays."""
    cyl = dt.CylinderVolume(dt.GAr_5bar, radius=R, length=L, center=(10, -20, 0))
    cone = dt.ConeVolume(dt.GAr_5bar, z0=-L / 2, z1=L / 2, r0=R, r1=R, center_xy=(10, -20))
    o, d = _random_rays(5000, scale=400.0)
    t_cyl, ch_cyl = cyl.intersect(o, d)
    t_cone, ch_cone = cone.intersect(o, d)
    assert (ch_cyl > 0).mean() > 0.05, "the sample should cross the volume"
    assert np.allclose(ch_cone, ch_cyl, rtol=1e-9, atol=1e-7)
    assert np.allclose(t_cone, t_cyl, rtol=1e-9, atol=1e-7)


def test_cone_chord_ends_lie_on_its_surface():
    cone = dt.ConeVolume(dt.GAr_5bar, z0=-200.0, z1=300.0, r0=40.0, r1=150.0)
    o, d = _random_rays(5000, scale=400.0, seed=1)
    t_entry, chord = cone.intersect(o, d)
    hit = chord > 1.0
    assert hit.mean() > 0.05
    for t, should_contain in ((t_entry + 0.5 * chord, True), (t_entry + chord + 1e-3, False)):
        p = o[:, hit] + t[hit] * d[:, hit]
        assert np.all(cone.contains(*p) == should_contain)


def test_cone_volume_limits():
    cylinder = dt.ConeVolume(dt.W, z0=0, z1=10, r0=3, r1=3)
    pointed = dt.ConeVolume(dt.W, z0=0, z1=10, r0=0, r1=3)
    assert cylinder.volume_cm3() == pytest.approx(np.pi * 9 * 10)
    assert pointed.volume_cm3() == pytest.approx(np.pi * 9 * 10 / 3)
    assert (pointed.length, pointed.radius) == (10.0, 3.0)
    assert pointed.radius_at(5.0) == pytest.approx(1.5)


@pytest.mark.parametrize("bad", [dict(z0=10, z1=0, r0=1, r1=1), dict(z0=0, z1=10, r0=-1, r1=1)])
def test_cone_rejects_inverted_or_negative_dimensions(bad):
    with pytest.raises(ValueError, match="need"):
        dt.ConeVolume(dt.W, **bad)


# ---------------------------------------------------------------------------
# Rays and flux binning
# ---------------------------------------------------------------------------

def test_sim_rays_are_decay_points_and_unit_directions(ray_sim):
    sim = ray_sim("numu", [10.0, 200.0], [[1, 2], [3, 4], [5, 6]], [[0, 3], [0, 0], [1, 4]])
    origin, direction = dt.sim_rays(sim)
    assert np.array_equal(np.array(origin), [[1, 2], [3, 4], [5, 6]])
    assert np.allclose(np.array(direction), [[0, 0.6], [0, 0], [1, 0.8]])


def test_bin_flux_conserves_the_flux_above_threshold():
    rng = np.random.default_rng(0)
    E = rng.uniform(1.0, 5000.0, 20_000)
    w = rng.uniform(0.0, 2.0, E.size)
    centers, W = dt.bin_flux(E, w, n_bins=40, E_min=20.0)
    assert W.sum() == pytest.approx(w[E >= 20.0].sum(), rel=1e-12)
    assert (W * centers).sum() == pytest.approx((w * E)[E >= 20.0].sum(), rel=1e-12)
    assert np.all(np.diff(centers) > 0) and centers[0] >= 20.0


# ---------------------------------------------------------------------------
# Interactions in a stack of volumes
# ---------------------------------------------------------------------------

SIGMA_THIN = 1e-36      # cm^2: optical depth 6e-10 through 10 m of hydrogen
SIGMA_THICK = 1e-26     # cm^2: optical depth 6


def _flat(sigma):
    return lambda E: sigma * np.ones_like(E)


@pytest.fixture
def hydrogen():
    """10 m of hydrogen at 1 g/cm^3, 2 m across, with its front face 1 km downstream."""
    return dt.uniform_hydrogen_cylinder(distance_cm=1e5, length_cm=1e3, diameter_cm=2e2)


@pytest.fixture
def axial(ray_sim):
    """One neutrino on the axis from the origin, of weight 5, born 2 ns after the crossing."""
    return ray_sim("numu", 100.0, (0, 0, 0), (0, 0, 1), w=5.0, t=2e-9)


def test_hydrogen_cylinder_has_avogadros_number_of_nucleons_per_gram(hydrogen):
    (vol,) = hydrogen.volumes
    assert vol.material.N == pytest.approx(const.NAvo, rel=0.01)
    assert (vol.radius, vol.length, vol.center[2]) == (100.0, 1000.0, 1e5 + 500.0)


def test_thin_target_rate_is_flux_times_column_times_sigma(hydrogen, axial):
    df = hydrogen.generate_interactions(axial, exposure=3.0, xsec=_flat(SIGMA_THIN))
    N = hydrogen.volumes[0].material.N
    assert len(df) == 1
    assert df.w[0] == pytest.approx(5.0 * 3.0 * N * 1e3 * SIGMA_THIN, rel=1e-8)
    assert df.attrs["total_interactions"] == pytest.approx(df.w.sum())
    assert df.attrs["nuflavor"] == "numu"


def test_thick_target_rate_saturates(hydrogen, axial):
    df = hydrogen.generate_interactions(axial, xsec=_flat(SIGMA_THICK))
    tau = hydrogen.volumes[0].material.N * 1e3 * SIGMA_THICK
    assert tau > 5
    assert df.w[0] == pytest.approx(5.0 * -np.expm1(-tau), rel=1e-12)


def test_upstream_material_attenuates_the_flux(axial):
    """Two halves of a thick target: the second sees exp(-tau) of the flux,
    and together they absorb what the whole target does. The order in which
    the volumes are listed must not matter."""
    H = dt.Material(1.0, 1.008, 1, 1)
    up = dt.CylinderVolume(H, 100, 500, center=(0, 0, 1e5 + 250), name="up")
    down = dt.CylinderVolume(H, 100, 500, center=(0, 0, 1e5 + 750), name="down")
    df = dt.VolumeStack([down, up]).generate_interactions(axial, xsec=_flat(SIGMA_THICK))
    w = df.set_index("volume").w
    tau = H.N * 500 * SIGMA_THICK
    assert w["up"] == pytest.approx(5.0 * -np.expm1(-tau), rel=1e-12)
    assert w["down"] == pytest.approx(5.0 * np.exp(-tau) * -np.expm1(-tau), rel=1e-12)
    assert w.sum() == pytest.approx(5.0 * -np.expm1(-2 * tau), rel=1e-12)


def test_vertices_are_uniform_along_a_thin_chord(hydrogen, ray_sim):
    sim = ray_sim("numu", np.full(20_000, 100.0), (0, 0, 0), (0, 0, 1), t=2e-9)
    df = hydrogen.generate_interactions(sim, xsec=_flat(SIGMA_THIN))
    depth = df.z - 1e5
    assert depth.min() >= 0 and depth.max() <= 1e3
    assert np.all(df.x == 0) and np.all(df.y == 0) and np.all(df.uz == 1)
    assert depth.mean() == pytest.approx(500.0, rel=0.02)
    assert depth.std() == pytest.approx(1e3 / np.sqrt(12), rel=0.02)
    # the vertex time is the decay time plus the neutrino time of flight
    assert np.allclose(df.t_bunchx, 2e-9 + df.z / const.c_LIGHT, rtol=1e-12)


def test_vertices_pile_up_at_the_front_of_a_thick_target(hydrogen, ray_sim):
    sim = ray_sim("numu", np.full(20_000, 100.0), (0, 0, 0), (0, 0, 1))
    df = hydrogen.generate_interactions(sim, xsec=_flat(SIGMA_THICK))
    interaction_length = 1.0 / (hydrogen.volumes[0].material.N * SIGMA_THICK)
    assert (df.z - 1e5).mean() == pytest.approx(interaction_length, rel=0.05)


def test_default_cross_section_is_the_mint_total(hydrogen, axial):
    df = hydrogen.generate_interactions(axial)
    N = hydrogen.volumes[0].material.N
    sigma = xsecs.total_xsecs["numu"](np.array([100.0]))[0]
    assert df.w[0] == pytest.approx(5.0 * N * 1e3 * sigma, rel=1e-6)


def test_rays_that_miss_give_an_empty_table(hydrogen, ray_sim):
    sim = ray_sim("numu", 100.0, (500, 0, 0), (0, 0, 1))
    df = hydrogen.generate_interactions(sim, xsec=_flat(SIGMA_THIN))
    assert len(df) == 0 and "w" in df.columns
    assert df.attrs["total_interactions"] == 0.0


def test_interactions_need_a_cross_section_and_a_placed_sample(hydrogen, ray_sim):
    with pytest.raises(ValueError, match="No default total cross section"):
        hydrogen.generate_interactions(ray_sim("nutau", 100.0, (0, 0, 0), (0, 0, 1)))

    class Unplaced:
        nuflavor = "numu"

    with pytest.raises(RuntimeError, match="place_muons_on_lattice"):
        hydrogen.generate_interactions(Unplaced())
