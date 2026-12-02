"""The material between the IP and the detector (mint.beamline).

Secondary production upstream of the detector is proportional to the column
each neutrino crosses: tungsten shielding in the straight section, tunnel air,
rock, and the air gap in front of the face. The checks follow single rays whose
column is known, and sample vertices from profiles with known proportions.
"""

import numpy as np
import pytest

import mint
from mint import beamline as bl
from mint import detector_tools as dt

N_SEGMENTS = 36


@pytest.fixture(scope="module")
def det():
    return mint.detectors.benchmark


@pytest.fixture(scope="module")
def line(det, ring):
    """The benchmark beamline, with the shield bore cut to the lattice envelope."""
    return bl.Beamline(det, lattice=ring)


def _parallel_rays(x):
    """Rays along +z from the IP plane, at transverse offsets ``x`` [cm]."""
    x = np.atleast_1d(np.asarray(x, float))
    origin = np.array([x, 0 * x, 0 * x])
    direction = np.array([0 * x, 0 * x, 1 + 0 * x])
    return origin, direction


# ---------------------------------------------------------------------------
# Straight-section shield
# ---------------------------------------------------------------------------

def test_shield_segments_tile_the_straight(line):
    """A chain of tube segments from L* to the end of the straight, with no gap or overlap."""
    shield = line.shield
    assert shield.edges[0] == bl.L_STAR and shield.edges[-1] == bl.STRAIGHT_HALF_LENGTH
    assert np.all(np.diff(shield.edges) > 0)
    z0, z1 = shield.segment_bounds(both_sides=False)
    assert np.array_equal(z0, shield.edges[:-1]) and np.array_equal(z1, shield.edges[1:])


def test_shield_is_mirrored_about_the_ip(line):
    one_side = line.shield.volumes(both_sides=False)
    both = line.shield.volumes()
    assert len(one_side) == N_SEGMENTS and len(both) == 2 * N_SEGMENTS
    assert all(v.r_out > v.r_in > 0 for v in both)
    z = np.array([v.center[2] for v in both])
    assert np.allclose(z[N_SEGMENTS:], -z[:N_SEGMENTS])
    z0, z1 = line.shield.segment_bounds()
    assert np.allclose(z0[N_SEGMENTS:], -z1[:N_SEGMENTS])


def test_shield_bore_follows_the_beam_envelope(line):
    """The bore is cut to the 5 sigma beam and floored, so it never closes."""
    shield = line.shield
    assert np.all(shield.r_in >= shield.min_aperture)
    assert shield.r_in.max() > 2 * shield.min_aperture, "the envelope should open the bore"
    assert np.allclose(shield.r_out - shield.r_in, shield.t_wall)


def test_chicane_gets_the_thicker_dipole_shielding(line):
    shield = line.shield
    thick = shield.t_wall == bl.SHIELD_T_DIPOLE
    assert 0 < thick.sum() < N_SEGMENTS
    assert np.all(shield.t_wall[~thick] == bl.SHIELD_T_QUAD)
    lo, hi = shield.chicane_span
    assert bl.L_STAR < lo < hi < bl.STRAIGHT_HALF_LENGTH


def test_shield_without_a_lattice_is_a_uniform_tube():
    shield = bl.StraightSectionShield()
    assert np.all(shield.r_in == bl.MIN_APERTURE)
    assert np.all(shield.t_wall == bl.SHIELD_T_QUAD)
    assert shield.chicane_span is None and shield.material is dt.W


def test_ray_down_the_bore_sees_no_tungsten_and_a_ray_in_the_wall_does(line):
    shield = line.shield
    in_wall = shield.r_in[0] + 0.5 * shield.t_wall[0]
    origin, direction = _parallel_rays([0.0, in_wall])
    chord = shield.chord(origin, direction)
    assert chord[0] == 0.0
    # the ray stays in the wall of every segment whose wall covers its radius
    covered = (shield.r_in < in_wall) & (in_wall < shield.r_out)
    assert chord[1] == pytest.approx((np.diff(shield.edges) * covered).sum())
    per_segment = shield.segment_chords(origin, direction)
    assert per_segment.shape == (2, 2 * N_SEGMENTS)
    assert np.allclose(per_segment.sum(axis=1), chord)


# ---------------------------------------------------------------------------
# Bulk media
# ---------------------------------------------------------------------------

def test_bulk_slabs_run_from_the_straight_to_the_face(line, det):
    """Tunnel air, then rock from 250 m, then the air gap in front of the detector."""
    slabs = line.bulk_slabs()
    assert [name for *_, name in slabs] == ["tunnel air", "rock", "gap"]
    z0 = [s[0] for s in slabs]
    z1 = [s[1] for s in slabs]
    assert z0[0] == bl.STRAIGHT_HALF_LENGTH and z1[-1] == det.dist
    assert z0[1:] == z1[:-1], "the slabs are contiguous"
    assert z0[1] == bl.ROCK_START == det.rock_start
    assert z1[1] - z0[1] == det.rock_length()
    assert slabs[1][2] is det.rock


def test_detector_at_the_rock_start_has_no_rock_upstream(ring):
    near = bl.Beamline(mint.detectors.load("benchmark_250m"), lattice=None)
    assert [name for *_, name in near.bulk_slabs()] == ["tunnel air"]
    assert "rock" not in near.columns()


def test_on_axis_columns(line, det):
    """4.74 km of standard rock is 1.26e6 g/cm^2, against 10 g/cm^2 of air."""
    columns = line.columns()
    length, nucleons, grams = columns["rock"]
    assert length == det.rock_length()
    assert grams == pytest.approx(2.65 * length)
    assert nucleons == pytest.approx(det.rock.N * length)
    assert columns["tunnel air"][2] + columns["gap"][2] == pytest.approx(
        dt.Air.density * (det.rock_start - bl.STRAIGHT_HALF_LENGTH + det.gap))


# ---------------------------------------------------------------------------
# Material along a ray
# ---------------------------------------------------------------------------

def test_ray_columns_add_the_tungsten_to_the_bulk(line):
    in_wall = line.shield.r_in[0] + 0.5 * line.shield.t_wall[0]
    origin, direction = _parallel_rays([0.0, in_wall])
    nucleons, electrons, grams = line.ray_columns(origin, direction)
    bulk = line.columns().values()
    assert grams[0] == pytest.approx(sum(c[2] for c in bulk), rel=1e-12)
    assert nucleons[0] == pytest.approx(sum(c[1] for c in bulk), rel=1e-12)
    chord = line.shield.chord(origin, direction)[1]
    assert grams[1] - grams[0] == pytest.approx(dt.W.density * chord, rel=1e-9)
    assert nucleons[1] - nucleons[0] == pytest.approx(dt.W.N * chord, rel=1e-9)
    assert np.all((0.40 < electrons / nucleons) & (electrons / nucleons < 0.51))


def test_ray_profile_is_ordered_along_the_line_of_sight(line, det):
    origin, direction = _parallel_rays([0.0, 3.0, 6.0])
    profile = line.ray_profile(origin, direction)
    n_slab = 2 * N_SEGMENTS + 3
    assert profile["z0"].shape == profile["z1"].shape == (n_slab,)
    assert len(profile["names"]) == n_slab and profile["names"][-3:] == ["tunnel air", "rock", "gap"]
    for key in ("n_nuc", "n_e", "rho"):
        assert profile[key].shape == (3, n_slab)
        assert np.all(profile[key] >= 0)
    assert np.all(np.diff(profile["z0"]) > 0) and profile["z1"][-1] == det.dist
    assert np.all(profile["rho"] <= dt.W.density * (1 + 1e-9)), "no slab is denser than tungsten"


def test_far_side_shield_can_be_left_out(line):
    origin, direction = _parallel_rays([0.0])
    profile = line.ray_profile(origin, direction, both_sides=False)
    assert profile["z0"].size == N_SEGMENTS + 3 and profile["z0"].min() > 0


def test_material_downstream_of_a_vertex(line, det):
    origin, direction = _parallel_rays([0.0, 0.0, 0.0])
    profile = line.ray_profile(origin, direction)
    total = line.ray_columns(origin, direction)[2][0]
    one_meter_of_rock_left = det.dist - det.gap - 100.0
    z = np.array([0.0, one_meter_of_rock_left, det.dist])
    grammage, density, length = line.downstream_slabs(profile, z, det.dist)
    assert grammage.shape == density.shape == length.shape == profile["rho"].shape
    assert grammage[0].sum() == pytest.approx(total, rel=1e-12)
    assert grammage[1].sum() == pytest.approx(100.0 * 2.65 + det.gap * dt.Air.density)
    assert length[1].sum() == pytest.approx(100.0 + det.gap)
    assert grammage[2].sum() == 0.0


# ---------------------------------------------------------------------------
# Vertex sampling
# ---------------------------------------------------------------------------

def test_vertices_follow_the_column_of_each_slab():
    """Two slabs with columns 1 : 3 take 25% and 75% of the vertices, uniformly inside."""
    n = 40_000
    profile = dict(z0=np.array([0.0, 10.0]), z1=np.array([10.0, 20.0]),
                   n_nuc=np.tile([1.0, 3.0], (n, 1)), n_e=np.tile([4.0, 0.0], (n, 1)))
    z, column, slab = bl.Beamline.sample_vertices(profile, np.random.default_rng(0))
    assert np.all(column == 40.0)
    assert np.mean(slab == 1) == pytest.approx(0.75, abs=0.01)
    assert np.all((z >= profile["z0"][slab]) & (z <= profile["z1"][slab]))
    assert z[slab == 1].mean() == pytest.approx(15.0, abs=0.05)
    # sampled on the electron density instead, everything lands in the first slab
    z, column, slab = bl.Beamline.sample_vertices(profile, np.random.default_rng(0), on="n_e")
    assert np.all(slab == 0) and np.all(column == 40.0)


def test_vertices_of_axial_rays_are_in_the_rock(line, det):
    origin, direction = _parallel_rays(np.zeros(2000))
    profile = line.ray_profile(origin, direction)
    z, column, slab = line.sample_vertices(profile, np.random.default_rng(1))
    assert np.all(column == pytest.approx(line.ray_columns(origin, direction)[0][0]))
    names = np.array(profile["names"])[slab]
    assert np.mean(names == "rock") > 0.999
    assert z.min() >= det.rock_start and z.max() <= det.dist


# ---------------------------------------------------------------------------
# Flux-weighted profile and density map
# ---------------------------------------------------------------------------

def test_flux_weighted_profile_of_one_axial_ray_is_its_own_profile(line, det, ray_sim):
    sim = ray_sim("numu", [100.0, 100.0], [[0.0, 2 * det.radius], [0, 0], [0, 0]], (0, 0, 1),
                  w=[5.0, 7.0])
    weighted = line.flux_weighted_profile(sim, exposure=2.0)
    assert weighted["n_rays"] == 1, "the second ray misses the detector face"
    assert weighted["flux"] == 10.0
    length = weighted["z1"] - weighted["z0"]
    assert weighted["rho"] @ length == pytest.approx(sum(c[2] for c in line.columns().values()))


def test_flux_weighted_profile_of_the_beam_is_mostly_rock(line, beam):
    """The beam crosses the rock in full. The bore narrows along the straight,
    so part of the beam also crosses the tungsten, at the few-percent level in column."""
    _, sim, _ = beam
    weighted = line.flux_weighted_profile(sim)
    assert weighted["n_rays"] > 100
    grams = weighted["rho"] * (weighted["z1"] - weighted["z0"])
    names = np.array(weighted["names"])
    assert grams[names == "rock"].sum() == pytest.approx(line.columns()["rock"][2])
    shield = np.char.startswith(names, "shield")
    assert 0 < grams[shield].sum() < 0.1 * grams.sum()


def test_density_map_shows_bore_wall_air_and_rock(line, det):
    """rho(r, z): vacuum in the bore, tungsten in the wall, air beyond, then rock."""
    shield = line.shield
    k = 10
    z_seg = 0.5 * (shield.edges[k] + shield.edges[k + 1])
    r = np.array([0.5 * shield.r_in[k], shield.r_in[k] + 0.5 * shield.t_wall[k], 100.0])
    z = np.array([z_seg, 0.5 * (bl.STRAIGHT_HALF_LENGTH + det.rock_start), 3e5])
    rho = line.density_map(z, r)
    assert rho.shape == (r.size, z.size)
    assert np.allclose(rho[:, 0], [0.0, dt.W.density, dt.Air.density])
    assert np.allclose(rho[:, 1], dt.Air.density)
    assert np.allclose(rho[:, 2], det.rock.density)


def test_density_map_includes_the_detector(line, det):
    z = det.dist + np.array([-0.5 * det.gap, 250.0, 1500.0])
    rho = line.density_map(z, np.array([10.0]))[0]
    assert np.allclose(rho, [dt.Air.density, det.vertex_mat.density, det.gas.density])
