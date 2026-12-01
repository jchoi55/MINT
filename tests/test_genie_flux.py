"""Exporting rays to GENIE (mint.genie_flux).

Only the parts that need neither ROOT nor GENIE are tested here: where rays
enter the geometry, and the table handed to GENIE. Writing the flat file needs
the optional extra (uproot) and is skipped without it.
"""

import numpy as np
import pytest

from mint import const
from mint import genie_flux as gf

BOX = (np.zeros(3), np.array([100.0, 100.0, 100.0]))


def rays(*pairs):
    """(3, N) origin and direction arrays from (origin, direction) pairs."""
    o = np.array([p[0] for p in pairs], float).T
    d = np.array([p[1] for p in pairs], float).T
    return o, d / np.linalg.norm(d, axis=0)


def test_ray_from_outside_starts_at_the_entry_face():
    o, d = rays(((0, 0, -1000), (0, 0, 1)))
    start, path, hit = gf.rays_into_box(o, d, BOX, margin=1.0)
    assert hit.all()
    np.testing.assert_allclose(start[:, 0], [0, 0, -101.0])
    assert path[0] == pytest.approx(899.0)


def test_ray_from_inside_keeps_its_origin():
    """A muon that decays inside the geometry: no material upstream of it."""
    o, d = rays(((10, -20, 30), (0.3, 0, -1)))
    start, path, hit = gf.rays_into_box(o, d, BOX)
    assert hit.all() and path[0] == 0
    np.testing.assert_allclose(start[:, 0], o[:, 0])


def test_rays_that_miss_or_point_away_are_dropped():
    o, d = rays(((0, 0, -1000), (0, 0, -1)),      # moving away
                ((500, 0, -1000), (0, 0, 1)),     # parallel, outside in x
                ((0, 0, -1000), (1, 0, 1)),       # oblique, passes beside
                ((0, 0, -1000), (0.05, 0, 1)))    # oblique, enters
    _, _, hit = gf.rays_into_box(o, d, BOX)
    np.testing.assert_array_equal(hit, [False, False, False, True])


def test_entry_point_is_on_the_box_surface():
    rng = np.random.default_rng(1)
    o = rng.uniform(-1000, 1000, (3, 2000))
    d = rng.normal(size=(3, 2000))
    d /= np.linalg.norm(d, axis=0)
    start, path, hit = gf.rays_into_box(o, d, BOX, margin=0.0)
    outside = np.any(np.abs(o[:, hit]) > 100, axis=0)
    on_face = np.isclose(np.max(np.abs(start[:, outside]), axis=0), 100.0)
    assert on_face.all()
    # and the start lies on the original ray
    np.testing.assert_allclose(start, o[:, hit] + path * d[:, hit], atol=1e-9)


class FakeSim:
    """The attributes of a placed MuDecaySimulator that flux_table reads."""

    def __init__(self, nuflavor, E, origin, direction, w, t):
        import vector
        self.nuflavor = nuflavor
        self.pnu = vector.array({"E": E, "px": E * direction[0],
                                 "py": E * direction[1], "pz": E * direction[2]})
        self.pos = vector.array({"x": origin[0], "y": origin[1], "z": origin[2]})
        self.weights = np.asarray(w, float)[:, None]
        self.mutimes_to_bunchx = np.asarray(t, float)


def test_flux_table_units_and_weights():
    o, d = rays(((0, 0, -1000), (0, 0, 1)), ((0, 0, -1000), (0, 0, -1)))
    sim = FakeSim("numubar", np.array([100.0, 200.0]), o, d,
                  w=[2.0, 3.0], t=[1e-9, 0.0])
    tab = gf.flux_table([sim], exposure=10.0, box=BOX, margin=1.0)

    assert tab["E"].size == 1, "the ray moving away never enters"
    assert tab["pdg"][0] == -14
    assert tab["wgt"][0] == pytest.approx(20.0)
    assert tab["vtxz"][0] == pytest.approx(-1.01), "positions are in meters"
    assert tab["dist"][0] == pytest.approx(8.99)
    assert tab["pz"][0] == pytest.approx(100.0)
    assert tab["vtxt"][0] == pytest.approx(1e-9 + 899.0 / const.c_LIGHT)


def test_gdml_world_box(tmp_path):
    gdml = tmp_path / "w.gdml"
    gdml.write_text(
        '<gdml><solids><box name="ws" x="6" y="4" z="8" lunit="m"/></solids>'
        '<structure><volume name="world"><solidref ref="ws"/></volume></structure>'
        '<setup name="default" version="1.0"><world ref="world"/></setup></gdml>')
    center, half = gf.gdml_world_box(gdml)
    np.testing.assert_allclose(half, [300, 200, 400])
    np.testing.assert_allclose(center, 0)


def test_write_flat_roundtrip(tmp_path):
    uproot = pytest.importorskip("uproot")
    o, d = rays(((0, 0, -1000), (0, 0, 1)))
    sim = FakeSim("nue", np.array([50.0]), o, d, w=[1.0], t=[0.0])
    tab = gf.flux_table([sim], exposure=1.0, box=BOX)
    path = gf.write_flat(tmp_path / "f.root", tab, exposure_label="years")
    with uproot.open(path) as f:
        back = f["mint_flux"].arrays(library="np")
        assert f["mint_meta"]["protons"].array(library="np")[0] == 1.0
    for k, v in tab.items():
        np.testing.assert_array_equal(back[k], v)


def test_write_flat_shuffles_rows_together(tmp_path):
    """GENIE reads entries in order, so flavors must not come in blocks; the
    shuffle must move whole rows, not columns independently."""
    uproot = pytest.importorskip("uproot")
    n = 200
    tab = {k: np.arange(n, dtype=float) for k in
           ("E", "px", "py", "pz", "vtxx", "vtxy", "vtxz", "vtxt", "dist", "wgt")}
    tab["pdg"] = np.repeat([-14, 12], n // 2).astype(np.int32)
    path = gf.write_flat(tmp_path / "f.root", tab)
    with uproot.open(path) as f:
        back = f["mint_flux"].arrays(library="np")
    assert not np.array_equal(back["E"], tab["E"])
    for k in tab:
        if k != "pdg":
            np.testing.assert_array_equal(back[k], back["E"])
    np.testing.assert_array_equal(back["pdg"], np.where(back["E"] < n // 2, -14, 12))
    assert set(back["pdg"][: n // 4]) == {-14, 12}
