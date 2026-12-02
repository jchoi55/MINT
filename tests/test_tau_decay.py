"""Handing GENIE taus to TAUOLA (mint.tau_decay).

TAUOLA++ is not available on CI, so the driver is replaced by a script that
decays every tau to a muon and two neutrinos. What is tested is everything
around it: which taus are exported and with which helicity, how the daughters
are read back, and when a cached result is reused.
"""

import os
import stat
import textwrap

import numpy as np
import pytest

from mint import tau_decay as td


def _daughters(rows):
    """The dict ``read_daughters`` returns, from (iev, pdg) pairs."""
    iev, pdg = np.array(rows, dtype=int).reshape(-1, 2).T
    zeros = np.zeros(iev.size)
    return {"iev": iev, "pdg": pdg, "px": zeros, "py": zeros, "pz": zeros, "E": zeros}


# ---------------------------------------------------------------------------
# Reading and summarizing daughters
# ---------------------------------------------------------------------------

def test_output_files_sit_next_to_the_gst_file(tmp_path):
    paths = td.output_paths("/data/run/nutau.gst.root")
    assert paths == {"taus": "/data/run/nutau.taus.txt",
                     "daughters": "/data/run/nutau.tau_daughters.txt",
                     "log": "/data/run/nutau.tauola.log"}
    elsewhere = td.output_paths("/data/run/nutau.gst.root", out_dir=str(tmp_path))
    assert elsewhere["taus"] == str(tmp_path / "nutau.taus.txt")


def test_daughters_read_back_as_typed_columns(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("# iev pdg px py pz E\n7 13 0.1 0.2 30.0 30.1\n7 -14 0.0 0.1 5.0 5.0\n")
    d = td.read_daughters(path)
    assert set(d) == set(td.DAUGHTER_COLUMNS)
    assert d["iev"].dtype.kind == "i" and list(d["iev"]) == [7, 7]
    assert list(d["pdg"]) == [13, -14]
    assert np.allclose(d["E"], [30.1, 5.0])


@pytest.mark.filterwarnings("ignore:.*input contained no data:UserWarning")
def test_a_sample_without_taus_reads_back_empty(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("# iev pdg px py pz E\n")
    d = td.read_daughters(path)
    assert all(d[name].size == 0 for name in td.DAUGHTER_COLUMNS)
    assert td.decay_summary(d) == {"n_tau": 0, "mu": 0.0, "e": 0.0, "hadronic": 0.0}


def test_decay_summary_classifies_each_tau_once():
    """Four taus: one to a muon, one to an electron, two hadronic."""
    daughters = _daughters([(1, 13), (1, -14), (1, 16),
                            (2, -11), (2, 12), (2, -16),
                            (5, -211), (5, 111), (5, 16),
                            (9, 211), (9, -211), (9, -211), (9, 16)])
    assert td.decay_summary(daughters) == {"n_tau": 4, "mu": 0.25, "e": 0.25, "hadronic": 0.5}


# ---------------------------------------------------------------------------
# Exporting taus and running the driver
# ---------------------------------------------------------------------------

@pytest.fixture
def gst_file(tmp_path, uproot):
    """A gst file with a tau-, a tau+, and a muon as primary leptons."""
    path = tmp_path / "nutau.gst.root"
    with uproot.recreate(path) as f:
        f["gst"] = {
            "iev": np.array([0, 1, 2], dtype=np.int32),
            "fspl": np.array([15, -15, 13], dtype=np.int32),
            "El": np.array([100.0, 200.0, 300.0]),
            "pxl": np.array([1.0, 2.0, 3.0]),
            "pyl": np.array([0.0, 0.0, 0.0]),
            "pzl": np.array([99.0, 199.0, 299.0]),
        }
    return path


@pytest.fixture
def fake_driver(tmp_path, monkeypatch):
    """A stand-in for the TAUOLA driver. Returns the file that logs its calls."""
    calls = tmp_path / "driver_calls.txt"
    driver = tmp_path / "tau_decay"
    driver.write_text(textwrap.dedent(f"""\
        #!/bin/sh
        # usage: tau_decay taus.txt daughters.txt seed
        echo "$3" >> "{calls}"
        grep -v '^#' "$1" | while read iev pdg rest; do
            echo "$iev 13 0 0 1 1"; echo "$iev -14 0 0 1 1"; echo "$iev 16 0 0 1 1"
        done > "$2"
        echo "$(grep -vc '^#' "$1") taus decayed"
        """))
    driver.chmod(driver.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(td, "DRIVER", str(driver))
    return calls


def test_only_taus_are_exported_with_the_helicity_genie_assigns(gst_file, tmp_path):
    """tau- is left-handed (-1) and tau+ right-handed (+1). The muon stays behind."""
    out = tmp_path / "taus.txt"
    assert td.export_taus(gst_file, out) == 2
    iev, pdg, px, py, pz, E, helicity = np.loadtxt(out).T
    assert list(iev) == [0, 1] and list(pdg) == [15, -15]
    assert list(helicity) == [-1.0, 1.0]
    assert np.allclose(E, [100.0, 200.0]) and np.allclose(pz, [99.0, 199.0])


def test_decays_run_once_and_are_reused(gst_file, fake_driver, capsys):
    first = td.decay_taus(gst_file, seed=11)
    assert "2 taus -> 2 taus decayed" in capsys.readouterr().out
    assert sorted(set(first["iev"])) == [0, 1]
    assert td.decay_summary(first) == {"n_tau": 2, "mu": 1.0, "e": 0.0, "hadronic": 0.0}

    again = td.decay_taus(gst_file, seed=11)
    assert np.array_equal(again["pdg"], first["pdg"])
    assert fake_driver.read_text().split() == ["11"], "the cached daughters were reused"


def test_decays_rerun_when_forced_or_when_the_sample_is_newer(gst_file, fake_driver):
    td.decay_taus(gst_file, seed=1)
    td.decay_taus(gst_file, seed=2, force=True)
    assert fake_driver.read_text().split() == ["1", "2"]

    # A regenerated gst file has new taus: stale daughters would be matched to
    # the wrong events by number.
    daughters = td.output_paths(gst_file)["daughters"]
    newer = os.path.getmtime(daughters) + 10
    os.utime(gst_file, (newer, newer))
    td.decay_taus(gst_file, seed=3)
    assert fake_driver.read_text().split() == ["1", "2", "3"]
