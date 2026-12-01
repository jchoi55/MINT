"""Export MINT neutrino rays as a GENIE flux ntuple.

GENIE's ``GSimpleNtpFlux`` driver (the ``gsimple:`` flux of ``gevgen_fnal``)
reads one entry per neutrino ray: flavor, four-momentum, a starting point and
time, and a weight. This module builds those entries from placed MINT
simulations, so GENIE can generate events in a full detector geometry (GDML)
with MINT's flux.

Three layers, so that only the last needs GENIE:

1. :func:`flux_table` -- pure numpy. Moves each ray's start to where it enters
   the geometry's world box (or keeps the decay point if the muon decayed
   inside it) and drops the rays that never enter.
2. :func:`write_flat` -- writes the table as a flat ROOT tree. Needs
   ``uproot``, the optional extra: ``pip install "mint-muc[genie]"``.
3. :func:`to_gsimple` -- converts the flat tree into the ``GSimpleNtpEntry``
   objects GENIE reads, by running a ROOT macro shipped with MINT. Needs ROOT
   and a GENIE installation (``$GENIE`` set), neither of which pip provides.

::

    import mint
    from mint import genie_flux as gf

    ring, sims, ipy = mint.beams.both_beams()
    box = gf.gdml_world_box("MAIA_v0.gdml")
    table = gf.flux_table(sims.values(), exposure=ipy, box=box)
    gf.write_flat("mint_flux.root", table, exposure_label="years")
    gf.to_gsimple("mint_flux.root", "mint_gsimple.root")

    # gevgen_fnal -f gsimple:mint_gsimple.root -g MAIA_v0.gdml -L cm -e 1 ...
    # (-e is in units of the exposure passed here: one year above)

Conventions
-----------
* Weights are ``sim.weights * exposure``, i.e. neutrinos per exposure unit for
  each ray, exactly as in the rate calculations elsewhere in MINT. The ntuple
  declares ``protons = 1``, so GENIE's "POT" is one exposure unit.
* Positions are written in meters and times in seconds, the units GENIE's
  flux interface uses; ``gevgen_fnal -L cm`` converts to the geometry's units.
* Times are relative to the bunch crossing at the IP: the muon decay time
  (``sim.mutimes_to_bunchx``) plus the path from the decay point to the ray
  start over c, the same convention as the event tables in
  :mod:`mint.detector_tools`.
"""

import shutil
import subprocess
import xml.etree.ElementTree as ET
from importlib.resources import files
from pathlib import Path

import numpy as np

from mint import const

#: PDG codes for MINT's flavor labels.
PDG = {"nue": 12, "nuebar": -12, "numu": 14, "numubar": -14,
       "nutau": 16, "nutaubar": -16}

_CM_PER_UNIT = {"mm": 0.1, "cm": 1.0, "m": 100.0, "km": 1.0e5}

#: The macro :func:`to_gsimple` runs, shipped as package data.
GSIMPLE_MACRO = files("mint") / "genie_data" / "flat_to_gsimple.C"


def gdml_world_box(path):
    """The world volume of a GDML file as ``(center, half_size)`` [cm].

    Reads only the XML, so it needs neither ROOT nor GENIE. The world must be
    a ``<box>`` placed at the origin, which is how DD4hep and Geant4 export it.
    """
    root = ET.parse(path).getroot()
    world = root.find("setup/world").get("ref")
    volume = next(v for v in root.find("structure") if v.get("name") == world)
    solid_name = volume.find("solidref").get("ref")
    solid = next(s for s in root.find("solids") if s.get("name") == solid_name)
    if solid.tag != "box":
        raise ValueError(f"world solid {solid_name!r} is a <{solid.tag}>, not a <box>")
    scale = _CM_PER_UNIT[solid.get("lunit", "mm")]
    # GDML boxes give full lengths
    half = 0.5 * scale * np.array([float(solid.get(k)) for k in "xyz"])
    return np.zeros(3), half


def rays_into_box(origin, direction, box, margin=1.0):
    """Move rays to the point where they enter an axis-aligned box.

    Parameters
    ----------
    origin, direction : (3, N) arrays
        Ray start points [cm] and unit directions, as from
        :func:`mint.detector_tools.sim_rays`.
    box : (center, half_size)
        The box, as returned by :func:`gdml_world_box` [cm].
    margin : float
        Start this far [cm] before the entry face, so that GENIE begins the
        ray outside the world volume rather than on its boundary.

    Returns
    -------
    start : (3, M) array
        New ray start points [cm] for the M rays that enter the box.
    path : (M,) array
        Distance [cm] from the original origin to the new start (0 for rays
        whose origin is already inside the box).
    hit : (N,) bool array
        Which of the input rays enter the box.
    """
    origin = np.asarray(origin, float)
    direction = np.asarray(direction, float)
    center, half = (np.asarray(b, float).reshape(3, 1) for b in box)

    # slab method: entry and exit parameters along each axis
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (center - half - origin) / direction
        t2 = (center + half - origin) / direction
    lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
    # a ray parallel to a slab is inside it for all t, or never
    parallel = direction == 0
    inside_slab = np.abs(origin - center) <= half
    lo = np.where(parallel, np.where(inside_slab, -np.inf, np.inf), lo)
    hi = np.where(parallel, np.where(inside_slab, np.inf, -np.inf), hi)
    t_in = np.max(lo, axis=0)
    t_out = np.min(hi, axis=0)

    hit = (t_out > t_in) & (t_out > 0)
    path = np.maximum(t_in[hit] - margin, 0.0)
    start = origin[:, hit] + path * direction[:, hit]
    return start, path, hit


def flux_table(sims, exposure=1.0, box=None, margin=1.0):
    """GSimpleNtp entries for the rays of one or more placed simulations.

    Parameters
    ----------
    sims : iterable of MuDecaySimulator
        Placed simulations, one flavor each (e.g. ``both_beams()[1].values()``).
    exposure : float
        Multiplies ``sim.weights``; with ``injections_per_year`` the weights
        are neutrinos per year.
    box : (center, half_size), optional
        Keep only rays entering this box [cm] and start them at its face
        (see :func:`rays_into_box`). Without it, rays start at the decay point.

    Returns
    -------
    dict of arrays
        ``pdg``, ``E``, ``px``, ``py``, ``pz`` [GeV], ``vtxx``, ``vtxy``,
        ``vtxz`` [m], ``vtxt`` [s], ``dist`` [m, decay point to ray start],
        and ``wgt`` [neutrinos per exposure unit].
    """
    from mint.detector_tools import sim_rays

    cols = {k: [] for k in ("pdg", "E", "px", "py", "pz", "vtxx", "vtxy",
                            "vtxz", "vtxt", "dist", "wgt")}
    for sim in sims:
        o, d = (np.vstack(a) for a in sim_rays(sim))
        E = np.asarray(sim.pnu["E"], float)
        w = sim.weights.flatten() * exposure
        t = np.asarray(sim.mutimes_to_bunchx, float)

        if box is None:
            start, path, hit = o, np.zeros(E.size), np.ones(E.size, bool)
        else:
            start, path, hit = rays_into_box(o, d, box, margin=margin)

        cols["pdg"].append(np.full(hit.sum(), PDG[sim.nuflavor], np.int32))
        cols["E"].append(E[hit])
        for k, i in (("px", 0), ("py", 1), ("pz", 2)):
            cols[k].append(E[hit] * d[i, hit])
        for k, i in (("vtxx", 0), ("vtxy", 1), ("vtxz", 2)):
            cols[k].append(start[i] / 100.0)
        cols["vtxt"].append(t[hit] + path / const.c_LIGHT)
        cols["dist"].append(path / 100.0)
        cols["wgt"].append(w[hit])

    return {k: np.concatenate(v) for k, v in cols.items()}


def _require_uproot():
    try:
        import uproot
    except ImportError as err:
        raise ImportError(
            "writing GENIE flux files needs uproot: pip install \"mint-muc[genie]\""
        ) from err
    return uproot


def write_flat(path, table, exposure_label="exposure", shuffle=True, seed=0):
    """Write a :func:`flux_table` as a flat ROOT file.

    The file holds a ``mint_flux`` tree with one branch per column and a
    one-entry ``mint_meta`` tree with ``protons = 1``: the weights are per
    exposure unit, and ``exposure_label`` (e.g. ``"years"``) records which.
    Needs the optional extra ``mint-muc[genie]``.

    GENIE reads the entries in order, so a run that stops before cycling the
    whole file only sees its beginning. The table is ordered by flavor and by
    decay position, so the rows are shuffled (reproducibly, with ``seed``)
    unless ``shuffle=False``.
    """
    uproot = _require_uproot()
    path = Path(path)
    order = np.arange(len(table["E"]))
    if shuffle:
        order = np.random.default_rng(seed).permutation(order)
    with uproot.recreate(path) as f:
        f["mint_flux"] = {k: np.ascontiguousarray(v[order]) for k, v in table.items()}
        f["mint_meta"] = {"protons": np.array([1.0])}
        f["exposure_label"] = exposure_label
    return path


def to_gsimple(flat_path, out_path, root_exe="root", genie_dir=None):
    """Convert a :func:`write_flat` file into a GENIE ``gsimple`` flux file.

    Runs the shipped ROOT macro ``flat_to_gsimple.C``, which needs GENIE's
    flux library for the ``GSimpleNtpEntry`` and ``GSimpleNtpMeta`` classes.
    ROOT must be on the PATH and ``$GENIE`` set (or ``genie_dir`` given), as
    after sourcing GENIE's setup script.
    """
    import os

    exe = shutil.which(root_exe)
    if exe is None:
        raise RuntimeError(f"{root_exe!r} not found: converting to gsimple needs ROOT")
    env = dict(os.environ)
    if genie_dir is not None:
        env["GENIE"] = str(genie_dir)
    if not env.get("GENIE"):
        raise RuntimeError("$GENIE is not set: source your GENIE setup script first")
    # cling needs GENIE's headers to use the flux classes; they include log4cpp
    incs = [f"{env['GENIE']}/src", env.get("LOG4CPP_INC", ""), env.get("ROOT_INCLUDE_PATH", "")]
    env["ROOT_INCLUDE_PATH"] = ":".join(p for p in incs if p)
    # and the library itself, plus the libraries it links against
    libs = [f"{env['GENIE']}/lib", env.get("LOG4CPP_LIB", ""), env.get("LD_LIBRARY_PATH", "")]
    env["LD_LIBRARY_PATH"] = ":".join(p for p in libs if p)

    flat_path, out_path = Path(flat_path).resolve(), Path(out_path).resolve()
    call = f'{GSIMPLE_MACRO}("{flat_path}", "{out_path}")'
    res = subprocess.run([exe, "-l", "-b", "-q", call], env=env,
                         capture_output=True, text=True)
    if res.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"flat_to_gsimple.C failed:\n{res.stdout}\n{res.stderr}")
    return out_path
