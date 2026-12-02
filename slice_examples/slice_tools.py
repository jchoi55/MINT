"""Tools for the neutrino-slice notebook: GENIE event files and the MAIA GDML.

    import slice_tools as st

    maia = st.MaiaGeometry("MAIA_v0.gdml")
    ev, years = st.load_events("output/events_50k")   # one row per interaction
    ev["region"] = maia.region(ev["x"], ev["y"], ev["z"])
    flux = st.load_flux(st.flux_file("output/events_50k"))

Lengths are in cm, times in ns, and energies in GeV, except the muon decay
points (``birth_*``), which are in m. Event weights ``w`` are interactions per
year and flux weights are neutrinos per year.

The geometry is read from the GDML alone. Each vertex is assigned to the
top-level MAIA volume that contains it (nozzle parts, trackers, solenoid, ECAL,
HCAL, yoke), so the regions are those of the geometry GENIE used.
"""

import gzip
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

C_CM_PER_NS = 29.9792458

FLAVOR_TEX = {12: r"$\nu_e$", -12: r"$\bar\nu_e$", 14: r"$\nu_\mu$", -14: r"$\bar\nu_\mu$",
              16: r"$\nu_\tau$", -16: r"$\bar\nu_\tau$"}
ELEMENT = {1: "H", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 13: "Al",
           14: "Si", 17: "Cl", 18: "Ar", 26: "Fe", 28: "Ni", 29: "Cu", 35: "Br", 74: "W"}

# ---------------------------------------------------------------------------
# GENIE events
# ---------------------------------------------------------------------------

_GST = ["neu", "Z", "A", "hitnuc", "cc", "dis", "wght", "Ev", "pzv", "El", "cthl",
        "x", "y", "Q2", "W", "vtxx", "vtxy", "vtxz", "vtxt", "fspl"]
_RAY = ["vtxx", "vtxy", "vtxz", "dist", "px", "py", "pz"]
_LEPTONS = [11, 12, 13, 14, 15, 16]


def load_events(event_dir):
    """Events of a ``run_gevgen.sh`` sample and the exposure they represent.

    Returns ``(events, years)``. ``events`` is a DataFrame with one row per
    interaction. ``years`` is the summed exposure of the jobs: the flux weights
    are neutrinos per year and the flux file declares one "proton" per unit
    weight, so the POT GENIE stores in each ``ghep`` file is an exposure in
    years. The events are unweighted, so each carries ``w = 1 / years``.

    The muon decay point comes from the flux ray ``gevgen_fnal`` copies into
    the ``simple`` branch of the ``ghep`` tree, in the order of the events.
    """
    import awkward as ak
    import uproot

    event_dir = Path(event_dir)
    frames, years = [], 0.0
    for gst in sorted(event_dir.glob("slice.*.gst.root")):
        ghep = gst.with_name(gst.name.replace(".gst.", ".ghep."))
        with uproot.open(ghep) as f:
            years += f["gtree"].member("fWeight")
            ray = f["gtree"].arrays([f"simple/{k}" for k in _RAY], library="np")
        with uproot.open(gst) as f:
            g = f["gst"].arrays(_GST, library="np")
            fs = f["gst"].arrays(["pdgf", "Ef"], library="ak")
        if len(g["Ev"]) != len(ray["simple/pz"]):
            raise ValueError(f"{gst.name} and {ghep.name} hold different numbers of events")
        if not np.all(g["wght"] == 1.0):
            raise ValueError(f"{gst.name}: expected unweighted events")

        df = pd.DataFrame({
            "run": int(gst.name.split(".")[1]),
            "pdg": g["neu"], "E": g["Ev"],
            "x": 100 * g["vtxx"], "y": 100 * g["vtxy"], "z": 100 * g["vtxz"],
            "t": 1e9 * g["vtxt"],
            "Z": g["Z"], "A": g["A"],
            "E_lep": g["El"],
            "theta_lep": np.arccos(np.clip(g["cthl"], -1, 1)),   # to the neutrino direction
            "x_bj": g["x"], "y_inel": g["y"], "Q2": g["Q2"], "W": g["W"],
        })
        df["r"] = np.hypot(df["x"], df["y"])
        # The mu+ beam (nubar_mu, nu_e) moves along +z at the IP, the mu- beam along -z.
        df["beam"] = np.where(np.isin(g["neu"], [-14, 12]), "mu+", "mu-")
        df["beam_sign"] = np.sign(g["pzv"])
        df["current"] = np.where(g["cc"] == 1, "CC", "NC")
        # gst has no flags for the lepton processes of GHE19 (GLRES, HENuEl,
        # PhotonRES, PhotonCOH): they are the non-DIS events.
        df["process"] = np.select(
            [g["dis"] == 1, g["hitnuc"] == 0, np.abs(g["fspl"]) == 24],
            ["DIS", "lepton target or coherent", "W production on a nucleon"], "other")
        # gst codes a free proton as tgt = 2212, but its Z and A columns are right.
        df["target"] = [f"{ELEMENT.get(z, z)}{a}" for z, a in zip(g["Z"], g["A"])]

        # Hadronic system: everything in the final state but leptons and photons.
        apdg = abs(fs["pdgf"])
        had = ~_isin(apdg, _LEPTONS) & (apdg != 22)
        df["E_had"] = ak.to_numpy(ak.sum(fs["Ef"][had], axis=1))
        df["n_charged"] = ak.to_numpy(ak.sum(_isin(apdg, [211, 321, 2212]), axis=1))

        p = np.sqrt(sum(ray[f"simple/p{c}"] ** 2 for c in "xyz"))
        for c in "xyz":   # decay point [m] = ray start - path * direction
            df[f"birth_{c}"] = ray[f"simple/vtx{c}"] - ray["simple/dist"] * ray[f"simple/p{c}"] / p
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"no slice.*.gst.root files in {event_dir}")
    ev = pd.concat(frames, ignore_index=True)
    ev["w"] = 1.0 / years
    return ev, years


def _isin(array, values):
    out = array == values[0]
    for v in values[1:]:
        out = out | (array == v)
    return out


def _gevgen_logs(event_dir):
    return sorted((Path(event_dir) / "logs").glob("gevgen.*.log"))


def flux_file(event_dir, kind="flat"):
    """The flux file a sample was generated from, as ``gevgen_fnal`` logged it.

    ``kind`` is ``"flat"`` (MINT's rays) or ``"gsimple"`` (what GENIE read). If
    the logged path no longer exists, the file is looked up by name next to
    the event directory.
    """
    log = _gevgen_logs(event_dir)[0].read_text()
    logged = Path(log.split("flux driver- file = ")[1].split(",")[0].strip())
    name = logged.name.replace(".gsimple.root", f".{kind}.root")
    for path in (logged.with_name(name), Path(event_dir).resolve().parent / name):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name} (logged as {logged})")


def flux_entries_read(event_dir):
    """Flux entries the jobs of a sample read, summed, from the gevgen logs."""
    return sum(int(line.split()[-1]) for log in _gevgen_logs(event_dir) for line in open(log)
               if "N of flux v read-in by flux driver" in line)


def load_flux(path):
    """The rays of a flat MINT flux file (``mint.genie_flux.write_flat``).

    Each ray starts where it enters the GDML world box, or at the muon decay
    point if that lies inside the box. Columns: start point ``x, y, z`` [cm],
    unit direction ``ux, uy, uz``, ``E`` [GeV], ``pdg``, ``beam``, the decay
    point ``birth_*`` [m], and the weight ``w`` [neutrinos/yr].
    """
    import uproot

    a = uproot.open(path)["mint_flux"].arrays(
        ["pdg", "E", "px", "py", "pz", "vtxx", "vtxy", "vtxz", "dist", "wgt"], library="np")
    p = np.sqrt(a["px"] ** 2 + a["py"] ** 2 + a["pz"] ** 2)
    fx = pd.DataFrame({"pdg": a["pdg"], "E": a["E"], "w": a["wgt"]})
    for c in "xyz":
        fx[f"u{c}"] = a[f"p{c}"] / p
        fx[c] = 100 * a[f"vtx{c}"]
        fx[f"birth_{c}"] = a[f"vtx{c}"] - a["dist"] * fx[f"u{c}"]
    fx["beam"] = np.where(np.isin(a["pdg"], [-14, 12]), "mu+", "mu-")
    return fx


def at_plane(fx, z_plane):
    """Where the rays of ``fx`` cross the plane ``z = z_plane`` [cm].

    Returns the rays that reach the plane, moving forward from their start
    point, with their crossing point in ``x_plane`` and ``y_plane`` [cm].
    """
    t = (z_plane - fx["z"]) / fx["uz"]
    out = fx[t > 0].copy()
    out["x_plane"] = out["x"] + t[t > 0] * out["ux"]
    out["y_plane"] = out["y"] + t[t > 0] * out["uy"]
    return out


# ---------------------------------------------------------------------------
# MAIA geometry from the GDML
# ---------------------------------------------------------------------------

_LUNIT = {"mm": 0.1, "cm": 1.0, "m": 100.0}
_AUNIT = {"deg": np.pi / 180, "rad": 1.0}

#: Top-level GDML volumes, grouped under the names used in the notebook.
REGION_OF_VOLUME = {
    "NozzleW_right": "nozzle W", "NozzleW_left": "nozzle W",
    "NozzleWCludding_right": "nozzle W cladding", "NozzleWCludding_left": "nozzle W cladding",
    "NozzleBCH_right": "nozzle BCH2", "NozzleBCH_left": "nozzle BCH2",
    "Vertex": "vertex detector", "OuterTrackers": "outer tracker", "Solenoid": "solenoid",
    "ECalBarrel_envelope": "ECAL barrel", "ECalEndcap_envelope": "ECAL endcap",
    "HCalBarrel_envelope": "HCAL barrel", "HCalEndcap_envelope": "HCAL endcap",
    "YokeBarrel_envelope": "yoke barrel", "YokeEndcap_envelope": "yoke endcap",
}
#: Vertices in none of those volumes: the inner tracker and beam pipe (GDML
#: assemblies, which have no solid of their own), or the air of the world box.
INNER, OUTSIDE = "inner tracker and beam pipe", "outside MAIA"


def ensure_gdml(path):
    """Path of the uncompressed GDML, decompressing ``<path>.gz`` if needed."""
    path = Path(path)
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():
        with gzip.open(gz, "rb") as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    if not path.exists():
        raise FileNotFoundError(f"{path}: the MAIA geometry is not distributed with MINT, "
                                "see README.md")
    return path


class MaiaGeometry:
    """Top-level volumes of the MAIA GDML, as point-in-solid tests.

    Only what the world volume directly contains is read: 15 solids (polycones,
    polyhedra, tubes, and subtractions of those) placed at the origin. That is
    enough to say which subdetector a vertex is in and to draw the detector in
    the (z, r) plane. The 12-sided barrels and endcaps are treated as polygons,
    not as circles.
    """

    def __init__(self, gdml):
        root = ET.parse(ensure_gdml(gdml)).getroot()
        self._solids = {s.get("name"): s for s in root.find("solids")}
        define = {d.get("name"): d for d in root.find("define")}
        volumes = {v.get("name"): v for v in root.find("structure")}
        world = volumes["world_volume"]
        box = self._solids[world.find("solidref").get("ref")]
        self.world_half = np.array([0.5 * float(box.get(k)) for k in "xyz"]) * _LUNIT[box.get("lunit", "mm")]

        self.volumes = {}       # GDML name -> (solid element, rotation about z [rad])
        for pv in world.findall("physvol"):
            name = pv.find("volumeref").get("ref")
            solidref = volumes[name].find("solidref")
            if solidref is None:
                continue        # an assembly: no solid of its own
            pos, rot = pv.find("positionref"), pv.find("rotationref")
            if pos is not None and any(float(define[pos.get("ref")].get(k, 0)) for k in "xyz"):
                raise NotImplementedError(f"{name} is not placed at the origin")
            rotz = 0.0
            if rot is not None:
                r = define[rot.get("ref")]
                if float(r.get("x", 0)) or float(r.get("y", 0)):
                    raise NotImplementedError(f"{name} is rotated out of the z axis")
                # GDML placements store the inverse rotation.
                rotz = -float(r.get("z", 0)) * _AUNIT[r.get("unit", "deg")]
            self.volumes[name] = (self._solids[solidref.get("ref")], rotz)
        missing = set(self.volumes) - set(REGION_OF_VOLUME)
        if missing:
            raise ValueError(f"unnamed top-level volumes in the GDML: {sorted(missing)}")
        # the outer tracker's bore bounds the inner tracker and beam pipe
        tube = self.volumes["OuterTrackers"][0]
        scale = _LUNIT[tube.get("lunit", "mm")]
        self._inner_r, self._inner_halfz = scale * float(tube.get("rmin")), 0.5 * scale * float(tube.get("z"))

    @property
    def regions(self):
        """Region names, in the order of the GDML."""
        return list(dict.fromkeys(REGION_OF_VOLUME[v] for v in self.volumes)) + [INNER, OUTSIDE]

    def inside(self, volume, x, y, z):
        """Whether the points [cm] are inside the named top-level GDML volume."""
        solid, rotz = self.volumes[volume]
        x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
        return self._inside(solid, np.hypot(x, y), np.arctan2(y, x) - rotz, z)

    def region(self, x, y, z):
        """Region name of each point [cm] (see :data:`REGION_OF_VOLUME`)."""
        x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
        inner = (np.hypot(x, y) < self._inner_r) & (np.abs(z) < self._inner_halfz)
        out = np.where(inner, INNER, OUTSIDE).astype(object)
        for volume in self.volumes:
            out[self.inside(volume, x, y, z)] = REGION_OF_VOLUME[volume]
        return out

    def rz_mask(self, region, z, r, phi=0.0):
        """Boolean map of a region on a (z, r) grid at azimuth ``phi``.

        ``ax.contour(z, r, mask.T, levels=[0.5])`` draws its outline.
        """
        Z, R = np.meshgrid(np.asarray(z, float), np.asarray(r, float), indexing="ij")
        x, y = R * np.cos(phi), R * np.sin(phi)
        mask = np.zeros(Z.shape, bool)
        for volume in self.volumes:
            if REGION_OF_VOLUME[volume] == region:
                mask |= self.inside(volume, x, y, Z)
        return mask

    # -- point-in-solid tests, in the solid's own frame (r, phi, z) ----------

    def _inside(self, s, r, phi, z):
        if s.tag == "subtraction":
            if any(c.tag not in ("first", "second") for c in s):
                raise NotImplementedError(f"{s.get('name')}: displaced subtraction")
            first, second = (self._solids[s.find(k).get("ref")] for k in ("first", "second"))
            return self._inside(first, r, phi, z) & ~self._inside(second, r, phi, z)
        scale = _LUNIT[s.get("lunit", "mm")]
        if s.tag == "tube":
            return ((r >= scale * float(s.get("rmin", 0))) & (r <= scale * float(s.get("rmax")))
                    & (np.abs(z) <= 0.5 * scale * float(s.get("z"))))
        if s.tag in ("polycone", "polyhedra"):
            if s.tag == "polyhedra":
                # rmin and rmax are distances to the flat sides: project the
                # radius on the normal of the nearest side.
                sector = 2 * np.pi / int(s.get("numsides"))
                phi0 = float(s.get("startphi", 0)) * _AUNIT[s.get("aunit", "rad")]
                r = r * np.cos(np.mod(phi - phi0, sector) - 0.5 * sector)
            planes = scale * np.array([[float(p.get(k)) for k in ("z", "rmin", "rmax")]
                                       for p in s.findall("zplane")])
            planes = planes[np.argsort(planes[:, 0], kind="stable")]
            inside = np.zeros(np.shape(z), bool)
            for (z0, lo0, hi0), (z1, lo1, hi1) in zip(planes[:-1], planes[1:]):
                if z1 <= z0:
                    continue        # a step in radius at fixed z
                f = (z - z0) / (z1 - z0)
                seg = (f >= 0) & (f <= 1)
                inside |= seg & (r >= lo0 + f * (lo1 - lo0)) & (r <= hi0 + f * (hi1 - hi0))
            return inside
        raise NotImplementedError(f"GDML solid <{s.tag}> ({s.get('name')})")
