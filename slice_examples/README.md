# The neutrino slice through the collider detector

Neutrinos from muon decays near the interaction point cross the collider
detector itself. We refer to this flux as the neutrino slice (Bojorquez-Lopez,
Hostert, Argüelles, and Liu, PRL **135**, 091803, arXiv:2412.14115). This
folder computes it with MINT at two levels of detail:

1. MINT volumes ([`neutrino_slice.ipynb`](neutrino_slice.ipynb)). The detector
   is a set of coaxial MINT volumes (`muc_detector.py`). Rates are flux times
   column density times MINT cross sections. Fast, needs only `mint`.
2. GENIE events ([`genie/`](genie/README.md)). MINT writes the rays as a GENIE
   flux ntuple (`mint.genie_flux`). GENIE then traces them through the full
   MAIA geometry (`MAIA_v0.gdml`, not distributed, see below) and generates
   final states with the GHE19_00a tune. Needs ROOT and GENIE.

| Path | Contents |
| --- | --- |
| [`neutrino_slice.ipynb`](neutrino_slice.ipynb) | Material map, column density against angle, rates by subdetector, the flux map at z = −6 m, timing and pseudorapidity, beamline shielding, and a comparison with the 3 TeV PRL rates (Sec. 9, see its caveat) |
| `muc_detector.py` | The MAIA/CLICdet-style detector as MINT volumes: W nozzle, ECAL, HCAL, solenoid, muon system. Lengths in cm, IP at the origin |
| `plots/` | Figures written by `neutrino_slice.ipynb` |
| `MAIA_v0.gdml` | MAIA geometry for GENIE (43 MB). Not in the repository: obtain it from [GEOMETRY SOURCE AND VERSION] and place it here, plain or gzipped |
| [`genie/`](genie/README.md) | Splines, flux, event generation, and analysis with GENIE; its README documents the full chain, tune, and validation |

Run the notebooks from the folder they live in, so that local imports and
`plots/` resolve:

```bash
cd slice_examples
jupyter lab
```

Both levels use the 10 TeV hybrid IR v0.6 lattice (`mc_10tev_hybrid_v06`) by
default. The slice geometry depends on where the bends sit relative to the IP,
so other IR designs move and repopulate it.

## Known limitations

* `muc_detector.py` omits the muon-system corner (r = 446.1 to 645 cm,
  |z| = 417.9 to 563.8 cm, 1.57 kt of Fe). Muon-system rates from the MINT
  volumes are therefore O(10%) low. The GENIE chain uses the full GDML and is
  not affected.
* The MINT-volume rates are interaction rates on the material, with no
  resolution or efficiency.
* The GDML world ends at |z| = 30 m, so the GENIE events include no material
  beyond it.
