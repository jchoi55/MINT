# The neutrino slice through MAIA

Neutrinos from muon decays near the interaction point (IP) cross the collider
detector itself. We refer to this flux as the neutrino slice (Bojorquez-Lopez,
Hostert, Argüelles, and Liu, PRL **135**, 091803, arXiv:2412.14115). This
folder generates the interactions it produces in the MAIA detector at a 10 TeV
muon collider: MINT provides the rays, and GENIE provides the cross sections,
the ray tracing through the MAIA geometry (`MAIA_v0.gdml`), and the final
states.

The result is 2.090 ± 0.009 (stat.) neutrino interactions per bunch crossing
in MAIA, 96.4% of them in the tungsten nozzles and 3.4% in the calorimeters.
[`analyze_genie_events.ipynb`](analyze_genie_events.ipynb) derives these
numbers and characterizes the events.

| Path | Contents |
| --- | --- |
| [`analyze_genie_events.ipynb`](analyze_genie_events.ipynb) | Rates by MAIA subdetector, the flux at the entrance face, vertex maps, muon decay points, energy and DIS kinematics, final states, timing, and the effect of beam dynamics |
| `slice_tools.py` | Reads the GENIE files and the GDML for the notebook: events and flux rays as DataFrames, and `MaiaGeometry`, which assigns a vertex to the top-level GDML volume that contains it |
| `make_splines.sh`, `make_flux.py`, `run_gevgen.sh` | The three steps that produce the events (see below) |
| `plots/` | Figures written by the notebook, in the MINT figure style (`mint.plot_tools`) |
| `MAIA_v0.gdml` | MAIA geometry (43 MB). Not in the repository: obtain it from [GEOMETRY SOURCE AND VERSION] and place it here, plain or gzipped (`MAIA_v0.gdml.gz` is decompressed on first use) |
| `output/` | Flux files and events. Not in the repository (1.7 GB for the samples below): regenerate them with the commands here |

The MAIA GDML is the only description of the detector used in this folder.
Run the notebook from this directory. The commands below are written for the
repository root.

## Chain at a glance

| Step | Tool | Input | Output |
| --- | --- | --- | --- |
| 1. Splines | `make_splines.sh` (`gmkspl`, `gspladd`) | genie_he_data free-nucleon splines, HEDIS and photon SF tables | `gxspl-MAIA.xml` |
| 2. Flux | `make_flux.py` (`mint.genie_flux`) | MINT simulation of both beams, GDML world box | `*.flat.root`, `*.gsimple.root` |
| 3. Events | `run_gevgen.sh` (`gevgen_fnal`, `gntpc`) | gsimple flux, GDML, splines | `slice.<run>.ghep.root`, `slice.<run>.gst.root` |
| 4. Analysis | `analyze_genie_events.ipynb` (`slice_tools.py`) | gst and ghep files, flat flux file, GDML | rates by subdetector, distributions, `plots/*.pdf` |

The scripts find GENIE and its data through four environment variables, with
defaults matching the installation described under Software:

| Variable | Default | Used by |
| --- | --- | --- |
| `GENIE_SETUP` | `~/Development/genie/setup-genie.sh` | `make_splines.sh`, `run_gevgen.sh` |
| `GENIE_HE_DATA` | `~/Development/genie/data/genie_he_data` | `make_splines.sh`, `run_gevgen.sh` |
| `SPLINES` | `~/Development/genie/data/genie_xsec/GHE19_00a_00_000-k55-e5000-MAIA/gxspl-MAIA.xml` | `run_gevgen.sh` |
| `GDML` | `MAIA_v0.gdml` in this folder | `run_gevgen.sh` |

Commands used for the test sample in `output/`:

```bash
source ~/Development/genie/setup-genie.sh
slice_examples/make_splines.sh \
    --freenuc ~/Development/genie/data/genie_he_data/splines/GHE19_00a_00_000.xml
python slice_examples/make_flux.py --n-evals 1e5 -o slice_examples/output/test_flux
slice_examples/run_gevgen.sh -f slice_examples/output/test_flux.gsimple.root \
    -n 100 -j 4 -o slice_examples/output/test_events
```

## Software

Tested with the versions below, on macOS.

| Component | Version | Notes |
| --- | --- | --- |
| GENIE Generator | 3.06.02 | `~/Development/genie/Generator-3.06.02`, built from source |
| ROOT | 6.40.02 | Homebrew |
| LHAPDF | 6.5.4 | Homebrew (davidchall/hep tap) |
| Pythia | 8.310 | Homebrew; GENIE built without Pythia 6 |
| log4cpp, libxml2, GSL | 1.1.6, 2.15.1, 2.8 | Homebrew |
| APFEL | 3.1.1 | installed, but GENIE is built with APFEL off (not needed, see below) |
| MINT | this repository | `mint.genie_flux`, extra `[genie]` |
| uproot | 5.5.1 | writes the flat flux file |

GENIE build options (`$GENIE/src/make/Make.config`): LHAPDF6 on, Pythia 8 on,
Pythia 6 off, APFEL off, flux and geometry drivers on, `GOPT_ENABLE_FNAL=YES`
(added for `gevgen_fnal`; the previous config is kept as `*.bak.prefnal`).
Because Pythia 6 is off, `~/Development/genie/config-pythia8` overrides the
hadronization and decay configurations with their Pythia 8 counterparts
through `$GXMLPATH`. The environment comes from
`~/Development/genie/setup-genie.sh`.

Local source patch: `$GENIE/src/Apps/gNtpConv.cxx` (original kept as
`gNtpConv.cxx.orig`). The gst writer of `gntpc` asserts that every event
without a struck nucleon is coherent, IMD, ν-e elastic, or one of a few other
types; the GHE19 lepton processes (GLRES, HENuEl, PhotonRES, PhotonCOH) are
missing from that list, so `gntpc -f gst` aborted on the first such event (6
of the 10 jobs of the 10k sample). The patch adds `IsGlashowResonance()`,
`IsPhotonResonance()`, and `IsPhotonCoherent()` to the assert. It changes no
event, only the check; `gntpc` was rebuilt alone.

## Physics model: tune GHE19_00a_00_000

GHE19_00a is GENIE's high-energy tune (Garcia et al., arXiv:1908.10077). Its
default generator list has 13 threads:

* HEDIS CC and NC: deep-inelastic scattering on nucleons with BGR18
  structure functions at NLO, computed with the `NNPDF31sx_nlo_as_0118_LHCb_nf_6`
  PDF set (NNPDF3.1 with small-x resummation and LHCb D-meson data), member 0.
  Phase space: Q² > 2.69 GeV², W > 2 GeV, x > 10⁻⁹. Hadronization with Pythia 8
  (`LeptoHadPythia8`).
* GLRES (4 channels): Glashow resonance on atomic electrons.
* HENuEl CC and NC: neutrino-electron scattering.
* PhotonRES (4 channels) and PhotonCOH: W production off the photon field of
  the nucleon and of the nucleus.

Assumptions that matter for the slice:

* Nuclei are built as σ_A = Z σ_p + N σ_n. There are no nuclear modifications
  of the PDFs (no shadowing or EMC effect) in the HEDIS cross sections.
* The HEDIS event chain has no hadron-transport step: final-state hadrons
  leave the nucleus without intranuclear re-interactions.
* The splines run from 100 GeV to 5000 GeV. Below 100 GeV GENIE has no cross
  section and the neutrinos never interact. In the test flux that is 3.5% of
  the neutrinos entering the geometry but only 0.08% of the rate (estimated
  with MINT's CC cross sections, scaled by 1.3 for NC). The beam endpoint is
  5 TeV, so nothing is lost at the top.
* PhotonRES requires the photon SF tables; both they and the HEDIS NLO tables
  are precomputed (genie_he_data). Computing them locally would need APFEL.

### Data products

| Product | Location | Source |
| --- | --- | --- |
| HEDIS NLO SF tables, photon SF tables, NNPDF31sx PDF set, free-nucleon splines (100 GeV to 5.5×10⁷ GeV) | `~/Development/genie/data/genie_he_data` | github.com/nusense/genie_he_data, commit `25ea060`, sparse checkout of the GHE19_00a parts |
| Fermilab spline product (reference only) | `~/Development/genie/data/genie_xsec/v3_06_02/NULL/GHE1900a00000-k55-e5000` | scisoft.fnal.gov `genie_xsec-3.06.02-noarch-GHE1900a00000-k55-e5000.tar.bz2` |
| MAIA splines used here | `~/Development/genie/data/genie_xsec/GHE19_00a_00_000-k55-e5000-MAIA/gxspl-MAIA.xml` | `make_splines.sh` |

## Step 1: cross-section splines

`gxspl-MAIA.xml` holds 7225 splines for six flavors on the free nucleons and
the 16 nuclei GENIE finds in `MAIA_v0.gdml`, at 55 log-spaced knots from
100 GeV to 5000 GeV.

* Targets. GENIE turns each GDML element into a target with
  A = round(molar mass), which is why Ni59, Cu64, and Br80 appear:
  H1, Be9, B11, C12, N14, O16, F19, Na23, Al27, Si28, Cl35, Ar40, Fe56, Ni59,
  Cu64, Br80, W184. The tungsten parts are W alloys (95% W with Ni and Cu at
  18 g/cm³, and 93% W with Ni and Fe at 17.8 g/cm³).
* Free nucleons come from genie_he_data. Computing them ourselves takes
  O(6 h) per (flavor, nucleon) job for HEDIS at NLO; the script can do it
  (stage 1) but we have not run it.
* Nuclear splines take about 15 min per target, mostly PhotonCOH.
* Validation. Below 5000 GeV our nuclear splines agree with the Fermilab
  `gxspl-NUsmall.xml` to 0.1% to 0.4%, the spread between the two free-nucleon
  sets. At the 5000 GeV knot the Fermilab nuclear splines are wrong: for C12
  they give 2.84×10⁻⁷ GeV⁻², against Z σ_p + N σ_n = 1.03×10⁻⁶ GeV⁻² from
  their own free-nucleon file. Their free-nucleon input ends exactly at
  5000 GeV and GENIE evaluates a spline to 0 at its last knot. We avoid this by
  using free-nucleon splines that extend past 5000 GeV, and the script refuses
  inputs that do not.

## Step 2: flux

`mint.genie_flux` turns placed MINT simulations into GENIE `GSimpleNtpEntry`
records.

* Beams: `mint.beams.both_beams` on the `mc_10tev_hybrid_v06` lattice,
  μ⁺ (ν̄_μ, ν_e, clockwise) and μ⁻ (ν_μ, ν̄_e, counter-clockwise), unpolarized,
  with beam dynamics. The test sample uses `n_evals = 1e5` per beam.
* Weights: `sim.weights × injections_per_year`, with
  injections_per_year = 5.02×10⁷ for this lattice. The weight of a ray is
  therefore neutrinos per year, as in MINT's own rate calculations.
* Geometry window: each ray starts 1 cm before it enters the GDML world box
  (60 m cube centered on the IP), or at the muon decay point if the muon
  decayed inside the box. Rays that never enter are dropped. In the test
  flux, 96404 of 374548 rays enter, about 3.2×10¹⁸ ν/yr per flavor.
* Units: positions in m, energies in GeV, times in s. The time of a ray is
  the muon decay time relative to the bunch crossing plus the path to the ray
  start over c. GENIE propagates it to the vertex, so the vertex time is
  +z/c for the μ⁺ beam and −z/c for the μ⁻ beam (test sample: median
  residual 3.5 ps, largest 0.15 ns).
* Rows are shuffled with a fixed seed, because GENIE reads the flux
  sequentially from a random starting entry.
* The flat file is converted with the ROOT macro
  `mint/genie_data/flat_to_gsimple.C`, which `mint.genie_flux.to_gsimple`
  runs. The metadata declares `protons = 1`.

## Step 3: events

`run_gevgen.sh` runs `gevgen_fnal` with
`-f gsimple:<file>,DEFAULT -g MAIA_v0.gdml -L cm -D g_cm3 -S 100000`, the tune
above, and `gxspl-MAIA.xml`, then converts each job with `gntpc -f gst`.

* Normalization. With weights in ν/yr and `protons = 1`, the "POT" GENIE
  stores as the weight of each `gtree` is the exposure, in years, that job
  represents. For a set of jobs, rate = (total events) / (Σ POT).
* Interaction probability. GENIE scales probabilities by the longest path
  through each material, estimated from 10⁵ flux rays (`-S`) times a safety
  factor of 1.1. If a later ray exceeds it, GENIE logs "Negative
  no-interaction probability" and the events are biased; the script checks
  every log for it.
* Speed: about 50 s of setup per job (splines, structure functions, path-length
  scan), then about 0.1 s per event. The four 100-event test jobs took 62 s each.
* Independent jobs use different seeds and run numbers and start at different
  entries of the flux file. A job reads about 130 flux entries per event, so
  large samples cycle the flux file; the flux statistics then limit the
  sample, not the number of events.

## Known limitations and open items

* Frame. MINT and the GDML both put the IP at the origin with z along the
  beam, and the vertices are consistent with it (vertex time follows ±z/c for
  the two beams, the slice appears at x < 0). MAIA is close to symmetric in x
  and z, so this check is weak against a mirrored geometry.
* gst has no flags for the GHE19 lepton processes. The notebook labels the
  non-DIS events with no struck nucleon as "lepton target or coherent"; they
  and W production on nucleons are 0.07% of the rate.
* The yoke of `MAIA_v0.gdml` contains no iron: its envelopes hold only the RPC
  layers (aluminum, glass, and gas in air). The yoke rate, 0.002 interactions
  per bunch crossing, is therefore a lower bound.
* The GDML world ends at |z| = 30 m. Material beyond it (beamline shielding,
  tunnel) is not in this simulation.
* A massless placeholder material in the GDML (Z = A = 0, used by assembly
  volumes) produces one harmless PDG error at startup.
* A warning about lower-energy neutrinos interacting more appears because
  GENIE tabulates probabilities slightly above the highest flux energy, where
  the summed spline is 0. It does not affect the events.
* Below 100 GeV and above 5000 GeV there are no interactions (see above).

## Samples

Rates per bunch crossing use 3.01×10¹¹ μ⁺μ⁻ crossings/yr at the IP:
MINT's full-injection convention follows each of the 5.02×10⁷ injections/yr
for 1/f_inj = 0.2 s, i.e. 5996 turns of the 10 km ring, with one crossing
per turn. They are averages over the injection cycle, over which the beam
intensity falls to e⁻¹·⁹ ≃ 15%.

| Sample | Flux | Beam dynamics | Events | Rate in MAIA [yr⁻¹] (stat.) | Per crossing | CC | In nozzle | On W | Flux read / size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `output/test_events` | `test_flux`, `--n-evals 1e5` (96404 rays) | on | 4 × 100 | (6.6 ± 0.3)×10¹¹ | 2.19 ± 0.11 | 72.5% | 94.5% | 89.5% | |
| `output/events_10k` | `flux_5e5`, `--n-evals 5e5` (483665 rays) | on | 10 × 1000 | (6.29 ± 0.06)×10¹¹ | 2.09 ± 0.02 | 75.4% | 96.1% | 91.5% | 1.4×10⁶ / 4.8×10⁵ |
| `output/events_50k` | `flux_2p5e6`, `--n-evals 2.5e6` (2423869 rays) | on | 10 × 5000 | (6.293 ± 0.028)×10¹¹ | 2.090 ± 0.009 | 74.6% | 96.4% | 91.9% | 8.0×10⁶ / 2.4×10⁶ |
| `output/events_50k_nobd` | `flux_2p5e6_nobd`, `--n-evals 2.5e6 --no-beam-dynamics` (2423244 rays) | off | 10 × 5000 | (1.385 ± 0.006)×10¹¹ | 0.460 ± 0.002 | 75.0% | 83.8% | 80.8% | 3.5×10⁷ / 2.4×10⁶ |

The beam-dynamics-on samples read their flux file about 3 times over; the
beam-dynamics-off sample, whose rays interact 4.5 times less often, about 15
times. The rate errors are statistical in the events only; the flux sampling
error is not included, and for the beam-dynamics-off sample it is the larger
one. A larger flux file (more `--n-evals`) is the way to reduce it.

Beam dynamics off removes 78% of the rate. The core (r < 10 cm) falls to 14%
of its value, while the slice is unchanged (ratio 0.997). The core rate comes
from the beam divergence and envelope sending rays into the 0.3 cm to 1.8 cm
nozzle bore walls; the slice comes from the bends, i.e. the geometry of the
orbit, which the optics do not change.

The 50k sample took 44 s for the flux and 84 s per 5000-event job (10 in
parallel). It contains 29 lepton-target or coherent events and 8 W-production events on
nucleons (PhotonRES), together 0.07% of the rate.
