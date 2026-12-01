"""Write the neutrino-slice flux as a GENIE gsimple ntuple for MAIA.

    source ~/Development/genie/setup-genie.sh
    python slice_examples/genie/make_flux.py --n-evals 4e5 -o slice_flux

writes slice_flux.flat.root (MINT's rays, flat) and slice_flux.gsimple.root
(what gevgen_fnal reads). Both beams and all four flavors go into one file.
Weights are neutrinos per year, so gevgen_fnal's "POT" is one year:

    gevgen_fnal -f gsimple:slice_flux.gsimple.root,DEFAULT \\
        -g slice_examples/MAIA_v0.gdml -L cm -D g_cm3 -e 1e-9 \\
        --tune GHE19_00a_00_000 --cross-sections <gxspl-MAIA.xml> -o slice

(-e is the exposure in years; GENIE also takes -n for a number of events.)
Needs mint-muc[genie] for the flat file, and ROOT + GENIE for the conversion.
"""

import argparse
import gzip
import shutil
from pathlib import Path

import numpy as np

import mint
from mint import genie_flux as gf

HERE = Path(__file__).resolve().parent

p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
p.add_argument("--n-evals", type=float, default=4e5, help="vegas evaluations per beam")
p.add_argument("--gdml", default=HERE.parent / "MAIA_v0.gdml")
p.add_argument("-o", "--out", default="slice_flux", help="output file prefix")
p.add_argument("--no-gsimple", action="store_true", help="only write the flat file")
p.add_argument("--no-beam-dynamics", action="store_true",
               help="put every muon on the ideal closed orbit (no divergence, "
                    "envelope or momentum spread)")
args = p.parse_args()

gdml = Path(args.gdml)
if not gdml.exists() and gdml.with_suffix(".gdml.gz").exists():
    # the geometry may be supplied gzipped; GENIE needs it uncompressed
    with gzip.open(gdml.with_suffix(".gdml.gz"), "rb") as src, open(gdml, "wb") as dst:
        shutil.copyfileobj(src, dst)
    print(f"decompressed {gdml}")
box = gf.gdml_world_box(gdml)
ring, sims, ipy = mint.beams.both_beams(n_evals=args.n_evals,
                                        beam_dynamics=not args.no_beam_dynamics)
print(f"beam dynamics {'off' if args.no_beam_dynamics else 'on'}")
table = gf.flux_table(sims.values(), exposure=ipy, box=box)

n_rays = sum(s.weights.size for s in sims.values())
print(f"{table['E'].size} of {n_rays} rays enter the {2 * box[1][0] / 100:.0f} m world box")
for pdg in np.unique(table["pdg"]):
    m = table["pdg"] == pdg
    print(f"  {pdg:4d}: {m.sum():7d} rays, {table['wgt'][m].sum():.3e} nu/yr")

flat = gf.write_flat(f"{args.out}.flat.root", table, exposure_label="years")
print(f"wrote {flat}")
if not args.no_gsimple:
    print(f"wrote {gf.to_gsimple(flat, f'{args.out}.gsimple.root')}")
