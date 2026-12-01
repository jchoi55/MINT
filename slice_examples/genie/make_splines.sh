#!/usr/bin/env bash
# Build GENIE cross-section splines for the neutrino slice through MAIA.
#
#   slice_examples/genie/make_splines.sh [-j N] [-o OUTDIR] [--freenuc FILE]
#
# Tune GHE19_00a_00_000 (HEDIS at NLO + GLRES + HENuEl + PhotonRES/COH),
# 55 log-spaced knots up to 5000 GeV, all six flavors. This reproduces the
# Fermilab product genie_xsec v3_06_02 GHE1900a00000-k55-e5000 (see ../README),
# restricted to the nuclei that appear in MAIA_v0.gdml.
#
# Two stages, both parallel and both restartable (finished pieces are skipped):
#   1. free nucleons: one gmkspl job per (flavor, p/n). This is the expensive
#      part (hours), since HEDIS integrates its NLO structure functions with
#      VEGAS. It runs to 2*EMAX, for the reason given in stage 1 below.
#   2. nuclei: one job per target, seeded with the free-nucleon file. HEDIS
#      then builds each nucleus as Z sigma_p + N sigma_n; PhotonCOH is the
#      only real integral left (~15 min per target).
# The pieces are merged with gspladd into OUTDIR/gxspl-MAIA.xml.
#
# The Fermilab gxspl-NUsmall.xml itself has nuclear splines that drop to
# ~30% of Z sigma_p + N sigma_n at the 5000 GeV knot (free-nucleon input that
# ended at EMAX). Splines from this script do not.
#
# Prerequisites (outside the repository):
#   ~/Development/genie/setup-genie.sh          GENIE 3.06.02 environment
#   ~/Development/genie/data/genie_he_data      precomputed HEDIS NLO and photon
#                                               SF tables + NNPDF31sx PDF set
#                                               (github.com/nusense/genie_he_data)
# Without the precomputed NLO tables GENIE needs APFEL to build them.
#
# Options:
#   -j N           parallel jobs (default: number of cores minus 2)
#   -o OUTDIR      output directory (default below, outside the repository)
#   --freenuc FILE skip stage 1 and use these free-nucleon splines instead.
#                  They must extend past EMAX, so use
#                  $GENIE_HE_DATA/splines/GHE19_00a_00_000.xml (to 5.5e7 GeV),
#                  not the Fermilab gxspl-freenuc.xml (stops at 5000 GeV).

set -euo pipefail

GENIE_SETUP="${GENIE_SETUP:-$HOME/Development/genie/setup-genie.sh}"
GENIE_HE_DATA="${GENIE_HE_DATA:-$HOME/Development/genie/data/genie_he_data}"
TUNE="GHE19_00a_00_000"
NKNOTS=55
EMAX=5000
JOBS=$(( $(sysctl -n hw.ncpu 2>/dev/null || nproc) - 2 ))
OUTDIR="$HOME/Development/genie/data/genie_xsec/${TUNE}-k${NKNOTS}-e${EMAX}-MAIA"
FREENUC=""

NU_PDGS="12 -12 14 -14 16 -16"
FREE_NUCLEONS="1000010010 1000000010"     # proton, neutron

# Nuclei GENIE sees in MAIA_v0.gdml. GENIE's ROOTGeomAnalyzer takes
# A = round(molar mass) for each element, which is why Cu64, Ni59 and Br80
# appear. H1 is the free proton and is covered by stage 1. Regenerate this
# list if the geometry changes.
NUCLEI="1000040090 1000050110 1000060120 1000070140 1000080160 1000090190
        1000110230 1000130270 1000140280 1000170350 1000180400 1000260560
        1000280590 1000290640 1000350800 1000741840"

while [ $# -gt 0 ]; do
    case "$1" in
        -j) JOBS="$2"; shift 2 ;;
        -o) OUTDIR="$2"; shift 2 ;;
        --freenuc) FREENUC="$2"; shift 2 ;;
        -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done
[ "$JOBS" -ge 1 ] || JOBS=1
# the script works inside OUTDIR, so make the input path absolute first
[ -n "$FREENUC" ] && FREENUC="$(cd "$(dirname "$FREENUC")" && pwd)/$(basename "$FREENUC")"

# --- environment --------------------------------------------------------------
# setup-genie.sh echoes a summary and selects a G18 spline file; neither matters
# here, since the tune and the input splines are passed explicitly. Neither
# script is written for `set -u`.
set +u
source "$GENIE_SETUP" >/dev/null
source "$GENIE_HE_DATA/setup_genie_he_data.sh"
set -u

for d in "$HEDIS_SF_DATA_PATH/$TUNE" "$PHOTON_SF_DATA_PATH" \
         "$GENIE_HE_DATA/pdfs/NNPDF31sx_nlo_as_0118_LHCb_nf_6"; do
    [ -d "$d" ] || { echo "missing $d" >&2; exit 1; }
done

mkdir -p "$OUTDIR/pieces" "$OUTDIR/logs"
cd "$OUTDIR"
echo "tune $TUNE, $NKNOTS knots to $EMAX GeV, $JOBS jobs -> $OUTDIR"

# One gmkspl job. Arguments: name, nu list, target, input splines ("-" for
# none), [knots, max energy]. Writes pieces/<name>.xml only on success, so an
# interrupted run resumes.
run_gmkspl() {
    local name=$1 nu=$2 tgt=$3 input=${4#-} nknots=${5:-$NKNOTS} emax=${6:-$EMAX}
    local out="pieces/$name.xml" log="logs/$name.log"
    [ -s "$out" ] && { echo "  have $name"; return 0; }
    local extra=()
    [ -n "$input" ] && extra=(--input-cross-sections "$input" --no-copy)
    local t0=$SECONDS
    # a fixed seed per job, so the VEGAS integrals are reproducible
    local seed=$(printf '%s' "$name" | cksum | cut -d' ' -f1)
    if gmkspl -p "$nu" -t "$tgt" -n "$nknots" -e "$emax" --tune "$TUNE" \
              --seed "$seed" --message-thresholds Messenger_whisper.xml \
              ${extra[@]+"${extra[@]}"} -o "$out.tmp" >"$log" 2>&1; then
        mv "$out.tmp" "$out"
        echo "  done $name ($(( SECONDS - t0 )) s)"
    else
        echo "  FAILED $name, see $OUTDIR/$log" >&2
        return 1
    fi
}
export -f run_gmkspl
export NKNOTS EMAX TUNE

# --- stage 1: free nucleons ---------------------------------------------------
if [ -n "$FREENUC" ]; then
    # Keep only the free-nucleon splines. Some published files also carry
    # nuclear PhotonCOH splines, which gmkspl would then reuse instead of
    # computing, and --no-copy would drop from the output.
    awk '/<spline name=/ { skip = !($0 ~ /tgt:1000000010;/ || $0 ~ /tgt:1000010010;/) }
         !skip { print }
         /<\/spline>/ { skip = 0 }' "$FREENUC" > gxspl-freenuc.xml
    # The input must extend past EMAX. A nuclear spline is built by evaluating
    # the free-nucleon one at each knot, and GENIE returns 0 at the very last
    # knot, so a free-nucleon file ending at EMAX gives nuclei that fall
    # linearly to zero over the last knot interval.
    emax_in=$(grep -o '<E>[^<]*</E>' gxspl-freenuc.xml | sed 's/<[^>]*>//g' | sort -g | tail -1)
    if awk -v a="$emax_in" -v b="$EMAX" 'BEGIN { exit !(a <= b) }'; then
        echo "free-nucleon splines stop at $emax_in GeV; need > $EMAX" >&2
        exit 1
    fi
    echo "stage 1: using $FREENUC (to $emax_in GeV)"
else
    # Run to 2*EMAX with the stage-2 log spacing (knots start at the 100 GeV
    # HEDIS threshold), so stage 2 never evaluates the free-nucleon endpoint.
    emax_free=$(( 2 * EMAX ))
    nknots_free=$(awk -v n="$NKNOTS" -v e="$EMAX" \
        'BEGIN { printf "%d", (n - 1) * log(2 * e / 100) / log(e / 100) + 1.5 }')
    echo "stage 1: free nucleons, $nknots_free knots to $emax_free GeV"
    for nu in $NU_PDGS; do
        for tgt in $FREE_NUCLEONS; do
            echo "freenuc_${nu}_${tgt} $nu $tgt - $nknots_free $emax_free"
        done
    done | xargs -P "$JOBS" -L 1 bash -c 'run_gmkspl "$@"' _
    gspladd -f "$(ls pieces/freenuc_*.xml | paste -sd, -)" -o gxspl-freenuc.xml \
        > logs/gspladd_freenuc.log 2>&1
fi

# --- stage 2: nuclei ----------------------------------------------------------
# Finished nuclear pieces are reused on a rerun, which is only valid if they
# were built from the same free-nucleon splines.
stamp=$(cksum < gxspl-freenuc.xml)
if [ -f freenuc.cksum ] && [ "$(cat freenuc.cksum)" != "$stamp" ] && \
   ls pieces/nuc_*.xml >/dev/null 2>&1; then
    echo "pieces/ were built from different free-nucleon splines; use a new -o" >&2
    exit 1
fi
echo "$stamp" > freenuc.cksum
echo "stage 2: nuclei"
for tgt in $NUCLEI; do
    echo "nuc_${tgt} 12,-12,14,-14,16,-16 $tgt $OUTDIR/gxspl-freenuc.xml"
done | xargs -P "$JOBS" -L 1 bash -c 'run_gmkspl "$@"' _

# --- merge --------------------------------------------------------------------
gspladd -f "gxspl-freenuc.xml,$(ls pieces/nuc_*.xml | paste -sd, -)" \
        -o gxspl-MAIA.xml > logs/gspladd_all.log 2>&1
echo "wrote $OUTDIR/gxspl-MAIA.xml ($(grep -c '<spline ' gxspl-MAIA.xml) splines)"
