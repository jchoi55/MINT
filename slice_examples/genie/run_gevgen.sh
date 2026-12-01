#!/usr/bin/env bash
# Generate GENIE events for the neutrino slice through MAIA.
#
#   slice_examples/genie/run_gevgen.sh -f FLUX.gsimple.root [-n N] [-j J] [-o OUTDIR]
#
# Runs J independent gevgen_fnal jobs of N events each (different seeds and
# run numbers), then converts each to the flat gst format with gntpc.
# Outputs, per job k: OUTDIR/slice.<k>.ghep.root, slice.<k>.gst.root, logs/.
#
# Normalization: the flux weights are neutrinos per year and the ntuple
# declares protons = 1, so the "POT" GENIE stores as the weight of each
# gtree is the exposure in years that job represents. A sample of jobs has
#   rate [events/yr] = (total events) / (sum of POT over jobs).
#
# Checks: GENIE estimates the longest path through each material from a scan
# of flux rays (-S). If a later ray sees a longer one, its interaction
# probability exceeds the scale and GENIE logs "Negative no-interaction
# probability"; the events would then be biased. Logs are kept at the laconic
# level so that error is visible, and the script fails if it appears.
#
# Options:
#   -f FILE   gsimple flux file (from make_flux.py)                 [required]
#   -n N      events per job                                         [100]
#   -j J      parallel jobs                                          [4]
#   -o DIR    output directory                                       [genie_events]
#   -S N      flux rays for the max-path-length scan                 [100000]
#   -r R      run number of the first job (later jobs R+1, ...)      [100]

set -euo pipefail

GENIE_SETUP="${GENIE_SETUP:-$HOME/Development/genie/setup-genie.sh}"
GENIE_HE_DATA="${GENIE_HE_DATA:-$HOME/Development/genie/data/genie_he_data}"
SPLINES="${SPLINES:-$HOME/Development/genie/data/genie_xsec/GHE19_00a_00_000-k55-e5000-MAIA/gxspl-MAIA.xml}"
TUNE="GHE19_00a_00_000"
HERE="$(cd "$(dirname "$0")" && pwd)"
GDML="${GDML:-$HERE/../MAIA_v0.gdml}"

FLUX=""; NEV=100; JOBS=4; OUTDIR="genie_events"; NSCAN=100000; RUN0=100
while [ $# -gt 0 ]; do
    case "$1" in
        -f) FLUX="$2"; shift 2 ;;
        -n) NEV="$2"; shift 2 ;;
        -j) JOBS="$2"; shift 2 ;;
        -o) OUTDIR="$2"; shift 2 ;;
        -S) NSCAN="$2"; shift 2 ;;
        -r) RUN0="$2"; shift 2 ;;
        -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
done
[ -n "$FLUX" ] || { echo "need -f FLUX.gsimple.root" >&2; exit 1; }
# the geometry may be supplied gzipped; GENIE needs it uncompressed
[ -f "$GDML" ] || [ ! -f "$GDML.gz" ] || gunzip -k "$GDML.gz"
FLUX="$(cd "$(dirname "$FLUX")" && pwd)/$(basename "$FLUX")"
GDML="$(cd "$(dirname "$GDML")" && pwd)/$(basename "$GDML")"

set +u
source "$GENIE_SETUP" >/dev/null
source "$GENIE_HE_DATA/setup_genie_he_data.sh"
set -u
for f in "$FLUX" "$GDML" "$SPLINES"; do
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done

mkdir -p "$OUTDIR/logs"
cd "$OUTDIR"
echo "$JOBS jobs x $NEV events, flux $(basename "$FLUX") -> $(pwd)"

run_job() {
    local run=$1 log="logs/gevgen.$1.log"
    local t0=$SECONDS
    if ! gevgen_fnal -f "gsimple:$FLUX,DEFAULT" -g "$GDML" -L cm -D g_cm3 \
            -n "$NEV" -S "$NSCAN" -r "$run" --seed "$run" -o slice \
            --tune "$TUNE" --cross-sections "$SPLINES" \
            --message-thresholds Messenger_laconic.xml > "$log" 2>&1; then
        echo "  FAILED run $run, see $(pwd)/$log" >&2; return 1
    fi
    if grep -q "Negative no-interaction probability" "$log"; then
        echo "  run $run: path-length scale exceeded (raise -S), see $log" >&2; return 1
    fi
    # gst conversion needs the local gNtpConv.cxx patch for GHE19's lepton
    # processes (see README); without it gntpc aborts on the first such event
    if ! gntpc -i "slice.$run.ghep.root" -f gst -o "slice.$run.gst.root" \
            --message-thresholds Messenger_whisper.xml > "logs/gntpc.$run.log" 2>&1; then
        rm -f "slice.$run.gst.root"
        echo "  run $run: gntpc failed, see $(pwd)/logs/gntpc.$run.log" >&2; return 1
    fi
    echo "  run $run: $(grep -o 'Normalization for generated sample: *[0-9.e+-]*' "$log" \
          | awk '{print $NF}') yr, $(( SECONDS - t0 )) s"
}
export -f run_job
export FLUX GDML NEV NSCAN TUNE SPLINES

seq "$RUN0" $(( RUN0 + JOBS - 1 )) | xargs -P "$JOBS" -I{} bash -c 'run_job {}'
echo "done: $(ls slice.*.gst.root | wc -l | tr -d ' ') gst files in $(pwd)"
