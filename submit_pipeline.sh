#!/bin/bash
# =============================================================================
# submit_pipeline.sh -- submit COxTAS2 investigations in the order given, chained with
# SLURM dependencies, each followed by its plotter. Run it on the cluster:
#
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 9 10       # investigation 9, then investigation 10
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh            # investigations 1 -> 2 -> 3 -> 4
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 1 4        # any subset, in the order given
#   V_COTA=0.0525 bash .../submit_pipeline.sh 1 2 3 4            # one-off V_CoTa without editing canonical_params.py
#   DRYRUN=1 bash .../submit_pipeline.sh 5 1 2 3 4               # show what would be submitted
#   NOPLOT=1 bash ...                                            # compute jobs only
#   DEP=afterok bash ...                                         # see "Chaining" below
#
# Investigation N lives in investigations/investigationN/ (what each one does: investigations/README.md).
# Its scripts import canonical_params.py from the repository root; t_perp, V_CoTa and the dressed
# mu_Co come from there. sbatch passes the environment to the jobs, so V_COTA=... reaches every
# script and plotter, and every output folder name carries the value.
#
# Chaining: each step starts when the previous step has ENDED (default DEP=afterany: even if a
# task failed -- the investigations do not need each other's output; the chain keeps the group under
# the 300-CPU limit). With DEP=afterok the next step starts only if every task of the previous one
# succeeded, otherwise it stays pending (scancel it). Investigations 5 and 6 submit their AMR and
# ARPES parts together, investigation 9 its L = 30 and L = 36 parts; the next step waits for the first
# (main) part only, and each plotter waits for all parts of its own step (afterany) and runs alongside the next step.
#
#   N  sbatch file(s) in investigations/investigationN/   resources
#   1  investigation1_ablation_AMR.sbatch                 14 tasks x 17 CPUs = 238 CPUs, 60 GB/task
#   2  investigation2_ablation_ARPES.sbatch                9 tasks x  5 CPUs =  45 CPUs, 32 GB/task
#   3  investigation3_ARPES_hz.sbatch                      9 tasks x  5 CPUs =  45 CPUs, 32 GB/task
#   4  investigation4_tperp_scan.sbatch                   11 tasks x 17 CPUs = 187 CPUs, 60 GB/task
#   5  investigation5_Vscan_AMR.sbatch                     8 tasks x 17 CPUs = 136 CPUs, 60 GB/task
#      investigation5_Vscan_ARPES.sbatch                   8 tasks x  5 CPUs =  40 CPUs, 32 GB/task  (together 176)
#   6  investigation6_dressedCo_AMR.sbatch                 6 tasks x 17 CPUs = 102 CPUs, 60 GB/task
#      investigation6_dressedCo_ARPES.sbatch               1 task  x  5 CPUs =   5 CPUs, 32 GB       (together 107)
#   7  investigation7_hscan_AMR.sbatch                    12 tasks x 17 CPUs = 204 CPUs, 60 GB/task
#   8  investigation8_construction_AMR.sbatch             15 tasks x 17 CPUs = 255 CPUs, 60 GB/task
#   9  investigation9_ripples_AMR.sbatch                  16 tasks x 17 CPUs = 272 CPUs, 60 GB/task
#      investigation9_ripples_AMR_L36.sbatch               2 tasks x 10 CPUs =  20 CPUs, 60 GB/task  (together 292)
#  10  investigation10_canting_series_AMR.sbatch           8 tasks x 17 CPUs = 136 CPUs, 60 GB/task
#  11  investigation11_Jco_scan_ARPES.sbatch               8 tasks x  4 CPUs =  32 CPUs, 16 GB/task
#  12  investigation12_tCo_Jco_scan_ARPES.sbatch          15 tasks x  4 CPUs =  60 CPUs, 16 GB/task  (INV12_MU=fixed: mu_Co held)
#      investigation12_Jcanon.sbatch                       5 tasks x  4 CPUs =  20 CPUs, 16 GB/task  (together 80)
#  12w investigation12_Jcanon_wide.sbatch                  5 tasks x  4 CPUs =  20 CPUs, 16 GB/task  (plot: investigation12_summaries.sbatch)
#   Plotter of investigation N: investigationN_plot.sbatch (1 CPU, 16-20 GB).
# =============================================================================
set -euo pipefail

WORKDIR=/home/amsalda/Co3rd_Ta_S2
INV=investigations
DEP="${DEP:-afterany}"

compute_sbatch() {   # one or more sbatch files per investigation (relative to WORKDIR), space-separated
    local d="$INV/investigation$1"
    case "$1" in
        1) echo "$d/investigation1_ablation_AMR.sbatch" ;;
        2) echo "$d/investigation2_ablation_ARPES.sbatch" ;;
        3) echo "$d/investigation3_ARPES_hz.sbatch" ;;
        4) echo "$d/investigation4_tperp_scan.sbatch" ;;
        5) echo "$d/investigation5_Vscan_AMR.sbatch $d/investigation5_Vscan_ARPES.sbatch" ;;
        6) echo "$d/investigation6_dressedCo_AMR.sbatch $d/investigation6_dressedCo_ARPES.sbatch" ;;
        7) echo "$d/investigation7_hscan_AMR.sbatch" ;;
        8) echo "$d/investigation8_construction_AMR.sbatch" ;;
        9) echo "$d/investigation9_ripples_AMR.sbatch $d/investigation9_ripples_AMR_L36.sbatch" ;;
        10) echo "$d/investigation10_canting_series_AMR.sbatch" ;;
        11) echo "$d/investigation11_Jco_scan_ARPES.sbatch" ;;
        12) echo "$d/investigation12_tCo_Jco_scan_ARPES.sbatch $d/investigation12_Jcanon.sbatch" ;;
        12w) echo "$INV/investigation12/investigation12_Jcanon_wide.sbatch" ;;   # wide t_Co scan at canonical J_Co only
        *) return 1 ;;
    esac
}

plot_sbatch() {
    case "$1" in
        12w) echo "$INV/investigation12/investigation12_summaries.sbatch" ;;   # Summary_DoubleVHS PDF only
        *) echo "$INV/investigation$1/investigation$1_plot.sbatch" ;;
    esac
}

submit() {   # submit <dependency or empty> <sbatch file>  ->  prints the job ID
    local dep="$1" file="$2" out
    local args=(--parsable)
    [ -n "$dep" ] && args+=("--dependency=$dep")
    if [ -n "${DRYRUN:-}" ]; then
        echo "  [dry run] sbatch ${args[*]} $file" >&2
        echo "<$(basename "${file%.sbatch}")>"
        return
    fi
    out=$(sbatch "${args[@]}" "$file")
    echo "${out%%;*}"          # --parsable may print "jobid;cluster"
}

cd "$WORKDIR"
mkdir -p jobs

JOBS=("$@")
[ ${#JOBS[@]} -eq 0 ] && JOBS=(1 2 3 4)

# --- Check everything before submitting anything ---
[ -f canonical_params.py ] || { echo "Missing $WORKDIR/canonical_params.py -- deploy it first"; exit 1; }
for j in "${JOBS[@]}"; do
    sbs=$(compute_sbatch "$j") || { echo "Unknown investigation '$j' (valid: 1 2 3 4 5 6 7 8 9 10 11 12 12w)"; exit 1; }
    files=($sbs)
    [ -z "${NOPLOT:-}" ] && files+=("$(plot_sbatch "$j")")
    for f in "${files[@]}"; do
        [ -f "$f" ] || { echo "Missing $WORKDIR/$f -- deploy it first"; exit 1; }
        py=$(grep -o "$WORKDIR/[A-Za-z0-9_/]*\.py" "$f" | tail -n 1)
        [ -n "$py" ] && [ -f "$py" ] || { echo "Missing Python script for $f: ${py:-not found in sbatch}"; exit 1; }
    done
done

v_default=$(sed -n 's/^V_COTA_DEFAULT *= *\([0-9.eE+-]*\).*/\1/p' canonical_params.py)
echo "Canonical V_CoTa: ${V_COTA:-$v_default} eV$( [ -n "${V_COTA:-}" ] && echo ' (from the V_COTA environment variable)' || echo ' (canonical_params.py)')"
echo

# --- Submit in order ---
printf "%-7s %-42s %-14s %s\n" "Step" "sbatch file" "Job ID" "Waits for"
prev=""
for j in "${JOBS[@]}"; do
    dep=""
    [ -n "$prev" ] && dep="${DEP}:${prev}"
    ids=()
    for sb in $(compute_sbatch "$j"); do
        jid=$(submit "$dep" "$sb")
        ids+=("$jid")
        printf "%-7s %-42s %-14s %s\n" "Inv $j" "$(basename "$sb")" "$jid" "${dep:-nothing (starts now)}"
    done
    joined=$(IFS=:; echo "${ids[*]}")
    if [ -z "${NOPLOT:-}" ]; then
        psb=$(plot_sbatch "$j")
        pid=$(submit "afterany:${joined}" "$psb")
        printf "%-7s %-42s %-14s %s\n" "  plot" "$(basename "$psb")" "$pid" "afterany:${joined}"
    fi
    prev="${ids[0]}"   # the next step waits for the main (first) part only; its plotter waits for all parts
done

echo
echo "Logs: $WORKDIR/jobs/    Watch: squeue -u \$USER    Cancel one step and its dependents: scancel <JobID> ..."
if [ -z "${DRYRUN:-}" ]; then
    squeue -u "$USER" -o "%.14i %.18j %.9T %.22E" || true
fi
