#!/bin/bash
# =============================================================================
# submit_pipeline.sh -- submit COxTAS2 jobs in the order given, chained with
# SLURM dependencies, each followed by its plotter. Run it on the cluster:
#
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 5          # Job 5: V_CoTa scan (canonical mu_Co)
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 6          # Job 6: V_CoTa scan at fixed dressed Co level
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh            # Jobs 1 -> 2 -> 3 -> 4 at the canonical V
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 1 4        # any subset, in the order given
#   V_COTA=0.0525 MU_CO=<value> bash .../submit_pipeline.sh 1 2 3 4   # one-off V_CoTa (mu_Co depends on V: give both)
#   MU_CO=-0.124 bash .../submit_pipeline.sh 5                    # Job 5 at a fixed mu_Co = 2 t_Co (Luo et al. J = 0 value)
#   DRYRUN=1 bash .../submit_pipeline.sh 5 1 2 3 4               # show what would be submitted
#   NOPLOT=1 bash ...                                            # compute jobs only
#   DEP=afterok bash ...                                         # see "Chaining" below
#
# Canonical t_perp and V_CoTa come from canonical_params.py (V_CoTa provisional 0.07 eV until
# Job 5 fixes it). sbatch passes the environment to the jobs, so V_COTA=... reaches every
# script and plotter, and every output folder name carries the value.
#
# Chaining: each step starts when the previous step has ENDED (default DEP=afterany: even if a
# task failed -- the jobs do not need each other's output; the chain keeps the group under the
# 300-CPU limit). With DEP=afterok the next step starts only if every task of the previous one
# succeeded, otherwise it stays pending (scancel it). Jobs 5 and 6 submit their AMR and ARPES parts
# together; each plotter waits for its own job (afterany) and runs alongside the next step.
#
#   Job 1  job1_ablation_spin.sbatch     14 tasks x 17 CPUs = 238 CPUs, 60 GB/task
#   Job 2  job2_ARPES_finite_h.sbatch     9 tasks x  5 CPUs =  45 CPUs, 32 GB/task
#   Job 3  job3_ARPES_finite_hz.sbatch    9 tasks x  5 CPUs =  45 CPUs, 32 GB/task
#   Job 4  job4_tperp_scan.sbatch        11 tasks x 17 CPUs = 187 CPUs, 60 GB/task
#   Job 5  job5_Vscan_AMR.sbatch          8 tasks x 17 CPUs = 136 CPUs, 60 GB/task
#          job5_Vscan_ARPES.sbatch        8 tasks x  5 CPUs =  40 CPUs, 32 GB/task  (together 176)
#   Job 6  job6_dressedCo_AMR.sbatch      6 tasks x 17 CPUs = 102 CPUs, 60 GB/task
#          job6_dressedCo_ARPES.sbatch    6 tasks x  5 CPUs =  30 CPUs, 32 GB/task  (together 132)
# =============================================================================
set -euo pipefail

WORKDIR=/home/amsalda/Co3rd_Ta_S2
DEP="${DEP:-afterany}"

compute_sbatch() {   # one or more sbatch files per job, space-separated
    case "$1" in
        1) echo "job1_ablation_spin.sbatch" ;;
        2) echo "job2_ARPES_finite_h.sbatch" ;;
        3) echo "job3_ARPES_finite_hz.sbatch" ;;
        4) echo "job4_tperp_scan.sbatch" ;;
        5) echo "job5_Vscan_AMR.sbatch job5_Vscan_ARPES.sbatch" ;;
        6) echo "job6_dressedCo_AMR.sbatch job6_dressedCo_ARPES.sbatch" ;;
        *) return 1 ;;
    esac
}

plot_sbatch() {
    case "$1" in
        1) echo plot_job1.sbatch ;;
        2) echo plot_job2_ARPES.sbatch ;;
        3) echo plot_job3_ARPES_hz.sbatch ;;
        4) echo plot_job4_tperp_scan.sbatch ;;
        5) echo plot_job5_Vscan.sbatch ;;
        6) echo plot_job6_Vscan.sbatch ;;
    esac
}

submit() {   # submit <dependency or empty> <sbatch file>  ->  prints the job ID
    local dep="$1" file="$2" out
    local args=(--parsable)
    [ -n "$dep" ] && args+=("--dependency=$dep")
    if [ -n "${DRYRUN:-}" ]; then
        echo "  [dry run] sbatch ${args[*]} $file" >&2
        echo "<${file%.sbatch}>"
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
    sbs=$(compute_sbatch "$j") || { echo "Unknown job '$j' (valid: 1 2 3 4 5 6)"; exit 1; }
    [ "$j" = 6 ] && [ ! -f co_level.py ] && { echo "Missing $WORKDIR/co_level.py (needed by Job 6) -- deploy it first"; exit 1; }
    files=($sbs)
    [ -z "${NOPLOT:-}" ] && files+=("$(plot_sbatch "$j")")
    for f in "${files[@]}"; do
        [ -f "$f" ] || { echo "Missing $WORKDIR/$f -- deploy it first"; exit 1; }
        py=$(grep -o "$WORKDIR/[A-Za-z0-9_]*\.py" "$f" | tail -n 1)
        [ -n "$py" ] && [ -f "$py" ] || { echo "Missing Python script for $f: ${py:-not found in sbatch}"; exit 1; }
    done
done

v_default=$(sed -n 's/^V_COTA_DEFAULT *= *\([0-9.eE+-]*\).*/\1/p' canonical_params.py)
echo "Canonical V_CoTa for Jobs 1-4: ${V_COTA:-$v_default} eV$( [ -n "${V_COTA:-}" ] && echo ' (from the V_COTA environment variable)' || echo ' (canonical_params.py)')"
mu_default=$(sed -n 's/^MU_CO_DEFAULT *= *\([0-9.eE+-]*\).*/\1/p' canonical_params.py)
echo "Canonical mu_Co for Jobs 1-5: ${MU_CO:-$mu_default} eV$( [ -n "${MU_CO:-}" ] && echo ' (from the MU_CO environment variable)' || echo ' (canonical_params.py)'); t_Co and J_Co from canonical_params.py"
echo

# --- Submit in order ---
printf "%-7s %-30s %-14s %s\n" "Step" "sbatch file" "Job ID" "Waits for"
prev=""
for j in "${JOBS[@]}"; do
    dep=""
    [ -n "$prev" ] && dep="${DEP}:${prev}"
    ids=()
    for sb in $(compute_sbatch "$j"); do
        jid=$(submit "$dep" "$sb")
        ids+=("$jid")
        printf "%-7s %-30s %-14s %s\n" "Job $j" "$sb" "$jid" "${dep:-nothing (starts now)}"
    done
    joined=$(IFS=:; echo "${ids[*]}")
    if [ -z "${NOPLOT:-}" ]; then
        psb=$(plot_sbatch "$j")
        pid=$(submit "afterany:${joined}" "$psb")
        printf "%-7s %-30s %-14s %s\n" "  plot" "$psb" "$pid" "afterany:${joined}"
    fi
    prev="$joined"
done

echo
echo "Logs: $WORKDIR/jobs/    Watch: squeue -u \$USER    Cancel one step and its dependents: scancel <JobID> ..."
if [ -z "${DRYRUN:-}" ]; then
    squeue -u "$USER" -o "%.14i %.18j %.9T %.22E" || true
fi
