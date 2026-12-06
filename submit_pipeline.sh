#!/bin/bash
# =============================================================================
# submit_pipeline.sh -- submit the canonical COxTAS2 jobs in order, chained with
# SLURM dependencies, each followed by its plotter. Run it on the cluster:
#
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh            # Jobs 1 -> 2 -> 3 -> 4 (+ plotters)
#   bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh 1 4        # only Job 1 -> Job 4 (+ plotters)
#   DRYRUN=1 bash /home/amsalda/Co3rd_Ta_S2/submit_pipeline.sh   # show what would be submitted
#   NOPLOT=1 bash ...                                            # compute jobs only
#   DEP=afterok bash ...                                         # see "Chaining" below
#
# Chaining: each compute job waits until the previous compute job has ENDED
# (default DEP=afterany: it starts even if a task of the previous job failed,
# because the jobs do not need each other's output -- the chain only keeps the
# group under the 300-CPU limit). With DEP=afterok the next job starts only if
# every task of the previous job succeeded; otherwise it stays pending forever
# (cancel it with scancel). Each plotter waits for its own compute job
# (afterany) and runs alongside the next compute job.
#
#   Job 1  job1_ablation_spin.sbatch     14 tasks x 17 CPUs = 238 CPUs, 60 GB/task
#   Job 2  job2_ARPES_finite_h.sbatch     9 tasks x  5 CPUs =  45 CPUs, 32 GB/task
#   Job 3  job3_ARPES_finite_hz.sbatch    9 tasks x  5 CPUs =  45 CPUs, 32 GB/task
#   Job 4  job4_tperp_scan.sbatch        11 tasks x 17 CPUs = 187 CPUs, 60 GB/task
# =============================================================================
set -euo pipefail

WORKDIR=/home/amsalda/Co3rd_Ta_S2
DEP="${DEP:-afterany}"

compute_sbatch() {
    case "$1" in
        1) echo job1_ablation_spin.sbatch ;;
        2) echo job2_ARPES_finite_h.sbatch ;;
        3) echo job3_ARPES_finite_hz.sbatch ;;
        4) echo job4_tperp_scan.sbatch ;;
        *) return 1 ;;
    esac
}

plot_sbatch() {
    case "$1" in
        1) echo plot_job1.sbatch ;;
        2) echo plot_job2_ARPES.sbatch ;;
        3) echo plot_job3_ARPES_hz.sbatch ;;
        4) echo plot_job4_tperp_scan.sbatch ;;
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
for j in "${JOBS[@]}"; do
    sb=$(compute_sbatch "$j") || { echo "Unknown job '$j' (valid: 1 2 3 4)"; exit 1; }
    files=("$sb")
    [ -z "${NOPLOT:-}" ] && files+=("$(plot_sbatch "$j")")
    for f in "${files[@]}"; do
        [ -f "$f" ] || { echo "Missing $WORKDIR/$f -- deploy it first"; exit 1; }
        py=$(grep -o "$WORKDIR/[A-Za-z0-9_]*\.py" "$f" | tail -n 1)
        [ -n "$py" ] && [ -f "$py" ] || { echo "Missing Python script for $f: ${py:-not found in sbatch}"; exit 1; }
    done
done

# --- Submit in order ---
printf "%-7s %-30s %-14s %s\n" "Step" "sbatch file" "Job ID" "Waits for"
prev=""
for j in "${JOBS[@]}"; do
    sb=$(compute_sbatch "$j")
    dep=""
    [ -n "$prev" ] && dep="${DEP}:${prev}"
    jid=$(submit "$dep" "$sb")
    printf "%-7s %-30s %-14s %s\n" "Job $j" "$sb" "$jid" "${dep:-nothing (starts now)}"
    if [ -z "${NOPLOT:-}" ]; then
        psb=$(plot_sbatch "$j")
        pid=$(submit "afterany:${jid}" "$psb")
        printf "%-7s %-30s %-14s %s\n" "  plot" "$psb" "$pid" "afterany:${jid}"
    fi
    prev="$jid"
done

echo
echo "Logs: $WORKDIR/jobs/    Watch: squeue -u \$USER    Cancel one step and its dependents: scancel <JobID> ..."
if [ -z "${DRYRUN:-}" ]; then
    squeue -u "$USER" -o "%.14i %.18j %.9T %.22E" || true
fi
