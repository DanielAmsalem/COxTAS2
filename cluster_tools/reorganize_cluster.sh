#!/bin/bash
# =============================================================================
# reorganize_cluster.sh -- bring /home/amsalda/Co3rd_Ta_S2 to the repo layout (decisions of 2026-12-10).
#
#   bash cluster_tools/reorganize_cluster.sh            # dry run: prints every move, changes nothing
#   APPLY=1 bash cluster_tools/reorganize_cluster.sh    # does the moves
#
# Only moves, never deletes. Every move is logged in _archive/2026-12-10/MOVES.tsv; _archive/2026-12-10/undo.sh
# puts everything back. Explicit lists, no wildcards. Refuses to apply while a job of yours runs FROM this folder
# (jobs of other projects are ignored), or if _archive/2026-12-10 already exists.
#
#   ARCHIVE    old top-level job*/plot_job* copies (now in investigations/), scratch folders bad*, old logs
#   COMPUTERS  cluster copies of top-level files that differ from the repo (main.py stays as it is);
#              upload the repo versions from PyCharm right after
#   RESULTS    results folders that are not from a Job / Investigation -> $RESULTS_DEST/
#   kept as they are: old/, Computers/ (apart from the files added), Functions/, test_verma_inversion.py, READ_ME.txt,
#              main.py, every job*/investigation* results folder, zfAMR_FC_results/, jobs/
# =============================================================================
set -uo pipefail
ROOT=/home/amsalda/Co3rd_Ta_S2
STAMP=2026-12-10
ARCH="_archive/$STAMP"
RESULTS_DEST="zfAMR_FC_results"
cd "$ROOT" || exit 1

ARCHIVE=(
  job1_ablation_spin.py job1_ablation_spin.sbatch
  job2_ARPES_finite_h.py job2_ARPES_finite_h.sbatch
  job3_ARPES_finite_hz.py job3_ARPES_finite_hz.sbatch
  job4_tperp_scan.py job4_tperp_scan.sbatch
  job5_Vscan_AMR.py job5_Vscan_AMR.sbatch
  job5_Vscan_ARPES.py job5_Vscan_ARPES.sbatch
  job6_dressedCo_AMR.py job6_dressedCo_AMR.sbatch
  job6_dressedCo_ARPES.py job6_dressedCo_ARPES.sbatch
  job7_hscan_AMR.py job7_hscan_AMR.sbatch
  job8_construction_AMR.py job8_construction_AMR.sbatch
  plot_job1.py plot_job1.sbatch plot_job2_ARPES.py plot_job2_ARPES.sbatch
  plot_job3_ARPES_hz.py plot_job3_ARPES_hz.sbatch plot_job4_tperp_scan.py plot_job4_tperp_scan.sbatch
  plot_job5_Vscan.py plot_job5_Vscan.sbatch plot_job6.py plot_job6.sbatch
  plot_job7.py plot_job7.sbatch plot_job8.py plot_job8.sbatch
  bad badd baddd
  job-24641404.out job-24652314.out job-24652514.out
  __pycache__
)
TO_COMPUTERS=(
  canonical_params.py chi_sweep.py plot_chi_sweep.py plot_zfAMR.py
  KMKtag_AND_ARPES_hightenedkondo.py KMKtag_AND_ARPES_hightenedkondo_withVcota.py README.md
)
TO_RESULTS=(
  chi_sweep_results
  JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated
  JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated_t_inter0_15
  JointModel_Coupled_NNNN_K0MK0tag_Superlattice_rotated_t_inter0_15_yesVcota
)

PLAN=(); problems=0
plan() {   # plan <src> <dst>
    if [ ! -e "$1" ]; then echo "  skip (not here): $1"; return; fi
    if [ -e "$2" ]; then echo "  PROBLEM: target exists: $2"; problems=$((problems+1)); return; fi
    PLAN+=("$1"$'\t'"$2")
}
for f in "${ARCHIVE[@]}";      do plan "$f" "$ARCH/$f"; done
for f in "${TO_COMPUTERS[@]}"; do plan "$f" "Computers/$f"; done
for f in "${TO_RESULTS[@]}";   do plan "$f" "$RESULTS_DEST/$f"; done

echo "== planned moves (${#PLAN[@]})"
for m in "${PLAN[@]}"; do
    s="${m%%$'\t'*}"; d="${m#*$'\t'}"
    printf "  %-8s %-75s -> %s\n" "$(du -sh -- "$s" 2>/dev/null | cut -f1)" "$s" "$d"
done
[ -d "$RESULTS_DEST" ] || { echo "  PROBLEM: $RESULTS_DEST/ does not exist"; problems=$((problems+1)); }

ours=$(squeue -h -u "$USER" -o "%i %Z" 2>/dev/null | awk -v r="$ROOT" '$2==r || index($2, r"/")==1')
if [ -n "$ours" ]; then echo "  PROBLEM: jobs running from this folder:"; echo "$ours"; problems=$((problems+1)); fi
[ -e "$ARCH" ] && { echo "  PROBLEM: $ARCH already exists (already applied?)"; problems=$((problems+1)); }

echo "== problems: $problems"
if [ -z "${APPLY:-}" ]; then echo "Dry run only. To apply: APPLY=1 bash $0"; exit 0; fi
[ "$problems" -eq 0 ] || { echo "Not applying: fix the problems above first."; exit 1; }

mkdir -p "$ARCH"
: > "$ARCH/MOVES.tsv"
for m in "${PLAN[@]}"; do
    s="${m%%$'\t'*}"; d="${m#*$'\t'}"
    mkdir -p "$(dirname "$d")"
    mv -n -- "$s" "$d" && printf "%s\t%s\n" "$s" "$d" >> "$ARCH/MOVES.tsv" || echo "  FAILED: $s"
done
{
  echo "#!/bin/bash"
  echo "# undo of reorganize_cluster.sh ($STAMP): moves everything back, last move first"
  echo "cd $ROOT || exit 1"
  tac "$ARCH/MOVES.tsv" | while IFS=$'\t' read -r s d; do printf 'mv -n -- %q %q\n' "$d" "$s"; done
} > "$ARCH/undo.sh"
echo "Done: $(wc -l < "$ARCH/MOVES.tsv") moves, logged in $ARCH/MOVES.tsv; undo with: bash $ARCH/undo.sh"
echo "Next: upload from PyCharm the repo versions of: ${TO_COMPUTERS[*]} and the folder investigations/"
