#!/bin/bash
# =============================================================================
# cluster_inventory.sh -- READ-ONLY inventory of the cluster workspace, compared with the repo.
# Changes nothing. Run on the cluster:
#
#   bash /home/amsalda/Co3rd_Ta_S2/cluster_tools/cluster_inventory.sh > ~/cluster_inventory.txt 2>&1
#
# Needs cluster_tools/repo_manifest.tsv (md5 <TAB> path of every file tracked in the repo, made on the Mac by
# cluster_tools/make_manifest.sh). Sections of the output:
#   RUNNING JOBS     squeue for this user
#   TOP LEVEL        every entry at the top of the workspace: type, size, last change, name
#   CODE vs REPO     every .py/.sbatch/.sh/.md outside the results folders: SAME | DIFFERS | NOT_IN_REPO
#   MISSING          files in the repo that are not on the cluster
#   DATA FOLDERS     results / log folders: size, number of files, last change
#   LOOSE FILES      other top-level files by extension (pdf, png, out, npz, json, ...)
# =============================================================================
ROOT="${1:-/home/amsalda/Co3rd_Ta_S2}"
MAN="$ROOT/cluster_tools/repo_manifest.tsv"
cd "$ROOT" || { echo "no such folder: $ROOT"; exit 1; }
[ -f "$MAN" ] || { echo "missing $MAN -- upload cluster_tools/ first"; exit 1; }

echo "# inventory of $ROOT on $(hostname) at $(date '+%F %T')"
echo
echo "## RUNNING JOBS"
squeue -u "$USER" -h -o "%i  %j  %T  %M" 2>/dev/null || echo "(squeue unavailable)"
echo
echo "## TOP LEVEL (type, size, last change, name)"
shopt -s dotglob nullglob
for e in *; do
    [ "$e" = "." ] || [ "$e" = ".." ] && continue
    t=F; [ -d "$e" ] && t=D; [ -L "$e" ] && t=L
    printf "%s\t%s\t%s\t%s\n" "$t" "$(du -sh -- "$e" 2>/dev/null | cut -f1)" "$(date -r "$e" +%F)" "$e"
done
shopt -u dotglob

declare -A REPO
while IFS=$'\t' read -r h p; do REPO["$p"]="$h"; done < "$MAN"

echo
echo "## CODE vs REPO (status, last change, path)   [results, log and cache folders skipped]"
find . \( -type d \( -name '__pycache__' -o -name '*_results*' -o -name 'jobs' -o -name '.git' -o -name '.idea' \
                     -o -name 'JointModel_*' -o -name 'Spin_phase_diagram*' -o -name '_archive' \) -prune \) \
       -o -type f \( -name '*.py' -o -name '*.sbatch' -o -name '*.sh' -o -name '*.md' -o -name '*.txt' -o -name '.gitignore' \) -print \
  | sed 's#^\./##' | LC_ALL=C sort | while IFS= read -r f; do
    h=$(md5sum -- "$f" | cut -d' ' -f1)
    if [ -z "${REPO[$f]+x}" ]; then s=NOT_IN_REPO; elif [ "${REPO[$f]}" = "$h" ]; then s=SAME; else s=DIFFERS; fi
    printf "%s\t%s\t%s\n" "$s" "$(date -r "$f" +%F)" "$f"
done

echo
echo "## MISSING (in the repo, not on the cluster)"
for p in "${!REPO[@]}"; do [ -e "$p" ] || echo "$p"; done | LC_ALL=C sort

echo
echo "## DATA FOLDERS (size, files, last change, name)"
for d in */; do
    d="${d%/}"
    case "$d" in
        *results*|JointModel_*|Spin_phase_diagram*|jobs|temp_pdfs|zfAMR*|chi_sweep*|_archive)
            printf "%s\t%s files\t%s\t%s\n" "$(du -sh -- "$d" 2>/dev/null | cut -f1)" "$(find "$d" -type f | wc -l)" \
                   "$(date -r "$d" +%F)" "$d" ;;
    esac
done

echo
echo "## LOOSE FILES at the top level, by extension (count, total size)"
find . -maxdepth 1 -type f ! -name '*.py' ! -name '*.sbatch' ! -name '*.sh' ! -name '*.md' -printf '%s %f\n' \
  | awk '{n=$2; e=(n ~ /\./) ? n : "(none)"; sub(/.*\./, "", e); c[e]++; s[e]+=$1}
         END {for (e in c) printf "%-8s %5d files  %8.1f MB\n", e, c[e], s[e]/1e6}' | sort
echo
echo "# end of inventory"
