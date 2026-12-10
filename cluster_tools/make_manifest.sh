#!/bin/bash
# make_manifest.sh -- run on the Mac, in the repo: md5 <TAB> path of every tracked file (working-tree content, which is
# what PyCharm deploys), for cluster_inventory.sh to compare the cluster against. .idea/ is left out.
cd "$(dirname "$0")/.." || exit 1
git ls-files -z | while IFS= read -r -d '' f; do
    case "$f" in .idea/*|cluster_tools/repo_manifest.tsv) continue ;; esac
    [ -f "$f" ] && printf "%s\t%s\n" "$( (md5sum -- "$f" 2>/dev/null || md5 -r -- "$f") | cut -d' ' -f1)" "$f"
done | LC_ALL=C sort -k2 > cluster_tools/repo_manifest.tsv
echo "wrote cluster_tools/repo_manifest.tsv ($(wc -l < cluster_tools/repo_manifest.tsv) files)"
