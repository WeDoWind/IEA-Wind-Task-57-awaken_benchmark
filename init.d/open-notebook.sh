#!/usr/bin/env bash
# RenkuLab: open the AWAKEN Part 2 notebook when a session starts - the one that draws the
# Participant 2 re-run (examples/awaken/) as its modelled layer by default.
#
# Renku's buildpacks copy init.d/*.sh into the session image and run them at every launch,
# before JupyterLab starts. This script writes JupyterLab's "default" workspace with the
# notebook open in the main area and the file browser in its folder, so a first-time visitor
# lands on the notebook, not on the Launcher. It never replaces a workspace that is already
# there (a resumed session keeps its own layout), and it must not fail: an error here would
# stop the session from starting. The image copies this file at build time, so a change to it
# needs a rebuild of the session environment.

{
  root="${RENKU_WORKING_DIR:-$HOME}"
  notebook="awaken_part2_modeling_results.ipynb"

  # The repository is mounted as a folder in the working directory (or is the working
  # directory); look for the notebook rather than hardcoding the folder's name.
  found=""
  for f in "$root"/notebooks/"$notebook" "$root"/*/notebooks/"$notebook"; do
    if [ -f "$f" ]; then found="$f"; break; fi
  done
  [ -n "$found" ] || exit 0
  rel="${found#"$root"/}"
  folder="$(dirname "$rel")"

  dir="${JUPYTERLAB_WORKSPACES_DIR:-${JUPYTER_CONFIG_DIR:-$HOME/.jupyter}/lab/workspaces}"
  file="$dir/default-37a8.jupyterlab-workspace"  # JupyterLab's file name for the id "default"
  [ -e "$file" ] && exit 0
  mkdir -p "$dir" || exit 0

  cat >"$file" <<EOF
{
  "data": {
    "layout-restorer:data": {
      "main": {
        "dock": {"type": "tab-area", "currentIndex": 0, "widgets": ["notebook:$rel"]},
        "current": "notebook:$rel"
      },
      "left": {"collapsed": false, "visible": true, "current": "filebrowser", "widgets": ["filebrowser"]},
      "relativeSizes": [0.2, 0.8, 0]
    },
    "notebook:$rel": {"data": {"path": "$rel", "factory": "Notebook"}},
    "file-browser-filebrowser:cwd": {"path": "$folder"}
  },
  "metadata": {"id": "default"}
}
EOF
} >/dev/null 2>&1

exit 0
