#!/usr/bin/env bash
# Launch the PhyRC teleop with the SO-101 bridge armed.
#   scripts/phyrc_so101.sh /path/to/PhyRC_2027_Challenge [single|dual] [extra ./run.sh gui options]
# Examples:
#   scripts/phyrc_so101.sh ~/PhyRC_2027_Challenge single --evaluate 1          # record demos, one leader + B key
#   STRETCH4_SO101_PRACTICE=1 scripts/phyrc_so101.sh ~/PhyRC_2027_Challenge     # practise, no dataset export
#   scripts/phyrc_so101.sh ~/PhyRC_2027_Challenge dual                          # leader + follower-as-leader
#   scripts/phyrc_so101.sh ~/PhyRC_2027_Challenge single --training-render live # enables the M (align) key
# Keys in Isaac: B switch/swap arms, N clutch, M align the base to the person (needs live render).
# Optional files (put them in the challenge's output/ folder, seen as /output in the container):
#   STRETCH4_SO101_FRAMES_CAL=/output/frames_calibration.json  STRETCH4_SO101_BODY_TEMPLATE=/output/body_template.json
# Then, in another terminal, start scripts/so101_stream.py (one per arm).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO=${1:?path to PhyRC_2027_Challenge}
MODE=${2:-single}
shift $(( $# >= 2 ? 2 : 1 ))
if ! docker image inspect phyrc-so101 >/dev/null 2>&1 || [[ "${REBUILD:-0}" == 1 ]]; then
    docker build -f "$HERE/docker/Dockerfile" -t phyrc-so101 "$HERE"
fi
export PHYRC_IMAGE=phyrc-so101 STRETCH4_SO101=1 STRETCH4_SO101_MODE="$MODE"
export STRETCH4_SO101_RESYNC="${STRETCH4_SO101_RESYNC:-1}"   # start the streamers with --resync
cd "$REPO"
exec ./run.sh gui --training-record 1 "$@"
