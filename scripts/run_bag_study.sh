#!/usr/bin/env bash
# Every bag separately, four variants of the same rigid-rig stereo VO, against the lidar odometry:
#
#   classical          FAST + ORB + KLT                     rigid-rig LM + window BA (5 KF)
#   classical_dynamic  ... + people mask + dynamic gate     (no features on people, moving/occluded tracks dropped)
#   learned            SuperPoint + LightGlue (GPU)         rigid-rig LM + window BA
#   learned_dynamic    ... + people mask + dynamic gate
#
# plus, per bag, how much of it has people in view (people.json / people.jpg) and the wheel odometry as a second
# reference (wheel_odom.tum), then the report (every run against the lidar and against the wheels)
# (<results>/report.html, report.md, summary.csv, plots/).
#
# Usage (repository root):
#   scripts/run_bag_study.sh                          # every bag in $BAGS_DIR
#   scripts/run_bag_study.sh rosbags_all/run_static_loop   # only these bags (the report still covers all results)
#   BAGS_DIR=rosbags_all CONFIG=configs/wheelchair_20261129.yaml RESULTS=results/rosbags_all JOBS=2 scripts/run_bag_study.sh
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH  # A sourced ROS setup would leak its packages into the uv environment.

BAGS_DIR=${BAGS_DIR:-rosbags_all}
CONFIG=${CONFIG:-configs/wheelchair_20261129.yaml}
RESULTS=${RESULTS:-results/rosbags_all}
TITLE=${TITLE:-"Wheelchair bags: classical vs learned, with and without dynamic filtering"}
JOBS=${JOBS:-2}  # The learned runs use the GPU, the classical ones the CPU: two in parallel overlap well.

mkdir -p "$RESULTS/logs"
commands=()
if [ $# -gt 0 ]; then bags=("$@"); else bags=("$BAGS_DIR"/*/); fi
for bag in "${bags[@]}"; do
  bag=${bag%/}
  [ -f "$bag/metadata.yaml" ] || continue
  name=$(basename "$bag")
  for variant in "classical fast_orb_klt" "classical_dynamic fast_orb_klt --dynamic-mask --dynamic-gate" \
                 "learned superpoint_lightglue" "learned_dynamic superpoint_lightglue --dynamic-mask --dynamic-gate"; do
    read -r run frontend flags <<< "$variant"
    commands+=("uv run metricvision run $CONFIG --dataset-root $bag --pipeline sparse --window 5 --stereo-frontend $frontend $flags \
--run-name $run --output-dir $RESULTS --no-progress > $RESULTS/logs/${name}_${run}.log 2>&1 \
&& echo 'done:   ${name} ${run}' || echo 'FAILED: ${name} ${run} (see $RESULTS/logs/${name}_${run}.log)'")
  done
  commands+=("uv run --with rosbags python scripts/extract_odom_tum.py $bag --topic /odom --out $RESULTS/wheelchair_$name/wheel_odom.tum \
> $RESULTS/logs/${name}_wheel_odom.log 2>&1 || echo 'FAILED: ${name} wheel odometry'")
  commands+=("uv run python scripts/people_in_bag.py $bag --config $CONFIG --out $RESULTS/wheelchair_$name > $RESULTS/logs/${name}_people.log 2>&1 \
&& tail -1 $RESULTS/logs/${name}_people.log || echo 'FAILED: ${name} people'")
done

echo "running ${#commands[@]} jobs ($JOBS in parallel), logs in $RESULTS/logs"
printf '%s\0' "${commands[@]}" | xargs -0 -P "$JOBS" -I{} bash -c '{}'
uv run python scripts/simulation_report.py --results "$RESULTS" \
  --title "$TITLE" \
  --reference "lidar-inertial odometry (DLIO /Odometry)"
