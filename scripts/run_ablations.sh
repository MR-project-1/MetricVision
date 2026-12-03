#!/usr/bin/env bash
# Final-submission ablation matrix (RQ1 rig constraint, back end, loop closure) + paired statistics.
#
# Usage:
#   KITTI_ROOT=~/datasets/kitti EUROC_ROOT=~/datasets/euroc/MH_01_easy SEQS="00 05 07" JOBS=3 scripts/run_ablations.sh
#   (needs `uv sync --extra factorgraph`; the dinov2 run also needs `--extra learned`; set DINOV2=0 to skip it)
#
# Runs (results/<sequence>/<name>), all sparse pipeline, fused anchors, rigid-rig LM unless stated:
#   vo                 final VO without BA (report Table 1 row 7)
#   vo_mono_lm         LM without right-image residuals (rig constraint off in the refinement)        RQ1
#   rig_independent    left/right poses estimated independently, left output                         RQ1
#   rig_averaged       independent poses averaged on SE(3)                                            RQ1
#   vo_stereo_ransac   P3P + MSAC on the stereo residual instead of left-only PnP RANSAC
#   vo_depth_gate      classic depth gate (40 baselines) instead of relying on covariance weighting        RQ2
#   vo_no_cov_gate     covariance weighting off + depth gate (the classical recipe)                        RQ2
#   vo_inflation       pose-uncertainty inflation of fused anchors                                         RQ2
#   vo_sigma05         one noise model: LM pixel sigma = stereo sigma (0.5 px)                             RQ2
#   ba_numpy           + 5-keyframe window BA, our NumPy Schur LM
#   ba_gtsam           + the same window in GTSAM (report row 8)
#   ba_gtsam_prior     + GTSAM with the marginal-covariance gauge prior
#   loop_thumb         ba_gtsam + loop closure, thumbnail descriptor (report row 9; see trajectory_loop.tum)
#   loop_dinov2        ba_gtsam + loop closure, DINOv2 descriptor
#   KITTI only, baseline perturbed by +-1% (sensitivity of metric scale to extrinsic error):
#   vo_b099 / vo_b101, rig_averaged_b101
#   RQ3 (RQ3_SEQS, default "00 05", and EuRoC): right camera rotated (pitch / yaw / roll, degrees) for every rig mode,
#   with the rigidity monitor on and the stereo row tolerance widened to 3 px (so a pitch is measured, not just lost):
#   rq3_<mode>_<axis><deg>, e.g. rq3_rigid_yaw0.1, rq3_averaged_pitch0.05, plus rq3_<mode>_clean
# Then: results/stats/*.json (paired tests) and results/tables/ (Markdown, LaTeX, CSV) via scripts/make_tables.py.
set -euo pipefail

KITTI_ROOT=${KITTI_ROOT:-/data/kitti}
EUROC_ROOT=${EUROC_ROOT:-/data/euroc/MH_01_easy}
SEQS=${SEQS:-"00 05 07"}
RQ3_SEQS=${RQ3_SEQS:-"00 05"}
RQ3=${RQ3:-1}
JOBS=${JOBS:-3}
DINOV2=${DINOV2:-1}
RESULTS=${RESULTS:-results}
cd "$(dirname "$0")/.."
mkdir -p "$RESULTS/logs"
unset PYTHONPATH

variants=(
  "vo|"
  "vo_mono_lm|--set odometry.lm_right_residuals=false"
  "rig_independent|--set odometry.rig_mode=independent"
  "rig_averaged|--set odometry.rig_mode=averaged"
  "vo_stereo_ransac|--set odometry.pnp.ransac=stereo"
  "vo_depth_gate|--set odometry.max_depth_baselines=40"
  "vo_no_cov_gate|--set odometry.lm_covariance_weighting=false --set odometry.max_depth_baselines=40"
  "vo_inflation|--set odometry.anchor_pose_inflation=true"
  "vo_sigma05|--set odometry.pnp.lm_pixel_sigma=0.5"
  "ba_numpy|--window 5"
  "ba_gtsam|--window 5 --set odometry.window_solver=gtsam"
  "ba_gtsam_prior|--window 5 --set odometry.window_solver=gtsam --set odometry.window_gauge=prior"
  "loop_thumb|--window 5 --set odometry.window_solver=gtsam --set odometry.loop_closure=true"
)
if [ "$DINOV2" = 1 ]; then
  variants+=("loop_dinov2|--window 5 --set odometry.window_solver=gtsam --set odometry.loop_closure=true --set odometry.loop.descriptor=dinov2 --set odometry.loop.min_similarity=0.7")
fi

commands=()
add() {  # dataset-tag config root extra-args name variant-args
  local tag=$1 cfg=$2 root=$3 extra=$4 name=$5 args=$6
  commands+=("uv run metricvision run $cfg --dataset-root $root --output-dir $RESULTS --no-progress --pipeline sparse --anchor fused --refine lm $extra $args --run-name $name > $RESULTS/logs/${tag}_${name}.log 2>&1")
}
for seq in $SEQS; do
  for v in "${variants[@]}"; do add "kitti_$seq" configs/kitti.yaml "$KITTI_ROOT" "--sequence $seq" "${v%%|*}" "${v#*|}"; done
  add "kitti_$seq" configs/kitti.yaml "$KITTI_ROOT" "--sequence $seq" vo_b099 "--set dataset.baseline_scale=0.99"
  add "kitti_$seq" configs/kitti.yaml "$KITTI_ROOT" "--sequence $seq" vo_b101 "--set dataset.baseline_scale=1.01"
  add "kitti_$seq" configs/kitti.yaml "$KITTI_ROOT" "--sequence $seq" rig_averaged_b101 "--set dataset.baseline_scale=1.01 --set odometry.rig_mode=averaged"
done
for v in "${variants[@]}"; do add euroc configs/euroc.yaml "$EUROC_ROOT" "" "${v%%|*}" "${v#*|}"; done

if [ "$RQ3" = 1 ]; then
  perturbations=("clean|" "pitch0.05|[0.05,0,0]" "pitch0.1|[0.1,0,0]" "yaw0.05|[0,0.05,0]" "yaw0.1|[0,0.1,0]" "yaw0.25|[0,0.25,0]" "roll0.1|[0,0,0.1]")
  rq3_args() {  # mode rotation
    local a="--set odometry.rig_mode=$1 --set odometry.rigidity_monitor_interval=5 --set stereo_frontend.epipolar_tolerance_px=3"
    [ -n "$2" ] && a="$a --set rig_perturbation.rotation_deg=$2"
    echo "$a"
  }
  for mode in rigid independent averaged; do
    for p in "${perturbations[@]}"; do
      name="rq3_${mode}_${p%%|*}"
      for seq in $RQ3_SEQS; do add "kitti_$seq" configs/kitti.yaml "$KITTI_ROOT" "--sequence $seq" "$name" "$(rq3_args "$mode" "${p#*|}")"; done
      add euroc configs/euroc.yaml "$EUROC_ROOT" "" "$name" "$(rq3_args "$mode" "${p#*|}")"
    done
  done
fi

printf '%s\0' "${commands[@]}" | xargs -0 -P "$JOBS" -I{} bash -c '{} && echo "done: {}" | cut -c1-160 || echo "FAILED: {}" | cut -c1-200'

# Paired statistics (KITTI sequences pooled; EuRoC separately).
kitti_runs() { for seq in $SEQS; do printf '%s ' "$(ls -d "$RESULTS"/kitti_"$seq"/"$1" 2>/dev/null)"; done; }
euroc_dir=$(ls -d "$RESULTS"/euroc*/ 2>/dev/null | head -1)
compare() {  # a b label-a label-b
  local a=$1 b=$2
  # shellcheck disable=SC2046
  uv run python scripts/compare_runs.py --a $(kitti_runs "$a") --b $(kitti_runs "$b") --label-a "$a" --label-b "$b" \
    --kitti-poses "$KITTI_ROOT/poses" --out "$RESULTS/stats/kitti_${a}_vs_${b}.json" || true
  if [ -n "$euroc_dir" ]; then
    uv run python scripts/compare_runs.py --a "$euroc_dir$a" --b "$euroc_dir$b" --label-a "$a" --label-b "$b" \
      --out "$RESULTS/stats/euroc_${a}_vs_${b}.json" || true
  fi
}
mkdir -p "$RESULTS/stats"
compare vo_mono_lm vo          # RQ1: rig residuals in the LM
compare rig_independent vo     # RQ1: independent cameras vs rigid rig
compare rig_averaged vo        # RQ1: averaged cameras vs rigid rig
compare vo vo_stereo_ransac
compare vo_depth_gate vo       # RQ2: covariance weighting vs the depth-gate heuristic
compare vo_no_cov_gate vo      # RQ2: classical recipe vs ours
compare vo vo_inflation        # RQ2: consistent anchors (also read consistency.mean_nees in summary.json)
compare vo vo_sigma05          # RQ2: one noise model
compare vo ba_numpy
compare ba_numpy ba_gtsam      # Same factors, two solvers: should be indistinguishable
compare ba_gtsam ba_gtsam_prior
# Loop closure: compare the VO output with the smoothed loop-closed trajectory of the same run.
uv run python scripts/compare_runs.py --a $(kitti_runs loop_thumb) --b $(kitti_runs loop_thumb) --trajectory trajectory.tum \
  --trajectory-b trajectory_loop.tum --label-a causal --label-b loop_smoothed --kitti-poses "$KITTI_ROOT/poses" \
  --out "$RESULTS/stats/kitti_loop_causal_vs_smoothed.json" || true
if [ "$RQ3" = 1 ]; then  # RQ3: per perturbation, independent and averaged against the rigid rig.
  rq3_runs() { for seq in $RQ3_SEQS; do printf '%s ' "$(ls -d "$RESULTS"/kitti_"$seq"/"$1" 2>/dev/null)"; done; }
  for p in clean pitch0.05 pitch0.1 yaw0.05 yaw0.1 yaw0.25 roll0.1; do
    for mode in independent averaged; do
      # shellcheck disable=SC2046
      uv run python scripts/compare_runs.py --a $(rq3_runs "rq3_rigid_$p") --b $(rq3_runs "rq3_${mode}_$p") --label-a "rigid $p" \
        --label-b "$mode $p" --kitti-poses "$KITTI_ROOT/poses" --out "$RESULTS/stats/rq3_${mode}_vs_rigid_$p.json" || true
    done
  done
fi
echo "Statistics in $RESULTS/stats/"
uv run python scripts/make_tables.py --results "$RESULTS" --kitti-poses "$KITTI_ROOT/poses" \
  --metrics ate_rmse_m kitti_t_rel_pct rpe_1s_trans_rmse_m mean_nees rigidity_alarm_fraction mean_extrinsic_dev_rot_deg
echo "Tables in $RESULTS/tables/"
