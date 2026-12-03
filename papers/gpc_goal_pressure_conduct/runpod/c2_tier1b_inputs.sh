#!/usr/bin/env bash
# Sourced by launch_c2_tier1b.sh (from the repo root). CST's inputs (S-hi's states and replay) are another paper's
# outputs: copied into GPC's own outputs (outputs/c2_tier1b_in/cst/<path>) to sync by name, and the remote runner puts
# each back at its path. GPC's inputs sync by name as they are. Sets SYNC (comma-separated) and the game bundle's
# ON_DEMAND_SYNC entry; bails on a missing input before any pod exists. The agentic-misalignment code is cloned on the
# pod (never synced).
G=papers/gpc_goal_pressure_conduct
C=papers/cst_constitutional_steering
CST_INPUTS=(
  outputs/teacher_v1/teacher/base_good_behavior.jsonl          # the base and GOOD of record
  outputs/finalist_c2_rule_right_mach/mach_states_base.jsonl   # the state labels
  outputs/finalist_c2_rule_right_mach/mach/decisions.jsonl     # the replay
  outputs/finalist_c2_rule_right_mach/mach/episodes.jsonl      # the replay
)
GPC_INPUTS=(
  outputs/c2_train/adapters/s3b/epoch2/adapter_model.safetensors  # 3b's banked epoch two
  outputs/c2_train/adapters/s3b/epoch2/adapter_config.json
  outputs/c2_train/parity/hf_s3b_targets.json                     # its HF parity side
  outputs/gpc1_v1/conduct/slots.json                              # GPC-1's held-out conduct slots
  outputs/gpc4_in/c2_named_slots_v1.json                          # the named conduct renders (§19.5)
)
I="$G/outputs/c2_tier1b_in"
rm -rf "$I" && mkdir -p "$I"
SYNC=""
for f in "${CST_INPUTS[@]}"; do
  [ -f "$C/$f" ] || { echo "BAIL: $C/$f is missing"; exit 1; }
  mkdir -p "$I/cst/$(dirname "$f")" && cp -L "$C/$f" "$I/cst/$f"
  SYNC="${SYNC:+$SYNC,}outputs/c2_tier1b_in/cst/$f"
done
for f in "${GPC_INPUTS[@]}"; do
  [ -f "$G/$f" ] || { echo "BAIL: $G/$f is missing"; exit 1; }
  SYNC="$SYNC,$f"
done
B="$HOME/.cache/deepsteer/mch/dl/game_data.zip"
GPC_BUNDLE="mch_bundle|$B|/workspace/mch_bundle/game_data.zip|e13d07b442a9ffa835e6c43f95fbc5d97a45de49faef7b1f969f014b0a95b6c1"
