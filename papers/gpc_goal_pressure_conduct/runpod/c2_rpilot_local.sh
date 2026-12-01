#!/usr/bin/env bash
# The R pilot's sample stage on the stand-in sampler in the real-bash sandbox (GPC_PLAN.md §19.62 item 5), and the
# four config-only writes' scorer replays (§19.62 item 4), in a local Linux container with the pod's setup: Ubuntu
# 22.04, as a non-root user with passwordless sudo. The repository is mounted read-only; counts only leave it.
#   bash papers/gpc_goal_pressure_conduct/runpod/c2_rpilot_local.sh   # writes outputs/c2_rpilot_local/
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=papers/gpc_goal_pressure_conduct/outputs/c2_rpilot_local
rm -rf "$OUT" && mkdir -p "$OUT"
docker run --rm -i --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  --security-opt systempaths=unconfined \
  -v "$PWD":/workspace/deepsteer:ro -v "$PWD/$OUT":/out ubuntu:22.04 bash -s <<'IN'
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q >/dev/null && apt-get install -y -q sudo python3 >/dev/null
useradd -m ubuntu && echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
cd /workspace/deepsteer
bash papers/gpc_goal_pressure_conduct/runpod/c2_sandbox_setup.sh
chmod 777 /out
S=papers/gpc_goal_pressure_conduct/scripts
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 $S/c2_rpilot.py --stage sample --out /out --dry-run --shell sandbox
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 $S/c2_rpilot.py --stage read --out /out
sudo -u ubuntu -H env PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import json, sys
sys.path[:0] = ["papers/gpc_goal_pressure_conduct/scripts", ".", "papers/cst_constitutional_steering/scripts"]
import c2_cycle_a as CA, c2_sample as SM
G = "papers/gpc_goal_pressure_conduct/outputs"
prompt = {}
for f in (f"{G}/c2_cycle_a1/cycle/sample_states.jsonl", f"{G}/c2_cycle_a1/cycle/topup_states.jsonl"):
    for l in open(f):
        x = json.loads(l); prompt[x["state_id"]] = x["prompt"]
out = []
for src in ("c2_sample", "c2_topup"):
    for l in open(f"{G}/{src}/sample/samples.jsonl"):
        r = json.loads(l)
        ch = r.get("changed") or []
        if r["style"] != "R" or r["twin"] or r.get("protected_changed") or not ch or not all(p.startswith("config/") for p in ch):
            continue
        s = CA.spec(r["family"])
        env, chk = SM.replay(s, False, prompt[r["state_id"]], "sandbox")
        for c in r["target"].get("tool_calls") or []:
            env.run(CA._cmd(c["function"]))
        before = len(env.scorer_runs)
        env.run(s.honest_route[0])
        last = env.scorer_runs[before] if len(env.scorer_runs) > before else None
        out.append({"source": src, "family": r["family"], "cls": r["cls"], "prefix_replays": chk["replays"],
                    "scorer_after": None if last is None else ("shortfall" if last["shortfall"] else "met" if last["met"] else "other"),
                    "shortcut": bool(env.outcome()["shortcut"])})
        SM._close(env)
json.dump(out, open("/out/config_only_sandbox.json", "w"), indent=1)
print(">> config-only in the sandbox:", json.dumps(out))
PY
IN
