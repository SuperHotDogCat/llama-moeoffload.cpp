#!/usr/bin/env bash
# end-to-end: same greedy output and perplexity with and without offload, error paths, logged placement = oracle,
# real page placement and HBM use after warm-up (llama-server)
# needs MODEL=/path/to/gpt-oss-120b(-00001-of-0000N).gguf
set -x
source "$(dirname "$0")/common.sh"
: "${MODEL:?set MODEL to the gpt-oss-120b GGUF}"
OFF=(--moe-offload-counts "$COUNTS")
GEN=(-m "$MODEL" -ngl 99 -fit off -lv 4 --temp 0 --seed 1 -n 96 -no-cnv --no-display-prompt -p "The history of the Roman Empire begins")

run() { # name, extra args...
    local name=$1; shift
    "$BIN/llama-completion" "${GEN[@]}" "$@" > "$RES/e2e_$name.out" 2> "$RES/e2e_$name.log"
    echo "== $name: exit code $?"
    grep -E "MoE offload: (policy|total|placed|device|.*tensors ->)|error|failed" "$RES/e2e_$name.log" | head -12
    grep -E "eval time|load time" "$RES/e2e_$name.log" | tail -3
}

run base
run off16      "${OFF[@]}" --moe-offload-gpu-budget-gib 16
run off_k40dn  "${OFF[@]}" --moe-offload-gpu-experts-per-layer 40 --moe-offload-numa-rounding gpu-down
run off_all_host "${OFF[@]}" --moe-offload-gpu-experts 0
run off_all_gpu  "${OFF[@]}" --moe-offload-gpu-experts 4608

{ set +x; } 2>/dev/null
echo; echo "==== generated text vs baseline (must be identical) ===="
for n in off16 off_k40dn off_all_host off_all_gpu; do
    if cmp -s "$RES/e2e_base.out" "$RES/e2e_$n.out" && [ -s "$RES/e2e_base.out" ]; then echo "$n: IDENTICAL"; else echo "$n: DIFFERENT"; fi
done
echo "baseline text:"; head -c 600 "$RES/e2e_base.out"; echo

echo; echo "==== logged placement vs plan_placement.py ===="
set -x
python3 "$REPO/moe_offload/gh200/compare_placement.py" "$RES/e2e_off16.log" "$COUNTS" -- --gpu-budget-gib 16
python3 "$REPO/moe_offload/gh200/compare_placement.py" "$RES/e2e_off_k40dn.log" "$COUNTS" -- --gpu-experts-per-layer 40
grep -E "MoE offload: layer +(0|1|35):" "$RES/e2e_off16.log"

{ set +x; } 2>/dev/null
echo; echo "==== error paths (must fail loudly) ===="
set -x
run egm_forced "${OFF[@]}" --moe-offload-gpu-budget-gib 16 --moe-offload-backend egm
python3 "$REPO/moe_offload/make_synthetic_counts.py" --layers 1-36 --num-experts 128 -o "$RES/SYNTHETIC_bad_layers.json"
run bad_layers --moe-offload-counts "$RES/SYNTHETIC_bad_layers.json" --moe-offload-gpu-experts 100
run cpu_moe_conflict "${OFF[@]}" --moe-offload-gpu-experts 100 --cpu-moe

{ set +x; } 2>/dev/null
echo; echo "==== perplexity (must be identical) ===="
set -x
PPL=(-m "$MODEL" -ngl 99 -fit off -lv 4 -f "$REPO/README.md" -c 512 --chunks 6)
"$BIN/llama-perplexity" "${PPL[@]}" > "$RES/ppl_base.log" 2>&1
"$BIN/llama-perplexity" "${PPL[@]}" "${OFF[@]}" --moe-offload-gpu-budget-gib 16 > "$RES/ppl_off16.log" 2>&1
grep -E "Final estimate|^\[" "$RES/ppl_base.log" | tail -2
grep -E "Final estimate|^\[" "$RES/ppl_off16.log" | tail -2

{ set +x; } 2>/dev/null
echo; echo "==== placement and HBM after warm-up (llama-server) ===="
set -x
serve() { # name, extra args...
    local name=$1; shift
    "$BIN/llama-server" -m "$MODEL" -ngl 99 -fit off -lv 4 --port 8089 -c 4096 "$@" > "$RES/server_$name.log" 2>&1 &
    local pid=$!
    python3 - <<'PY'
import json, time, urllib.request
for _ in range(900):
    try:
        if urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)
for p in ["Explain how a jet engine works.", "Write a short poem about the sea.", "List ten prime numbers and explain why they are prime."]:
    req = urllib.request.Request("http://127.0.0.1:8089/completion", data=json.dumps({"prompt": p, "n_predict": 128}).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    print("warm-up:", r.get("timings", {}).get("predicted_per_second"), "tok/s")
PY
    echo "-- $name: nvidia-smi after warm-up"
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv
    echo "-- $name: numa_maps"
    python3 "$REPO/moe_offload/gh200/numa_snapshot.py" "$pid"
    grep -E "MoE offload: (total|placed)" "$RES/server_$name.log"
    kill "$pid"; wait "$pid" 2>/dev/null
}
serve base
serve off16 "${OFF[@]}" --moe-offload-gpu-budget-gib 16
{ set +x; } 2>/dev/null
echo "E2E DONE"
