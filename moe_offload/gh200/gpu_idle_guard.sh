# sourced by the step scripts: stop if other processes hold GPU memory (e.g. a llama-server left over from an
# interrupted run); they skew HBM numbers, --fit and page placement. FORCE=1 continues anyway.
gpu_idle_guard() {
  local apps
  apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)
  if [ -n "$apps" ]; then
    echo "GPU NOT IDLE, other processes hold GPU memory:"
    echo "$apps"
    if [ "${FORCE:-0}" != 1 ]; then
      echo "stop them (kill PID) and re-run, or set FORCE=1"
      exit 1
    fi
  fi
}
