# sourced by the step scripts; run from the llama.cpp repo root on a GH200 node
export REPO=$(pwd)
# one build directory per checkout path: the host (/home/...) and a container (/workspace/...) see the same files
export BUILD=${BUILD:-build-gh200-$(printf %s "$(pwd)" | md5sum | cut -c1-6)}
export BIN=$REPO/$BUILD/bin
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
export RES=$REPO/moe_offload/gh200/results
mkdir -p "$RES"

# home is shared with x86 machines: find a cmake that runs on this machine
CMAKE=""
for c in /usr/bin/cmake /usr/local/bin/cmake /usr/bin/cmake3 "$(command -v cmake 2>/dev/null)"; do
  if [ -n "$c" ] && [ -x "$c" ] && "$c" --version >/dev/null 2>&1; then CMAKE=$c; break; fi
done
if [ -z "$CMAKE" ]; then
  VENV=$REPO/moe_offload/gh200/.venv-$(uname -m)
  if [ ! -x "$VENV/bin/cmake" ]; then
    python3 -m venv "$VENV" && "$VENV/bin/pip" install -q cmake ninja
  fi
  [ -x "$VENV/bin/cmake" ] && CMAKE=$VENV/bin/cmake
fi
export CMAKE
echo "repo: $REPO build: $BUILD cmake: ${CMAKE:-NOT FOUND} ($($CMAKE --version 2>/dev/null | head -1))" | tee $RES/env_$(basename $BUILD).txt
