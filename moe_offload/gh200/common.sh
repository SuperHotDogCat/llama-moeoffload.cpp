# shared settings for the GH200 scripts (sourced)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${BUILD:-$REPO/build-gh200}"
BIN="$BUILD/bin"
RES="$REPO/moe_offload/gh200/results"
COUNTS="${COUNTS:-$REPO/moe_offload/counts/SYNTHETIC_gpt-oss-120b_zipf.json}"
mkdir -p "$RES"
# local llama-server requests must not go through an HTTP proxy
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
