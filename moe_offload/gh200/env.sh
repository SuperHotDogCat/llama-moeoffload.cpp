# sourced by the step scripts
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# report which userspace we are in: binaries must run where they were built
ENV_OS=$( . /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-unknown}")
ENV_CTR=none; { [ -e /.dockerenv ] || [ -e /run/.containerenv ] || [ -n "${APPTAINER_CONTAINER:-}${SINGULARITY_CONTAINER:-}" ]; } && ENV_CTR=yes
# one build dir per userspace, so host and container builds never mix
# (keyed on the OS, since some container runtimes leave no marker; the gh1 host is Rocky -> build-gh200)
ENV_OSID=$( . /etc/os-release 2>/dev/null; echo "${ID:-x}${VERSION_ID:-}")
case "$ENV_OSID" in rocky*) BUILD=${BUILD:-$REPO/build-gh200} ;; *) BUILD=${BUILD:-$REPO/build-gh200-$ENV_OSID} ;; esac
BIN=$BUILD/bin
RES=$REPO/moe_offload/gh200/results
mkdir -p "$RES"
# first cmake on PATH that actually runs (a foreign-arch pip cmake in ~/.local/bin may shadow the system one)
CMAKE=${CMAKE:-}
if [ -z "$CMAKE" ]; then
    for c in $(which -a cmake 2>/dev/null); do
        if "$c" --version >/dev/null 2>&1; then CMAKE=$c; break; fi
    done
fi
# the build-time RPATH is absolute; the same tree may be mounted elsewhere (e.g. /home/... vs /workspace/...)
export LD_LIBRARY_PATH=$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
