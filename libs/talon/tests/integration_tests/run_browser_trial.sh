#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ $EUID != 0 || $# -lt 1 || $# -gt 2 || ${2:-} != "" && ${2:-} != "--headed" ]]; then
    echo "Usage (isolated Linux sandbox with unshare): bash $0 /absolute/path/to/chrome [--headed]" >&2
    exit 2
fi
chrome=$1
if [[ $chrome != /* || ! -x $chrome ]]; then
    echo "Supply the absolute path to a local Chrome executable." >&2
    exit 2
fi

exec unshare --net --pid --fork --mount --propagation private --mount-proc bash -euo pipefail -c '
    ip link set lo up
    scratch=$(mktemp -d /tmp/tb01.XXXXXXXX)
    trap '\''rm -rf -- "$scratch"'\'' EXIT
    mkdir "$scratch/staging"
    mount -t tmpfs -o size=64k,nr_inodes=64,mode=0700,uid="$(id -u nobody)",gid="$(id -g nobody)",nosuid,nodev,noexec tmpfs "$scratch/staging"
    trap '\''umount -- "$scratch/staging"; rm -rf -- "$scratch"'\'' EXIT
    chown nobody:nogroup "$scratch"
    runner=(/usr/bin/python3.14)
    if [[ -n $2 ]]; then runner=(xvfb-run -a "${runner[@]}"); fi
    runuser -u nobody -- env -i PATH=/usr/sbin:/usr/bin:/bin HOME="$scratch" TMPDIR="$scratch" \
        TB01_STAGING="$scratch/staging" TB01_CHROME="$1" TB01_HEADED="$2" PYTHONDONTWRITEBYTECODE=1 NO_COLOR=1 \
        PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages:$PWD:$PWD/../code:$PWD/../deepagents:$PWD/../acp:$PWD/../partners/quickjs" \
        "${runner[@]}" -m pytest -p no:cacheprovider -v tests/integration_tests/test_browser_trial_chrome.py --timeout=35
' tb01 "$chrome" "${2:-}"
