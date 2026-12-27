#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ $EUID != 0 || $# < 1 || $# > 2 || $1 != /* || ! -x $1 ]]; then
    echo "Usage (isolated Linux sandbox): bash $0 /absolute/path/to/chrome [test-filter]" >&2
    exit 2
fi

exec unshare --net --pid --fork --mount --propagation private --mount-proc bash -euo pipefail -c '
    ip link set lo up
    scratch=$(mktemp -d /tmp/tb11.XXXXXXXX)
    trap '\''rm -rf -- "$scratch"; test ! -e "$scratch" && echo "TB-11 scratch removed"'\'' EXIT
    mkdir "$scratch/staging"
    mount -t tmpfs -o size=64k,nr_inodes=64,mode=0700,uid="$(id -u nobody)",gid="$(id -g nobody)",nosuid,nodev,noexec tmpfs "$scratch/staging"
    trap '\''umount -- "$scratch/staging" && rm -rf -- "$scratch" && test ! -e "$scratch" && echo "TB-09/TB-11 scratch removed"'\'' EXIT
    chown nobody:nogroup "$scratch"
    runuser -u nobody -- unshare -Ur true
    runuser -u nobody -- env -i PATH=/usr/sbin:/usr/bin:/bin HOME="$scratch" TMPDIR="$scratch" \
        DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER=1 \
        TB09_VOLUME="$scratch/staging" TB11_CHROME="$1" PYTHONDONTWRITEBYTECODE=1 NO_COLOR=1 \
        PYTHONPATH="$PWD/.venv/lib/python3.14/site-packages:$PWD:$PWD/../code:$PWD/../deepagents:$PWD/../acp:$PWD/../partners/quickjs" \
        xvfb-run -a /usr/bin/python3.14 -m pytest -p no:cacheprovider -v \
        tests/integration_tests/test_browser_local_chrome.py ${2:+-k "$2"} --timeout=50
    if ps -eo stat,args | awk -v profile="$scratch/" '\''$1 !~ /^Z/ && /--user-data-dir=/ && index($0,profile) && $2 ~ /chrome/ { found=1 } END { exit !found }'\''; then
        echo "TB-11 Chrome child still running" >&2
        exit 1
    fi
    echo "TB-11 no live Chrome with a test profile"
' tb11 "$1" "${2:-}"
