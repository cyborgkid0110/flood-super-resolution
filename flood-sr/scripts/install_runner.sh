#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || -z $1 || -z $2 ]]; then
    printf 'Usage: %s <repo-url> <registration-token> [additional-labels]\n' "$0" >&2
    exit 2
fi
repo_url=${1%/}
repo_url=${repo_url%.git}
token=$2
labels=${3:-homeserver}
if [[ ,$labels, != *,homeserver,* ]]; then
    labels="homeserver,$labels"
fi

case $(uname -m) in
    x86_64) arch=x64 ;;
    aarch64) arch=arm64 ;;
    *) echo 'Unsupported Linux runner architecture.' >&2; exit 1 ;;
esac
systemctl --user show-environment >/dev/null

runner_dir="$HOME/actions-runner"
mkdir -p -- "$runner_dir"
cd -- "$runner_dir"
exec 9>.install.lock
flock 9

if [[ ! -f .runner ]]; then
    if [[ ! -x config.sh ]]; then
        asset=$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest |
            python3 -c '
import json
import sys

prefix = f"actions-runner-linux-{sys.argv[1]}-"
for asset in json.load(sys.stdin)["assets"]:
    if asset["name"].startswith(prefix) and asset["name"].endswith(".tar.gz"):
        algorithm, digest = asset["digest"].split(":", 1)
        if algorithm != "sha256":
            raise SystemExit("Expected a SHA-256 digest for the runner archive")
        print(asset["browser_download_url"], digest)
        break
else:
    raise SystemExit(f"No runner archive for {prefix}")
' "$arch")
        read -r url digest <<< "$asset"
        archive=$(mktemp)
        trap 'rm -f -- "$archive"' EXIT
        curl -fsSL "$url" -o "$archive"
        printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status
        tar -xzf "$archive"
    fi
    ./config.sh --unattended --url "$repo_url" --token "$token" --labels "$labels"
elif ! python3 -c '
import json
import sys

with open(".runner", encoding="utf-8-sig") as config:
    configured_url = json.load(config)["gitHubUrl"].rstrip("/")
sys.exit(configured_url.lower() != sys.argv[1].lower())
' "$repo_url"; then
    printf '%s already contains a runner configured for a different repository.\n' "$runner_dir" >&2
    exit 1
fi

unit_dir="$HOME/.config/systemd/user"
mkdir -p -- "$unit_dir"
cat > "$unit_dir/flood-sr-runner.service" <<'UNIT'
[Unit]
Description=GitHub Actions runner for flood-sr

[Service]
WorkingDirectory=%h/actions-runner
ExecStart=%h/actions-runner/bin/runsvc.sh
Restart=on-failure
RestartSec=5
KillMode=mixed
TimeoutStopSec=5min

[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now flood-sr-runner.service
systemctl --user is-active flood-sr-runner.service
