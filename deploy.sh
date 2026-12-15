#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

REGISTRY=/etc/pi-projects/projects
UNIT_DIR="$HOME/.config/systemd/user"

cargo install --force --path .
rm -f "$HOME/.cargo/bin/claude-memory-mcp"

echo "Installed claude-memory to ~/.cargo/bin"
echo "Removed retired claude-memory-mcp executable"

mkdir -p "$UNIT_DIR"
install -m 0644 systemd/claude-memory-serve@.service \
    systemd/claude-memory-index-sandboxes.service \
    systemd/claude-memory-index-sandboxes.timer \
    "$UNIT_DIR/"
systemctl --user daemon-reload
systemctl --user enable --now claude-memory-index-sandboxes.timer

# One serve instance per registry id (`<id> <uid> <root>`; blank and # lines skipped).
while read -r id _; do
    [[ -z "$id" || "$id" == \#* ]] && continue
    systemctl --user enable "claude-memory-serve@$id.service"
    systemctl --user restart "claude-memory-serve@$id.service"
done < "$REGISTRY"

echo "Installed systemd user units; serve instances restarted for $REGISTRY"
