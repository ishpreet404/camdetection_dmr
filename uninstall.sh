#!/usr/bin/env bash
# Removes the RoomWatch service and command. Asks before deleting settings and recorded data.
set -uo pipefail
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
INSTALL_DIR=/opt/roomwatch

echo "Stopping and removing the RoomWatch service..."
$SUDO systemctl disable --now roomwatch 2>/dev/null
$SUDO rm -f /etc/systemd/system/roomwatch.service /usr/local/bin/roomwatch
$SUDO systemctl daemon-reload
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
rm -f "$DESK/RoomWatch.desktop"

read -rp "Also delete $INSTALL_DIR including settings, logs and snapshots? [y/N] " a
if [[ "$a" =~ ^[Yy]$ ]]; then
  $SUDO rm -rf "$INSTALL_DIR"
  echo "Deleted $INSTALL_DIR."
else
  echo "Kept $INSTALL_DIR (settings and data). Running install.sh again will reuse them."
fi
echo "RoomWatch uninstalled."
