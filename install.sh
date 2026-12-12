#!/usr/bin/env bash
# RoomWatch one-click installer for NVIDIA Jetson (JetPack 6.x, Ubuntu 22.04).
#
#   bash install.sh          interactive install (asks 3 optional questions)
#   bash install.sh --yes    install with defaults, no questions
#
# Safe to run again: it updates the program and keeps your config.yaml and data.
set -Eeuo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$SRC_DIR/$(basename "${BASH_SOURCE[0]}")"

# Double-clicked from the file manager: reopen in a terminal so prompts and sudo work.
if [ ! -t 0 ] && [ -z "${ROOMWATCH_IN_TERMINAL:-}" ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  export ROOMWATCH_IN_TERMINAL=1
  if command -v gnome-terminal >/dev/null; then exec gnome-terminal -- bash "$SELF" "$@"; fi
  if command -v x-terminal-emulator >/dev/null; then exec x-terminal-emulator -e bash "$SELF" "$@"; fi
  if command -v xterm >/dev/null; then exec xterm -e bash "$SELF" "$@"; fi
fi

# ----------------------------------------------------------------- settings
INSTALL_DIR="/opt/roomwatch"
SERVICE="roomwatch"
# PyTorch wheels for JetPack 6 (from the Ultralytics Jetson guide). Override with env vars if they move.
TORCH_WHL="${TORCH_WHL:-https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.10.0-cp310-cp310-linux_aarch64.whl}"
TORCHVISION_WHL="${TORCHVISION_WHL:-https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.25.0-cp310-cp310-linux_aarch64.whl}"
CUDSS_DEB_URL="${CUDSS_DEB_URL:-https://developer.download.nvidia.com/compute/cudss/0.7.1/local_installers/cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb}"

ASSUME_YES=0
for arg in "$@"; do
  case "$arg" in
    -y|--yes) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,8p' "$SELF"; exit 0 ;;
  esac
done
[ -t 0 ] || ASSUME_YES=1

# ----------------------------------------------------------------- helpers
B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'
STEP=0
step() { STEP=$((STEP+1)); echo; echo "${B}[$STEP/9] $*${N}"; }
ok()   { echo "  ${G}✔${N} $*"; }
warn() { echo "  ${Y}!${N} $*"; }
die()  { echo "  ${R}✘ $*${N}"; finish 1; }
finish() {
  if [ -n "${ROOMWATCH_IN_TERMINAL:-}" ]; then read -rp "Press Enter to close this window..." _ || true; fi
  exit "${1:-0}"
}
trap 'echo; echo "${R}Install failed at line $LINENO. Re-run the installer after fixing the problem above.${N}"; finish 1' ERR

ask() {  # ask "Question" "default" -> REPLY
  local q="$1" def="${2:-}"
  if [ "$ASSUME_YES" = 1 ]; then REPLY="$def"; return; fi
  read -rp "  $q ${def:+[$def] }" REPLY || REPLY=""
  REPLY="${REPLY:-$def}"
}

if [ "$(id -u)" -eq 0 ]; then
  RUN_USER="${SUDO_USER:-root}"; SUDO=""
else
  RUN_USER="$(id -un)"; SUDO="sudo"
fi
as_user() { if [ "$(id -un)" = "$RUN_USER" ]; then "$@"; else sudo -u "$RUN_USER" -H "$@"; fi; }

echo "${B}RoomWatch installer${N} — people counting with over-capacity alarm"
echo "Installs to $INSTALL_DIR and runs as user '$RUN_USER'. Needs internet and about 15–30 minutes."
[ -n "$SUDO" ] && { echo "Your password is needed for system changes."; sudo -v; }
# keep sudo alive during the long install
if [ -n "$SUDO" ]; then ( while true; do sudo -n true; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) 2>/dev/null & fi

# ----------------------------------------------------------------- 1. checks
step "Checking this device"
IS_JETSON=0
if [ -f /etc/nv_tegra_release ]; then
  IS_JETSON=1
  L4T="$(head -n1 /etc/nv_tegra_release)"
  ok "Jetson detected: ${L4T%%,*}"
  grep -q "R36" /etc/nv_tegra_release || warn "This installer targets JetPack 6 (L4T R36). Other versions may need different PyTorch wheels."
else
  warn "Not a Jetson. Installing the generic version (fine for testing on a normal Ubuntu PC)."
fi
. /etc/os-release
ok "OS: $PRETTY_NAME, $(uname -m)"
PY="$(command -v python3 || true)"; [ -n "$PY" ] || die "python3 not found"
ok "Python: $($PY --version)"
curl -fsS --max-time 10 https://pypi.org >/dev/null 2>&1 && ok "Internet: reachable" || die "No internet connection (pypi.org unreachable)."
FREE_GB=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
[ "${FREE_GB:-0}" -ge 8 ] && ok "Free disk space: ${FREE_GB} GB" || warn "Only ${FREE_GB} GB free; at least 8 GB is recommended."

# ----------------------------------------------------------------- 2. system packages
step "Installing system packages"
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq python3-pip python3-venv python3-dev libopenblas-dev v4l-utils curl >/dev/null
ok "Base packages installed"
if [ "$IS_JETSON" = 1 ]; then
  if ! dpkg -s python3-libnvinfer >/dev/null 2>&1; then
    $SUDO apt-get install -y -qq python3-libnvinfer >/dev/null 2>&1 \
      && ok "TensorRT Python bindings installed" \
      || warn "Could not install TensorRT Python bindings; RoomWatch will use PyTorch on the GPU instead (a bit slower)."
  else
    ok "TensorRT Python bindings present"
  fi
  if ! dpkg -s cudss >/dev/null 2>&1; then
    TMP_DEB="$(mktemp -d)"
    if curl -fsSL -o "$TMP_DEB/cudss.deb" "$CUDSS_DEB_URL"; then
      $SUDO dpkg -i "$TMP_DEB/cudss.deb" >/dev/null
      $SUDO cp /var/cudss-local-tegra-repo-ubuntu2204-*/cudss-*-keyring.gpg /usr/share/keyrings/ 2>/dev/null || true
      $SUDO apt-get update -qq
      $SUDO apt-get install -y -qq cudss >/dev/null && ok "cuDSS installed (needed by PyTorch 2.10)" || warn "cuDSS install failed"
    else
      warn "Could not download cuDSS; PyTorch may fail to load on the GPU"
    fi
    rm -rf "$TMP_DEB"
  else
    ok "cuDSS present"
  fi
fi

# ----------------------------------------------------------------- 3. program files
step "Copying RoomWatch to $INSTALL_DIR"
if [ "$SRC_DIR" != "$INSTALL_DIR" ]; then
  $SUDO mkdir -p "$INSTALL_DIR"
  $SUDO rm -rf "$INSTALL_DIR/roomwatch"
  $SUDO cp -r "$SRC_DIR/roomwatch" "$INSTALL_DIR/"
  for f in config.example.yaml install.sh uninstall.sh roomwatch-cli README.md; do
    [ -f "$SRC_DIR/$f" ] && $SUDO cp "$SRC_DIR/$f" "$INSTALL_DIR/"
  done
fi
$SUDO mkdir -p "$INSTALL_DIR/data"
$SUDO chown -R "$RUN_USER":"$RUN_USER" "$INSTALL_DIR"
$SUDO find "$INSTALL_DIR" -maxdepth 1 -name '*.sh' -exec chmod +x {} +
$SUDO install -m 755 "$INSTALL_DIR/roomwatch-cli" /usr/local/bin/roomwatch
ok "Program files in place; 'roomwatch' command installed"

# ----------------------------------------------------------------- 4. python environment
step "Installing the AI software (the longest step)"
VENV="$INSTALL_DIR/venv"
VPY="$VENV/bin/python"
if [ ! -x "$VPY" ]; then
  # --system-site-packages lets the venv see JetPack's TensorRT bindings
  as_user python3 -m venv --system-site-packages "$VENV"
fi
as_user "$VPY" -m pip install -q -U pip wheel
if [ "$IS_JETSON" = 1 ]; then
  if ! as_user "$VPY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "  Downloading PyTorch for Jetson (about 300 MB)..."
    as_user "$VPY" -m pip install -q "$TORCH_WHL" "$TORCHVISION_WHL"
  fi
fi
as_user "$VPY" -m pip install -q ultralytics pyyaml "lap>=0.5.12" onnx onnxslim
[ "$IS_JETSON" = 1 ] && as_user "$VPY" -m pip install -q Jetson.GPIO || true
ok "Python packages installed"

CHECK='
import sys
import torch, cv2, ultralytics
cuda = torch.cuda.is_available()
try:
    import tensorrt; trt = tensorrt.__version__
except Exception as e:
    trt = None
print(f"torch={torch.__version__} cuda={cuda} trt={trt} ultralytics={ultralytics.__version__} opencv={cv2.__version__}")
'
REPORT="$(as_user "$VPY" -c "$CHECK" 2>&1 | tail -1)" || die "Python packages failed to import: $REPORT"
if [ "$IS_JETSON" = 1 ] && ! echo "$REPORT" | grep -q "trt=[0-9]"; then
  warn "TensorRT not importable; trying the NumPy 1.x compatibility fix"
  as_user "$VPY" -m pip install -q "numpy<2" "opencv-python<4.12" || true
  REPORT="$(as_user "$VPY" -c "$CHECK" 2>&1 | tail -1)" || true
fi
ok "$REPORT"
if [ "$IS_JETSON" = 1 ] && echo "$REPORT" | grep -q "cuda=False"; then
  warn "PyTorch cannot see the GPU. RoomWatch will run on the CPU (slow). Check JetPack version and the wheel URLs at the top of install.sh."
fi

# ----------------------------------------------------------------- 5. configuration
step "Setting up configuration"
CFG="$INSTALL_DIR/config.yaml"
CONF() { as_user "$VPY" -m roomwatch.configure "$CFG" "$@"; }
if [ -f "$CFG" ]; then
  ok "Keeping your existing config.yaml"
else
  as_user cp "$INSTALL_DIR/config.example.yaml" "$CFG"
  cd "$INSTALL_DIR"
  echo "  Press Enter to accept the value in brackets. Everything can be changed later with: roomwatch config"
  ask "Room name:" "Room 1"; CONF room_name="$REPLY"
  ask "Alarm when more than how many people?" "5"
  [[ "$REPLY" =~ ^[0-9]+$ ]] || REPLY=5
  CONF alarm.max_people="$REPLY"

  ask "Dashboard password (Enter for none):" ""
  [ -n "$REPLY" ] && CONF web.password="$REPLY"
  ok "Saved $CFG"
fi

# camera check
if command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null | grep -q "/dev/video"; then
  ok "Cameras found:"; v4l2-ctl --list-devices 2>/dev/null | sed 's/^/      /'
else
  warn "No USB camera detected right now. Plug it in; RoomWatch keeps retrying."
fi

# ----------------------------------------------------------------- 6. permissions
step "Granting camera and GPIO access to '$RUN_USER'"
for g in video gpio; do
  if getent group "$g" >/dev/null; then $SUDO usermod -aG "$g" "$RUN_USER"; ok "added to group $g"; fi
done

# ----------------------------------------------------------------- 7. model
step "Preparing the AI model (first time: downloads it and builds a TensorRT engine, 5–15 minutes)"
cd "$INSTALL_DIR"
PREP_LOG="$INSTALL_DIR/data/prepare.log"
if as_user "$VPY" -m roomwatch --config "$CFG" --prepare 2>&1 | tee "$PREP_LOG" | sed 's/^/      /' \
   && grep -q "^READY" "$PREP_LOG"; then
  ok "$(grep '^READY' "$PREP_LOG" | tail -1)"
else
  die "Model preparation failed; see $PREP_LOG"
fi

# ----------------------------------------------------------------- 8. service
step "Installing the background service (starts at boot, restarts on failure)"
GROUPS_LINE="SupplementaryGroups=video"
getent group gpio >/dev/null && GROUPS_LINE="$GROUPS_LINE gpio"
$SUDO tee /etc/systemd/system/$SERVICE.service >/dev/null <<EOF
[Unit]
Description=RoomWatch people counter
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_USER
$GROUPS_LINE
WorkingDirectory=$INSTALL_DIR
ExecStart=$VPY -m roomwatch --config $CFG
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
EOF
$SUDO systemctl daemon-reload
$SUDO systemctl enable $SERVICE >/dev/null 2>&1
$SUDO systemctl restart $SERVICE
sleep 5
systemctl is-active --quiet $SERVICE && ok "Service running" || warn "Service not running yet; check: roomwatch logs"

# ----------------------------------------------------------------- 9. shortcut
step "Adding a desktop shortcut"
PORT="$(grep -E '^\s+port:' "$CFG" | head -1 | tr -dc '0-9')"; PORT="${PORT:-8080}"
USER_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
DESK="$(as_user xdg-user-dir DESKTOP 2>/dev/null || echo "$USER_HOME/Desktop")"
if [ -d "$DESK" ]; then
  as_user tee "$DESK/RoomWatch.desktop" >/dev/null <<EOF
[Desktop Entry]
Type=Application
Name=RoomWatch Dashboard
Comment=Open the live people-counting dashboard
Exec=xdg-open http://localhost:$PORT
Icon=camera-web
Terminal=false
EOF
  as_user chmod +x "$DESK/RoomWatch.desktop"
  as_user gio set "$DESK/RoomWatch.desktop" metadata::trusted true 2>/dev/null || true
  ok "Shortcut created on the desktop"
else
  ok "No desktop folder; skipped"
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
echo "${G}${B}RoomWatch is installed and running.${N}"
echo "  Dashboard on this device:   http://localhost:$PORT"
[ -n "$IP" ] && echo "  From a phone or PC on the same network:   http://$IP:$PORT"
echo "  Commands:  roomwatch status | logs | restart | config | stop | start"
echo "  Note: log out and back in once so the new camera/GPIO group membership applies to your desktop session."
finish 0
