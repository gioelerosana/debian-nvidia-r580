#!/bin/sh
# Installatore pulito per il repository APT personale NVIDIA R580 + CUDA 12.9 + Container Toolkit
# su Debian 13 (trixie) amd64 (+ multiarch i386 opzionale per Steam/Wine).
#
# Uso:
#   curl -fsSL https://raw.githubusercontent.com/gioelerosana/debian-nvidia-r580/main/install.sh | sudo sh
#   sudo apt install nvidia-r580-full       # driver R580 + CUDA 12.9 + Container Toolkit + tools
#   sudo apt install nvidia-r580-desktop    # solo driver R580 + nvidia-smi + tools (+ i386)
set -eu

REPO_OWNER="gioelerosana"
REPO_NAME="debian-nvidia-r580"
RELEASE_TAG="apt-trixie"
BASE_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}/releases/download/${RELEASE_TAG}"
KEYRING="/usr/share/keyrings/nvidia-r580-personal.gpg"
SOURCES="/etc/apt/sources.list.d/nvidia-r580-personal.sources"
PREFS="/etc/apt/preferences.d/90-nvidia-r580-personal"

if [ "$(id -u)" -ne 0 ]; then
    echo "ERRORE: eseguire come root (es. ... | sudo sh)." >&2
    exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y --no-install-recommends ca-certificates curl
fi

echo ">> Abilitazione multiarch i386 (per librerie 32-bit Steam/Wine)..."
if ! dpkg --print-foreign-architectures | grep -qx i386; then
    dpkg --add-architecture i386
fi

echo ">> Installazione chiave GPG del repository..."
install -d -m 0755 /usr/share/keyrings
tmpkey=$(mktemp)
trap 'rm -f "$tmpkey"' EXIT
curl -fsSL --retry 3 "${BASE_URL}/pubkey.gpg" -o "$tmpkey"
install -m 0644 "$tmpkey" "$KEYRING"

echo ">> Configurazione sorgente APT (${SOURCES})..."
cat > "$SOURCES" <<EOF
Types: deb
URIs: ${BASE_URL}/
Suites: ./
Architectures: amd64 i386
Signed-By: ${KEYRING}
EOF
chmod 0644 "$SOURCES"

echo ">> Configurazione APT pinning (${PREFS})..."
cat > "$PREFS" <<'EOF'
# Dai priorita' al repository personale NVIDIA R580 rispetto ai driver 550 di Debian,
# senza mai forzare downgrade silenziosi (priorita' 990 < 1000).
Package: *
Pin: release o=GioeleRosana-NVIDIA-R580
Pin-Priority: 990
EOF
chmod 0644 "$PREFS"

echo ">> Aggiornamento indici APT..."
apt-get update

cat <<'EOF'

===========================================================================
Repository personale NVIDIA R580 configurato con successo!

Scegli cosa installare:
  1) Suite completa (Driver R580 + nvidia-smi + i386 + CUDA 12.9 + Container Toolkit + DKMS tools):
     sudo apt install linux-headers-amd64 nvidia-r580-full

  2) Solo desktop/gaming (Driver R580 + nvidia-smi + i386 + DKMS tools):
     sudo apt install linux-headers-amd64 nvidia-r580-desktop

  3) Componenti singoli:
     sudo apt install nvidia-driver nvidia-driver-cuda nvidia-r580-debian-tools
     sudo apt install cuda-toolkit-12-9 nvidia-r580-cuda-env
     sudo apt install nvidia-container-toolkit
===========================================================================
EOF
