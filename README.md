# Debian 13 (trixie) — Personal NVIDIA R580 + CUDA 12.9 + Container Toolkit APT Repo

Repository APT personale firmato GPG e ospitato gratuitamente su GitHub Releases (`apt-trixie`), progettato per installare e mantenere in modo pulito su **Debian 13 (trixie)** tutto lo stack NVIDIA per GPU **Pascal** (es. GTX 1050, ultimo ramo driver supportato: **R580**; ultimo ramo CUDA supportato per `sm_61`: **CUDA 12.9**):

- **Driver NVIDIA R580 proprietario** (`amd64` + `i386` per Steam/Wine + librerie EGL Wayland/GBM/XCB/Xlib + `nvidia-driver-cuda` con `nvidia-smi` nativo, senza conflitti OpenCL).
- **CUDA 12.9 Toolkit** (`cuda-toolkit-12-9`, compatibile con GCC 14 di Debian 13 e architettura Pascal `sm_61`).
- **NVIDIA Container Toolkit** (ultimo ramo stabile per Docker/Podman).
- **Pacchetti helper puliti Debian 13**:
  - `nvidia-r580-repo`: keyring GPG, sorgente DEB822 e pinning pulito (`Pin-Priority: 990`).
  - `nvidia-r580-debian-tools`: `nvidia-dkms-verify`, hook APT post-invoke, unità systemd `nvidia-dkms-check.service` e hook initramfs `zz-nvidia-pascal-drop-gsp` (risparmia ~100 MB nell'initramfs su GPU Pascal).
  - `nvidia-r580-cuda-env`: configura `PATH` (`/usr/local/cuda-12.9/bin`) e `ldconfig`.
  - `nvidia-r580-desktop` / `nvidia-r580-full`: metapacchetti pronti all'uso.

Nessun pacchetto spazzatura (`dkms` resta quello nativo di Debian, esclusi `collectx-bringup`, `cuda-compat-13-0`, `nvidia-kernel-open-dkms`, `nvidia-fabricmanager`, `nvidia-imex`). Ogni `.deb` upstream viene verificato contro i keyring GPG ufficiali NVIDIA (`3BF863CC` e `libnvidia-container`) prima di essere incluso e rifirmato con la chiave personale.

## Installazione su qualsiasi Debian 13 pulita

```sh
curl -fsSL https://raw.githubusercontent.com/gioelerosana/debian-nvidia-r580/main/install.sh | sudo sh
```

Poi scegli il profilo desiderato:

```sh
# Stack completo (driver R580 + nvidia-smi + i386 + CUDA 12.9 + Container Toolkit + tools)
sudo apt install linux-headers-amd64 nvidia-r580-full

# Solo desktop / gaming (driver R580 + nvidia-smi + i386 + tools)
sudo apt install linux-headers-amd64 nvidia-r580-desktop
```

Per Docker con GPU (dopo aver installato `nvidia-container-toolkit` o `nvidia-r580-full`):

```sh
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Mantenere aggiornato il repository

In locale, quando esce una nuova versione di R580 o Container Toolkit:

```sh
python3 sync-repo.py --check-only              # controlla le versioni disponibili
GITHUB_TOKEN=ghp_... python3 sync-repo.py --publish
```

Lo script è incrementale: carica su GitHub Releases solo i `.deb` nuovi o modificati (i ~3,7 GB di CUDA 12.9 invariati vengono saltati automaticamente).

### Automazione opzionale via GitHub Actions

Se vuoi che il workflow `.github/workflows/sync.yml` aggiorni automaticamente il repository ogni settimana:

1. Esporta la tua chiave GPG privata (conservata in `~/.local/share/debian-nvidia-r580/gnupg`):
   ```sh
   GNUPGHOME=~/.local/share/debian-nvidia-r580/gnupg gpg --armor --export-secret-keys
   ```
2. Salvala come GitHub Actions Secret chiamato `APT_GPG_PRIVATE_KEY` in **Settings → Secrets and variables → Actions**.

> **Backup chiave GPG**: fai sempre un backup sicuro di `~/.local/share/debian-nvidia-r580/gnupg`, perché è la chiave che firma `InRelease`.
