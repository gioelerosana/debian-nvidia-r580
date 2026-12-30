#!/usr/bin/env python3
"""
sync-repo.py — Costruisce, verifica crittograficamente, firma e pubblica su
GitHub Releases il repository APT personale Debian 13 (trixie) contenente:
  - Driver NVIDIA R580 proprietario (amd64 + i386 + EGL companions + nvidia-driver-cuda/nvidia-smi)
  - CUDA 12.9 Toolkit (ultimo ramo CUDA compatibile con Pascal sm_61 e GCC 14)
  - NVIDIA Container Toolkit (ultimo ramo stabile)
  - Pacchetti helper Debian 13 (nvidia-r580-repo, nvidia-r580-debian-tools,
    nvidia-r580-cuda-env, nvidia-r580-desktop, nvidia-r580-full)

Ogni pacchetto upstream viene verificato contro i keyring GPG ufficiali NVIDIA
(InRelease -> Packages -> SHA256 del singolo .deb) prima di essere incluso.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import gzip
import hashlib
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS_DIR = ROOT / "keys"
BUILD_DIR = ROOT / "build"
CACHE_DIR = BUILD_DIR / "cache"
REPO_OUT = BUILD_DIR / "repo"

REPO_OWNER = os.environ.get("NVIDIA_REPO_OWNER", "gioelerosana")
REPO_NAME = os.environ.get("NVIDIA_REPO_NAME", "debian-nvidia-r580")
RELEASE_TAG = os.environ.get("NVIDIA_RELEASE_TAG", "apt-trixie")
APT_ORIGIN = "GioeleRosana-NVIDIA-R580"
APT_LABEL = "Personal NVIDIA R580 + CUDA 12.9 + Container Toolkit"
APT_CODENAME = "trixie"
DRIVER_BRANCH = "580"
CUDA_MAJOR_MINOR = "12-9"

NVIDIA_BASE = "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64"
CTK_BASE = "https://nvidia.github.io/libnvidia-container/stable/deb/amd64"

DEFAULT_GNUPGHOME = Path.home() / ".local/share/debian-nvidia-r580/gnupg"

# Pacchetti NVIDIA da ESCLUDERE esplicitamente (si usano i pacchetti nativi Debian
# o non servono su desktop Pascal).
SKIP_PACKAGES = {
    "dkms",
    "dh-dkms",
    "dkms-test-dkms",
    "dkms-noautoinstall-test-dkms",
    "dkms-replace-test-dkms",
    "collectx-bringup",
    "cuda-compat-13-0",
    "nvidia-kernel-open-dkms",
    "nvidia-open",
    "nvidia-open-580",
    "nvidia-fabricmanager",
    "nvidia-fabricmanager-dev",
    "nvidia-imex",
    "nvlink5",
    "nvlink5-580",
}

DRIVER_SEEDS = [
    ("nvidia-driver", "amd64"),
    ("nvidia-driver-cuda", "amd64"),
    ("nvidia-kernel-dkms", "amd64"),
    ("nvidia-driver-libs", "amd64"),
    ("nvidia-driver-libs", "i386"),
    ("nvidia-settings", "amd64"),
    ("nvidia-xconfig", "amd64"),
    ("nvidia-vdpau-driver", "i386"),
    ("nvidia-vulkan-icd", "i386"),
    ("nvidia-egl-icd", "i386"),
    ("nvidia-opencl-icd", "i386"),
    ("libcuda1", "amd64"),
    ("libcuda1", "i386"),
    ("libnvcuvid1", "i386"),
    ("libnvidia-encode1", "i386"),
    ("libnvidia-ml1", "i386"),
    ("libnvidia-ptxjitcompiler1", "i386"),
    ("libnvidia-pkcs11-openssl3", "amd64"),
]

CTK_SEEDS = [
    ("nvidia-container-toolkit", "amd64"),
    ("nvidia-container-toolkit-base", "amd64"),
    ("libnvidia-container-tools", "amd64"),
    ("libnvidia-container1", "amd64"),
    ("nvidia-container-runtime", "amd64"),
    ("nvidia-docker2", "amd64"),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=capture,
    )


@functools.lru_cache(maxsize=None)
def dpkg_cmp(v1: str, v2: str) -> int:
    if v1 == v2:
        return 0
    r = subprocess.run(["dpkg", "--compare-versions", v1, "lt", v2])
    return -1 if r.returncode == 0 else 1


def sort_versions(entries: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(entries, key=functools.cmp_to_key(lambda a, b: dpkg_cmp(a["Version"], b["Version"])))


def sanitize_filename(name: str) -> str:
    """GitHub Releases riscrive ':', '+', '~' in '.'. Sanitizziamo prima di apt-ftparchive."""
    return re.sub(r"[^A-Za-z0-9._-]", ".", name)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha512_file(path: Path) -> str:
    h = hashlib.sha512()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_sha256:
        if sha256_file(dest) == expected_sha256:
            return
        dest.unlink()

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 5):
        try:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry", "3",
                    "--retry-delay", "2",
                    "--connect-timeout", "20",
                    "-A", "debian-nvidia-r580-sync/1.0",
                    "-o", str(part),
                    url,
                ],
                check=True,
            )
            if expected_sha256:
                got = sha256_file(part)
                if got != expected_sha256:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA256 mismatch for {url}: got {got}, want {expected_sha256}")
            part.replace(dest)
            return
        except Exception as exc:
            part.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2 * attempt)


def parse_inrelease_hashes(inrelease_text: str, section: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    in_sec = False
    for line in inrelease_text.splitlines():
        if line.startswith(f"{section}:"):
            in_sec = True
            continue
        if in_sec:
            if not line.startswith(" "):
                in_sec = False
                continue
            parts = line.split()
            if len(parts) >= 3:
                hashes[parts[2]] = parts[0]
    return hashes


def verify_and_fetch_index(base_url: str, keyring: Path, index_name: str, hash_algo: str) -> list[dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="apt-verify-") as td:
        tdp = Path(td)
        inrelease = tdp / "InRelease"
        download_file(f"{base_url}/InRelease", inrelease)
        r = subprocess.run(
            ["gpgv", "--keyring", str(keyring), str(inrelease)],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"GPG signature verification FAILED for {base_url}/InRelease:\n{r.stderr}")

        hashes = parse_inrelease_hashes(inrelease.read_text(encoding="utf-8", errors="replace"), hash_algo)
        if index_name not in hashes:
            raise RuntimeError(f"{index_name} not listed under {hash_algo} in {base_url}/InRelease")
        want_hash = hashes[index_name]

        idx_path = tdp / index_name
        download_file(f"{base_url}/{index_name}", idx_path)
        got_hash = sha256_file(idx_path) if hash_algo == "SHA256" else sha512_file(idx_path)
        if got_hash != want_hash:
            raise RuntimeError(f"{hash_algo} mismatch for {base_url}/{index_name}: got {got_hash}, want {want_hash}")

        raw_bytes = idx_path.read_bytes()
        if index_name.endswith(".gz"):
            raw_bytes = gzip.decompress(raw_bytes)
        elif index_name.endswith(".xz"):
            raw_bytes = lzma.decompress(raw_bytes)

        return parse_packages(raw_bytes.decode("utf-8", errors="replace"))


def parse_packages(raw: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    last_key = None
    for line in raw.splitlines():
        if not line.strip():
            if "Package" in cur:
                entries.append(cur)
            cur = {}
            last_key = None
        elif line.startswith((" ", "\t")) and last_key:
            cur[last_key] += "\n" + line
        elif ":" in line:
            k, v = line.split(":", 1)
            cur[k.strip()] = v.strip()
            last_key = k.strip()
    if "Package" in cur:
        entries.append(cur)
    return entries


def parse_deps(dep_str: str) -> list[list[tuple[str, str | None, str | None, str | None]]]:
    out = []
    if not dep_str:
        return out
    for part in dep_str.split(","):
        alts = []
        for alt in part.split("|"):
            m = re.match(
                r"\s*([a-z0-9+.-]+)(?::([a-z0-9]+))?(?:\s*\(\s*(<<|<=|=|>=|>>)\s*([^)\s]+)\s*\))?",
                alt.strip(),
            )
            if m:
                alts.append((m.group(1), m.group(2), m.group(3), m.group(4)))
        if alts:
            out.append(alts)
    return out


def version_satisfies(ver: str, op: str | None, req: str | None) -> bool:
    if not op or not req:
        return True
    c = dpkg_cmp(ver, req)
    if op == "=":
        return ver == req or ver.startswith(req + "-")
    if op == ">=":
        return c >= 0
    if op == ">>":
        return c > 0
    if op == "<=":
        return c <= 0
    if op == "<<":
        return c < 0
    return True


def index_by_pa(entries: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    idx: dict[tuple[str, str], list[dict[str, str]]] = {}
    for e in entries:
        idx.setdefault((e["Package"], e.get("Architecture", "amd64")), []).append(e)
    return idx


def resolve_closure(
    by_pa: dict[tuple[str, str], list[dict[str, str]]],
    seeds: list[tuple[str, str]],
    *,
    pin_version: str | None = None,
) -> dict[tuple[str, str], dict[str, str]]:
    selected: dict[tuple[str, str], dict[str, str]] = {}
    queue: list[tuple[str, str, str | None, str | None]] = [(p, a, None, None) for p, a in seeds]

    while queue:
        name, arch, op, req_ver = queue.pop(0)
        if name in SKIP_PACKAGES:
            continue
        cands = list(by_pa.get((name, arch), []))
        if arch != "all":
            cands.extend(by_pa.get((name, "all"), []))
        if not cands:
            continue

        # Se esiste una versione esattamente pari a pin_version (es. 580.196.11-1),
        # usiamo sempre quella per non sconfinare in rami 590+/620+.
        filtered = cands
        if pin_version:
            pinned = [c for c in cands if c["Version"] == pin_version]
            if pinned:
                filtered = pinned

        if op and req_ver:
            matching = [c for c in filtered if version_satisfies(c["Version"], op, req_ver)]
            if matching:
                filtered = matching

        chosen = sort_versions(filtered)[-1]
        key = (chosen["Package"], chosen["Architecture"])
        if key in selected:
            continue
        selected[key] = chosen

        for alts in parse_deps(chosen.get("Depends", "")):
            picked = None
            for aname, aarch, aop, aver in alts:
                if aname in SKIP_PACKAGES:
                    continue
                tarch = aarch or (arch if chosen["Architecture"] != "all" else "amd64")
                if (aname, tarch) in by_pa or (aname, "all") in by_pa:
                    picked = (aname, tarch, aop, aver)
                    break
            if picked:
                queue.append(picked)

    return selected


def build_deb(pkg_dir: Path, out_deb: Path) -> None:
    out_deb.parent.mkdir(parents=True, exist_ok=True)
    run(["dpkg-deb", "--root-owner-group", "-Zxz", "--build", str(pkg_dir), str(out_deb)], capture=True)


def build_helper_packages(
    out_dir: Path,
    *,
    driver_ver: str,
    cuda_ver: str,
    ctk_ver: str,
    pubkey_gpg: Path,
) -> list[Path]:
    built: list[Path] = []
    base_url = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{RELEASE_TAG}"

    with tempfile.TemporaryDirectory(prefix="helpers-") as td:
        tdp = Path(td)

        # 1. nvidia-r580-repo: keyring + DEB822 .sources + pin 990
        d = tdp / "nvidia-r580-repo"
        (d / "DEBIAN").mkdir(parents=True)
        (d / "usr/share/keyrings").mkdir(parents=True)
        (d / "etc/apt/sources.list.d").mkdir(parents=True)
        (d / "etc/apt/preferences.d").mkdir(parents=True)

        shutil.copy2(pubkey_gpg, d / "usr/share/keyrings/nvidia-r580-personal.gpg")
        os.chmod(d / "usr/share/keyrings/nvidia-r580-personal.gpg", 0o644)

        (d / "etc/apt/sources.list.d/nvidia-r580-personal.sources").write_text(
            f"Types: deb\n"
            f"URIs: {base_url}/\n"
            f"Suites: ./\n"
            f"Architectures: amd64 i386\n"
            f"Signed-By: /usr/share/keyrings/nvidia-r580-personal.gpg\n",
            encoding="utf-8",
        )
        (d / "etc/apt/preferences.d/90-nvidia-r580-personal").write_text(
            "# Prefer personal curated NVIDIA R580 + CUDA 12.9 + Container Toolkit repo\n"
            "# over Debian's 550 driver without forcing silent downgrades.\n"
            "Package: *\n"
            f"Pin: release o={APT_ORIGIN}\n"
            "Pin-Priority: 990\n",
            encoding="utf-8",
        )
        (d / "DEBIAN/control").write_text(
            "Package: nvidia-r580-repo\n"
            "Version: 1.0.0-1\n"
            "Section: admin\n"
            "Priority: optional\n"
            "Architecture: all\n"
            "Maintainer: Gioele Rosana <gioelerosana@users.noreply.github.com>\n"
            "Description: Personal signed APT repository configuration for NVIDIA R580 on Debian 13\n"
            " Installs the GPG signing key, DEB822 APT source, and clean pinning for\n"
            " the curated NVIDIA R580, CUDA 12.9, and Container Toolkit repository.\n",
            encoding="utf-8",
        )
        deb_path = out_dir / sanitize_filename("nvidia-r580-repo_1.0.0-1_all.deb")
        build_deb(d, deb_path)
        built.append(deb_path)

        # 2. nvidia-r580-debian-tools: nvidia-dkms-verify + APT hook + systemd boot guard + Pascal GSP hook
        d = tdp / "nvidia-r580-debian-tools"
        (d / "DEBIAN").mkdir(parents=True)
        (d / "usr/sbin").mkdir(parents=True)
        (d / "etc/apt/apt.conf.d").mkdir(parents=True)
        (d / "lib/systemd/system").mkdir(parents=True)
        (d / "etc/initramfs-tools/hooks").mkdir(parents=True)

        verify_script = d / "usr/sbin/nvidia-dkms-verify"
        verify_script.write_text(
            """#!/bin/sh
# Verify that the installed NVIDIA DKMS driver is bootable on Debian kernels.
set -u

PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export PATH

repair=false
load=false
all_installed=false
kernel=""

usage() {
    echo "Usage: $0 [--all-installed | --kernel RELEASE] [--repair] [--load]" >&2
    exit 2
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --all-installed) all_installed=true ;;
        --kernel)
            [ "$#" -ge 2 ] || usage
            kernel=$2
            shift
            ;;
        --repair) repair=true ;;
        --load) load=true ;;
        -h|--help) usage ;;
        *) usage ;;
    esac
    shift
done

if [ "$all_installed" = true ] && [ -n "$kernel" ]; then
    usage
fi

if ! driver_version=$(dpkg-query -W -f='${Version}' nvidia-kernel-dkms 2>/dev/null); then
    exit 0
fi
[ -n "$driver_version" ] || exit 0
driver_version=${driver_version%%-*}

# In container/chroot environments without installed Debian kernels, do not block APT.
if [ "$all_installed" = true ]; then
    has_kernel=false
    for image in /boot/vmlinuz-*; do
        if [ -e "$image" ] && [ -d "/lib/modules/${image#/boot/vmlinuz-}" ]; then
            has_kernel=true
            break
        fi
    done
    if [ "$has_kernel" = false ]; then
        echo "INFO: no installed Debian kernel under /boot/vmlinuz-* (container/chroot); skipping DKMS verify."
        exit 0
    fi
fi

kernel_list() {
    if [ -n "$kernel" ]; then
        printf '%s\\n' "$kernel"
    elif [ "$all_installed" = true ]; then
        for image in /boot/vmlinuz-*; do
            [ -e "$image" ] || continue
            release=${image#/boot/vmlinuz-}
            [ -d "/lib/modules/$release" ] || continue
            printf '%s\\n' "$release"
        done
    else
        uname -r
    fi
}

verify_kernel() {
    release=$1
    failed=false

    status=$(/usr/sbin/dkms status -m nvidia -v "$driver_version" -k "$release" 2>/dev/null || true)
    if ! printf '%s\\n' "$status" | grep -q ': installed$'; then
        echo "ERROR: NVIDIA $driver_version is not installed by DKMS for $release." >&2
        failed=true
    fi

    for module in nvidia nvidia_modeset nvidia_drm nvidia_uvm nvidia_peermem; do
        filename=$(/usr/sbin/modinfo -k "$release" -F filename "$module" 2>/dev/null || true)
        version=$(/usr/sbin/modinfo -k "$release" -F version "$module" 2>/dev/null || true)
        if [ -z "$filename" ] || [ ! -f "$filename" ]; then
            echo "ERROR: module $module is missing for $release." >&2
            failed=true
        elif [ "$version" != "$driver_version" ]; then
            echo "ERROR: module $module for $release is version ${version:-unknown}, expected $driver_version." >&2
            failed=true
        fi
    done

    initrd="/boot/initrd.img-$release"
    for ko in "/lib/modules/$release/updates/dkms/nvidia.ko"*; do
        if [ -e "$ko" ] && [ -e "$initrd" ] && [ "$ko" -nt "$initrd" ]; then
            echo "ERROR: $initrd is older than $ko (stale initramfs)." >&2
            failed=true
        fi
    done
    if [ ! -r "$initrd" ]; then
        echo "ERROR: initramfs $initrd is missing or unreadable." >&2
        failed=true
    elif command -v lsinitramfs >/dev/null 2>&1; then
        contents=$(lsinitramfs "$initrd" 2>/dev/null || true)
        for module in nvidia nvidia-modeset nvidia-drm nvidia-uvm nvidia-peermem; do
            if ! printf '%s\\n' "$contents" | grep -q "/$module\\.ko"; then
                echo "ERROR: $module is missing from $initrd." >&2
                failed=true
            fi
        done
    fi

    [ "$failed" = false ]
}

repair_kernel() {
    release=$1
    echo "Repairing NVIDIA DKMS for $release..." >&2

    /usr/sbin/dkms autoinstall -k "$release" || true
    if ! verify_kernel "$release" >/dev/null 2>&1; then
        /usr/sbin/dkms install -m nvidia -v "$driver_version" -k "$release" --force || return 1
    fi
    /usr/sbin/depmod -a "$release" || return 1
    /usr/sbin/update-initramfs -u -k "$release" || return 1
    verify_kernel "$release"
}

kernels=$(kernel_list)
[ -n "$kernels" ] || exit 0

result=0
for release in $kernels; do
    if verify_kernel "$release"; then
        echo "OK: NVIDIA $driver_version DKMS and initramfs verified for $release."
    elif [ "$repair" = true ]; then
        if repair_kernel "$release"; then
            echo "OK: NVIDIA $driver_version repaired and verified for $release."
        else
            echo "ERROR: NVIDIA repair failed for $release. Do not boot this kernel." >&2
            result=1
        fi
    else
        echo "ERROR: NVIDIA is not ready for $release. Do not boot this kernel." >&2
        result=1
    fi
done

if [ "$load" = true ] && [ "$result" -eq 0 ]; then
    if ! /usr/sbin/modprobe nvidia; then
        echo "ERROR: NVIDIA module could not be loaded on $(uname -r)." >&2
        result=1
    fi
fi

exit "$result"
""",
            encoding="utf-8",
        )
        os.chmod(verify_script, 0o755)

        (d / "etc/apt/apt.conf.d/99-nvidia-dkms-verify").write_text(
            "// Verify every installed kernel after an APT/dpkg transaction and repair\n"
            "// missing DKMS builds or stale initramfs images automatically.\n"
            'DPkg::Post-Invoke { "if [ -x /usr/sbin/nvidia-dkms-verify ]; then /usr/sbin/nvidia-dkms-verify --all-installed --repair; fi"; };\n',
            encoding="utf-8",
        )
        (d / "lib/systemd/system/nvidia-dkms-check.service").write_text(
            "[Unit]\n"
            "Description=Verify and recover NVIDIA DKMS before the display manager\n"
            "Documentation=man:dkms(8)\n"
            "After=local-fs.target systemd-modules-load.service\n"
            "Before=display-manager.service\n"
            "ConditionPathExists=/usr/sbin/nvidia-dkms-verify\n"
            "\n"
            "[Service]\n"
            "Type=oneshot\n"
            "ExecStart=/usr/sbin/nvidia-dkms-verify --repair --load\n"
            "RemainAfterExit=yes\n"
            "\n"
            "[Install]\n"
            "WantedBy=graphical.target\n",
            encoding="utf-8",
        )
        gsp_hook = d / "etc/initramfs-tools/hooks/zz-nvidia-pascal-drop-gsp"
        gsp_hook.write_text(
            """#!/bin/sh
# Pascal GPUs (GP10x, PCI IDs 0x1b.., 0x1c.., 0x1d.. under vendor 0x10de,
# including GTX 1050 0x1c81) have no GSP and never load gsp_*.bin (~100 MB).
# Drop unused GSP firmware from initramfs only when all detected NVIDIA GPUs are Pascal.
PREREQ=""
prereqs() { echo "$PREREQ"; }
case "$1" in prereqs) prereqs; exit 0 ;; esac

found_nv=false
all_pascal=true
for dev in /sys/bus/pci/devices/*; do
    [ -r "$dev/vendor" ] && [ -r "$dev/device" ] && [ -r "$dev/class" ] || continue
    [ "$(cat "$dev/vendor" 2>/dev/null)" = "0x10de" ] || continue
    cls=$(cat "$dev/class" 2>/dev/null)
    case "$cls" in
        0x03*) ;;
        *) continue ;;
    esac
    found_nv=true
    did=$(cat "$dev/device" 2>/dev/null)
    case "$did" in
        0x1b*|0x1c*|0x1d*) ;;
        *) all_pascal=false ;;
    esac
done

if [ "$found_nv" = true ] && [ "$all_pascal" = true ]; then
    rm -f "${DESTDIR}"/usr/lib/firmware/nvidia/[0-9]*/gsp_*.bin
fi
exit 0
""",
            encoding="utf-8",
        )
        os.chmod(gsp_hook, 0o755)

        postinst = d / "DEBIAN/postinst"
        postinst.write_text(
            "#!/bin/sh\nset -e\n"
            "if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then\n"
            "    systemctl daemon-reload || true\n"
            "    systemctl enable nvidia-dkms-check.service || true\n"
            "fi\n",
            encoding="utf-8",
        )
        os.chmod(postinst, 0o755)

        prerm = d / "DEBIAN/prerm"
        prerm.write_text(
            "#!/bin/sh\nset -e\n"
            "if [ \"$1\" = \"remove\" ] && [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then\n"
            "    systemctl disable nvidia-dkms-check.service || true\n"
            "fi\n",
            encoding="utf-8",
        )
        os.chmod(prerm, 0o755)

        (d / "DEBIAN/control").write_text(
            "Package: nvidia-r580-debian-tools\n"
            "Version: 1.0.0-1\n"
            "Section: admin\n"
            "Priority: optional\n"
            "Architecture: all\n"
            "Depends: dkms, kmod\n"
            "Maintainer: Gioele Rosana <gioelerosana@users.noreply.github.com>\n"
            "Description: Debian 13 DKMS verification and Pascal initramfs helpers for NVIDIA R580\n"
            " Provides nvidia-dkms-verify, an APT post-invoke verification/repair hook,\n"
            " a pre-display-manager systemd recovery unit, and an initramfs hook that\n"
            " omits unused GSP firmware blobs on Pascal GPUs (e.g. GTX 1050).\n",
            encoding="utf-8",
        )
        deb_path = out_dir / sanitize_filename("nvidia-r580-debian-tools_1.0.0-1_all.deb")
        build_deb(d, deb_path)
        built.append(deb_path)

        # 3. nvidia-r580-cuda-env: PATH + ld.so.conf.d for CUDA 12.9
        d = tdp / "nvidia-r580-cuda-env"
        (d / "DEBIAN").mkdir(parents=True)
        (d / "etc/profile.d").mkdir(parents=True)
        (d / "etc/ld.so.conf.d").mkdir(parents=True)
        (d / "etc/profile.d/cuda-12-9.sh").write_text(
            'if [ -d /usr/local/cuda-12.9/bin ]; then\n'
            '    case ":$PATH:" in\n'
            '        *":/usr/local/cuda-12.9/bin:"*) ;;\n'
            '        *) export PATH="/usr/local/cuda-12.9/bin${PATH:+:$PATH}" ;;\n'
            '    esac\n'
            'fi\n',
            encoding="utf-8",
        )
        (d / "etc/ld.so.conf.d/cuda-12-9.conf").write_text("/usr/local/cuda-12.9/lib64\n", encoding="utf-8")
        for hook_name in ("postinst", "postrm"):
            hp = d / "DEBIAN" / hook_name
            hp.write_text("#!/bin/sh\nset -e\nldconfig || true\n", encoding="utf-8")
            os.chmod(hp, 0o755)
        (d / "DEBIAN/control").write_text(
            f"Package: nvidia-r580-cuda-env\n"
            f"Version: {cuda_ver}\n"
            f"Section: devel\n"
            f"Priority: optional\n"
            f"Architecture: all\n"
            f"Depends: cuda-toolkit-12-9\n"
            f"Maintainer: Gioele Rosana <gioelerosana@users.noreply.github.com>\n"
            f"Description: Environment integration (PATH and ldconfig) for CUDA 12.9\n"
            f" Adds /usr/local/cuda-12.9/bin to login shells and registers\n"
            f" /usr/local/cuda-12.9/lib64 with ldconfig.\n",
            encoding="utf-8",
        )
        deb_path = out_dir / sanitize_filename(f"nvidia-r580-cuda-env_{cuda_ver}_all.deb")
        build_deb(d, deb_path)
        built.append(deb_path)

        # 4. nvidia-r580-desktop: metapackage driver proprietario + nvidia-driver-cuda + tools + i386
        d = tdp / "nvidia-r580-desktop"
        (d / "DEBIAN").mkdir(parents=True)
        (d / "DEBIAN/control").write_text(
            f"Package: nvidia-r580-desktop\n"
            f"Version: {driver_ver}\n"
            f"Section: metapackages\n"
            f"Priority: optional\n"
            f"Architecture: amd64\n"
            f"Depends: nvidia-driver (= {driver_ver}), nvidia-driver-cuda (= {driver_ver}), "
            f"nvidia-kernel-dkms (= {driver_ver}), nvidia-settings (= {driver_ver}), "
            f"nvidia-r580-debian-tools, nvidia-r580-repo\n"
            f"Recommends: nvidia-driver-libs:i386 (= {driver_ver}), nvidia-vulkan-icd:i386 (= {driver_ver}), "
            f"libcuda1:i386 (= {driver_ver})\n"
            f"Maintainer: Gioele Rosana <gioelerosana@users.noreply.github.com>\n"
            f"Description: Curated NVIDIA R580 proprietary desktop driver metapackage for Debian 13\n"
            f" Installs the proprietary NVIDIA R580 kernel module (required for Pascal),\n"
            f" userspace libraries, native nvidia-smi via nvidia-driver-cuda, nvidia-settings,\n"
            f" 32-bit gaming libraries, and Debian 13 DKMS/initramfs verification tools.\n",
            encoding="utf-8",
        )
        deb_path = out_dir / sanitize_filename(f"nvidia-r580-desktop_{driver_ver}_amd64.deb")
        build_deb(d, deb_path)
        built.append(deb_path)

        # 5. nvidia-r580-full: desktop + CUDA 12.9 + Container Toolkit
        d = tdp / "nvidia-r580-full"
        (d / "DEBIAN").mkdir(parents=True)
        (d / "DEBIAN/control").write_text(
            f"Package: nvidia-r580-full\n"
            f"Version: {driver_ver}\n"
            f"Section: metapackages\n"
            f"Priority: optional\n"
            f"Architecture: amd64\n"
            f"Depends: nvidia-r580-desktop (= {driver_ver}), cuda-toolkit-12-9 (= {cuda_ver}), "
            f"nvidia-r580-cuda-env, nvidia-container-toolkit (= {ctk_ver})\n"
            f"Maintainer: Gioele Rosana <gioelerosana@users.noreply.github.com>\n"
            f"Description: Full NVIDIA R580 + CUDA 12.9 + Container Toolkit stack for Debian 13\n"
            f" Installs the complete curated NVIDIA R580 proprietary driver stack,\n"
            f" CUDA 12.9 Toolkit (final branch supporting Pascal sm_61), and\n"
            f" NVIDIA Container Toolkit from one signed personal APT repository.\n",
            encoding="utf-8",
        )
        deb_path = out_dir / sanitize_filename(f"nvidia-r580-full_{driver_ver}_amd64.deb")
        build_deb(d, deb_path)
        built.append(deb_path)

    return built


def generate_apt_metadata(repo_dir: Path, gnupghome: Path, gpg_key: str | None) -> None:
    log(">> Generazione indici APT (Packages, Packages.gz, Packages.xz, Release, InRelease)...")
    res = run(["apt-ftparchive", "packages", "."], cwd=repo_dir, capture=True)
    # Rimuovi eventuale prefisso "./" in Filename: per compatibilita' pulita con GitHub Releases
    fixed_lines = []
    for line in res.stdout.splitlines():
        if line.startswith("Filename: ./"):
            line = "Filename: " + line[len("Filename: ./"):]
        fixed_lines.append(line)
    packages_txt = "\n".join(fixed_lines) + "\n"

    (repo_dir / "Packages").write_text(packages_txt, encoding="utf-8")
    with gzip.open(repo_dir / "Packages.gz", "wb", compresslevel=9) as gz:
        gz.write(packages_txt.encode("utf-8"))
    with lzma.open(repo_dir / "Packages.xz", "wb") as xz:
        xz.write(packages_txt.encode("utf-8"))

    # Rimuovi eventuali Release precedenti prima di rigenerare Release
    for f in ("Release", "Release.gpg", "InRelease"):
        (repo_dir / f).unlink(missing_ok=True)

    rel = run(
        [
            "apt-ftparchive",
            "-o", f"APT::FTPArchive::Release::Origin={APT_ORIGIN}",
            "-o", f"APT::FTPArchive::Release::Label={APT_LABEL}",
            "-o", f"APT::FTPArchive::Release::Suite={APT_CODENAME}",
            "-o", f"APT::FTPArchive::Release::Codename={APT_CODENAME}",
            "-o", "APT::FTPArchive::Release::Architectures=amd64 i386 all",
            "-o", "APT::FTPArchive::Release::Components=main",
            "-o", "APT::FTPArchive::Release::Description=Personal signed Debian 13 repo for NVIDIA R580, CUDA 12.9, Container Toolkit",
            "release",
            ".",
        ],
        cwd=repo_dir,
        capture=True,
    )
    (repo_dir / "Release").write_text(rel.stdout, encoding="utf-8")

    env = os.environ.copy()
    env["GNUPGHOME"] = str(gnupghome)
    key_args = ["-u", gpg_key] if gpg_key else []

    run(
        ["gpg", "--batch", "--yes", "--pinentry-mode", "loopback", "--passphrase", "",
         *key_args, "--digest-algo", "SHA256", "-abs", "-o", "Release.gpg", "Release"],
        cwd=repo_dir,
        env=env,
    )
    run(
        ["gpg", "--batch", "--yes", "--pinentry-mode", "loopback", "--passphrase", "",
         *key_args, "--digest-algo", "SHA256", "--clearsign", "-o", "InRelease", "Release"],
        cwd=repo_dir,
        env=env,
    )

    # Verifica immediata della firma prodotta
    run(["gpgv", "--keyring", str(KEYS_DIR / "pubkey.gpg"), str(repo_dir / "InRelease")], capture=True)
    log("   InRelease e Release.gpg firmati e verificati con pubkey.gpg.")


def gh_api(token: str, method: str, url: str, body: dict | None = None) -> tuple[int, dict | list | str]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "debian-nvidia-r580-sync/1.0",
    }
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def list_release_assets(token: str, release_id: int) -> dict[str, dict]:
    assets: dict[str, dict] = {}
    page = 1
    while True:
        code, data = gh_api(
            token,
            "GET",
            f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/{release_id}/assets?per_page=100&page={page}",
        )
        if code != 200 or not isinstance(data, list):
            raise RuntimeError(f"Failed listing release assets: {code} {data}")
        for a in data:
            assets[a["name"]] = a
        if len(data) < 100:
            break
        page += 1
    return assets


def delete_asset(token: str, asset_id: int) -> None:
    code, data = gh_api(
        token,
        "DELETE",
        f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/assets/{asset_id}",
    )
    if code not in (204, 404):
        raise RuntimeError(f"Failed deleting asset {asset_id}: {code} {data}")


def upload_asset(token: str, upload_base: str, file_path: Path) -> None:
    name = urllib.parse.quote(file_path.name)
    url = f"{upload_base}?name={name}"
    for attempt in range(1, 5):
        r = subprocess.run(
            [
                "curl",
                "-fsSL",
                "-X", "POST",
                "-H", f"Authorization: Bearer {token}",
                "-H", "Accept: application/vnd.github+json",
                "-H", "Content-Type: application/octet-stream",
                "--data-binary", f"@{file_path}",
                url,
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            return
        if attempt == 4:
            raise RuntimeError(f"Upload failed for {file_path.name}: {r.stderr}\n{r.stdout}")
        time.sleep(3 * attempt)


def publish_github_release(
    token: str,
    repo_dir: Path,
    *,
    driver_ver: str,
    cuda_ver: str,
    ctk_ver: str,
    total_pkgs: int,
    total_mb: float,
    workers: int,
) -> None:
    log(f">> Pubblicazione su GitHub Release {REPO_OWNER}/{REPO_NAME}@{RELEASE_TAG}...")
    body_md = (
        f"Repository APT firmato per Debian 13 (trixie) `amd64` + `i386`.\n\n"
        f"- **NVIDIA R580 (proprietario, Pascal/GTX 1050)**: `{driver_ver}`\n"
        f"- **CUDA Toolkit 12.9**: `{cuda_ver}`\n"
        f"- **NVIDIA Container Toolkit**: `{ctk_ver}`\n"
        f"- **Pacchetti totali**: `{total_pkgs}` ({total_mb:.1f} MB)\n\n"
        f"### Installazione rapida su Debian 13\n"
        f"```sh\n"
        f"curl -fsSL https://raw.githubusercontent.com/{REPO_OWNER}/{REPO_NAME}/main/install.sh | sudo sh\n"
        f"sudo apt install linux-headers-amd64 nvidia-r580-full\n"
        f"```\n"
    )

    code, rel = gh_api(token, "GET", f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/tags/{RELEASE_TAG}")
    if code == 404:
        code, rel = gh_api(
            token,
            "POST",
            f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases",
            {
                "tag_name": RELEASE_TAG,
                "target_commitish": "main",
                "name": f"Debian 13 APT Repo — NVIDIA {driver_ver} / CUDA {cuda_ver} / CTK {ctk_ver}",
                "body": body_md,
                "draft": False,
                "prerelease": False,
            },
        )
        if code not in (200, 201):
            raise RuntimeError(f"Failed creating release {RELEASE_TAG}: {code} {rel}")
    elif code == 200:
        gh_api(
            token,
            "PATCH",
            f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/{rel['id']}",
            {
                "name": f"Debian 13 APT Repo — NVIDIA {driver_ver} / CUDA {cuda_ver} / CTK {ctk_ver}",
                "body": body_md,
            },
        )
    else:
        raise RuntimeError(f"Failed fetching release {RELEASE_TAG}: {code} {rel}")

    release_id = rel["id"]
    upload_base = rel["upload_url"].split("{", 1)[0]
    existing = list_release_assets(token, release_id)
    log(f"   Asset gia' presenti nella release: {len(existing)}")

    metadata_names = {"Packages", "Packages.gz", "Packages.xz", "Release", "Release.gpg", "InRelease", "pubkey.gpg", "install.sh", "manifest.json"}
    all_local = sorted(p for p in repo_dir.iterdir() if p.is_file())
    deb_files = [p for p in all_local if p.name not in metadata_names]
    meta_files = [p for p in all_local if p.name in metadata_names]

    # 1. Carica solo i .deb nuovi o modificati
    to_upload: list[Path] = []
    skipped = 0
    for p in deb_files:
        ex = existing.get(p.name)
        if ex:
            local_size = p.stat().st_size
            digest = ex.get("digest") or ""
            if digest.startswith("sha256:"):
                if digest.split(":", 1)[1] == sha256_file(p):
                    skipped += 1
                    continue
            elif ex.get("size") == local_size:
                skipped += 1
                continue
            delete_asset(token, ex["id"])
        to_upload.append(p)

    log(f"   .deb invariati (skip): {skipped}, .deb da caricare: {len(to_upload)}")

    def _upload_one(path: Path) -> str:
        upload_asset(token, upload_base, path)
        return path.name

    if to_upload:
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex_pool:
            futs = [ex_pool.submit(_upload_one, p) for p in to_upload]
            for fut in concurrent.futures.as_completed(futs):
                name = fut.result()
                done += 1
                if done % 10 == 0 or done == len(to_upload):
                    log(f"   Caricati {done}/{len(to_upload)} .deb (ultimo: {name})")

    # 2. Carica i metadati APT (sempre aggiornati dopo i .deb per atomicita')
    log("   Aggiornamento metadati APT e chiave pubblica nella release...")
    for p in meta_files:
        ex = existing.get(p.name)
        if ex:
            delete_asset(token, ex["id"])
        upload_asset(token, upload_base, p)

    # 3. Pulisci eventuali vecchi .deb non piu' nel repo
    wanted_names = {p.name for p in all_local}
    obsolete = [a for name, a in existing.items() if name not in wanted_names]
    for a in obsolete:
        log(f"   Rimozione vecchio asset obsoleto: {a['name']}")
        delete_asset(token, a["id"])

    log(f">> Pubblicazione completata: https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/tag/{RELEASE_TAG}")


def main() -> int:
    os.umask(0o022)
    ap = argparse.ArgumentParser(description="Build, verify, sign, and publish personal Debian 13 NVIDIA R580 APT repo.")
    ap.add_argument("--driver-version", help="Pin specific R580 version (default: latest 580.*)")
    ap.add_argument("--publish", action="store_true", help="Publish built repo to GitHub Releases")
    ap.add_argument("--token-file", type=Path, help="Path to file containing GitHub token")
    ap.add_argument("--gnupghome", type=Path, default=Path(os.environ.get("GNUPGHOME", str(DEFAULT_GNUPGHOME))))
    ap.add_argument("--gpg-key", default=os.environ.get("APT_GPG_KEY"), help="GPG key fingerprint/ID to sign with")
    ap.add_argument("--workers", type=int, default=4, help="Parallel download/upload workers")
    ap.add_argument("--check-only", action="store_true", help="Only resolve and report upstream versions/counts")
    ap.add_argument(
        "--skip-if-unchanged",
        action="store_true",
        help="Skip download/build/publish when the live release manifest.json already matches upstream",
    )
    args = ap.parse_args()

    log(">> Verifica firme GPG e download indici upstream NVIDIA...")
    nv_entries = verify_and_fetch_index(NVIDIA_BASE, KEYS_DIR / "nvidia-cuda-3bf863cc.gpg", "Packages.gz", "SHA256")
    ctk_entries = verify_and_fetch_index(CTK_BASE, KEYS_DIR / "nvidia-container-toolkit.gpg", "Packages", "SHA512")

    nv_by_pa = index_by_pa(nv_entries)
    ctk_by_pa = index_by_pa(ctk_entries)

    # Trova la versione target R580
    r580_cands = [e for e in nv_by_pa.get(("nvidia-driver", "amd64"), []) if e["Version"].startswith(f"{DRIVER_BRANCH}.")]
    if not r580_cands:
        raise RuntimeError(f"Nessun driver ramo {DRIVER_BRANCH} trovato nell'indice NVIDIA")
    if args.driver_version:
        want_v = args.driver_version if "-" in args.driver_version else f"{args.driver_version}-1"
        driver_ver = want_v
    else:
        driver_ver = sort_versions(r580_cands)[-1]["Version"]

    cuda_cands = nv_by_pa.get((f"cuda-toolkit-{CUDA_MAJOR_MINOR}", "amd64"), [])
    cuda_ver = sort_versions(cuda_cands)[-1]["Version"]

    ctk_cands = ctk_by_pa.get(("nvidia-container-toolkit", "amd64"), [])
    ctk_ver = sort_versions(ctk_cands)[-1]["Version"]

    log(f"   Driver R580 target      : {driver_ver}")
    log(f"   CUDA Toolkit 12.9 target: {cuda_ver}")
    log(f"   Container Toolkit target: {ctk_ver}")

    driver_pkgs = resolve_closure(nv_by_pa, DRIVER_SEEDS, pin_version=driver_ver)
    cuda_pkgs = resolve_closure(nv_by_pa, [(f"cuda-toolkit-{CUDA_MAJOR_MINOR}", "amd64")])
    ctk_pkgs = resolve_closure(ctk_by_pa, CTK_SEEDS)

    # Unisci tutti i pacchetti upstream con relativo base URL
    all_upstream: list[tuple[str, dict[str, str]]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for base, mapping in ((NVIDIA_BASE, driver_pkgs), (NVIDIA_BASE, cuda_pkgs), (CTK_BASE, ctk_pkgs)):
        for entry in mapping.values():
            k = (entry["Package"], entry["Architecture"], entry["Version"])
            if k not in seen_keys:
                seen_keys.add(k)
                all_upstream.append((base, entry))

    total_bytes = sum(int(e.get("Size", "0")) for _, e in all_upstream)
    log(
        f">> Risoluzione completata: {len(driver_pkgs)} driver + {len(cuda_pkgs)} CUDA 12.9 + "
        f"{len(ctk_pkgs)} Container Toolkit = {len(all_upstream)} pacchetti unici "
        f"({total_bytes / 1024 / 1024:.1f} MB)"
    )

    if args.check_only:
        for base, e in sorted(all_upstream, key=lambda x: (x[1]["Package"], x[1]["Architecture"])):
            if base == NVIDIA_BASE and e["Version"] != driver_ver and not e["Package"].startswith(("cuda-", "libcu", "libnpp", "libnv", "nsight-", "gds-")):
                log(f"   [companion] {e['Package']}:{e['Architecture']} = {e['Version']}")
        return 0

    desired_packages = [
        {
            "package": e["Package"],
            "architecture": e["Architecture"],
            "version": e["Version"],
            "filename": sanitize_filename(Path(e["Filename"].lstrip("./")).name),
            "sha256": e["SHA256"],
            "size": int(e.get("Size", "0")),
        }
        for _, e in sorted(all_upstream, key=lambda x: (x[1]["Package"], x[1]["Architecture"]))
    ]

    if args.skip_if_unchanged:
        manifest_url = f"https://github.com/{REPO_OWNER}/{REPO_NAME}/releases/download/{RELEASE_TAG}/manifest.json"
        try:
            req = urllib.request.Request(manifest_url, headers={"User-Agent": "debian-nvidia-r580-sync/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                remote_manifest = json.loads(resp.read().decode("utf-8"))
            if (
                remote_manifest.get("driver_version") == driver_ver
                and remote_manifest.get("cuda_version") == cuda_ver
                and remote_manifest.get("container_toolkit_version") == ctk_ver
                and remote_manifest.get("packages") == desired_packages
            ):
                log(
                    f">> Nessun aggiornamento upstream rispetto alla release {RELEASE_TAG} "
                    f"(driver {driver_ver}, CUDA {cuda_ver}, CTK {ctk_ver}): skip."
                )
                return 0
            log(">> Rilevate differenze rispetto alla release pubblicata: procedo con la sincronizzazione.")
        except Exception as exc:
            log(f">> Impossibile confrontare manifest.json remoto ({exc}): procedo con la sincronizzazione completa.")

    # Scarica e verifica SHA256 di tutti i .deb upstream in build/cache/
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log(f">> Download e verifica SHA256 di {len(all_upstream)} pacchetti in {CACHE_DIR}...")

    def _fetch_pkg(item: tuple[str, dict[str, str]]) -> tuple[Path, dict[str, str]]:
        base, entry = item
        rel_fn = entry["Filename"].lstrip("./")
        raw_name = Path(rel_fn).name
        safe_name = sanitize_filename(raw_name)
        dest = CACHE_DIR / safe_name
        download_file(f"{base}/{rel_fn}", dest, expected_sha256=entry["SHA256"])
        return dest, entry

    downloaded: list[tuple[Path, dict[str, str]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_fetch_pkg, item) for item in all_upstream]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            downloaded.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(all_upstream):
                log(f"   Verificati {done}/{len(all_upstream)} pacchetti...")

    # Prepara directory pulita build/repo/ usando hardlink dalla cache
    if REPO_OUT.exists():
        shutil.rmtree(REPO_OUT)
    REPO_OUT.mkdir(parents=True)

    for cache_path, _ in downloaded:
        os.link(cache_path, REPO_OUT / cache_path.name)

    # Costruisci pacchetti helper personalizzati
    log(">> Costruzione pacchetti helper Debian 13...")
    helpers = build_helper_packages(
        REPO_OUT,
        driver_ver=driver_ver,
        cuda_ver=cuda_ver,
        ctk_ver=ctk_ver,
        pubkey_gpg=KEYS_DIR / "pubkey.gpg",
    )
    for h in helpers:
        log(f"   Creato {h.name}")

    # Copia pubkey.gpg e install.sh nella directory repo
    shutil.copy2(KEYS_DIR / "pubkey.gpg", REPO_OUT / "pubkey.gpg")
    shutil.copy2(ROOT / "install.sh", REPO_OUT / "install.sh")

    # Scrivi manifest.json
    manifest = {
        "driver_version": driver_ver,
        "cuda_version": cuda_ver,
        "container_toolkit_version": ctk_ver,
        "packages": [
            {
                "package": e["Package"],
                "architecture": e["Architecture"],
                "version": e["Version"],
                "filename": p.name,
                "sha256": e["SHA256"],
                "size": int(e.get("Size", "0")),
            }
            for p, e in sorted(downloaded, key=lambda x: (x[1]["Package"], x[1]["Architecture"]))
        ],
        "helpers": [h.name for h in helpers],
    }
    (REPO_OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Genera e firma indici APT
    generate_apt_metadata(REPO_OUT, args.gnupghome, args.gpg_key)

    if args.publish:
        token = None
        if args.token_file and args.token_file.exists():
            token = args.token_file.read_text(encoding="utf-8").strip()
        elif os.environ.get("GITHUB_TOKEN"):
            token = os.environ["GITHUB_TOKEN"].strip()
        else:
            default_tf = Path.home() / ".config/debian-nvidia-r580/github-token"
            if default_tf.exists():
                token = default_tf.read_text(encoding="utf-8").strip()
        if not token:
            raise RuntimeError("Token GitHub mancante: passa --token-file o imposta GITHUB_TOKEN")

        publish_github_release(
            token,
            REPO_OUT,
            driver_ver=driver_ver,
            cuda_ver=cuda_ver,
            ctk_ver=ctk_ver,
            total_pkgs=len(downloaded) + len(helpers),
            total_mb=total_bytes / 1024 / 1024,
            workers=args.workers,
        )

    log(">> Tutto completato con successo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
