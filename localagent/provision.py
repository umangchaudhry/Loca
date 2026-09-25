"""Download a prebuilt llama.cpp ``llama-server`` — no Homebrew required.

Fetches the latest official macOS build from ggml-org/llama.cpp's GitHub releases
into ``~/.loca/bin`` so the local-model path works on a bare Mac with only Python.
The macOS build is a flat directory of binaries + dylibs where ``llama-server``
finds its libraries via ``@loader_path`` (the same directory), so we just drop the
whole bin directory's contents into ``~/.loca/bin``.

An existing ``llama-server`` on ``PATH`` (e.g. ``brew install llama.cpp``) is always
preferred; this is the fallback that removes the Homebrew dependency.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

# Recent releases, newest first. Not /releases/latest: llama.cpp publishes its
# bNNNN builds as prereleases, which "latest" skips, so it names a release with
# no binaries at all (v0.5.0 carries one text file). The newest release that
# actually has our asset is picked from the list instead.
RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30"
BIN_DIR = Path.home() / ".loca" / "bin"


def find_llama_server(config_bin: str = "llama-server") -> str | None:
    """Resolve a usable llama-server: an explicit path, then PATH, then ~/.loca/bin."""
    p = Path(config_bin).expanduser()
    if p.is_file() and os.access(p, os.X_OK):
        return str(p)
    found = shutil.which(config_bin)
    if found:
        return found
    managed = BIN_DIR / "llama-server"
    if managed.is_file():
        return str(managed)
    return None


def _asset_substring() -> str:
    if platform.system() != "Darwin":
        raise RuntimeError(
            f"Auto-download supports macOS only (this is {platform.system()}). Install "
            "llama.cpp yourself and set llama_server_bin, or use an OpenAI-compatible endpoint."
        )
    arch = "arm64" if platform.machine() in ("arm64", "aarch64") else "x64"
    return f"bin-macos-{arch}"


def _log(console, msg: str) -> None:
    (console.print if console is not None else print)(msg)


def _pick_release(releases: list[dict], want: str) -> tuple[str, dict]:
    """The newest non-draft release with a ``want`` tarball, and that asset.

    Prereleases count: that is how llama.cpp marks its ordinary builds.
    """
    for release in releases:
        if release.get("draft"):
            continue
        for asset in release.get("assets", []):
            if want in asset["name"] and asset["name"].endswith(".tar.gz"):
                return release.get("tag_name", "?"), asset
    raise RuntimeError(f"No '{want}' asset in the {len(releases)} most recent llama.cpp releases.")


def setup_llama(console=None) -> Path:
    """Download + install the latest macOS llama-server into ~/.loca/bin. Returns its path."""
    want = _asset_substring()
    _log(console, "Querying latest llama.cpp release…")
    req = urllib.request.Request(RELEASES_API, headers={"User-Agent": "loca"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.load(resp)
    tag, asset = _pick_release(releases, want)

    _log(console, f"Downloading {asset['name']} ({asset['size'] // 1_000_000} MB) [{tag}]…")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / asset["name"]
        urllib.request.urlretrieve(asset["browser_download_url"], tmp)
        with tarfile.open(tmp) as tf:
            try:
                tf.extractall(td, filter="data")  # py3.12+; trusted asset anyway
            except TypeError:
                tf.extractall(td)
        server = next(Path(td).rglob("llama-server"), None)
        if server is None:
            raise RuntimeError("Archive did not contain llama-server.")
        # Co-locate llama-server with all its dylibs (rpath = @loader_path).
        for item in server.parent.iterdir():
            dest = BIN_DIR / item.name
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            if item.is_symlink():
                os.symlink(os.readlink(item), dest)
            else:
                shutil.copy2(item, dest)

    # Clear the macOS quarantine flag so Gatekeeper doesn't block the binaries.
    subprocess.run(["xattr", "-dr", "com.apple.quarantine", str(BIN_DIR)], capture_output=True)
    target = BIN_DIR / "llama-server"
    target.chmod(0o755)

    # Verify it actually runs.
    try:
        out = subprocess.run([str(target), "--version"], capture_output=True, text=True, timeout=30)
        ver = ((out.stderr or "") + (out.stdout or "")).strip().splitlines()
        _log(console, f"Installed llama-server → {target}")
        if ver:
            _log(console, f"  {ver[0]}")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Downloaded llama-server but it failed to run: {exc}")
    return target
