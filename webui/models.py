"""Finding, fetching and assigning GGUF models.

Loca's rule is that the models folder is the source of truth: drop a ``.gguf`` in
and it appears. That is fine once you have the files and unhelpful when you do
not, so this adds the missing half — search Hugging Face, download into the right
place with progress, and say which file serves which tier.

Loca picks tiers by size on its own (smallest → ``small``, biggest → ``large``)
and sizes each context window to the machine's RAM. Pinning only exists for when
you disagree with that; it is stored in ``~/.loca/settings.toml`` so the CLI
honours it too.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from localagent import download as curated
from localagent import hardware, settings
from localagent.llm import ModelRegistry
from localagent.localmodels import discover, resolve_models_dir

HUB_BROWSE = "https://huggingface.co/models?library=gguf&sort=trending"
HUB_SEARCH = "https://huggingface.co/models?library=gguf&sort=trending&search="

# Poll interval for download progress. The bytes are counted off the filesystem
# rather than hooked out of huggingface_hub, whose progress plumbing is private
# and has changed shape more than once.
_TICK = 1.0


def _hub():
    try:
        from huggingface_hub import HfApi

        return HfApi()
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError(
            "huggingface_hub is needed to search or download models. "
            "Install it with `pip install huggingface_hub`, or drop a .gguf "
            "into the models folder yourself."
        ) from exc


def _dir_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _repo_id(text: str) -> str:
    """Accept a repo id, a full URL, or a paste of either."""
    text = (text or "").strip().rstrip("/")
    if not text:
        return ""
    if "huggingface.co/" in text:
        text = text.split("huggingface.co/", 1)[1]
        for prefix in ("models/", "datasets/"):
            if text.startswith(prefix):
                text = text[len(prefix) :]
    parts = [p for p in text.split("/") if p]
    return "/".join(parts[:2])


def catalogue(config: Any) -> dict[str, Any]:
    """What is installed, what each tier uses, and what suits this machine."""
    models_dir = resolve_models_dir(config.models_dir)
    found = discover(config.models_dir)

    # The live tier assignment, read from the resolved config rather than
    # re-deriving it — that way an explicit [models.*] in loca.toml shows up too.
    serving: dict[str, str] = {}
    try:
        registry = ModelRegistry(config)
        for tier in registry.tiers():
            gguf = registry.spec(tier).gguf
            if gguf:
                serving[str(Path(gguf).expanduser().resolve())] = tier
    except Exception:
        pass

    pinned = settings.load_model_tiers()
    pinned_paths = set()
    for gguf in pinned.values():
        try:
            pinned_paths.add(str(Path(gguf).expanduser().resolve()))
        except OSError:
            pinned_paths.add(str(gguf))

    installed = []
    for model in found:
        try:
            key = str(Path(model.path).expanduser().resolve())
        except OSError:
            key = str(model.path)
        installed.append({
            "name": model.name,
            "path": str(model.path),
            "bytes": model.size,
            "files": model.files,
            "tier": serving.get(key, ""),
            "pinned": key in pinned_paths,
        })

    installed_names = {m["name"].lower() for m in installed}
    recommended = set(hardware.recommend_models())
    options = []
    for name, (repo, files, ram, blurb) in curated.CURATED.items():
        stem = (files[0].rsplit(".", 1)[0].lower() if files else name.lower())
        options.append({
            "name": name,
            "repo": repo,
            "file": files[0] if files else "",
            "ram": ram,
            "blurb": blurb,
            "recommended": name in recommended,
            "installed": any(stem in n or n in stem for n in installed_names),
        })

    return {
        "models_dir": str(models_dir),
        "ram_gb": hardware.total_ram_gb(),
        "installed": installed,
        "curated": options,
        "tiers": ["small", "large"],
        "auto": not pinned,
        "hub": HUB_BROWSE,
        "explain": (
            "Loca uses two models: a small one for quick work and routing, and a "
            "large one for the rest. It picks them by size and fits each context "
            "window to your RAM — pin one only if you disagree."
        ),
    }


def search(repo: str) -> dict[str, Any]:
    """The GGUF files in a Hugging Face repo, largest last."""
    repo_id = _repo_id(repo)
    if not repo_id or "/" not in repo_id:
        return {"ok": False, "error": "Give a repo like unsloth/Qwen3-8B-GGUF, or paste its URL."}
    try:
        api = _hub()
        info = api.model_info(repo_id, files_metadata=True)
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"Could not read {repo_id}: {type(exc).__name__}: {exc}"}

    files = []
    for entry in getattr(info, "siblings", None) or []:
        name = getattr(entry, "rfilename", "")
        if not name.lower().endswith(".gguf"):
            continue
        files.append({"file": name, "bytes": getattr(entry, "size", None) or 0})
    files.sort(key=lambda f: f["bytes"])
    return {
        "ok": True,
        "repo": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "files": files,
        "error": "" if files else "That repo has no .gguf files.",
    }


class Downloader:
    """One download at a time, with progress counted off the filesystem."""

    def __init__(self, bus: Any):
        self.bus = bus
        self._lock = threading.Lock()
        self.active: dict[str, Any] | None = None
        self._cancel = threading.Event()

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.active) if self.active else {}

    def start(self, repo: str, filename: str, models_dir: Any) -> dict[str, Any]:
        repo_id = _repo_id(repo)
        if not repo_id:
            return {"ok": False, "error": "No repo given."}
        with self._lock:
            if self.active:
                return {"ok": False, "error": f"Already downloading {self.active['repo']}."}
            self.active = {
                "repo": repo_id, "file": filename, "done": 0, "total": 0,
                "started": time.time(), "state": "starting",
            }
        self._cancel.clear()
        threading.Thread(
            target=self._run, args=(repo_id, filename, models_dir), daemon=True
        ).start()
        return {"ok": True, "repo": repo_id, "file": filename}

    def cancel(self) -> dict[str, Any]:
        """Stop reporting and let the transfer finish in the background.

        huggingface_hub has no interruption point we can reach from here, and
        killing it mid-file would leave a partial .gguf that looks installed."""
        self._cancel.set()
        return {"ok": True}

    def _publish(self, **fields: Any) -> None:
        with self._lock:
            if self.active is not None:
                self.active.update(fields)
                snapshot = dict(self.active)
            else:
                snapshot = dict(fields)
        self.bus.publish("model_progress", **snapshot)

    def _run(self, repo_id: str, filename: str, models_dir: Any) -> None:
        dest = resolve_models_dir(models_dir)
        dest.mkdir(parents=True, exist_ok=True)
        baseline = _dir_bytes(dest)
        total = 0
        try:
            api = _hub()
            info = api.model_info(repo_id, files_metadata=True)
            for entry in getattr(info, "siblings", None) or []:
                name = getattr(entry, "rfilename", "")
                if name == filename or (not filename and name.lower().endswith(".gguf")):
                    total += getattr(entry, "size", None) or 0
        except Exception:
            total = 0  # progress falls back to "bytes so far"
        self._publish(total=total, state="downloading")

        stop = threading.Event()

        def watch() -> None:
            while not stop.wait(_TICK):
                grown = max(0, _dir_bytes(dest) - baseline)
                self._publish(done=grown, state="downloading")

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            from huggingface_hub import hf_hub_download, snapshot_download

            if filename:
                path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest))
                paths = [path]
            else:
                snapshot_download(
                    repo_id=repo_id, allow_patterns=["*.gguf"], local_dir=str(dest)
                )
                paths = [str(dest)]
        except Exception as exc:
            stop.set()
            self._publish(state="failed", error=f"{type(exc).__name__}: {exc}")
            self.bus.publish(
                "line", text=f"model download failed: {type(exc).__name__}: {exc}", tone="error"
            )
            with self._lock:
                self.active = None
            return
        stop.set()
        self._publish(done=max(0, _dir_bytes(dest) - baseline), state="done", paths=paths)
        self.bus.publish("line", text=f"downloaded {repo_id} → {dest}", tone="ok")
        with self._lock:
            self.active = None
        self.bus.publish("models_changed")


def _resolved(found: list, pinned: dict[str, str]) -> dict[str, Any]:
    """Which model each slot ends up with — the same rule config applies."""
    def match(gguf: str):
        try:
            key = str(Path(gguf).expanduser().resolve())
        except OSError:
            key = str(gguf)
        for model in found:
            try:
                if str(Path(model.path).resolve()) == key:
                    return model
            except OSError:
                continue
        return None

    out = {}
    if found:
        out["small"] = match(pinned.get("small", "")) or found[0]
        out["large"] = match(pinned.get("large", "")) or found[-1]
    return out


def remove(path: str, models_dir: Any = None) -> dict[str, Any]:
    """Delete a model file. These are 10–20 GB each, so getting rid of one has
    to be possible without a terminal."""
    target = Path(path).expanduser()
    base = resolve_models_dir(models_dir).resolve()
    try:
        resolved = target.resolve()
    except OSError:
        return {"ok": False, "error": "No such file."}
    # The path comes from a browser: only ever a .gguf inside the models folder.
    if not resolved.is_file() or resolved.suffix.lower() != ".gguf":
        return {"ok": False, "error": "That is not a .gguf file."}
    if not resolved.is_relative_to(base):
        return {"ok": False, "error": "That file is not in the models folder."}

    removed = []
    for sibling in sorted(base.glob(f"{resolved.stem.rsplit('-0000', 1)[0]}*.gguf")):
        # Sharded models are several files; deleting one of them leaves a model
        # that looks present and cannot load.
        if sibling == resolved or sibling.stem.startswith(resolved.stem.rsplit("-0000", 1)[0]):
            try:
                sibling.unlink()
                removed.append(str(sibling))
            except OSError as exc:
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    # A pin pointing at a file that is gone would silently fall back to auto;
    # clearing it says so instead.
    for tier, gguf in settings.load_model_tiers().items():
        if str(Path(gguf).expanduser()) in removed or gguf == str(resolved):
            settings.set_model_tier(tier, None)
    return {"ok": True, "removed": removed}


def assign(
    tier: str,
    path: str | None,
    models_dir: Any = None,
    tiers: tuple[str, ...] = ("small", "large"),
) -> dict[str, Any]:
    """Pin a tier to a model file, or clear the pin with an empty path."""
    if tier not in tiers:
        return {"ok": False, "error": f"tier must be one of {', '.join(tiers)}"}
    if not path:
        settings.set_model_tier(tier, None)
        return {"ok": True, "tier": tier, "cleared": True}
    target = Path(path).expanduser()
    if not target.is_file() or target.suffix.lower() != ".gguf":
        return {"ok": False, "error": "That is not a .gguf file."}
    resolved = str(target.resolve())
    settings.set_model_tier(tier, resolved)

    # Two slots holding the same file is one tier, not two — and it silently
    # costs the routing and the fast path. If the other slot would now land on
    # the same model, move it to the best remaining one.
    other = "large" if tier == "small" else "small"
    found = discover(models_dir)
    if len(found) > 1:
        pinned = settings.load_model_tiers()
        landed = _resolved(found, pinned)
        chosen = landed.get(other)
        if chosen is not None and str(Path(chosen.path).resolve()) == resolved:
            rest = [m for m in found if str(Path(m.path).resolve()) != resolved]
            if rest:
                fallback = rest[-1] if other == "large" else rest[0]
                settings.set_model_tier(other, str(Path(fallback.path).resolve()))
                return {
                    "ok": True, "tier": tier, "path": resolved,
                    "moved": {"tier": other, "name": fallback.name},
                }
    return {"ok": True, "tier": tier, "path": resolved}
