"""Configuration loading and defaults for Loca.

Configuration is resolved with the following precedence (highest first):

1. Environment variables (LOCA_* and OPENAI_*)
2. A project-local ``loca.toml`` in the current working directory
3. A user-global config at ``~/.config/loca/config.toml``
4. Built-in defaults

``loca --init`` (setup.py) writes the user-global config for this machine;
``loca.toml.example`` at the repo root documents the full schema.
"""

from __future__ import annotations

import difflib
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - fallback for 3.10
    import tomli as tomllib  # type: ignore


USER_CONFIG_PATH = Path.home() / ".config" / "loca" / "config.toml"
PROJECT_CONFIG_NAME = "loca.toml"

# Commands "allowlist" mode may run without asking.
#
# These are NOT read-only and this is NOT a sandbox: python, pip, npm, cargo, go and
# git all execute arbitrary code (`python -c ...`, a package's install hook, a git
# hook). Allowlist mode is a convenience for a trusted project directory. Genuinely
# read-only commands (ls, cat, grep, git status, …) don't need to be listed: they are
# classified in permissions.py and never prompt in any mode.
DEFAULT_ALLOWLIST = [
    "git", "python", "python3", "pip", "pip3", "node", "npm", "pnpm",
    "uv", "cargo", "go", "ruff", "pytest", "make",
]

# Held back per tier when two local models can load together: enough for the other
# tier's own minimum KV cache and scratch, on top of its weights. Co-residency is only
# worth taking while both tiers keep at least _CO_RESIDENT_MIN_CTX tokens.
_CO_RESIDENT_CACHE_RESERVE = 2 * 1024**3
_CO_RESIDENT_MIN_CTX = 32768

VALID_MODES = ("ask", "allowlist", "auto")
VALID_ROUTING = ("manual", "auto")
VALID_EFFORT = ("low", "medium", "high", "max")

# How each effort level dials behaviour:
#   tier      - which model tier to prefer: "cheap", "power", or "route"
#               ("route" defers to the task-based router / default tier)
#   step_scale- multiplier on the tool-call step budget per turn
#   token_scale - multiplier on max_tokens per response. Thinking counts against
#               max_tokens, and effort scales the thinking budget (localmodels.py:
#               8192 tokens at high, uncapped at max) — so the response ceiling
#               must rise with it or the model gets cut off before it can act.
#   instruction - guidance injected into the system prompt
EFFORT_PROFILES = {
    "low": {
        "tier": "cheap",
        "step_scale": 0.5,
        "token_scale": 0.5,
        "instruction": "Work fast and minimal: prefer the cheapest viable approach, "
        "the fewest tool calls, and short answers. Don't over-investigate or spawn sub-agents unless truly needed.",
    },
    "medium": {
        "tier": "route",
        "step_scale": 1.0,
        "token_scale": 1.0,
        "instruction": "Balance speed and thoroughness. Verify the important parts.",
    },
    "high": {
        "tier": "power",
        "step_scale": 1.5,
        "token_scale": 1.5,
        "instruction": "Be thorough: investigate before acting, verify your work by "
        "running it or its tests, and consider edge cases. Use sub-agents for independent subtasks.",
    },
    "max": {
        "tier": "power",
        "step_scale": 2.0,
        "token_scale": 2.0,
        "instruction": "Maximize rigor: investigate deeply, verify thoroughly, check "
        "edge cases, and use sub-agents to parallelize work and cross-check conclusions before finishing.",
    },
}


@dataclass
class ModelSpec:
    """One model tier (e.g. "small", "large"). Unset fields fall back to the
    top-level Config defaults, so a tier usually only needs ``model``.

    Alternatively, set ``gguf`` (a path) and Loca will manage a local
    ``llama-server`` for this tier instead of connecting to a shared endpoint.
    """

    model: str = ""
    base_url: str | None = None
    api_key: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # Sampling (unset => server default, or the family profile in localmodels.py
    # when this tier points at a local gguf). top_p is sent as a standard param;
    # top_k / min_p / repeat_penalty go through the OpenAI client's extra_body.
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    description: str = ""  # guides the auto-router when choosing a tier
    # Managed-server fields (used when `gguf` is set):
    gguf: str = ""  # path to a .gguf file; Loca spawns llama-server for it
    mmproj: str = ""  # optional vision projector .gguf (for VL models)
    ctx: int = 0  # context size passed to llama-server (-c); 0 = server default
    port: int = 0  # fixed port; 0 = auto-pick a free port
    server_args: list[str] = field(default_factory=list)  # extra llama-server args


@dataclass
class Config:
    # --- LLM / endpoint (shared defaults for all tiers) ---
    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"  # LM Studio ignores this, but the SDK requires a value
    model: str = ""  # empty => auto-detect the first model the server reports
    temperature: float = 0.2
    # Per-response generation cap (llama.cpp n_predict), INCLUDING a reasoning
    # model's thinking. It's a limit, not a reservation — unused headroom costs
    # nothing. Scaled per request by the effort level's token_scale (½× at low,
    # 2× at max), so higher effort gets room to think *and* act.
    max_tokens: int = 8192
    # Resilience: retry transient model/network errors (timeouts, 5xx, rate limits,
    # dropped connections) with exponential backoff before failing the turn.
    max_retries: int = 2  # 0 disables retries
    retry_base_delay: float = 0.5  # base seconds; doubles each retry, capped + jittered
    # How long to wait for one response. Generous by design: a max-effort 16k-token
    # generation on a 30B local model legitimately takes many minutes, and abandoning
    # it mid-flight wastes all of that work.
    request_timeout: float = 900.0
    # Optional hard cap on how many recent messages stay in context. OFF by default:
    # max_context_chars already bounds the window, and a count cap forced the window
    # to slide on every request even with a nearly-empty context window — which moves
    # the prompt prefix, voids llama.cpp's prompt cache, and made every step re-process
    # the entire conversation (agent.AgentRunner.start_turn). When set, it is applied
    # at turn boundaries only.
    context_messages: int = 0
    # When the conversation exceeds this many characters (~4 chars/token), older
    # turns are summarized into a compact note instead of being silently dropped.
    max_context_chars: int = 48000
    compact_keep_recent: int = 6  # most-recent messages kept verbatim when compacting

    # --- Model tiers & routing ---
    # Map of tier name -> ModelSpec. Empty => a single implicit "default" tier
    # built from base_url/model above (backward compatible, works out of the box).
    models: dict[str, ModelSpec] = field(default_factory=dict)
    default_tier: str = ""  # which tier the main agent uses ("" => first/only tier)
    routing_mode: str = "manual"  # manual = always default_tier; auto = pick per task
    router_tier: str = ""  # tier used to classify tasks in auto mode (the cheap one)
    vision_tier: str = ""  # tier to use when a turn contains an image (auto-routed)
    # Managed local inference: when a tier sets `gguf`, Loca runs llama-server for it.
    llama_server_bin: str = "llama-server"
    llama_server_timeout: int = 180  # seconds to wait for a model to load
    llama_server_args: list[str] = field(default_factory=list)  # extra args for all servers
    # KV-cache element type for managed servers (llama.cpp -ctk/-ctv). Quantizing the
    # cache (q8_0 ≈ half the memory of f16, negligible quality loss) roughly doubles the
    # context that fits in memory — this is what lets a 30B+ model reach 128k on a Mac.
    kv_cache_type: str = "q8_0"  # f16 | q8_0 | q5_1 | q5_0 | q4_1 | q4_0
    # Flash attention (llama.cpp -fa). Required for a quantized KV cache. "auto" turns it
    # on automatically whenever kv_cache_type is quantized; force with "on"/"off".
    flash_attn: str = "auto"  # auto | on | off
    effort: str = "medium"  # low | medium | high | max — global effort dial
    plan_mode: bool = False  # start in read-only plan mode
    stream: bool = True  # stream model output token-by-token

    # --- Agent behaviour ---
    permission_mode: str = "ask"  # ask | allowlist | auto
    allowlist: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOWLIST))
    # Fine-grained rules that override the mode. Form: "Tool(glob)" or "Tool".
    allow_rules: list[str] = field(default_factory=list)
    deny_rules: list[str] = field(default_factory=list)
    ask_rules: list[str] = field(default_factory=list)
    restrict_to_workspace: bool = True  # prompt for file access outside the workspace
    # Show the model's thinking, dimmed, as it streams. Off by default: the toolbar
    # already reports "✻ thinking · 12s", and with it on every step of a turn was
    # narrated twice — once in the reasoning channel and again in the answer channel
    # ("Now let me run the tests." / "Let me run the tests:"). Ctrl-O toggles it live.
    show_reasoning: bool = False
    bell: bool = True  # ring the terminal bell when a slow turn finishes
    render_markdown: bool = True  # render the model's answers as Markdown (code blocks, lists)
    require_read_before_edit: bool = True  # refuse editing/overwriting a file not read this session
    # Per-turn file checkpoints, so /undo can put a bad edit back. Covers the file
    # tools (write/edit/move/delete/notebook); a shell command that writes files is
    # not tracked. Snapshots live outside the workspace, under ~/.loca/checkpoints.
    checkpoints: bool = True
    checkpoint_keep: int = 10        # how many recent turns stay undoable
    checkpoint_max_mb: int = 64      # skip snapshotting anything larger than this
    # Tool-call steps per turn before the main agent checks in ("keep going?"),
    # scaled by effort. Not a wall: an interactive turn carries on when told to,
    # and a turn nobody can be asked about stops here with a progress summary.
    max_steps: int = 100
    subagent_max_steps: int = 15  # max tool-call iterations for a sub-agent
    max_subagent_depth: int = 2  # how deep sub-agents may spawn sub-agents
    max_parallel_agents: int = 4  # max sub-agents run concurrently by spawn_agents
    # Cap on the report a sub-agent injects into the parent's context: an unbounded
    # report can consume the window the parent needs in order to act on it.
    subagent_result_chars: int = 4000
    shell_timeout: int = 120  # seconds before a shell command is killed
    max_output_chars: int = 16000  # truncate tool output longer than this
    # Default seconds before a lifecycle hook command is killed; an individual
    # [[hooks]] entry may override it with its own `timeout` key (see hooks.py).
    hook_timeout: int = 60

    # --- Workspace / capabilities ---
    workspace: str = "."  # directory the agent operates in
    # User-controlled folder of downloaded .gguf models (empty => ~/.loca/models).
    # Drop GGUFs here and Loca auto-discovers them; see localmodels.py.
    models_dir: str = ""
    # Skills are discovered (highest priority last) from the bundled built-ins, the
    # global ~/.loca/skills, the project's .claude/skills (Claude-compatible), and
    # `skills_dir` (.loca/skills natively). Each holds <name>/SKILL.md folders.
    skills_dir: str = ".loca/skills"  # relative to workspace (or absolute)
    commands_dir: str = ".loca/commands"  # user-defined slash commands
    agents_dir: str = ".loca/agents"  # named sub-agent definitions
    memory_file: str = "AGENTS.md"  # persistent project memory, loaded each session
    enable_web: bool = True
    # Web search backend. "auto" uses the first keyed provider with an API key present
    # (Tavily > Brave > SerpAPI), else falls back to keyless DuckDuckGo. Keys may be set
    # here or via env (TAVILY_API_KEY / BRAVE_API_KEY / SERPAPI_API_KEY).
    search_provider: str = "auto"  # auto | duckduckgo | tavily | brave | serpapi
    tavily_api_key: str = ""
    brave_api_key: str = ""
    serpapi_api_key: str = ""
    hooks: list[dict] = field(default_factory=list)  # lifecycle shell hooks
    mcp_servers: dict[str, dict] = field(default_factory=dict)  # external MCP servers

    def normalized(self) -> "Config":
        """Validate and clean up fields after loading."""
        if self.permission_mode not in VALID_MODES:
            raise ValueError(
                f"permission_mode must be one of {VALID_MODES}, got {self.permission_mode!r}"
            )
        if self.routing_mode not in VALID_ROUTING:
            raise ValueError(
                f"routing_mode must be one of {VALID_ROUTING}, got {self.routing_mode!r}"
            )
        if self.effort not in VALID_EFFORT:
            raise ValueError(f"effort must be one of {VALID_EFFORT}, got {self.effort!r}")
        if self.models:
            tiers = list(self.models)
            if not self.default_tier:
                self.default_tier = "large" if "large" in self.models else tiers[0]
            if self.default_tier not in self.models:
                raise ValueError(
                    f"default_tier {self.default_tier!r} is not a defined tier ({tiers})"
                )
            if not self.router_tier:
                self.router_tier = "small" if "small" in self.models else tiers[0]
            if self.router_tier not in self.models:
                raise ValueError(
                    f"router_tier {self.router_tier!r} is not a defined tier ({tiers})"
                )
            if self.vision_tier and self.vision_tier not in self.models:
                raise ValueError(
                    f"vision_tier {self.vision_tier!r} is not a defined tier ({tiers})"
                )
        else:
            # No tiers configured: routing has nothing to choose between.
            self.routing_mode = "manual"
        return self


def _warn_unknown_keys(keys, valid, where: str) -> None:
    """A typo'd config key silently doing nothing is one of the most expensive
    kinds of bug to find — warn, with a did-you-mean when one is close."""
    for key in keys:
        close = difflib.get_close_matches(key, sorted(valid), n=1)
        hint = f" — did you mean {close[0]!r}?" if close else ""
        warnings.warn(
            f"Unknown config key {key!r} in {where}; it is ignored{hint}",
            stacklevel=2,
        )


def _coerce_models(raw: Any) -> dict[str, ModelSpec]:
    """Turn a parsed [models.*] table into a dict of ModelSpec."""
    out: dict[str, ModelSpec] = {}
    if not isinstance(raw, dict):
        return out
    valid = set(ModelSpec.__dataclass_fields__.keys())
    for tier, spec in raw.items():
        if isinstance(spec, ModelSpec):
            out[tier] = spec
        elif isinstance(spec, dict):
            _warn_unknown_keys(
                (k for k in spec if k not in valid), valid, f"[models.{tier}]"
            )
            out[tier] = ModelSpec(**{k: v for k, v in spec.items() if k in valid})
        elif isinstance(spec, str):
            out[tier] = ModelSpec(model=spec)  # allow models.small = "id" shorthand
    return out


def _apply_auto_ctx(
    models: dict[str, ModelSpec],
    kv_cache_type: str,
    swa_full: bool = False,
    ubatch: int | None = None,
) -> None:
    """Give every managed (gguf) tier with no explicit ``ctx`` a real one.

    Without ``-c``, llama-server runs at its own 4096-token default while Loca's
    context budgets assume the auto-sized window — the session would overflow the
    real window long before Loca thought it was full. Sized like autodiscovery:
    this machine's memory, the KV-cache type actually in use, and (when the GGUF
    header is readable) the model's true trained context and KV geometry.
    """
    from .hardware import auto_ctx, model_kv_profile

    for spec in models.values():
        if not spec.gguf or spec.ctx:
            continue
        path = Path(spec.gguf).expanduser()
        if not path.is_file():
            continue  # missing file fails later with a clearer error
        bpt, native = model_kv_profile(path, kv_cache_type, swa_full, ubatch)
        spec.ctx = auto_ctx(path.stat().st_size, bytes_per_token=bpt, native_max=native)


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _apply_env(data: dict[str, Any]) -> dict[str, Any]:
    """Overlay environment variables onto a config dict."""
    env_map = {
        "LOCA_BASE_URL": "base_url",
        "OPENAI_BASE_URL": "base_url",
        "LOCA_API_KEY": "api_key",
        "OPENAI_API_KEY": "api_key",
        "LOCA_MODEL": "model",
        "LOCA_PERMISSION_MODE": "permission_mode",
        "LOCA_DEFAULT_TIER": "default_tier",
        "LOCA_ROUTING_MODE": "routing_mode",
        "LOCA_EFFORT": "effort",
        "LOCA_WORKSPACE": "workspace",
        "LOCA_MODELS_DIR": "models_dir",
        "LOCA_SKILLS_DIR": "skills_dir",
        "LOCA_MEMORY_FILE": "memory_file",
        "LOCA_SEARCH_PROVIDER": "search_provider",
        # Set by the Mac app's launchers to the llama-server bundled inside it.
        "LOCA_LLAMA_SERVER_BIN": "llama_server_bin",
    }
    for env_key, field_name in env_map.items():
        val = os.environ.get(env_key)
        if val:
            data[field_name] = val
    if os.environ.get("LOCA_TEMPERATURE"):
        data["temperature"] = float(os.environ["LOCA_TEMPERATURE"])
    if os.environ.get("LOCA_MAX_TOKENS"):
        data["max_tokens"] = int(os.environ["LOCA_MAX_TOKENS"])
    return data


def load_config(extra: dict[str, Any] | None = None) -> Config:
    """Load configuration from all sources and return a validated Config."""
    from .hardware import swa_full_requested, ubatch_requested

    data: dict[str, Any] = {}
    data.update(_load_toml(USER_CONFIG_PATH))
    data.update(_load_toml(Path.cwd() / PROJECT_CONFIG_NAME))
    data = _apply_env(data)
    if extra:
        data.update({k: v for k, v in extra.items() if v is not None})

    if "models" in data:
        data["models"] = _coerce_models(data["models"])
        # A hand-written gguf tier without `ctx` would get no -c flag at all
        # (llama-server's 4k default) while budgets assume far more: auto-size it.
        _apply_auto_ctx(
            data["models"],
            data.get("kv_cache_type", "q8_0"),
            swa_full_requested(data.get("llama_server_args") or ()),
            ubatch_requested(data.get("llama_server_args") or ()),
        )

    # Zero-config: if no tiers are explicitly defined, discover local GGUF files
    # in the models directory and build tiers from them (user drops files; Loca
    # picks them up). Explicit [models.*] config always wins over discovery.
    if not data.get("models"):
        discovered = _autodiscover_models(
            data.get("models_dir") or "",
            data.get("kv_cache_type", "q8_0"),
            swa_full_requested(data.get("llama_server_args") or ()),
            ubatch_requested(data.get("llama_server_args") or ()),
        )
        if discovered:
            data["models"] = discovered
            # Scale the compaction threshold to the default tier's (auto-sized)
            # context window, unless the user set max_context_chars explicitly.
            if "max_context_chars" not in data:
                from .hardware import compaction_chars

                default_spec = discovered.get("large") or next(iter(discovered.values()))
                if default_spec.ctx:
                    data["max_context_chars"] = compaction_chars(default_spec.ctx)

    # Only keep keys that Config actually understands — but say so, instead of
    # silently dropping a typo (e.g. `max_context_char`) on the floor.
    valid_keys = set(Config.__dataclass_fields__.keys())
    _warn_unknown_keys(
        (k for k in data if k not in valid_keys), valid_keys, "loca config"
    )
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return Config(**filtered).normalized()


def _spec_from_local(
    lm,
    kv_cache_type: str = "q8_0",
    reserve_bytes: int = 0,
    swa_full: bool = False,
    ubatch: int | None = None,
) -> ModelSpec:
    """Build a managed-llama-server ModelSpec from a discovered local model, with a
    context window auto-sized to fit this machine's memory. The KV-cache type matters:
    a quantized cache (the default) costs less memory per token, so more context fits.
    When the GGUF header is readable, the model's real trained context caps the
    window and its real KV geometry prices it (else conservative heuristics)."""
    from .hardware import auto_ctx, model_kv_profile

    bpt, native = model_kv_profile(lm.path, kv_cache_type, swa_full, ubatch)
    prof = lm.profile()
    return ModelSpec(
        gguf=str(lm.path),
        ctx=auto_ctx(lm.size, bytes_per_token=bpt, native_max=native,
                     reserve_bytes=reserve_bytes),
        description=f"local GGUF · {lm.path.name} (~{lm.size_gb:.0f} GB)",
        temperature=prof.get("temperature"),
        top_p=prof.get("top_p"),
        top_k=prof.get("top_k"),
        min_p=prof.get("min_p"),
        repeat_penalty=prof.get("repeat_penalty"),
    )


def _pinned_tiers(found: list) -> dict:
    """Discovered models the user has pinned to a tier, by path then by name."""
    try:
        from .settings import load_model_tiers
    except Exception:
        return {}
    wanted = load_model_tiers()
    if not wanted:
        return {}
    by_path = {str(Path(m.path).expanduser().resolve()): m for m in found}
    by_name = {m.name: m for m in found}
    out = {}
    for tier, gguf in wanted.items():
        try:
            key = str(Path(gguf).expanduser().resolve())
        except OSError:
            key = str(gguf)
        model = by_path.get(key) or by_name.get(Path(gguf).stem)
        if model is not None:
            out[tier] = model
    return out


def _autodiscover_models(
    models_dir: str,
    kv_cache_type: str = "q8_0",
    swa_full: bool = False,
    ubatch: int | None = None,
) -> dict[str, ModelSpec]:
    """Turn GGUFs in the models directory into tiers (empty dict if none found).

    One model => a single "default" tier. Two or more => a "small" tier (the
    smallest file, for fast/cheap work and the auto-router) and a "large" tier
    (the biggest, used as the default). Other files remain loadable via /model.
    """
    from .localmodels import discover

    found = discover(models_dir)
    if not found:
        return {}
    # Loca picks by size — smallest for the fast tier, biggest for the strong one
    # — unless the user has said otherwise (settings.toml [models]).
    pinned = _pinned_tiers(found)
    small = pinned.get("small") or found[0]
    large = pinned.get("large") or found[-1]
    if len(found) == 1 or small is large:
        return {"default": _spec_from_local(small, kv_cache_type, swa_full=swa_full, ubatch=ubatch)}
    # Prefer sizing both tiers so they can be resident TOGETHER: the small tier serves
    # auto-routing, low-effort turns and compaction summaries, and a tier sized as if
    # it owned the machine forces the other to be evicted every time it is needed.
    # But co-residency is not always possible — two big models on a 48GB Mac exceed
    # the GPU budget on weights alone — and paying for it with an 8k window would be a
    # much worse trade. So take it only when both tiers keep a usable context.
    joint = {
        "small": _spec_from_local(
            small, kv_cache_type, large.size + _CO_RESIDENT_CACHE_RESERVE, swa_full, ubatch
        ),
        "large": _spec_from_local(
            large, kv_cache_type, small.size + _CO_RESIDENT_CACHE_RESERVE, swa_full, ubatch
        ),
    }
    if all(spec.ctx >= _CO_RESIDENT_MIN_CTX for spec in joint.values()):
        return joint
    # Solo sizing: each tier gets the machine's full budget, and the memory arbiter
    # (servers.start) evicts an idle tier or shrinks the incoming one when both are
    # actually wanted at once.
    return {
        "small": _spec_from_local(small, kv_cache_type, swa_full=swa_full, ubatch=ubatch),
        "large": _spec_from_local(large, kv_cache_type, swa_full=swa_full, ubatch=ubatch),
    }
