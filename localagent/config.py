"""Configuration loading and defaults for Loca.

Configuration is resolved with the following precedence (highest first):

1. Environment variables (LOCA_* and OPENAI_*)
2. A project-local ``loca.toml`` in the current working directory
3. A user-global config at ``~/.config/loca/config.toml``
4. Built-in defaults

Run ``loca --init`` to write a starter ``loca.toml`` you can edit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - fallback for 3.10
    import tomli as tomllib  # type: ignore


USER_CONFIG_PATH = Path.home() / ".config" / "loca" / "config.toml"
PROJECT_CONFIG_NAME = "loca.toml"

# Commands that are safe to auto-run in "allowlist" permission mode.
# These are read-only / inspection commands by default. Edit freely.
DEFAULT_ALLOWLIST = [
    "ls", "pwd", "cat", "head", "tail", "wc", "echo", "date", "whoami",
    "grep", "rg", "find", "tree", "stat", "file", "which", "type",
    "git", "python", "python3", "pip", "pip3", "node", "npm", "pnpm",
    "uv", "cargo", "go", "ruff", "pytest", "jq", "env", "uname",
]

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
    context_messages: int = 40  # hard cap on recent messages kept in context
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
    show_reasoning: bool = True  # show <think> reasoning (dimmed) from local models
    render_markdown: bool = True  # render the model's answers as Markdown (code blocks, lists)
    require_read_before_edit: bool = True  # refuse editing/overwriting a file not read this session
    max_steps: int = 25  # max tool-call iterations per user turn (main agent)
    subagent_max_steps: int = 15  # max tool-call iterations for a sub-agent
    max_subagent_depth: int = 2  # how deep sub-agents may spawn sub-agents
    max_parallel_agents: int = 4  # max sub-agents run concurrently by spawn_agents
    shell_timeout: int = 120  # seconds before a shell command is killed
    max_output_chars: int = 16000  # truncate tool output longer than this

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
            out[tier] = ModelSpec(**{k: v for k, v in spec.items() if k in valid})
        elif isinstance(spec, str):
            out[tier] = ModelSpec(model=spec)  # allow models.small = "id" shorthand
    return out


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
    data: dict[str, Any] = {}
    data.update(_load_toml(USER_CONFIG_PATH))
    data.update(_load_toml(Path.cwd() / PROJECT_CONFIG_NAME))
    data = _apply_env(data)
    if extra:
        data.update({k: v for k, v in extra.items() if v is not None})

    if "models" in data:
        data["models"] = _coerce_models(data["models"])

    # Zero-config: if no tiers are explicitly defined, discover local GGUF files
    # in the models directory and build tiers from them (user drops files; Loca
    # picks them up). Explicit [models.*] config always wins over discovery.
    if not data.get("models"):
        discovered = _autodiscover_models(
            data.get("models_dir") or "", data.get("kv_cache_type", "q8_0")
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

    # Only keep keys that Config actually understands.
    valid_keys = set(Config.__dataclass_fields__.keys())
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return Config(**filtered).normalized()


def _spec_from_local(lm, kv_cache_type: str = "q8_0") -> ModelSpec:
    """Build a managed-llama-server ModelSpec from a discovered local model, with a
    context window auto-sized to fit this machine's memory. The KV-cache type matters:
    a quantized cache (the default) costs less memory per token, so more context fits."""
    from .hardware import auto_ctx, kv_bytes_per_token

    prof = lm.profile()
    return ModelSpec(
        gguf=str(lm.path),
        ctx=auto_ctx(lm.size, bytes_per_token=kv_bytes_per_token(kv_cache_type)),
        description=f"local GGUF · {lm.path.name} (~{lm.size_gb:.0f} GB)",
        temperature=prof.get("temperature"),
        top_p=prof.get("top_p"),
        top_k=prof.get("top_k"),
        min_p=prof.get("min_p"),
        repeat_penalty=prof.get("repeat_penalty"),
    )


def _autodiscover_models(models_dir: str, kv_cache_type: str = "q8_0") -> dict[str, ModelSpec]:
    """Turn GGUFs in the models directory into tiers (empty dict if none found).

    One model => a single "default" tier. Two or more => a "small" tier (the
    smallest file, for fast/cheap work and the auto-router) and a "large" tier
    (the biggest, used as the default). Other files remain loadable via /model.
    """
    from .localmodels import discover

    found = discover(models_dir)
    if not found:
        return {}
    if len(found) == 1:
        return {"default": _spec_from_local(found[0], kv_cache_type)}
    return {
        "small": _spec_from_local(found[0], kv_cache_type),
        "large": _spec_from_local(found[-1], kv_cache_type),
    }


STARTER_CONFIG = """\
# Loca configuration. See `loca --help` and the README.
# Precedence: env vars > ./loca.toml > ~/.config/loca/config.toml > defaults.

# --- LLM / endpoint (LM Studio defaults; shared by all tiers) ---
base_url = "http://localhost:1234/v1"
api_key = "lm-studio"          # LM Studio ignores this; the SDK just needs a value
model = ""                      # used when no tiers are defined; "" = auto-detect
temperature = 0.2
max_tokens = 8192                # per-response cap incl. thinking; effort scales it (½× low … 2× max)
max_retries = 2                 # retry transient model/network errors (0 disables)
retry_base_delay = 0.5          # base backoff seconds; doubles each retry, capped + jittered
context_messages = 40
max_context_chars = 48000       # over this, older turns are summarized (not dropped)
compact_keep_recent = 6         # recent messages kept verbatim when compacting

# --- Agent behaviour ---
permission_mode = "ask"         # ask | allowlist | auto
restrict_to_workspace = true    # prompt before touching files outside the workspace
show_reasoning = true           # show <think> reasoning (dimmed) from local models
render_markdown = true          # render answers as Markdown (code highlighting, lists, headings)
require_read_before_edit = true # refuse editing/overwriting a file you haven't read this session
# Fine-grained rules that override the mode. Form: "Tool(glob)" or "Tool".
# Aliases: Bash/Shell=run_shell, Write=write_file, Edit=edit_file, Read=read_file.
# allow_rules = ["run_shell(git status*)", "run_shell(ls*)"]
# deny_rules  = ["run_shell(git push*)", "write_file(*.env)", "delete_path(*)"]
# ask_rules   = ["run_shell(git commit*)"]
effort = "medium"               # low | medium | high | max (tier choice + thoroughness)
plan_mode = false               # start read-only; investigate then present a plan
stream = true                   # stream model output token-by-token
max_steps = 25                  # max tool calls per turn (main agent)
subagent_max_steps = 15         # max tool calls per sub-agent
max_subagent_depth = 2          # how deep sub-agents may nest
max_parallel_agents = 4         # max sub-agents run concurrently (spawn_agents)
shell_timeout = 120
max_output_chars = 16000

# --- Workspace / capabilities ---
workspace = "."
# Skills are <name>/SKILL.md folders. Loca discovers them from the bundled built-ins,
# ~/.loca/skills (global), the project's .claude/skills (Claude-compatible), and
# skills_dir below (.loca/skills) — later layers win. Invoke a skill as /<skill-name>
# or just describe the task and Loca loads the matching skill on its own.
skills_dir = ".loca/skills"
memory_file = "AGENTS.md"
enable_web = true

# --- Web search backend ------------------------------------------------------
# "auto" uses the first keyed provider whose key is set (Tavily > Brave > SerpAPI),
# else keyless DuckDuckGo. Keys can live here or in env (TAVILY_API_KEY, etc.).
# search_provider = "auto"        # auto | duckduckgo | tavily | brave | serpapi
# tavily_api_key = ""
# brave_api_key = ""
# serpapi_api_key = ""

# --- Managed local inference (context window) --------------------------------
# Quantizing the KV cache (q8_0) ~halves its memory vs f16, so a big model reaches
# ~128k context on a memory-bound Mac. flash_attn = "auto" enables it when needed.
# kv_cache_type = "q8_0"          # f16 | q8_0 | q5_1 | q5_0 | q4_1 | q4_0
# flash_attn = "auto"             # auto | on | off

# --- Lifecycle hooks (OPTIONAL) ---------------------------------------------
# Run a shell command at lifecycle events. A PostToolUse hook on edits is a cheap
# way to surface problems the moment they appear: its output is fed back to the
# model, so a failing check forces the model to react instead of moving on. Keep
# it FAST (format / lint / typecheck) — full test or app verification is better
# done once at the end of a change (load the `verify` skill), not after every edit.
#
# [[hooks]]
# event = "PostToolUse"
# matcher = "edit_file"          # fires after edit_file (add a second hook for write_file)
# command = "ruff check . 2>&1 | tail -20"

# --- Model tiers & routing (OPTIONAL) ---------------------------------------
# Define tiers to let Loca pick between a small/fast model and a large/powerful
# one. Load both models in LM Studio (it serves them by id on the same port).
# After defining tiers, set default_tier and (optionally) routing_mode = "auto".
#
# routing_mode = "auto"          # auto = classify each task and pick a tier
# default_tier = "large"         # tier the main agent uses (and the auto fallback)
# router_tier  = "small"         # cheap tier used to classify tasks in auto mode
#
# [models.small]
# model = "qwen2.5-7b-instruct"
# description = "Fast and cheap. Good for simple edits, quick questions, summaries."
#
# [models.large]
# model = "qwen2.5-32b-instruct"
# description = "Slower but powerful. Use for complex reasoning, multi-step coding, debugging."
"""


def write_starter_config(path: Path | None = None) -> Path:
    """Write a starter loca.toml into the current directory."""
    target = path or (Path.cwd() / PROJECT_CONFIG_NAME)
    target.write_text(STARTER_CONFIG, encoding="utf-8")
    return target
