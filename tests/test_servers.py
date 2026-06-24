"""The managed llama-server command picks up KV-cache quantization + flash attention,
which is what lets a big model reach a large context window on a memory-bound Mac."""

import io

from rich.console import Console

from localagent.config import Config, ModelSpec
from localagent.servers import LlamaServerManager


def _mgr(config):
    return LlamaServerManager(config, Console(file=io.StringIO(), force_terminal=False))


def test_build_command_quantizes_kv_and_enables_flash_attn(tmp_path):
    cmd = _mgr(Config()).build_command(  # defaults: kv_cache_type=q8_0, flash_attn=auto
        ModelSpec(gguf=str(tmp_path / "m.gguf"), ctx=65536), 9999
    )
    assert "-ctk" in cmd and "-ctv" in cmd and cmd.count("q8_0") == 2
    fa = cmd.index("-fa")
    assert cmd[fa + 1] == "on"  # auto => on, because the cache is quantized
    c = cmd.index("-c")
    assert cmd[c + 1] == "65536"


def test_build_command_f16_cache_skips_quant_and_flash_attn(tmp_path):
    # f16 cache + auto flash attn => neither flag emitted (llama.cpp's own default applies).
    cmd = _mgr(Config(kv_cache_type="f16")).build_command(
        ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999
    )
    assert "-ctk" not in cmd and "-ctv" not in cmd
    assert "-fa" not in cmd


def test_build_command_flash_attn_can_be_forced_off(tmp_path):
    cmd = _mgr(Config(kv_cache_type="q8_0", flash_attn="off")).build_command(
        ModelSpec(gguf=str(tmp_path / "m.gguf")), 9999
    )
    assert "-ctk" in cmd  # cache still quantized
    fa = cmd.index("-fa")
    assert cmd[fa + 1] == "off"
