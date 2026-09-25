import pytest

from localagent.provision import _pick_release

WANT = "bin-macos-arm64"


def _asset(name):
    return {"name": name, "browser_download_url": f"https://example/{name}", "size": 1}


def test_skips_a_newer_release_without_binaries():
    """GitHub's "latest" llama.cpp release once carried only a text file."""
    releases = [
        {"tag_name": "v0.5.0", "assets": [_asset("nightly-tag.txt")]},
        {"tag_name": "b11183", "assets": [_asset("llama-b11183-bin-macos-x64.tar.gz"),
                                          _asset("llama-b11183-bin-macos-arm64.tar.gz")]},
        {"tag_name": "b11182", "assets": [_asset("llama-b11182-bin-macos-arm64.tar.gz")]},
    ]
    tag, asset = _pick_release(releases, WANT)
    assert tag == "b11183"
    assert asset["name"] == "llama-b11183-bin-macos-arm64.tar.gz"


def test_prereleases_count_but_drafts_do_not():
    """llama.cpp publishes its ordinary bNNNN builds as prereleases."""
    releases = [
        {"tag_name": "b3", "draft": True, "assets": [_asset("llama-b3-bin-macos-arm64.tar.gz")]},
        {"tag_name": "b2", "prerelease": True, "assets": [_asset("llama-b2-bin-macos-arm64.tar.gz")]},
        {"tag_name": "b1", "assets": [_asset("llama-b1-bin-macos-arm64.tar.gz")]},
    ]
    assert _pick_release(releases, WANT)[0] == "b2"


def test_no_matching_release_is_an_error():
    with pytest.raises(RuntimeError, match=WANT):
        _pick_release([{"tag_name": "v0.5.0", "assets": [_asset("nightly-tag.txt")]}], WANT)
