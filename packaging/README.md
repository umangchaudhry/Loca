# Building the Mac installer

`packaging/build.sh` builds `dist/Loca-<version>.pkg`, which installs
`/Applications/Loca.app` and links `/usr/local/bin/loca` into it.

```bash
packaging/build.sh              # unsigned, to try on this Mac
packaging/build.sh --sign       # Developer ID–signed
packaging/build.sh --notarize   # signed, notarized and stapled: a release
```

Releases are built on a maintainer's Mac, not in CI, so the signing keys never
leave its keychain. To publish one:

```bash
# bump `version` in pyproject.toml and localagent/__init__.py, commit, then
packaging/build.sh --notarize
gh release create v0.2.0 dist/Loca-0.2.0.pkg --generate-notes
```

## What is in the app

```
Loca.app/Contents/
  MacOS/Loca           Swift window (app/main.swift), built with swiftc
  Resources/
    python/            python-build-standalone + Loca and its dependencies
    llama/             llama-server and its dylibs
    bin/loca           CLI launcher   (/usr/local/bin/loca links here)
    bin/loca-ui        server launcher (what the window runs)
```

- **One runtime.** The CLI and the app run the same bundled Python and
  llama-server, so they cannot drift apart. The launchers set
  `LOCA_LLAMA_SERVER_BIN` to the bundled llama-server.
- **Lifetime.** The window starts `webui --linger --exit-with-parent` and stops
  it with SIGTERM on quit, so models unload cleanly. `--exit-with-parent` covers
  the app crashing. Quitting from ⚙ settings also quits the app.
- **Environment.** Apps opened from the Dock get launchd's bare PATH. The window
  asks your login shell for its environment first (as VS Code does), so the
  agent finds Homebrew, nvm and the rest.
- **Models are not bundled.** They are downloaded into `~/.loca/models`, shared
  with the CLI and with source installs.
- **Output.** Server output goes to `~/.loca/logs/webui.log` (Help → Show Log).

## Pinned inputs

`versions.env` pins the Python and llama.cpp builds by SHA-256, and holds the
signing identities and the `notarytool` keychain profile. After bumping
llama.cpp, load a model and run a turn before releasing: its flags and
defaults change between builds.

## One-time signing setup

On a Mac with the Developer ID Application and Developer ID Installer
certificates in the login keychain:

```bash
xcrun notarytool store-credentials loca-notary \
  --key AuthKey_XXXXXXXXXX.p8 --key-id XXXXXXXXXX --issuer <issuer-uuid>
```

The API key comes from App Store Connect → Users and Access → Integrations →
Team Keys, with the Developer role.

## Notes

- The build works in `~/Library/Caches/loca-build` rather than the repo. A
  synced folder such as an iCloud Desktop stamps extended attributes that
  `codesign` rejects.
- Only git-tracked files are built into the app; `git add` a new file first.
- The pkg is not relocatable. Otherwise Installer would "upgrade" a Loca.app it
  found somewhere else, such as a dev build, instead of installing to
  /Applications.
