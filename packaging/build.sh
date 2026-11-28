#!/usr/bin/env bash
#
# Build Loca.app and the Loca-<version>.pkg that installs it plus the `loca` CLI.
#
#   packaging/build.sh              unsigned (ad-hoc) — to try it on this Mac
#   packaging/build.sh --sign       signed with the Developer ID certificates
#   packaging/build.sh --notarize   signed, notarized and stapled (implies --sign)
#
# Output: dist/Loca-<version>.pkg. The app is staged under ~/Library/Caches/loca-build
# (override with LOCA_BUILD_DIR), outside the repo: a synced folder such as an
# iCloud Desktop stamps extended attributes on files, which codesign rejects.
# Pinned inputs and signing identities live in packaging/versions.env.
#
# The app is built from git-tracked files only (working-tree contents), so
# stray local files never ship — `git add` a new file before building.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
# shellcheck source=versions.env
source "$here/versions.env"

sign=0
notarize=0
for arg in "$@"; do
  case "$arg" in
    --sign) sign=1 ;;
    --notarize) sign=1; notarize=1 ;;
    -h|--help) sed -n '3,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { echo "error: $*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] || die "builds on macOS only"
[ "$(uname -m)" = arm64 ] || die "builds on Apple Silicon only (the app is arm64-only)"

version="$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/pyproject.toml" | head -1)"
[ -n "$version" ] || die "no version in pyproject.toml"
build_no="$(git -C "$root" rev-list --count HEAD)"
pkg_id="$BUNDLE_ID.pkg"

work="${LOCA_BUILD_DIR:-$HOME/Library/Caches/loca-build}"
cache="$work/downloads"
build="$work/build"
dist="$root/dist"
app="$build/root/Applications/Loca.app"   # staged at its install path, for pkgbuild
res="$app/Contents/Resources"
py="$res/python/bin/python3"
pkg="$dist/Loca-$version.pkg"

# ---------------------------------------------------------------- inputs

fetch() {  # fetch <url> <sha256> → prints the cached path
  local url="$1" sha="$2" out
  out="$cache/$(basename "${url//%2B/+}")"
  mkdir -p "$cache"
  if [ ! -f "$out" ] || [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" != "$sha" ]; then
    echo "downloading $(basename "$out")" >&2
    curl -fL --retry 3 --progress-bar -o "$out.part" "$url"
    mv "$out.part" "$out"
  fi
  [ "$(shasum -a 256 "$out" | cut -d' ' -f1)" = "$sha" ] || die "checksum mismatch: $out"
  echo "$out"
}

step "Loca $version (build $build_no)"
python_tgz="$(fetch "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_BUILD/cpython-$PYTHON_VERSION%2B$PYTHON_BUILD-aarch64-apple-darwin-install_only_stripped.tar.gz" "$PYTHON_SHA256")"
llama_tgz="$(fetch "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_BUILD/llama-$LLAMA_BUILD-bin-macos-arm64.tar.gz" "$LLAMA_SHA256")"

rm -rf "$build"
mkdir -p "$app/Contents/MacOS" "$res/bin" "$res/llama" "$build/src" "$build/wheel" "$dist"

# ---------------------------------------------------------------- python

step "Python $PYTHON_VERSION"
tar -xzf "$python_tgz" -C "$res"   # → $res/python
pyver="$("$py" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
stdlib="$res/python/lib/python$pyver"

step "Loca and its dependencies"
git -C "$root" ls-files -z | rsync -a --from0 --files-from=- "$root/" "$build/src/"
before="$(ls "$res/python/bin")"
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_WARN_SCRIPT_LOCATION=1
"$py" -I -m pip wheel -q --no-deps -w "$build/wheel" "$build/src"
wheel="$(ls "$build/wheel"/loca-*.whl)"
"$py" -I -m pip install -q --no-cache-dir --only-binary=:all: "$wheel[web,pdf]"
# pip's console scripts carry this build's absolute path in their shebang and
# would be broken once installed; the launchers below replace them.
for f in $(ls "$res/python/bin"); do
  grep -qx "$f" <<<"$before" || rm -f "$res/python/bin/$f"
done

step "Trimming"
rm -rf "$stdlib"/{tkinter,idlelib,turtledemo,ensurepip,turtle.py} \
       "$stdlib"/lib-dynload/_tkinter* \
       "$res/python/lib"/{tcl*,tk*,itcl*,thread*,pkgconfig} "$res/python/lib"/libtcl* "$res/python/lib"/libtk* \
       "$res/python/include" "$res/python/share" \
       "$stdlib"/site-packages/pip "$stdlib"/site-packages/pip-*.dist-info \
       "$res/python/bin"/{pip,pip3,pip$pyver,idle3,idle$pyver,pydoc3,pydoc$pyver}
find "$res/python" -name __pycache__ -type d -prune -exec rm -rf {} +
# Prebuilt bytecode: the launchers run with -B, since a signed bundle is
# read-only. unchecked-hash .pycs are trusted without a source mtime check,
# which installers do not preserve.
"$py" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$res/python/lib" >/dev/null || true

# ---------------------------------------------------------------- llama.cpp

step "llama.cpp $LLAMA_BUILD"
tar -xzf "$llama_tgz" -C "$build"
# llama-server and every dylib it may load, side by side (its rpath is
# @loader_path); the other llama tools are not needed.
cp -a "$build/llama-$LLAMA_BUILD"/{llama-server,LICENSE} "$build/llama-$LLAMA_BUILD"/lib*.dylib "$res/llama/"

# ---------------------------------------------------------------- app shell

step "App shell"
swiftc -O -target "arm64-apple-macos$MIN_MACOS" -o "$app/Contents/MacOS/Loca" "$here/app/main.swift"
sed -e "s/@BUNDLE_ID@/$BUNDLE_ID/" -e "s/@VERSION@/$version/" -e "s/@BUILD@/$build_no/" \
    -e "s/@MIN_MACOS@/$MIN_MACOS/" "$here/app/Info.plist" > "$app/Contents/Info.plist"
plutil -lint -s "$app/Contents/Info.plist"
cp "$root/LICENSE" "$res/LICENSE"  # AGPL-3.0: the license text ships with every binary copy
for mod in loca:localagent loca-ui:webui; do
  sed "s/@MODULE@/${mod#*:}/" "$here/bin/launcher.sh" > "$res/bin/${mod%%:*}"
  chmod 755 "$res/bin/${mod%%:*}"
done
"$py" -I "$root/webui/mac/make_icon.py" "$res/loca.icns" >/dev/null

# ---------------------------------------------------------------- smoke test

step "Smoke test"
"$res/bin/loca" --version
"$res/bin/loca-ui" --help >/dev/null
"$res/llama/llama-server" --version 2>&1 | head -1
"$py" -I -B -c 'import ssl, urllib.request; urllib.request.urlopen("https://huggingface.co", timeout=20)' \
  || die "HTTPS from the bundled Python failed (certificate store?)"

# ---------------------------------------------------------------- signing

if [ "$sign" = 1 ]; then
  identity="$APP_IDENTITY"
  sign_opts=(--options runtime --timestamp)
  security find-identity -v -p codesigning | grep -qF "$identity" || die "no signing identity: $identity"
else
  identity="-"   # ad-hoc: runs on this Mac, blocked by Gatekeeper anywhere else
  sign_opts=()
fi
step "Signing (${identity})"
ent="$here/app/entitlements.plist"
# Inside out: every Mach-O file in Resources, then the app, which seals them.
# (--deep is deprecated for signing and would skip the entitlements.)
count=0
while IFS= read -r -d '' f; do
  if file -b "$f" | grep -q 'Mach-O'; then
    codesign --force ${sign_opts[@]+"${sign_opts[@]}"} --entitlements "$ent" --sign "$identity" "$f" 2>/dev/null \
      || codesign --force ${sign_opts[@]+"${sign_opts[@]}"} --entitlements "$ent" --sign "$identity" "$f"
    count=$((count + 1))
  fi
done < <(find "$res" -type f \( -name '*.so' -o -name '*.dylib' -o -perm -u+x \) -print0)
echo "signed $count binaries"
xattr -cr "$app"
codesign --force ${sign_opts[@]+"${sign_opts[@]}"} --entitlements "$ent" --sign "$identity" "$app"
codesign --verify --strict --deep "$app"

notarize() {  # notarize <file>
  local out id status
  out="$(xcrun notarytool submit "$1" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json)"
  id="$(plutil -extract id raw - <<<"$out")"
  status="$(plutil -extract status raw - <<<"$out")"
  echo "notarization $id: $status"
  if [ "$status" != Accepted ]; then
    xcrun notarytool log "$id" --keychain-profile "$NOTARY_PROFILE" >&2 || true
    die "notarization failed"
  fi
}

if [ "$notarize" = 1 ]; then
  # The app is notarized on its own as well as inside the pkg, so its ticket
  # can be stapled to it: Gatekeeper then accepts it with the network off.
  step "Notarizing the app (a few minutes)"
  ditto -c -k --keepParent "$app" "$build/Loca.zip"
  notarize "$build/Loca.zip"
  xcrun stapler staple -q "$app"
fi

# ---------------------------------------------------------------- pkg

step "Package"
pkgbuild --analyze --root "$build/root" "$build/component.plist" >/dev/null
# Not relocatable: otherwise Installer "upgrades" any Loca.app it finds
# elsewhere on disk (an old dev build, say) instead of installing to /Applications.
plutil -replace 0.BundleIsRelocatable -bool NO "$build/component.plist"
plutil -replace 0.BundleIsVersionChecked -bool NO "$build/component.plist"
pkgbuild --quiet --root "$build/root" --component-plist "$build/component.plist" \
  --scripts "$here/pkg/scripts" --identifier "$pkg_id" --version "$version" \
  --install-location / "$build/Loca-component.pkg"
sed -e "s/@PKG_ID@/$pkg_id/g" -e "s/@VERSION@/$version/" -e "s/@MIN_MACOS@/$MIN_MACOS/" \
  "$here/pkg/distribution.xml" > "$build/distribution.xml"
pkg_sign=()
[ "$sign" = 1 ] && pkg_sign=(--sign "$INSTALLER_IDENTITY" --timestamp)
rm -f "$pkg"
productbuild --quiet --distribution "$build/distribution.xml" --package-path "$build" \
  --resources "$here/pkg/resources" ${pkg_sign[@]+"${pkg_sign[@]}"} "$pkg"

if [ "$notarize" = 1 ]; then
  step "Notarizing the pkg"
  notarize "$pkg"
  xcrun stapler staple -q "$pkg"
  spctl --assess --type install -v "$pkg"
fi

step "Done"
echo "app: $app"
du -sh "$app" | sed 's/\t/  /'
ls -lh "$pkg" | awk '{print $5 "  " $NF}'
[ "$sign" = 1 ] || echo "(unsigned — for this Mac only; use --notarize for a release)"
