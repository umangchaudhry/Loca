#!/bin/sh
# Template for Loca.app/Contents/Resources/bin/{loca,loca-ui}; packaging/build.sh
# fills in @MODULE@. /usr/local/bin/loca is a symlink to the first.
#
# Runs Loca on the Python bundled in the app, isolated from whatever Python the
# user has: -I ignores PYTHON* variables, the user site-packages and the current
# directory (so a folder named `localagent` in a project cannot shadow Loca);
# -B because the bundle is signed and read-only — its .pyc files are prebuilt.
res="$(dirname "$(dirname "$(/usr/bin/readlink -f "$0")")")"

# The llama-server built and tested with this release, unless overridden.
: "${LOCA_LLAMA_SERVER_BIN:=$res/llama/llama-server}"
export LOCA_LLAMA_SERVER_BIN

exec "$res/python/bin/python3" -I -B -X utf8 -m @MODULE@ "$@"
