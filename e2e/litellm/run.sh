#!/usr/bin/env bash
# Run the LiteLLM plugin inside a real LiteLLM proxy, against a fake provider, in a container: no keys, no spend.
#
#   e2e/litellm/run.sh [OUTPUT_DIR]
#
# Uses Apple's `container` when installed, otherwise Docker. The proxy logs, the ledger and the report land in
# OUTPUT_DIR (a new temporary directory by default). To move to another LiteLLM version, change requirements.in and
# regenerate the lock with:
#   uv pip compile requirements.in --generate-hashes --only-binary :all: --python-version 3.12 --universal \
#     --no-header -o requirements.txt
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-$(mktemp -d)}
tool=$(command -v container || command -v docker) || { echo "run.sh needs Apple's container or Docker" >&2; exit 2; }

context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
cp "$here/Containerfile" "$here/requirements.txt" "$here/fake_provider.py" "$here/check.py" "$context/"
if command -v uv >/dev/null && [ -z "${PYTHON:-}" ]; then
  uv build --quiet --wheel --out-dir "$context" "$root"
else
  "${PYTHON:-python3}" -m pip wheel --quiet --no-deps --wheel-dir "$context" "$root"
fi
ls "$context"/cachehop-*.whl >/dev/null 2>&1 || {
  echo "could not build the cachehop wheel: install uv, or set PYTHON to a Python 3.11+ with a recent pip" >&2
  exit 2
}

if [ "$(basename "$tool")" = container ]; then
  container system status >/dev/null 2>&1 || container system start --enable-kernel-install
  trap 'rm -rf "$context"; container builder stop >/dev/null 2>&1 || true' EXIT  # the builder VM holds ~1 GB
fi

mkdir -p "$out"
chmod 777 "$out"  # the run inside writes here as an unprivileged user
"$tool" build --tag cachehop-e2e-litellm --file "$context/Containerfile" "$context"
status=0
"$tool" run --rm --memory 4G --volume "$out:/out" cachehop-e2e-litellm || status=$?
echo "logs, ledger and report: $out"
exit $status
