#!/usr/bin/env bash
set -euo pipefail

# Run full zstep Rust + Python CI gates on Linux ONLY (never on GitHub Actions or macOS).
#
# Execution modes:
#   - Direct on-Linux mode: When invoked directly on a Linux machine with `--local` (or with no
#     remote host configured), runs CI in-place inside the local checkout.
#   - Remote dispatch mode: When `--host` / `ZSTEP_CI_HOST` is configured (e.g. from macOS to an
#     intranet Linux machine), syncs via rsync+ssh and runs CI on the target Linux host.
#
# Configuration precedence (highest to lowest):
#   1. CLI flags: --local | --host <user@host> --port <port> --dir <remote_dir> --ssh-opts <opts>
#   2. Environment variables: ZSTEP_CI_HOST, ZSTEP_CI_PORT, ZSTEP_CI_DIR, ZSTEP_CI_SSH_OPTS
#   3. Repo-local config: <repo>/.ci_linux.env (gitignored)
#   4. User config: ~/.config/zstep/ci_linux.env

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ENV_HOST="${ZSTEP_CI_HOST-}"
ENV_PORT="${ZSTEP_CI_PORT-}"
ENV_DIR="${ZSTEP_CI_DIR-}"
ENV_SSH_OPTS="${ZSTEP_CI_SSH_OPTS-}"

for cfg in "$HOME/.config/zstep/ci_linux.env" "$ROOT_DIR/.ci_linux.env"; do
  if [ -f "$cfg" ]; then
    # shellcheck disable=SC1090
    source "$cfg"
  fi
done

REMOTE_HOST="${ENV_HOST:-${ZSTEP_CI_HOST-}}"
REMOTE_PORT="${ENV_PORT:-${ZSTEP_CI_PORT:-22}}"
REMOTE_DIR="${ENV_DIR:-${ZSTEP_CI_DIR:-zstep-ci}}"
SSH_OPTS="${ENV_SSH_OPTS:-${ZSTEP_CI_SSH_OPTS:--o BatchMode=yes}}"
FORCE_LOCAL=0

usage() {
  cat <<'EOF'
Usage: ./scripts/ci_linux.sh [options]

Options:
  --local              Run CI directly on the current machine (requires Linux; refused on macOS)
  --host <user@host>   Intranet Linux SSH target (or set ZSTEP_CI_HOST)
  --port <port>        SSH port (default: 22, or ZSTEP_CI_PORT)
  --dir <remote_dir>   Remote workspace directory (default: zstep-ci, or ZSTEP_CI_DIR)
  --ssh-opts <opts>    Extra ssh options (default: "-o BatchMode=yes", or ZSTEP_CI_SSH_OPTS)
  -h, --help           Show this help message

Config files (optional, lowest precedence):
  ~/.config/zstep/ci_linux.env
  <repo>/.ci_linux.env
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --local)
      FORCE_LOCAL=1
      shift
      ;;
    --host)
      REMOTE_HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --port)
      REMOTE_PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --dir)
      REMOTE_DIR="${2:?--dir requires a value}"
      shift 2
      ;;
    --ssh-opts)
      SSH_OPTS="${2:?--ssh-opts requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_ci_steps() {
  local work_dir="$1"
  export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
  cd "$work_dir"

  echo "--- cargo fmt --all --check"
  cargo fmt --all --check

  echo "--- cargo clippy --workspace --all-targets -- -D warnings"
  cargo clippy --workspace --all-targets -- -D warnings

  echo "--- cargo test --workspace"
  cargo test --workspace

  if [ ! -x .venv/bin/python ]; then
    echo "--- creating Python 3.12 .venv with uv"
    uv venv --python 3.12 .venv
  fi
  echo "--- syncing worker[test] into .venv"
  uv pip install --python .venv/bin/python -e "./worker[test]"

  echo "--- ruff check worker/"
  .venv/bin/ruff check worker/

  echo "--- pytest CPU/SHM/AST suites"
  # Note: `worker[test]` on the CPU-only Linux CI host does not install PyTorch or
  # require GPUs. The ignored suites below MUST be run in the PyTorch/GPU container
  # (e.g. SM120 8-GPU / SAIL runtime) whenever touching CUDA driver/runahead,
  # DRAM KV tiering, canonical Top-K (`topk_canon`), or phase0/2/3 kernels:
  #   - worker/tests/phase0, phase2, phase3: multi-GPU / CUDA kernel & parity suites
  #   - test_cuda_driver_and_runahead.py: imports `torch` (CudaDriverGuard & runahead)
  #   - test_dram_kv_tier.py: imports `torch` (HostDramKvTier & sm_h2d)
  #   - test_topk_canon.py: imports `torch` (deterministic Top-K tie canonicalization)
  .venv/bin/pytest -q \
    worker/tests \
    --ignore=worker/tests/phase0 \
    --ignore=worker/tests/phase2 \
    --ignore=worker/tests/phase3 \
    --ignore=worker/tests/test_cuda_driver_and_runahead.py \
    --ignore=worker/tests/test_dram_kv_tier.py \
    --ignore=worker/tests/test_topk_canon.py
}

HOST_OS="$(uname -s)"

if [ "$FORCE_LOCAL" -eq 1 ] || [ -z "$REMOTE_HOST" ]; then
  if [ "$HOST_OS" != "Linux" ]; then
    echo "Error: Refusing to run zstep CI locally on $HOST_OS (macOS does not run CI)." >&2
    echo "Run ./scripts/ci_linux.sh directly on your intranet Linux machine, or configure ZSTEP_CI_HOST." >&2
    exit 2
  fi
  echo "==> Running zstep CI directly on Linux host ($(hostname))"
  run_ci_steps "$ROOT_DIR"
  exit 0
fi

echo "==> Syncing $ROOT_DIR -> $REMOTE_HOST:$REMOTE_DIR (port $REMOTE_PORT)"
rsync -az --delete \
  --exclude '/.git/' \
  --exclude '/target/' \
  --exclude '/.venv/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '/docs/assets/' \
  --exclude '/.ci_linux.env' \
  -e "ssh -p $REMOTE_PORT $SSH_OPTS" \
  "$ROOT_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"

echo "==> Running Linux Rust + Python CI on $REMOTE_HOST"
# shellcheck disable=SC2086
ssh -p "$REMOTE_PORT" $SSH_OPTS "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" <<'EOF'
set -euo pipefail
if [ "$(uname -s)" != "Linux" ]; then
  echo "Error: Target CI host must be Linux, got $(uname -s)" >&2
  exit 2
fi
REMOTE_DIR="${1/#\~/$HOME}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$REMOTE_DIR"

echo "--- cargo fmt --all --check"
cargo fmt --all --check

echo "--- cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings

echo "--- cargo test --workspace"
cargo test --workspace

if [ ! -x .venv/bin/python ]; then
  echo "--- creating Python 3.12 .venv with uv"
  uv venv --python 3.12 .venv
fi
echo "--- syncing worker[test] into .venv"
uv pip install --python .venv/bin/python -e "./worker[test]"

echo "--- ruff check worker/"
.venv/bin/ruff check worker/

echo "--- pytest CPU/SHM/AST suites"
.venv/bin/pytest -q \
  worker/tests \
  --ignore=worker/tests/phase0 \
  --ignore=worker/tests/phase2 \
  --ignore=worker/tests/phase3 \
  --ignore=worker/tests/test_cuda_driver_and_runahead.py \
  --ignore=worker/tests/test_dram_kv_tier.py \
  --ignore=worker/tests/test_topk_canon.py
EOF
