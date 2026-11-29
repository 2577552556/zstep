# zstep Agent Rules

## Intranet Linux CI Only (Never GitHub Actions or macOS)

- GitHub Actions CI is permanently disabled for `zstep`. Never add or restore
  `.github/workflows/*.yml`, never re-enable GitHub Actions via `gh api`, and
  never run `gh workflow run` or poll GitHub Actions runs.
- Do not run CI locally on macOS workstations (`./scripts/ci_linux.sh` refuses
  local execution on non-Linux hosts).
- Run all CI verification on an intranet Linux machine via `./scripts/ci_linux.sh`
  (`cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace`,
  `ruff`, and CPU/SHM/AST `pytest` suites):
  - Directly on the intranet Linux machine: `./scripts/ci_linux.sh` (or `--local`).
  - Dispatched over `rsync + ssh` to an intranet Linux host: configure
    `~/.config/zstep/ci_linux.env` or repo-local `.ci_linux.env` (gitignored),
    or pass `--host <user@intranet-linux>`.
- Never hardcode or commit private host IPs, SSH ports, usernames, or private
  host filesystem paths into tracked files, benchmark archives, commit messages,
  or PR descriptions.

## Engineering & Runtime Invariants

- Maintain Rust/Python shared-memory wire parity (`test_shm_layout_parity.py`)
  whenever touching `crates/zs-wire` or `worker/zstep_worker/shm_protocol.py`.
- Keep per-step and per-draft hot paths free of `torch.cuda.synchronize()`,
  `dist.barrier()`, host `.item()` / `.cpu()` transfers, and dynamic Triton
  recompilations (`test_hotpath_ast_guards.py`).
- Do not modify existing services or publish changes without user authorization.
