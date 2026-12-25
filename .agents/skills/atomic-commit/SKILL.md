---
name: atomic-commit
description: >-
  Use this skill whenever committing changes or pushing to GitHub in trans2vn,
  especially before reaching <10% context/token limit or after finishing a phase/milestone.
  Splits staged changes into clean, logical, topic-separated Conventional Commits,
  runs safety checks against secrets/heavy binaries, syncs .handoff/, and pushes safely.
---

# Atomic Topic-Separated Commit & Handoff Push Skill (`trans2vn`)

Use this skill to commit work cleanly **by logical topic** (never dump unrelated files into one giant commit), verify zero secrets or heavy model binaries are staged, sync `.handoff/`, and push to GitHub.

## 1. Pre-Commit Safety & Verification

1. Run the safety scanner before staging anything:
   ```bash
   bash .agents/skills/atomic-commit/scripts/check_commit_safety.sh
   ```
   - Aborts if any secret/credential (`*.pem`, `*.key`, `.env`, `*cloudflared*.json`) or heavy ML artifact (`*.pt`, `*.onnx`, `*.bin`, `*.safetensors`, `*.model`) is untracked/staged.
   - Verifies Hard Invariants (0 `torch`/`transformers`/`fastapi` in `src/trans2vn/serve/` & `src/trans2vn/inference/`, 0 `innerHTML` in `extension/`).
2. Run project tests before committing code:
   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
   and JS syntax check when `extension/` changed:
   ```bash
   node --check extension/src/injected/*.js extension/src/content/*.js extension/src/background/*.js extension/src/wasm/*.js extension/src/popup/*.js
   ```

## 2. Sync `.handoff/` Before Final Commit (Mandatory on `<10%` Limit or Milestone)

Update `.handoff/STATE.md`, `.handoff/TASKS.md`, and `.handoff/LOG.md` with:
- Completed tasks & test counts.
- Any **in-progress / partial work** (exact file paths, what is finished, what remains next).
- Next exact command for a fresh session (never rely on `/compact`).

## 3. Split Changes Into Separate Logical Commits

Inspect `git status --short` and group files into **separate, cohesive commits** in dependency order (skip any empty group):

| Order | Commit Type & Scope | Paths Included | Example Message |
| :---: | :--- | :--- | :--- |
| 1 | `docs(plans)` | `plans/`, `AGENTS.md`, `README.md` | `docs(plans): add architecture plans, tech-stack, and AGENTS.md` |
| 2 | `chore(skills)` | `.agents/skills/` | `chore(skills): add atomic-commit skill and safety checker` |
| 3 | `chore(config)` | `pyproject.toml`, `.gitignore`, `configs/` | `chore(config): configure project dependencies and hardware configs` |
| 4 | `feat(contracts)` | `contracts/`, `tests/test_contracts.py` | `feat(contracts): define WS protocol, Caption IR, and endpoint schemas` |
| 5 | `feat(data)` | `src/trans2vn/__init__.py`, `src/trans2vn/data/`, `data/sample/`, `tests/test_data*.py` | `feat(data): add OpenCC/NFC normalization, parsers, register tagger, and sample data` |
| 6 | `feat(serve)` | `src/trans2vn/inference/`, `src/trans2vn/serve/`, `deploy/`, `tests/test_serve*.py` | `feat(serve): add Zero-PyTorch WS server, bulkhead lanes, and free-VPS deploy` |
| 7 | `feat(extension)` | `extension/`, `tests/test_extension*.py` | `feat(extension): add Chrome/Safari MV3 caption hook, Dual Renderer, and WASM fallback` |
| 8 | `feat(train)` | `src/trans2vn/model/`, `src/trans2vn/train/`, `src/trans2vn/export/`, `src/trans2vn/benchmark/`, `src/trans2vn/cli.py`, `tests/test_model*.py` | `feat(train): add DESD model, low-VRAM trainer, export gate, and latency benchmark` |
| 9 | `feat(clients)` | `clients/ios/`, `clients/desktop/` | `feat(clients): add iOS ReplayKit/PiP and Desktop system-wide blueprints` |
| 10 | `test(e2e)` | `tests/test_e2e*.py` | `test(e2e): add end-to-end integration and hard-invariant tests` |
| 11 | `chore(handoff)` | `.handoff/` | `chore(handoff): snapshot phase progress and next-session resume state` |

### Rules for Staging Each Group
- Stage **only** the exact paths for one group (`git add <paths>`), verify with `git diff --cached --stat`, then commit with a clear Conventional Commit subject (`<type>(<scope>): <imperative summary>`).
- Never use `git add -A` or `git add .` when multiple unrelated topics are dirty.
- Never `--amend` already-pushed commits or force-push `main`.

## 4. Push & Verify

```bash
git status --short
git log --oneline -n 12
git push origin HEAD
```
Confirm working tree is clean and remote branch matches `HEAD`.
