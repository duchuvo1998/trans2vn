# AGENTS.md — Shared Guide for AI Coding Agents (`trans2vn`)

This document applies to all coding agent platforms (Antigravity, Claude Code, Codex, Cursor, GitHub Copilot, Windsurf, OpenCode, etc.). **Read carefully before creating or editing any code file.**

---

## 1. Project Context

- **Goal:** Translate live video subtitles (**EN / JA / ZH Simplified & Traditional → VI**) with ultra-light parameters, low latency, Free VPS deployability, local PC training (without requiring a high-end GPU), and system-wide subtitle overlay (Chrome/Safari Extension + iOS/Desktop).
- **Source of Truth:** Read the `plans/` directory:
  - `plans/README.md` — High-level overview
  - `plans/tech-stack.md` — Technologies, frameworks, and detailed techniques
  - `plans/01-architecture.md` — Dual-mode architecture, server lane isolation, repo layout
  - `plans/02-model-and-training.md` — DESD/OPUS-MT model design & low-VRAM PC training
  - `plans/03-free-vps-and-protocol.md` — Free VPS infrastructure & WebSocket protocol
  - `plans/04-clients-browser-and-system-wide.md` — Browser extension & iOS/Desktop system-wide clients
  - `plans/05-risks-and-roadmap.md` — Technical pitfalls & phased roadmap

---

## 2. Hard Invariants — MUST NEVER Be Violated

1. **Zero PyTorch in Production Runtime:**
   - `src/trans2vn/serve/` and `src/trans2vn/inference/` **must never import `torch`, `transformers`, or `fastapi`**.
   - Serving must use only the lightweight stack: `uvloop`, `websockets`, `ctranslate2` (or `onnxruntime`), `sentencepiece`, `opencc`, `sherpa-onnx`.
2. **Commercial-Clean Licensing (Apache-2.0 / MIT):**
   - Never integrate non-commercial restricted models (such as `NLLB-200`, `SeamlessM4T` — CC-BY-NC) into the default pipeline or as distillation teachers.
   - Use commercial-clean open models only: `Helsinki-NLP/opus-mt-{en,ja,zh}-vi`, `MADLAD-400-3B`, `Qwen2.5-1.5B` / `Qwen2.5-7B-Instruct`, `sherpa-onnx`.
3. **Unified Text Normalization & Long Context Between Training & Inference:**
   - All Chinese text must pass through **OpenCC (`t2s`/`tw2sp`)**; all Vietnamese text must be normalized to **Unicode NFC**.
   - Share a single normalization module in `src/trans2vn/data/` — never duplicate normalization logic across modules.
   - Never translate fragmented subtitle chunks in isolation: always support **Clause Merging**, **Sliding-Window Context (3–5 sentences)**, and **Session Memory** (locking `dom`, pronoun `reg`, and `gl` glossary terms per `sid`) so Vietnamese output reads naturally and consistently rather than like stiff sentence-by-sentence machine translation.
4. **Ultra-Light WebSocket Protocol:**
   - **Disable `permessage-deflate`** on the WebSocket server.
   - **25-second heartbeat** (`{"t":"p"}` ↔ `{"t":"q"}`) to avoid Cloudflare 100s idle timeout and Chrome MV3 30s Service Worker sleep.
   - Batch `translate_track` (`"t":"b"`) **only sends `[cueId, text]`** — never send `[startMs, endMs]` to the server (the client retains timestamps locally).
   - Audio sent over the Internet **must pass through Client VAD + Opus 16–24 kbps** (send raw PCM16 only when connected to `ws://127.0.0.1`).
   - Strictly separate **Fast Lane (NMT)** and **Heavy Lane (ASR)**; never allow ASR to stall subtitle translation.
5. **Browser Safety & Compatibility (Chrome MV3 + Safari):**
   - **Forbid `innerHTML`** across the entire `extension/` directory — use only `textContent` / safe DOM APIs (prevents XSS and satisfies YouTube Trusted Types).
   - `fetch`/`XHR` hooks must run in the **`MAIN` world** and always use non-blocking **`response.clone().text()`**. **Never** send subtitle URLs containing PoTokens/cookies to the VPS.
   - Original tracks must be set to `mode = 'hidden'` (not `'disabled'`).
   - Support **Dual Renderer**: Shadow DOM that automatically `re-parent`s on `fullscreenchange` + `video.addTextTrack` / `VTTCue` for bare `<video>` fullscreen, PiP, and Safari iOS.
6. **OOM-Safe & Crash-Safe Training:**
   - Use **Dynamic Token-Budget Batching** (never fix `batch_size` by sentence count).
   - Write checkpoints atomically (`.tmp → fsync → os.replace`) with full state for auto-resume.
   - Auto-detect hardware `CUDA → MPS → CPU` (never hardcode `.cuda()` or force `bitsandbytes` on macOS/CPU).
7. **iOS ReplayKit Safety:**
   - `RPBroadcastSampleHandler` must drop 100% of `.video` frames, load no ML models, avoid large dynamic allocations, and stay **`< 35 MB`** RAM (well below the 50 MB Jetsam ceiling).

---

## 3. Directory Structure & Code Conventions

- **Python (`src/trans2vn/`, `tests/`):**
  - Python >= 3.10, complete type hints, concise functions, clear separation across `data`, `model`, `train`, `export`, `inference`, `serve`, and `benchmark`.
  - Place all model/training/serving settings in `configs/*.yaml` or environment variables (`TRANS2VN_*`); never hardcode secrets, tokens, or IPs.
- **Extension (`extension/`):**
  - Vanilla JS/CSS using clean ES modules; avoid bundlers or heavy frameworks unless strictly required.
  - Every JS file must pass `node --check`.
- **Contracts (`contracts/`):**
  - Whenever changing WebSocket frame schemas or Canonical Caption IR, **update the JSON Schema in `contracts/` first** before modifying Python/JS/Swift code.
- **Swift / Native (`clients/ios/`, `clients/desktop/`):**
  - Follow the WebSocket contract and RAM/DRM constraints documented in `plans/04-clients-browser-and-system-wide.md`.

---

## 4. Workflow, Handoff (`.handoff/`) & Parallel Multi-Agent Rules

1. **Read state before starting (prefer fresh sessions over `/compact`):** At the start of any new session or subagent, **always read** `AGENTS.md` and the entire `.handoff/` directory (`STATE.md`, `TASKS.md`, `DECISIONS.md`, `LOG.md`).
2. **Conflict-Free Parallel Execution (Multi-Agent Isolation):**
   - Each agent only creates/edits files within the `Owned Paths` of its assigned task in `.handoff/TASKS.md`.
   - Never edit shared files (`contracts/`, `pyproject.toml`, `.handoff/*`) concurrently from multiple workers — only the Coordinator integrates and updates them.
3. **Follow Phase Order Strictly** in `plans/05-risks-and-roadmap.md` (Phase 0 → Phase 6). Do not skip ahead before Exit Criteria of the previous phase pass.
4. **Write Tests Alongside Code:**
   - Python: run `PYTHONPATH=src python3 -m unittest discover -s tests -v` (and `pytest tests/ -v` if `pytest` is installed).
   - Extension JS: run `node --check extension/src/**/*.js`.
   - When modifying models/exports: run the latency benchmark (`src/trans2vn/benchmark/`) and verify `ΔchrF++ <= 0.5`.
5. **Save Progress, Guard `<10%` Context Limit & Use Atomic Commits:**
   - After **every completed task or small milestone** that passes tests: update `.handoff/STATE.md`, `.handoff/TASKS.md`, and `.handoff/LOG.md`.
   - **`< 10%` limit rule:** Before remaining context/token budget drops below `< 10%`, **stop accepting new work**, record full in-progress state (finished files, partial files, exact next steps) in `.handoff/STATE.md`, then follow `.agents/skills/atomic-commit/SKILL.md` to create **topic-separated atomic commits** and **push to GitHub**.
   - When context grows large, **open a fresh session** and read `.handoff/` instead of using `/compact` to preserve 100% technical accuracy.
6. **Never Leak Secrets:** Never commit API tokens, private keys, `cloudflared` tunnel credentials (`*.json`), or heavy checkpoint binaries (`*.pt`, `*.onnx`, `*.bin`) into Git.
7. **Keep Docs Aligned With Design Changes:** If real-world constraints require adjusting the architecture, update the corresponding files in `plans/`, `.handoff/DECISIONS.md`, and `AGENTS.md` in the same change.
