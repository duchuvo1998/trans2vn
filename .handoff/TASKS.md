# .handoff/TASKS.md — Bảng Chia Việc Song Song Cho Nhiều Agent

> **Quy tắc chống xung đột (Zero-Conflict Parallel Ownership):**
> Mỗi Agent chỉ tạo/sửa file trong **Owned Paths** của task mình nhận. Không sửa file dùng chung (`contracts/`, `pyproject.toml`, `.handoff/*`) từ nhiều worker cùng lúc — chỉ Coordinator gom kết quả và cập nhật.

| ID | Phase | Role | Trạng thái | Phụ thuộc | Owned Paths | Tiêu chí xong |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| **T0** | Phase 0 | Core & Data Architect | `DONE` | — | `pyproject.toml`, `.gitignore`, `contracts/*`, `data/sample/*`, `src/trans2vn/__init__.py`, `src/trans2vn/data/*`, `tests/test_contracts.py`, `tests/test_data_phase0.py` | **15/15 PASS** |
| **T1** | Phase 1 | Serving & Free-VPS Engineer | `DONE` | `T0` | `src/trans2vn/inference/*`, `src/trans2vn/serve/*`, `configs/serve_*.yaml`, `deploy/*`, `tests/test_serve_phase1.py` | **17/17 PASS**, Zero-PyTorch AST verified, Docker/Caddy/Nginx/CF Worker ready |
| **T2** | Phase 2 | Browser Extension Engineer | `DONE` | `T0` | `extension/*`, `tests/test_extension_phase2.py` | **6/6 PASS**, 10/10 JS `node --check` OK, 0 `innerHTML`, Canonical IR & Dual Renderer verified |
| **T3** | Phase 3–4 | ML Training & Export Engineer | `DONE` | `T0` | `src/trans2vn/model/*`, `src/trans2vn/train/*`, `src/trans2vn/export/*`, `src/trans2vn/benchmark/*`, `configs/train_*.yaml`, `src/trans2vn/cli.py`, `tests/test_model_phase3.py` | **12/12 PASS**, DESD 11.9M–18.98M (11.8–18.58 MB INT8), Quality Gate & CLI smoke PASS |
| **T4** | Phase 5 | Native System-Wide Engineer | `DONE` | `T0` | `clients/ios/*`, `clients/desktop/*` | 10/10 files hoàn chỉnh, `sidecar_launcher.py --check` PASS, iOS `<35MB` & Desktop invariants verified |
| **T5** | Phase 6 | QA & Integration Lead | `DONE` | `T1`, `T2`, `T3`, `T4` | `tests/test_e2e_integration.py`, `.handoff/*`, `.agents/skills/atomic-commit/*` | **54/54 total tests PASS**, safety script & CLI smoke PASS, `.handoff/` synced |
