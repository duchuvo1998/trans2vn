# .handoff/STATE.md — Trạng Thái Live Để Mở Session Mới (Không Cần `/compact`)

> **Cách mở Session mới khi context lớn hoặc sau khi Codespace nghỉ:**
> Không cần chạy `/compact`. Mở **session mới** và gửi đúng 1 dòng:
> ```text
> Đọc AGENTS.md và thư mục .handoff/ (STATE.md, TASKS.md, DECISIONS.md) rồi tiếp tục từ bước Next Actions.
> ```

---

## 1. Snapshot Hiện Tại

- **Cập nhật lúc:** 2026-12-26
- **Trạng thái tổng thể:** Đã hoàn tất toàn bộ codebase nền tảng **T0 → T5 (Phase 0 → Phase 6)** + bộ cài đặt local Zero-PyTorch (`LOCAL_SETUP.md`, `configs/serve_local.yaml`, `scripts/setup_models.py` tải & nén 3 model OPUS-MT EN/JA/ZH→VI sang CT2 INT8, hỗ trợ `source.spm`/`target.spm` + `/health` HTTP check) với **55/55 tests PASS**, **11/11 file JS pass `node --check`**, **0 `innerHTML`**, **0 PyTorch/Transformers/FastAPI trong `serve/` & `inference/`**. Đã phát hành bộ cài đặt **GitHub Release `v0.1.0`**.
- **Task hoàn thành:** `T0`, `T1`, `T2`, `T3`, `T4`, `T5` — **ALL DONE**.
- **Công việc đang dở:** Không có file nào đang viết dở dang (repo ở trạng thái sạch, toàn bộ test pass).

---

## 2. Kết Quả Kiểm Chứng Mới Nhất

| Kiểm tra | Lệnh chạy | Kết quả |
| :--- | :--- | :--- |
| Full Python Test Suite (`T0`–`T5`) | `PYTHONPATH=src python3 -m unittest discover -s tests -v` | **56/56 PASS (2.81s)** |
| Hard Invariants & Secret Safety | `bash .agents/skills/atomic-commit/scripts/check_commit_safety.sh` | **PASS** |
| JS Syntax Check (Extension + CF Worker) | `node --check deploy/cf-worker/worker.js extension/src/**/*.js` | **11/11 PASS** |
| Desktop Sidecar Launcher Check | `python3 clients/desktop/sidecar_launcher.py --check` | **PASS (Zero-PyTorch, loopback-only)** |
| CLI Translate & Latency Bench Smoke | `PYTHONPATH=src python3 -m trans2vn.cli bench --iterations 15 --warmup 2 --markdown` | **PASS (RSS 18.49 MB, 12 buckets OK)** |

---

## 3. Bước Tiếp Theo Cho Session Mới (Next Actions — Vận Hành Thực Tế)

1. **Huấn luyện thực tế (PC cá nhân 4–8 GB VRAM / Apple MPS hoặc Kaggle/Colab Free T4):**
   - Cài môi trường train: `pip install -e ".[train,export]"`
   - Chuẩn bị dữ liệu song ngữ EN/JA/ZH→VI (OPUS/PhoMT/OpenSubtitles) và chạy Teacher Seq-KD (Apache-2.0): `python -m trans2vn.cli distill ...`
   - Fine-tune v1 hoặc train DESD v2: `python -m trans2vn.cli train --config configs/train_desd_student.yaml`
   - Xuất CTranslate2 INT8 / ONNX INT8 qua Quality Gate (`ΔchrF++ <= 0.5`): `python -m trans2vn.cli export ...`
2. **Triển khai Free VPS (Oracle Always Free A1 ARM64 + PC Cloudflare Named Tunnel):**
   - Điền `.env` (`TRANS2VN_AUTH_TOKEN`, `CLOUDFLARE_TUNNEL_TOKEN`) — **không commit `.env`**!
   - Chạy `docker compose -f deploy/docker-compose.yml up -d`
   - Deploy Endpoint Registry lên Cloudflare Workers KV (`cd deploy/cf-worker && wrangler deploy`).
3. **Chạy thử Extension & Build App Native:**
   - Chrome: `chrome://extensions` → Load unpacked thư mục `extension/`.
   - Safari macOS/iOS: `xcrun safari-web-extension-converter extension/` + ghép các file Swift trong `clients/ios/` vào Xcode project.
   - Desktop Local Sidecar: `pip install -e ".[serve]"` → `python3 clients/desktop/sidecar_launcher.py`.
