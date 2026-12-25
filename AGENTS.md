# AGENTS.md — Hướng Dẫn Chung Cho AI Coding Agents (`trans2vn`)

Tài liệu này dành cho mọi nền tảng coding agent (Antigravity, Claude Code, Codex, Cursor, GitHub Copilot, Windsurf, OpenCode...). **Đọc kỹ trước khi tạo hoặc sửa bất kỳ file code nào.**

---

## 1. Bối Cảnh Dự Án

- **Mục tiêu:** Dịch phụ đề video live (**EN / JA / ZH giản-phồn thể → VI**) với tham số siêu nhẹ, độ trễ thấp, deploy được trên VPS Free, tự train được trên PC thường (không cần VGA mạnh), và hiển thị phụ đề đè toàn hệ thống (Chrome/Safari Extension + iOS/Desktop).
- **Tài liệu nguồn sự thật (Source of Truth):** Đọc trong thư mục `plans/`:
  - `plans/README.md` — Tóm tắt tổng thể
  - `plans/tech-stack.md` — Công nghệ, framework & kỹ thuật chi tiết
  - `plans/01-architecture.md` — Kiến trúc 2 chế độ, tách làn server, cấu trúc repo
  - `plans/02-model-and-training.md` — Thiết kế model DESD/OPUS-MT & training PC yếu
  - `plans/03-free-vps-and-protocol.md` — Hạ tầng VPS Free & giao thức WebSocket
  - `plans/04-clients-browser-and-system-wide.md` — Extension & iOS/Desktop system-wide
  - `plans/05-risks-and-roadmap.md` — Cạm bẫy kỹ thuật & Roadmap theo Phase

---

## 2. Nguyên Tắc Cứng — KHÔNG Được Phá Vỡ (Hard Invariants)

1. **Zero PyTorch ở Runtime Production:**
   - Thư mục `src/trans2vn/serve/` và `src/trans2vn/inference/` **tuyệt đối không import `torch`, `transformers`, hay `fastapi`**.
   - Serving chỉ dùng stack nhẹ: `uvloop`, `websockets`, `ctranslate2` (hoặc `onnxruntime`), `sentencepiece`, `opencc`, `sherpa-onnx`.
2. **Sạch Bản Quyền (Apache-2.0 / MIT):**
   - Không tích hợp model bị hạn chế phi thương mại (như `NLLB-200`, `SeamlessM4T` — CC-BY-NC) vào pipeline mặc định hoặc làm Teacher distill.
   - Dùng các nguồn mở thương mại sạch: `Helsinki-NLP/opus-mt-{en,ja,zh}-vi`, `MADLAD-400-3B`, `Qwen2.5-1.5B`, `sherpa-onnx`.
3. **Chuẩn Hóa Text & Ngữ Cảnh Dài Đồng Nhất Giữa Train & Inference:**
   - Mọi văn bản tiếng Trung phải đi qua **OpenCC (`t2s`/`tw2sp`)**; mọi văn bản tiếng Việt phải chuẩn hóa **Unicode NFC**.
   - Dùng chung 1 module chuẩn hóa ở `src/trans2vn/data/` — không viết lại logic tách rời ở nhiều nơi.
   - Không dịch từng mảnh phụ đề cụt lủn rời rạc: luôn hỗ trợ **Clause Merging**, **Sliding-Window Context (3–5 câu)** và **Session Memory** (khóa `dom`, `reg` xưng hô, `gl` thuật ngữ theo `sid`) để câu tiếng Việt tự nhiên, nhất quán, không bị ngang như dịch máy từng câu.
4. **Giao Thức WebSocket Siêu Gọn:**
   - **Tắt `permessage-deflate`** trên WebSocket server.
   - **Heartbeat mỗi 25 giây** (`{"t":"p"}` ↔ `{"t":"q"}`) để tránh Cloudflare 100s timeout & Chrome MV3 30s SW sleep.
   - Batch `translate_track` (`"t":"b"`) **chỉ gửi `[cueId, text]`** — không gửi `[startMs, endMs]` lên server (Client giữ cục bộ).
   - Audio gửi qua Internet **bắt buộc qua Client VAD + Opus 16–24 kbps** (chỉ gửi PCM16 thô khi nối `ws://127.0.0.1`).
   - Tách riêng **Fast Lane (NMT)** và **Heavy Lane (ASR)**; không để ASR làm treo dịch phụ đề.
5. **An Toàn & Tương Thích Trình Duyệt (Chrome MV3 + Safari):**
   - **Cấm `innerHTML`** trong toàn bộ `extension/` — chỉ dùng `textContent` / DOM API an toàn (chống XSS & vượt qua Trusted Types của YouTube).
   - `fetch`/`XHR` hook phải chạy ở **`MAIN` world** và luôn dùng **`response.clone().text()`** non-blocking. **Không bao giờ** gửi URL phụ đề chứa PoToken/cookie lên VPS.
   - Track gốc phải đặt `mode = 'hidden'` (không `'disabled'`).
   - Hỗ trợ **Dual Renderer**: Shadow DOM tự `re-parent` theo `fullscreenchange` + `video.addTextTrack` / `VTTCue` cho bare `<video>` fullscreen, PiP & Safari iOS.
6. **Training Chống OOM & Chống Mất Tiến Độ:**
   - Dùng **Dynamic Token-Budget Batching** (không fix `batch_size` theo số câu).
   - Lưu checkpoint nguyên tử (`.tmp → fsync → os.replace`) kèm đủ state để auto-resume.
   - Tự phát hiện phần cứng `CUDA → MPS → CPU` (không hardcode `.cuda()` hay ép `bitsandbytes` trên macOS/CPU).
7. **An Toàn iOS ReplayKit:**
   - `RPBroadcastSampleHandler` phải drop 100% `.video` frame, không load model ML, không cấp phát động lớn, giữ RAM **`< 35 MB`** (xa trần Jetsam 50 MB).

---

## 3. Cấu Trúc Thư Mục & Quy Ước Code

- **Python (`src/trans2vn/`, `tests/`):**
  - Python >= 3.10, type hints đầy đủ, hàm ngắn gọn, tách biệt rõ tầng `data`, `model`, `train`, `export`, `inference`, `serve`, `benchmark`.
  - Mọi cấu hình model/training/serving đặt trong `configs/*.yaml` hoặc biến môi trường (`TRANS2VN_*`), không hardcode secret/token/IP.
- **Extension (`extension/`):**
  - Vanilla JS/CSS chuẩn ES modules, không thêm bundler hay framework nặng nếu không thực sự cần thiết.
  - Mọi file JS phải vượt qua `node --check`.
- **Contracts (`contracts/`):**
  - Khi thay đổi cấu trúc gói tin WebSocket hoặc Canonical Caption IR, **bắt buộc cập nhật JSON Schema trong `contracts/` trước** rồi mới sửa Python/JS/Swift.
- **Swift / Native (`clients/ios/`, `clients/desktop/`):**
  - Bám sát contract WebSocket & giới hạn RAM/DRM đã ghi trong `plans/04-clients-browser-and-system-wide.md`.

---

## 4. Quy Trình Làm Việc, Handoff (`.handoff/`) & Đa Agent Song Song

1. **Đọc trạng thái trước khi làm (ưu tiên mở session mới thay vì `/compact`):** Khi bắt đầu bất kỳ phiên mới hoặc subagent nào, **bắt buộc đọc** `AGENTS.md` và toàn bộ thư mục `.handoff/` (`STATE.md`, `TASKS.md`, `DECISIONS.md`, `LOG.md`).
2. **Chạy song song không xung đột (Multi-Agent Isolation):**
   - Mỗi agent chỉ tạo/sửa file nằm trong `Owned Paths` của task mình phụ trách trong `.handoff/TASKS.md`.
   - Không sửa file dùng chung (`contracts/`, `pyproject.toml`, `.handoff/*`) song song từ nhiều worker — chỉ Coordinator gom kết quả và cập nhật.
3. **Làm theo đúng thứ tự Phase** trong `plans/05-risks-and-roadmap.md` (Phase 0 → Phase 6). Không nhảy cóc khi Exit Criteria của Phase trước chưa đạt.
4. **Viết test song song với code:**
   - Python: chạy `PYTHONPATH=src python3 -m unittest discover -s tests -v` (và `pytest tests/ -v` nếu đã cài `pytest`).
   - Extension JS: chạy `node --check extension/src/**/*.js`.
   - Khi thay đổi model/export: chạy benchmark độ trễ (`src/trans2vn/benchmark/`) và kiểm tra `ΔchrF++ <= 0.5`.
5. **Lưu tiến độ, Bảo vệ Ngưỡng `<10%` Limit & Commit Tách Biệt (Atomic Commits):**
   - Sau **mỗi task hoặc milestone nhỏ** pass test: cập nhật ngay `.handoff/STATE.md`, `.handoff/TASKS.md`, `.handoff/LOG.md`.
   - **Quy tắc `< 10%` limit:** Trước khi ngữ cảnh/token sắp chạm ngưỡng còn `< 10%`, **bắt buộc dừng nhận việc mới**, ghi đầy đủ trạng thái công việc đang làm dở (file nào đã xong, file nào đang dở, bước kế tiếp) vào `.handoff/STATE.md`, rồi dùng skill `.agents/skills/atomic-commit/SKILL.md` để **commit tách biệt theo từng nhóm nội dung** và **push lên GitHub**.
   - Khi context lớn, **mở session mới** đọc `.handoff/` thay vì dùng `/compact` để giữ chính xác 100% ngữ cảnh kỹ thuật.
6. **Không để lộ bí mật:** Không commit API token, private key, tunnel credentials (`*.json` của `cloudflared`), hoặc file checkpoint nặng (`*.pt`, `*.onnx`, `*.bin`) vào Git.
7. **Cập nhật tài liệu khi lệch thiết kế:** Nếu gặp giới hạn thực tế buộc phải điều chỉnh kiến trúc, cập nhật lại file tương ứng trong `plans/`, `.handoff/DECISIONS.md` và `AGENTS.md` trong cùng lần thay đổi.
