# .handoff/DECISIONS.md — Quyết Định Kiến Trúc Đã Khóa (Immutable Context)

Tài liệu này cô đọng toàn bộ quyết định đã thống nhất với người dùng để bất kỳ session/agent mới nào cũng giữ **100% đúng ngữ cảnh** mà không cần đọc lại lịch sử chat dài hay chạy `/compact`:

1. **Mục tiêu sản phẩm:** Dịch phụ đề video live **EN / JA / ZH (giản & phồn thể) → VI**, tham số siêu nhẹ, độ trễ thấp, deploy được trên **VPS Free**, tự train trên **PC cá nhân không cần VGA mạnh**, hiển thị đè toàn hệ thống (Chrome/Safari Extension + iOS/Desktop).
2. **Ngữ cảnh dài & Văn phong xưng hô tiếng Việt:**
   - Chống dịch ngang như Google Dịch bằng **Clause Merging + Sliding-Window Context (3–5 câu) + Session Memory (~10 KB/video khóa `dom`, `reg`, `gl`) + Document-Level Seq-KD**.
   - Huấn luyện phân tách rõ các hệ xưng hô Việt bằng Control Tokens (`<reg:minh-ban>`, `<reg:toi-ban>`, `<reg:anh-em>`, `<reg:em-anh>`, `<reg:tao-may>`, `<reg:to-cau>`, `<reg:ta-nguoi>`, `<reg:auto>`) + Auto-Tagging ngược từ câu đích tiếng Việt + Tag Dropout 20–30% + thẻ đổi vai `<spk:A/B>`.
3. **Model siêu nhẹ & Bản quyền sạch (Apache-2.0):**
   - **Cấm** dùng `NLLB-200` / `SeamlessM4T` (CC-BY-NC).
   - 3 model pairwise (`en→vi`, `ja→vi`, `zh→vi`): v1 `OPUS-MT` fine-tune (~75–85 MB CT2 INT8) → v2 **DESD 6-Enc / 1–2 Dec** (10M–19M params, 10–20 MB INT8, `5–14 ms`/câu; 3-way tied cho EN→VI, **Asymmetric 2-way tying `tgt=8k–12k`** cho JA/ZH→VI + `vmap` shortlist + `beam_size=1` + repetition guard).
4. **Hạ tầng Free & Giao thức WebSocket siêu gọn:**
   - Failover chain: Local Sidecar (`ws://127.0.0.1`) → PC + Cloudflare Named Tunnel (`wss://`) → Oracle Always Free A1 (`2 OCPU / 12 GB ARM64`) → Browser WASM INT8. Control Plane: Cloudflare Workers + KV.
   - **Zero PyTorch** trong `serve/` và `inference/`.
   - **Tắt `permessage-deflate`**, **Heartbeat 25s** (`p`/`q`), batch `"t":"b"` chỉ gửi `[cueId, text]` (Client giữ timestamp cục bộ), audio Internet qua **Client VAD + Opus 16–24 kbps** (header nhị phân 6 bytes), tách riêng **Fast Lane (NMT)** và **Heavy Lane (ASR)**.
5. **Browser Extension & System-Wide:**
   - Chrome MV3 + Safari (`all_frames: true`), **0 `innerHTML`**, `MAIN` world `fetch`/`XHR` hook dùng `response.clone().text()`, không gửi PoToken URL lên VPS, track gốc `mode='hidden'`.
   - Dual Renderer: Shadow DOM re-parent theo `fullscreenchange` + Native `video.addTextTrack`/`VTTCue` (iOS Native Fullscreen/PiP/bare `<video>`) + Pseudo-Fullscreen.
   - iOS System-Wide: `ReplayKit` drop `.video`, truyền `.audioApp` qua App Group `mmap` (`< 35 MB` RAM) → Main App + `AVPictureInPictureController` (`AVSampleBufferDisplayLayer`) + cảnh báo FairPlay DRM silence.
   - Desktop: macOS `ScreenCaptureKit` + `.fullScreenAuxiliary` overlay; Windows `WASAPI Process Loopback` (QPC clock) + `Per-Monitor V2` click-through overlay.
