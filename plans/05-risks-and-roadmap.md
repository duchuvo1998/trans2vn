# 05. Các Bẫy Kỹ Thuật Hay Gặp & Roadmap Triển Khai

## 1. Bảng Cạm Bẫy & Cách Tránh Sẵn Trong Thiết Kế

| Khu vực | Vấn đề dễ gặp | Cách giải quyết đã khóa |
| :--- | :--- | :--- |
| **Cloudflare & Chrome MV3** | Cloudflare ngắt WS im lặng sau **100s**; Chrome tắt Service Worker sau **30s** | Gửi Heartbeat mỗi **25 giây** + đặt Nginx `proxy_read_timeout 3600s`. |
| **VPS Free (Oracle A1)** | Bị thu hồi nếu idle 7 ngày; ASR làm treo NMT do chỉ có 2 OCPU | Chạy Zero-PyTorch CT2 + `sherpa-onnx` (~2.5–3.2 GB trên 12 GB RAM > 20%) + **tách riêng Fast Lane / Heavy Lane**. |
| **Băng thông & Độ trễ WS** | Audio PCM16 tốn 256 kbps; bật `permessage-deflate` làm chậm gói nhỏ; gửi thừa timestamp | **Client VAD + Opus 16–24 kbps**; **tắt `permessage-deflate`**; chỉ gửi `[cueId, text]`. |
| **Train trên PC yếu** | Nổ VRAM (`CUDA OOM`), NaN trên GTX 1660, mất tiến độ khi tắt máy | **Dynamic token-budget batching**, auto precision theo VGA/MPS/CPU, **Atomic auto-resume checkpoint**. |
| **Chất lượng & Bản quyền** | Vỡ chữ Phồn-Giản thể; mất dấu Việt; dịch ngang word-by-word & loạn xưng hô; 3-way tied CJK phí Softmax; NLLB cấm thương mại | **OpenCC + NFC**; **Clause Merging + Sliding Context (3–5 câu) + Session Memory (khóa xưng hô/glossary) + Document-Level Seq-KD**; **Asymmetric 2-way tying (`tgt=8k–12k`)** cho JA/ZH; 100% **Apache-2.0**; gate `ΔchrF++ <= 0.5`. |
| **Extension & Fullscreen** | `fetch` hook không chạy ở Isolated World; URL YouTube có PoToken; mất sub khi Fullscreen / Safari iOS | `MAIN` world + `response.clone().text()`; **Dual Renderer** (re-parent Shadow DOM + Native `addTextTrack/VTTCue` + Pseudo-Fullscreen). |
| **iOS & Desktop App** | ReplayKit vượt 50 MB RAM bị iOS kill; Netflix/Disney+ bị FairPlay DRM trả im lặng | ReplayKit drop `.video`, truyền `mmap` (`< 35 MB` RAM) sang Main App; phát hiện im lặng `> 3s` cảnh báo DRM. |

---

## 2. Roadmap Triển Khai (Theo Phase — Không Timeline)

Mỗi Phase chỉ xong khi vượt qua đủ **Tiêu chí hoàn thành (Done)** để không dồn lỗi sang giai đoạn sau.

### Phase 0 — Khung Dự Án & Hợp Đồng Dữ Liệu
- **Việc làm:** Tạo cấu trúc monorepo, tách dependency `train` / `serve` (Zero-PyTorch); định nghĩa JSON Schema (WS protocol, Caption IR, Endpoint Registry); xây bộ chuẩn hóa `OpenCC + NFC + lang_detect (<0.05 ms)` và parser phụ đề (`.vtt`, `.srt`, `json3`, `bcc`, `ttml`, `.ass`); tạo dữ liệu mẫu EN/JA/ZH → VI.
- **Done khi:** Pass 100% contract test & golden test chuẩn hóa EN/JA/ZH-Hans/ZH-Hant → VI (không lỗi dấu, không sót tag rác).

### Phase 1 — WebSocket Server Siêu Nhẹ & Hạ Tầng Free
- **Việc làm:** Xây WS Server `Python + uvloop + websockets + CTranslate2 INT8` (1 worker, tắt `permessage-deflate`, Auth Token, Heartbeat 25s, binary header 6B, batch `[cueId, text]`, Bulkhead Fast/Heavy Lane, LRU Cache 50k). Đóng gói Docker `amd64/arm64` + Cloudflare Named Tunnel + Caddy/Nginx + CF Workers KV registry.
- **Done khi:** Giữ kết nối WS qua CF Tunnel liên tục `> 100s` không đứt; tắt server chính → tự chuyển dự phòng `< 3s`; RAM NMT-only giữ gọn (`< 1.5 GB` bản v1 OPUS-MT, `< 220 MB` bản v2 DESD); từ chối mọi request sai token.

### Phase 2 — Browser Extension Mode A (Chặn Phụ Đề Gốc & Dual Renderer)
- **Việc làm:** Extension Chrome MV3 + Safari (`all_frames: true`): `MAIN` world non-blocking hook + đọc HTML5 `textTracks` (`mode='hidden'`); chuẩn hóa Canonical IR; dịch batch sliding-window theo playhead + cache IndexedDB; **Dual Renderer** (Shadow DOM re-parent Fullscreen + Native `addTextTrack/VTTCue` cho iOS/PiP + Pseudo-Fullscreen).
- **Done khi:** Test mượt trên YouTube, Bilibili, HTML5 HLS (Chrome + Safari); lệch đồng bộ `< 50 ms` sau tua/đổi tốc độ/quảng cáo; 0 `innerHTML`; không mất phụ đề khi phóng to Fullscreen.

### Phase 3 — Custom Training v1 (PC Thường) & Mode B (Audio + Live DOM)
- **Việc làm:**
  - *Training:* Pipeline lọc dữ liệu + PyTorch Trainer (dynamic token batching, auto-detect CUDA/MPS/CPU, atomic auto-resume) → fine-tune 3 cặp `OPUS-MT` (`en/ja/zh→vi`) + Export Gate CTranslate2 INT8.
  - *Mode B:* DOM `MutationObserver` + Prefix-Diff; `AudioWorklet` 16kHz + Client VAD + Opus; gắn `sherpa-onnx` streaming INT8 vào Heavy Lane + báo lỗi CORS/DRM im lặng.
- **Done khi:** Bản fine-tune v1 tăng điểm `chrF++` so với gốc (`ΔchrF++ INT8 <= 0.5`); tắt ngang lúc train rồi bật lại chạy tiếp đúng step; chạy ASR không làm chậm p95 của Mode A quá `15%`.

### Phase 4 — Model DESD Siêu Nhẹ (v2), Ngữ Cảnh Dài & Chạy Offline Local/WASM
- **Việc làm:** Chạy Teacher Apache-2.0 (`Qwen2.5-7B` / `MADLAD-400-3B`) offline trên Kaggle/Colab Free dịch theo **đoạn hội thoại dài 10–20 câu** (Document-Level Seq-KD khẩu ngữ tiếng Việt tự nhiên) → train 3 model **Context-Aware DESD 6-Enc/1–2 Dec** (`10–19M` params, hỗ trợ `<dom>`, `<reg>`, `<prev>/<next>`, Asymmetric 2-way tying cho JA/ZH, `vmap` shortlist) + **Session Memory** (~10 KB/video khóa xưng hô & glossary) + tùy chọn **Pass 2 Refinement** trên PC nhà → xuất **CT2 INT8**, **ONNX INT8 (WASM)** và **CoreML**. Bật **Local Sidecar** và **WASM Fallback** (tùy chọn port gateway sang Rust/Go).
- **Done khi:** Mỗi cặp nặng **`10–20 MB` INT8**, tốc độ **`5–14 ms/câu` p95** trên CPU; vượt bài test **nhất quán xưng hô & độ tự nhiên tiếng Việt** trên đoạn hội thoại 20 câu liên tiếp (EN/JA/ZH → VI); cắt toàn bộ mạng/VPS mà Extension vẫn dịch được Mode A bằng WASM.

### Phase 5 — App Ghi Đè Toàn Hệ Thống (iOS & Desktop)
- **Việc làm:**
  - *iOS:* App gom chung Safari Extension + `ReplayKit` (`< 35 MB` RAM `mmap`) + Main App (`wss://` Opus / CoreML) + `AVPictureInPictureController` (`AVSampleBufferDisplayLayer`) + cảnh báo FairPlay DRM.
  - *Desktop:* macOS `ScreenCaptureKit` + `.fullScreenAuxiliary` overlay; Windows `WASAPI Process Loopback` + QPC clock + click-through DPI overlay; mặc định nối Local Sidecar.
- **Done khi:** ReplayKit iOS chạy dài dưới `35 MB` RAM, tự phục hồi PiP sau cuộc gọi, cảnh báo DRM `< 5s`; Desktop overlay giữ ổn định khi Fullscreen và đổi tai nghe.

### Phase 6 — Củng Cố Độ Bền & Phát Hành
- **Việc làm:** Fuzz test file phụ đề lỗi/sai bảng mã (Shift-JIS, GBK, UTF-8 BOM); soak test đa thiết bị trên VPS Free; tinh chỉnh rate-limit/bảo mật; đóng gói phát hành Chrome Web Store, Safari & App Store (mô tả chuẩn Accessibility cho PiP/ReplayKit).
- **Done khi:** 0 crash/OOM qua soak test; 0 lộ token/PoToken; sẵn sàng phát hành alpha đa nền tảng.
