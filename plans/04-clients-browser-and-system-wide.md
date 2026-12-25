# 04. Client: Browser Extension & Ghi Đè Toàn Hệ Thống

## 1. Browser Extension (Chrome MV3 + Safari macOS & iOS)

Extension viết bằng Vanilla JS/CSS (~50 KB), bật `"all_frames": true` để xử lý cả video nằm trong `<iframe>`.

### A. Tự Dò Phụ Đề 4 Bước (Bao Phủ Mọi Kiểu Player Web)

1. **Bước 1 — HTML5 `video.textTracks`:** Đọc trực tiếp cue của web chuẩn (Coursera, Vimeo, Video.js...). Giữ track gốc ở `mode='hidden'` (không `'disabled'`) để trình duyệt vẫn cập nhật cue.
2. **Bước 2 — Chặn Network (`MAIN` world `fetch`/`XHR`):**
   - Dùng `response.clone().text()` ngay trong trang web (không làm chết video, **không** gửi URL có PoToken/cookie lên VPS).
   - Parse chuẩn nhiều định dạng: YouTube `json3` (khử lặp rolling ASR), Bilibili `bcc`, WebVTT (kể cả HLS `X-TIMESTAMP-MAP`), SRT, TTML, và file `.ass` của web anime vẽ bằng Canvas.
   - Dịch theo **cửa sổ trượt ưu tiên playhead** (`[t, t+60s]` trước → phần sau chạy nền) + lưu **IndexedDB** theo `(videoId, cueHash, srcLang)`.
3. **Bước 3 — DOM `MutationObserver` (Live Caption):** Dùng cho YouTube Live, Google Meet, Zoom, Twitch. Áp dụng **Prefix-Diff** (chữ đuôi đang nhảy hiện mờ, chỉ chốt phần đầu khi đứng yên `350–600 ms`). Cấm `innerHTML`, chỉ dùng `textContent`.
4. **Bước 4 — Audio Capture (`AudioWorklet`):** Dùng khi web không có phụ đề (hardsub TikTok/Douyin/OBS). Downsample 16kHz + VAD + Opus gửi lên server (Chrome desktop có thêm fallback `tabCapture` qua Offscreen Document).

### B. Dual Renderer — Giữ Phụ Đề Không Biến Mất Khi Fullscreen & Trên iPhone

| Khi người dùng xem ở... | Cách Extension hiển thị |
| :--- | :--- |
| **Cửa sổ thường & Desktop Fullscreen (YouTube, Bilibili...)** | **Shadow DOM Overlay** — tự động di chuyển (`re-parent`) vào bên trong `document.fullscreenElement` khi bấm phóng to. |
| **Desktop Fullscreen thẻ `<video>` trần, PiP, & Safari iPhone Native Fullscreen** | **Native `TextTrack`** — bơm phụ đề tiếng Việt bằng `video.addTextTrack` + `VTTCue` (ưu tiên hơn Blob `.vtt` để tránh bị CSP chặn hoặc WebKit xóa sớm). |
| **Safari iPhone xem Live / Audio** | Nút **Pseudo-Fullscreen** (`playsinline` + CSS `100dvw × 100dvh`) để giữ 100% Shadow DOM mượt mà không bị `AVPlayer` cướp màn hình. |

---

## 2. Ghi Đè Toàn Hệ Thống Ngoài Trình Duyệt (Mọi App iOS & Desktop)

### A. Trên iOS (YouTube App, TikTok/Douyin, Bilibili, Zoom, Game...)

Apple không cho app này vẽ tự do lên app khác, nên ta dùng đúng bộ API chuẩn App Store:
1. **Bắt âm thanh:** `ReplayKit Broadcast Extension` (`RPBroadcastSampleHandler`) — bỏ qua 100% khung hình video, chỉ lấy `.audioApp`, ghi vào **App Group `mmap` ring buffer** (giữ RAM extension **`< 35 MB`**, an toàn dưới mức Apple tự kill 50 MB).
2. **Xử lý ở Main App:** Đọc audio từ `mmap` → VAD + Opus → gửi `wss://` tới VPS/PC (hoặc dịch bằng CoreML ngay trên máy).
3. **Hiện phụ đề nổi trên mọi app:** Vẽ chữ thành khung hình banner (1–2 fps) đẩy vào **`AVPictureInPictureController` (`AVSampleBufferDisplayLayer`)** → tạo cửa sổ phụ đề nổi kéo đi đâu cũng được.
4. **Giới hạn cần báo rõ cho người dùng:** Các app có **FairPlay DRM** cứng (Netflix, Apple TV+, Disney+) trả audio im lặng (`RMS = 0`) qua ReplayKit → sau 3 giây im lặng sẽ hiện thông báo rõ ràng.

### B. Trên Desktop (macOS & Windows) + Local Sidecar

| Hệ điều hành | Bắt âm thanh | Vẽ phụ đề đè toàn màn hình | Điểm cần lưu ý |
| :--- | :--- | :--- | :--- |
| **macOS (13+)** | `ScreenCaptureKit` (loại PID của chính app) | `NSWindow` trong suốt, click xuyên qua, bật `.fullScreenAuxiliary` | Bắt buộc có `.fullScreenAuxiliary` để không bị mất phụ đề khi chuyển sang app Fullscreen. |
| **Windows (10/11)** | `WASAPI Process Loopback` (lọc đúng app video) | Layered Window click-through + `Per-Monitor V2` DPI | Tự tạo nhịp đồng hồ im lặng (QPC), bắt sự kiện đổi tai nghe; dùng Borderless Windowed với game. |

> Trên Desktop có thể bật **Local Sidecar (`ws://127.0.0.1`)** để chạy dịch & ASR ngay tại máy tính: **0 độ trễ mạng, 0 tốn băng thông VPS**.
