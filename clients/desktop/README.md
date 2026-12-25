# Trans2VN Desktop System-Wide Clients (macOS & Windows) + Local Sidecar

Ứng dụng Desktop hỗ trợ bắt âm thanh theo tiến trình ứng dụng đang phát video (YouTube, VLC, MPV, PotPlayer, Bilibili Desktop, Zoom, Game...) và vẽ lớp phụ đề trong suốt **click xuyên qua (click-through)** đè toàn màn hình, kết nối mặc định tới **Local Sidecar (`ws://127.0.0.1:8765`)** để đạt **0 ms độ trễ mạng, 0 băng thông VPS**.

---

## 1. Luồng Dữ Liệu Desktop + Local Sidecar

```text
[Video Player / Game App]
   ├── macOS 13+: ScreenCaptureKit (loại trừ PID của chính Trans2VN)
   └── Windows 10/11: WASAPI Process Loopback (lọc đúng PID app video + QPC clock)
          │
          ▼  16 kHz Mono PCM16 + Client Energy VAD + 6-byte Binary Header
   ├── Ưu tiên 1: Local Sidecar ws://127.0.0.1:8765  (msg_type = 0x03 PCM16 thô, 0 bước nén Opus)
   └── Dự phòng : PC Tunnel / Oracle A1 wss://...    (msg_type = 0x01 Opus 16-24 kbps, Heartbeat 25s)
          │
          ▼  JSON {"t":"cap","q":...,"f":0|1,"s":...,"o":...}
[Click-Through Overlay Window]
   ├── macOS: NSWindow .borderless + ignoresMouseEvents + .fullScreenAuxiliary + .accessory
   └── Windows: WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW (Per-Monitor V2 DPI)
```

---

## 2. Chạy Local Sidecar (`ws://127.0.0.1:8765` — Zero-PyTorch)

Local Sidecar chạy ngay trên máy tính cá nhân với stack nhẹ (`uvloop + websockets + ctranslate2 INT8 + sherpa-onnx`, **tuyệt đối không import PyTorch/FastAPI**).

### Cài đặt phụ thuộc serving
```bash
pip install -e ".[serve,asr]"
```

### Kiểm tra nhanh môi trường (Zero-PyTorch & Loopback Check)
```bash
python3 clients/desktop/sidecar_launcher.py --check
```

### Khởi động Local Sidecar
```bash
# Mặc định bind chặt vào 127.0.0.1:8765, tự tạo token bảo mật lưu ở ~/.trans2vn/sidecar.json (chmod 600)
python3 clients/desktop/sidecar_launcher.py

# Hoặc truyền token/config qua biến môi trường TRANS2VN_*
TRANS2VN_TOKEN="local-dev-secret" \
TRANS2VN_PORT=8765 \
TRANS2VN_MAX_ASR=4 \
python3 clients/desktop/sidecar_launcher.py --config configs/serve_pc.yaml
```

> **Lưu ý an toàn:** Local Sidecar mặc định **chỉ bind `127.0.0.1`** vì giao thức cho phép gửi PCM16 thô (`msg_type = 0x03`) trên loopback. Nếu muốn chia sẻ qua Internet tới iPhone/máy khác, hãy đi qua Cloudflare Named Tunnel (`wss://`) với Opus (`msg_type = 0x01`).

---

## 3. Build & Chạy Trên macOS (13.0+ Ventura / Sonoma / Sequoia)

File nguồn: [`macos/ScreenCaptureOverlay.swift`](macos/ScreenCaptureOverlay.swift)

### Yêu cầu hệ thống & Quyền
- **macOS 13.0+** (bắt buộc cho `ScreenCaptureKit` audio capture `SCStreamConfiguration.capturesAudio`).
- **Quyền Screen & System Audio Recording:** Hệ thống sẽ hỏi quyền lần đầu chạy (hoặc bật thủ công trong *System Settings → Privacy & Security → Screen & System Audio Recording*).
- Thêm vào `Info.plist` nếu đóng gói `.app`:
  - `LSUIElement = YES` (tương ứng `NSApp.setActivationPolicy(.accessory)`, không chiếm Dock/Space).
  - `NSScreenCaptureUsageDescription`: mô tả lý do thu âm thanh ứng dụng để tạo phụ đề trực tiếp.

### Biên dịch nhanh bằng `swiftc` (CLI test trên macOS)
```bash
swiftc -O \
  -framework AppKit \
  -framework ScreenCaptureKit \
  -framework CoreMedia \
  -framework AVFoundation \
  clients/desktop/macos/ScreenCaptureOverlay.swift \
  -o clients/desktop/macos/Trans2VNOverlay

# Chạy nối vào Local Sidecar (đọc token tự động từ ~/.trans2vn/sidecar.json hoặc TRANS2VN_TOKEN)
TRANS2VN_WS_URL="ws://127.0.0.1:8765" \
TRANS2VN_TOKEN="local-dev-secret" \
./clients/desktop/macos/Trans2VNOverlay
```

### Điểm kỹ thuật quan trọng trên macOS
- **Loại trừ PID của chính app:** Luôn lọc `ProcessInfo.processInfo.processIdentifier` qua `SCContentFilter(..., excludingApplications:)` và bật `excludesCurrentProcessAudio = true` để tránh vòng lặp phản hồi âm thanh.
- **Giữ phụ đề trên Fullscreen Space:** `NSWindow.collectionBehavior` bắt buộc có `[.canJoinAllSpaces, .fullScreenAuxiliary]` kết hợp `NSApp.setActivationPolicy(.accessory)` và `level = .floating` (hoặc `.screenSaver`).

---

## 4. Build & Chạy Trên Windows (10 Build 20348+ / Windows 11)

Tài liệu thiết kế chi tiết: [`windows/wasapi_overlay_spec.md`](windows/wasapi_overlay_spec.md)  
Mã nguồn blueprint C++17: [`windows/wasapi_capture_blueprint.cpp`](windows/wasapi_capture_blueprint.cpp)

### Yêu cầu biên dịch (MSVC / Windows SDK 10.0.20348.0+)
```powershell
cl /std:c++17 /EHsc /DUNICODE /D_UNICODE /DWIN32_LEAN_AND_MEAN ^
  clients\desktop\windows\wasapi_capture_blueprint.cpp ^
  /Fe:Trans2VNWindowsOverlay.exe ^
  ole32.lib avrt.lib mmdevapi.lib user32.lib gdi32.lib dwmapi.lib winhttp.lib
```

### Lưu ý khi xem phim / chơi game Fullscreen trên Windows
- **Đổi tai nghe / thiết bị âm thanh:** `IMMNotificationClient::OnDefaultDeviceChanged` tự động rebind WASAPI mà không cần khởi động lại ứng dụng.
- **Đa màn hình khác tỷ lệ phóng đại (100% / 150% / 200%):** Đã bật `Per-Monitor V2` DPI Awareness (`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`) và xử lý `WM_DPICHANGED`.
- **Game DirectX / Vulkan:** Chuyển game sang chế độ **Borderless Windowed (Không viền)** để lớp phụ đề DWM click-through hiển thị ổn định trên game (Exclusive Fullscreen bỏ qua DWM compositor).
