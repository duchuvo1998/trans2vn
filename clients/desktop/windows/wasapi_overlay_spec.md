# Đặc Tả Kỹ Thuật Windows System-Wide Client (WASAPI Process Loopback + Layered DPI Overlay)

Tài liệu đặc tả kiến trúc client Windows 10 (Build 20348+) & Windows 11 cho `trans2vn`, đi kèm mã nguồn blueprint tại [`wasapi_capture_blueprint.cpp`](wasapi_capture_blueprint.cpp).

---

## 1. Bắt Âm Thanh Đúng Tiến Trình Video (`WASAPI Process Loopback`)

### Tại sao dùng Process Loopback thay vì Device Loopback?
- **Lọc sạch nguồn âm thanh:** `ActivateAudioInterfaceAsync` với `VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK` và `AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK` cho phép bắt đúng âm thanh của **1 tiến trình phát video cụ thể** (ví dụ `chrome.exe`, `vlc.exe`, `mpv.exe`, `PotPlayerMini64.exe` bằng `PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`), không bị dính tiếng thông báo Windows, Discord hay âm thanh phản hồi.
- **Tự động chuyển đổi định dạng:** Bật cờ `AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY` yêu cầu trực tiếp **16,000 Hz, Mono, 16-bit Signed PCM (`WAVE_FORMAT_PCM`)**.

### Quy Trình Khởi Tạo
1. Gọi `CoInitializeEx(nullptr, COINIT_MULTITHREADED)` trên worker thread (có thể đăng ký MMCSS `"Pro Audio"` qua `AvSetMmThreadCharacteristicsW`).
2. Cấu hình `AUDIOCLIENT_ACTIVATION_PARAMS`:
   - `ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`
   - `ProcessLoopbackParams.TargetProcessId = targetPid`
   - `ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`
3. Gọi `ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, __uuidof(IAudioClient), &activateParams, completionHandler, &asyncOp)` và chờ sự kiện hoàn tất.
4. Gọi `IAudioClient::Initialize(AUDCLNT_SHAREMODE_SHARED, flags, hnsBufferDuration, 0, &wfx16kMono, nullptr)` → lấy `IAudioCaptureClient` → `Start()`.

---

## 2. QPC Monotonic Silence Clock (Chống Treo ASR Khi Video Im Lặng)

### Cạm bẫy kinh điển của WASAPI Loopback
Khi ứng dụng phát video tạm dừng hoặc rơi vào đoạn im lặng, WASAPI Loopback **ngừng đẩy gói dữ liệu** (`GetNextPacketSize() == 0` liên tục) và không kích hoạt event handle. Nếu client chỉ chờ dữ liệu mới từ WASAPI:
- Bộ đệm VAD sẽ không bao giờ biết câu nói đã kết thúc → không gửi gói **End-of-Utterance Flush (`msg_type = 0x02`)** → câu phụ đề cuối cùng bị treo trên server ASR!

### Giải Pháp Đã Khóa: Đồng Hồ Đơn Điệu `QueryPerformanceCounter` (QPC)
- Dùng `QueryPerformanceFrequency(&qpcFreq)` và `QueryPerformanceCounter(&now)` chạy vòng lặp nhịp cố định **`20 ms` (320 mẫu @ 16 kHz)** — không dùng `GetTickCount` hay đồng hồ tường dễ bị nhảy giờ NTP.
- Ở mỗi tick `20 ms`:
  1. Đọc tất cả gói sẵn có từ `IAudioCaptureClient::GetBuffer()` (nếu cờ `AUDCLNT_BUFFERFLAGS_SILENT` bật, coi như buffer toàn số `0`).
  2. Nếu không có gói mới trong tick `20 ms` hiện tại, cấp 320 mẫu im lặng ảo cho bộ đếm **Energy VAD Hangover**.
  3. Khi chuỗi im lặng vượt ngưỡng hangover (`400 ms` = 20 tick) sau một đoạn thoại đang hoạt động → phát ngay gói **6-byte Flush (`msg_type = 0x02`, payload rỗng)** lên WebSocket để server chốt ngay câu `final`.

---

## 3. Tự Động Gắn Lại Khi Đổi Tai Nghe (`IMMNotificationClient::OnDefaultDeviceChanged`)

- Đăng ký COM listener `IMMNotificationClient` với `IMMDeviceEnumerator::RegisterEndpointNotificationCallback`.
- Trong callback `OnDefaultDeviceChanged(EDataFlow flow, ERole role, LPCWSTR pwstrDefaultDeviceId)`:
  - Kiểm tra `flow == eRender && (role == eConsole || role == eMultimedia)`.
  - **TUYỆT ĐỐI KHÔNG** gọi `IAudioClient::Stop()` / khởi tạo lại COM ngay bên trong callback của Windows Audio Service (nguy cơ deadlock!).
  - Chỉ đặt cờ nguyên tử `std::atomic<bool> rebindRequested{true}` để capture thread tự dừng `IAudioClient`, giải phóng tài nguyên và khởi tạo lại sạch sẽ với backoff ngắn (`150 ms`).
- Ngoài ra, bắt mã lỗi `AUDCLNT_E_DEVICE_INVALIDATED` / `AUDCLNT_E_SERVICE_NOT_RUNNING` từ `GetBuffer()` để kích hoạt cùng luồng rebind.

---

## 4. Cửa Sổ Phụ Đề Click-Through & `Per-Monitor V2` DPI Awareness

### Cờ Extended Window Styles Bắt Buộc
```cpp
DWORD exStyle = WS_EX_LAYERED      // Cho phép alpha trong suốt từng pixel (UpdateLayeredWindow)
              | WS_EX_TRANSPARENT  // 100% click-through — chuột xuyên thẳng xuống video/game
              | WS_EX_TOPMOST      // Luôn nổi trên cùng các cửa sổ desktop & Borderless Windowed
              | WS_EX_NOACTIVATE   // Không bao giờ cướp focus bàn phím khi cập nhật chữ
              | WS_EX_TOOLWINDOW;  // Ẩn khỏi Alt+Tab và Taskbar
```

### `Per-Monitor V2` DPI Awareness (Đa Màn Hình 100% / 125% / 150% / 200%)
1. Gọi ngay đầu `wWinMain` trước khi tạo bất kỳ cửa sổ nào:
   ```cpp
   SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
   ```
2. Đính kèm Application Manifest XML:
   ```xml
   <application xmlns="urn:schemas-microsoft-com:asm.v3">
     <windowsSettings>
       <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
     </windowsSettings>
   </application>
   ```
3. Xử lý thông điệp `WM_DPICHANGED`: cập nhật cỡ chữ (scale theo `HIWORD(wParam) / 96.0f`), cập nhật lại kích thước & tọa độ cửa sổ theo `RECT* suggested = (RECT*)lParam`, và vẽ lại bitmap alpha qua `UpdateLayeredWindow`.

### Lưu Ý Fullscreen Trên Game
- **Hoạt động 100%:** Trình duyệt Fullscreen (Chrome/Edge/Firefox), VLC/MPV/PotPlayer, và game ở chế độ **Borderless Windowed (Cửa sổ không viền)**.
- **Giới hạn DWM:** Game dùng **DirectX/Vulkan Exclusive Fullscreen** bỏ qua Windows Desktop Window Manager (DWM) nên cửa sổ layered thông thường không thể vẽ đè lên. Hướng dẫn người dùng chuyển game sang **Borderless Windowed**.

---

## 5. Hợp Đồng Giao Thức WebSocket (`contracts/protocol.schema.json`)

- **Local Sidecar (`ws://127.0.0.1:8765`):**
  1. Gửi gói auth đầu tiên: `{"t":"auth","k":"<TOKEN>","v":1}`.
  2. Nhận `{"t":"ok",...}` → gửi `{"t":"ctx","sid":"win_pid_<PID>","dom":"general","reg":"auto"}`.
  3. Heartbeat mỗi **25 giây**: `{"t":"p","ts":<epoch_ms>}` ↔ `{"t":"q","ts":...}`.
  4. Header nhị phân **6 bytes**:
     - Byte `0`: `0x03` (`pcm16_local_only` cho `127.0.0.1`), `0x02` (`end_of_utterance_flush`), hoặc `0x01` (`opus_audio` khi nối remote `wss://`).
     - Byte `1`: `lang_flags` (`0=auto, 1=en, 2=ja, 3=zh`).
     - Bytes `2..5`: `uint32_le seq_id`.
     - Bytes `6..N`: payload âm thanh.
- **Tắt `permessage-deflate`** (WinHTTP WebSocket mặc định không bật nén permessage-deflate).
