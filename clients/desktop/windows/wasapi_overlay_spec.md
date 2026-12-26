# Windows System-Wide Client Technical Specification (WASAPI Process Loopback + Layered DPI Overlay)

Architecture specification for the Windows 10 (Build 20348+) & Windows 11 `trans2vn` desktop client, paired with the C++17 blueprint at [`wasapi_capture_blueprint.cpp`](wasapi_capture_blueprint.cpp).

---

## 1. Per-Process Video Audio Capture (`WASAPI Process Loopback`)

### Why Process Loopback Instead of Device Loopback?
- **Clean audio isolation:** `ActivateAudioInterfaceAsync` with `VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK` and `AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK` captures audio strictly from **one target video process tree** (e.g. `chrome.exe`, `vlc.exe`, `mpv.exe`, `PotPlayerMini64.exe` via `PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`), excluding Windows notification sounds, Discord chatter, or feedback.
- **Automatic format conversion:** Enabling `AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY` requests **16,000 Hz, Mono, 16-bit Signed PCM (`WAVE_FORMAT_PCM`)** directly.

### Initialization Flow
1. Call `CoInitializeEx(nullptr, COINIT_MULTITHREADED)` on the capture worker thread (optionally register MMCSS `"Pro Audio"` via `AvSetMmThreadCharacteristicsW`).
2. Configure `AUDIOCLIENT_ACTIVATION_PARAMS`:
   - `ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK`
   - `ProcessLoopbackParams.TargetProcessId = targetPid`
   - `ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`
3. Call `ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, __uuidof(IAudioClient), &activateParams, completionHandler, &asyncOp)` and wait for completion.
4. Call `IAudioClient::Initialize(AUDCLNT_SHAREMODE_SHARED, flags, hnsBufferDuration, 0, &wfx16kMono, nullptr)` → acquire `IAudioCaptureClient` → `Start()`.

---

## 2. QPC Monotonic Silence Clock (Preventing ASR Stalls on Silence)

### Classic WASAPI Loopback Pitfall
When the target video pauses or hits digital silence, WASAPI Loopback **stops emitting packets** (`GetNextPacketSize() == 0` indefinitely) and stops signaling the event handle. If the client only blocks on WASAPI packets:
- Client VAD never detects end-of-speech → never emits **End-of-Utterance Flush (`msg_type = 0x02`)** → the final subtitle stalls on the ASR server!

### Locked-In Solution: Monotonic `QueryPerformanceCounter` (QPC) Clock
- Use `QueryPerformanceFrequency(&qpcFreq)` and `QueryPerformanceCounter(&now)` to drive a steady **`20 ms` tick (320 samples @ 16 kHz)** — never rely on `GetTickCount` or wall-clock time subject to NTP jumps.
- On every `20 ms` tick:
  1. Drain all ready packets from `IAudioCaptureClient::GetBuffer()` (if `AUDCLNT_BUFFERFLAGS_SILENT` is set, treat the buffer as zeros).
  2. If no packet arrived during the `20 ms` tick, feed 320 synthetic zero samples into the **Energy VAD Hangover** tracker.
  3. Once consecutive silence exceeds the hangover threshold (`400 ms` = 20 ticks) after active speech → immediately send a **6-byte Flush (`msg_type = 0x02`, empty payload)** over WebSocket so the server commits the `final` caption.

---

## 3. Automatic Rebind on Audio Device Swap (`IMMNotificationClient::OnDefaultDeviceChanged`)

- Register a COM `IMMNotificationClient` with `IMMDeviceEnumerator::RegisterEndpointNotificationCallback`.
- Inside `OnDefaultDeviceChanged(EDataFlow flow, ERole role, LPCWSTR pwstrDefaultDeviceId)`:
  - Check `flow == eRender && (role == eConsole || role == eMultimedia)`.
  - **NEVER** call `IAudioClient::Stop()` or re-initialize COM inside the Windows Audio Service callback (deadlock hazard!).
  - Only flip an atomic flag `std::atomic<bool> rebindRequested{true}` so the capture thread cleanly stops `IAudioClient`, releases handles, and re-initializes after a brief backoff (`150 ms`).
- Also treat `AUDCLNT_E_DEVICE_INVALIDATED` and `AUDCLNT_E_SERVICE_NOT_RUNNING` from `GetBuffer()` as triggers for the same rebind path.

---

## 4. Click-Through Overlay Window & `Per-Monitor V2` DPI Awareness

### Mandatory Extended Window Styles
```cpp
DWORD exStyle = WS_EX_LAYERED      // Per-pixel alpha transparency (UpdateLayeredWindow)
              | WS_EX_TRANSPARENT  // 100% click-through — mouse events pass directly to video/game
              | WS_EX_TOPMOST      // Always on top of desktop & Borderless Windowed apps
              | WS_EX_NOACTIVATE   // Never steals keyboard focus on caption updates
              | WS_EX_TOOLWINDOW;  // Hidden from Alt+Tab and Taskbar
```

### `Per-Monitor V2` DPI Awareness (Mixed-Scale Monitors 100% / 125% / 150% / 200%)
1. Call at the very start of `wWinMain` before creating any window:
   ```cpp
   SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
   ```
2. Embed the Application Manifest XML:
   ```xml
   <application xmlns="urn:schemas-microsoft-com:asm.v3">
     <windowsSettings>
       <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2</dpiAwareness>
     </windowsSettings>
   </application>
   ```
3. Handle `WM_DPICHANGED`: rescale font size (`HIWORD(wParam) / 96.0f`), reposition/resize the window using `RECT* suggested = (RECT*)lParam`, and redraw the alpha bitmap via `UpdateLayeredWindow`.

### Fullscreen Gaming Notes
- **Works 100%:** Fullscreen browsers (Chrome/Edge/Firefox), VLC/MPV/PotPlayer, and **Borderless Windowed** games.
- **DWM limitation:** **DirectX/Vulkan Exclusive Fullscreen** bypasses the Windows Desktop Window Manager (DWM), so standard layered windows cannot composite above it. Instruct users to switch games to **Borderless Windowed**.

---

## 5. WebSocket Protocol Contract (`contracts/protocol.schema.json`)

- **Local Sidecar (`ws://127.0.0.1:8765`):**
  1. First frame auth: `{"t":"auth","k":"<TOKEN>","v":1}`.
  2. Upon `{"t":"ok",...}` → send `{"t":"ctx","sid":"win_pid_<PID>","dom":"general","reg":"auto"}`.
  3. Heartbeat every **25 seconds**: `{"t":"p","ts":<epoch_ms>}` ↔ `{"t":"q","ts":...}`.
  4. **6-byte binary header**:
     - Byte `0`: `0x03` (`pcm16_local_only` on `127.0.0.1`), `0x02` (`end_of_utterance_flush`), or `0x01` (`opus_audio` on remote `wss://`).
     - Byte `1`: `lang_flags` (`0=auto, 1=en, 2=ja, 3=zh`).
     - Bytes `2..5`: `uint32_le seq_id`.
     - Bytes `6..N`: audio payload.
- **Disable `permessage-deflate`** (WinHTTP WebSocket disables permessage-deflate by default).
