# Trans2VN Desktop System-Wide Clients (macOS & Windows) + Local Sidecar

Desktop clients capture per-process audio from any video player or game (YouTube, VLC, MPV, PotPlayer, Bilibili Desktop, Zoom, Games, etc.) and draw a transparent **click-through** fullscreen subtitle overlay. By default, they connect to the **Local Sidecar (`ws://127.0.0.1:8765`)** for **0 ms network latency and 0 VPS bandwidth**.

---

## 1. Desktop + Local Sidecar Data Flow

```text
[Video Player / Game App]
   ├── macOS 13+: ScreenCaptureKit (excludes Trans2VN's own PID)
   └── Windows 10/11: WASAPI Process Loopback (target video PID + QPC silence clock)
          │
          ▼  16 kHz Mono PCM16 + Client Energy VAD + 6-byte Binary Header
   ├── Priority 1: Local Sidecar ws://127.0.0.1:8765  (msg_type = 0x03 raw PCM16, zero Opus overhead)
   └── Fallback  : Home PC Tunnel / Oracle A1 wss://  (msg_type = 0x01 Opus 16-24 kbps, 25s Heartbeat)
          │
          ▼  JSON {"t":"cap","q":...,"f":0|1,"s":...,"o":...}
[Click-Through Overlay Window]
   ├── macOS: NSWindow .borderless + ignoresMouseEvents + .fullScreenAuxiliary + .accessory
   └── Windows: WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW (Per-Monitor V2 DPI)
```

---

## 2. Running Local Sidecar (`ws://127.0.0.1:8765` — Zero-PyTorch)

Local Sidecar runs on your machine using the lightweight serving stack (`uvloop + websockets + ctranslate2 INT8 + sherpa-onnx`, **strictly zero PyTorch/FastAPI imports**).

### Install serving dependencies
```bash
pip install -e ".[serve,asr]"
```

### Verify environment (Zero-PyTorch & Loopback Check)
```bash
python3 clients/desktop/sidecar_launcher.py --check
```

### Start Local Sidecar
```bash
# Strictly binds 127.0.0.1:8765 by default, generates a secret token in ~/.trans2vn/sidecar.json (chmod 600)
python3 clients/desktop/sidecar_launcher.py

# Or pass token/config via TRANS2VN_* environment variables
TRANS2VN_TOKEN="local-dev-secret" \
TRANS2VN_PORT=8765 \
TRANS2VN_MAX_ASR=4 \
python3 clients/desktop/sidecar_launcher.py --config configs/serve_pc.yaml
```

> **Security Note:** Local Sidecar binds **only `127.0.0.1`** by default because the protocol allows raw PCM16 (`msg_type = 0x03`) on loopback only. To expose serving over the Internet to an iPhone or remote machine, always route through a Cloudflare Named Tunnel (`wss://`) with Opus (`msg_type = 0x01`).

---

## 3. Build & Run on macOS (13.0+ Ventura / Sonoma / Sequoia)

Source file: [`macos/ScreenCaptureOverlay.swift`](macos/ScreenCaptureOverlay.swift)

### Requirements & Permissions
- **macOS 13.0+** (required for `ScreenCaptureKit` audio capture `SCStreamConfiguration.capturesAudio`).
- **Screen & System Audio Recording permission:** Prompted on first launch (or enable manually in *System Settings → Privacy & Security → Screen & System Audio Recording*).
- Add to `Info.plist` when packaging a `.app` bundle:
  - `LSUIElement = YES` (matches `NSApp.setActivationPolicy(.accessory)`, keeps app out of Dock/Spaces).
  - `NSScreenCaptureUsageDescription`: clear explanation of app audio capture for live captions.

### Quick `swiftc` CLI build on macOS
```bash
swiftc -O \
  -framework AppKit \
  -framework ScreenCaptureKit \
  -framework CoreMedia \
  -framework AVFoundation \
  clients/desktop/macos/ScreenCaptureOverlay.swift \
  -o clients/desktop/macos/Trans2VNOverlay

# Run connected to Local Sidecar (reads token automatically from ~/.trans2vn/sidecar.json or TRANS2VN_TOKEN)
TRANS2VN_WS_URL="ws://127.0.0.1:8765" \
TRANS2VN_TOKEN="local-dev-secret" \
./clients/desktop/macos/Trans2VNOverlay
```

### Critical macOS Implementation Details
- **Exclude own PID:** Always filter out `ProcessInfo.processInfo.processIdentifier` via `SCContentFilter(..., excludingApplications:)` and set `excludesCurrentProcessAudio = true` to avoid audio feedback loops.
- **Stay visible on Fullscreen Spaces:** `NSWindow.collectionBehavior` must include `[.canJoinAllSpaces, .fullScreenAuxiliary]` paired with `NSApp.setActivationPolicy(.accessory)` and `level = .floating` (or `.screenSaver`).

---

## 4. Build & Run on Windows (10 Build 20348+ / Windows 11)

Detailed specification: [`windows/wasapi_overlay_spec.md`](windows/wasapi_overlay_spec.md)  
C++17 blueprint source: [`windows/wasapi_capture_blueprint.cpp`](windows/wasapi_capture_blueprint.cpp)

### Build requirements (MSVC / Windows SDK 10.0.20348.0+)
```powershell
cl /std:c++17 /EHsc /DUNICODE /D_UNICODE /DWIN32_LEAN_AND_MEAN ^
  clients\desktop\windows\wasapi_capture_blueprint.cpp ^
  /Fe:Trans2VNWindowsOverlay.exe ^
  ole32.lib avrt.lib mmdevapi.lib user32.lib gdi32.lib dwmapi.lib winhttp.lib
```

### Fullscreen Video / Gaming Notes on Windows
- **Headphone / audio device hot-swaps:** `IMMNotificationClient::OnDefaultDeviceChanged` automatically rebinds WASAPI without restarting the overlay.
- **Mixed-DPI multi-monitor setups (100% / 150% / 200%):** Enables `Per-Monitor V2` DPI Awareness (`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`) and handles `WM_DPICHANGED`.
- **DirectX / Vulkan games:** Switch games to **Borderless Windowed** mode so the DWM click-through overlay renders reliably (Exclusive Fullscreen bypasses the DWM compositor).
