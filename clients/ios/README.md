# Trans2VN iOS All-in-One App (Safari Extension + ReplayKit + PiP)

Unified iOS application (**All-in-One Bundle**) supporting both **Mode A** (web subtitles via Safari Web Extension) and **Mode B** (live system-wide captions over any iOS app such as YouTube App, TikTok/Douyin, Bilibili, Zoom, and Games using ReplayKit + Picture-in-Picture).

---

## 1. Three-Target Xcode Project Architecture

| Target | Suggested Bundle ID | Responsibility | System Constraint |
| :--- | :--- | :--- | :--- |
| **`Trans2VN` (Main App)** | `com.trans2vn.app` | Control UI, reads audio from `MmapRingBuffer`, runs Energy VAD + Opus + `WSOpusClient` (`wss://` `< 3s` failover via CF Workers KV), renders floating captions via `LiveCaptionPiPManager` (plus optional offline CoreML `.mlpackage`). | `UIBackgroundModes: audio` |
| **`Trans2VNBroadcastExtension`** | `com.trans2vn.app.BroadcastExtension` | `RPBroadcastSampleHandler`: **drops 100% of `.video` frames**, reads `.audioApp` only, downsamples to 16 kHz Mono Int16 inside pre-allocated buffers, and writes to `MmapRingBuffer`. | **RAM < 35 MB** (safely under iOS's **50 MB** Jetsam limit) |
| **`Trans2VNSafariExtension`** | `com.trans2vn.app.SafariExtension` | Converted directly from `extension/` via `xcrun safari-web-extension-converter` (supports Dual Renderer `video.addTextTrack`/`VTTCue` + Pseudo-Fullscreen on iOS Safari). | Shares settings via App Group |

---

## 2. Xcode & Entitlements Setup

### A. Minimum Requirements
- **Xcode:** 15.0+ (Swift 5.9+)
- **Deployment Target:** **iOS 15.0+** (required for `AVPictureInPictureController.ContentSource(sampleBufferDisplayLayer:playbackDelegate:)`).
- **Test Device:** Physical iOS device (iOS Simulator does not fully support `ReplayKit` `.audioApp` capture or cross-app `AVPictureInPictureController`).

### B. Shared App Group Across All 3 Targets
1. Open **Signing & Capabilities** on **all 3 targets** (`Trans2VN`, `Trans2VNBroadcastExtension`, `Trans2VNSafariExtension`).
2. Add the **App Groups** capability and select:
   ```text
   group.com.trans2vn.shared
   ```
3. Ensure `MmapRingBuffer.swift` has **Target Membership** enabled for both `Trans2VN` and `Trans2VNBroadcastExtension`.

### C. `Info.plist` Configuration for Main App
Enable background audio mode so `AVPictureInPictureController` and `URLSessionWebSocketTask` remain active while switching to external video apps:

```xml
<key>UIBackgroundModes</key>
<array>
    <string>audio</string>
</array>
```

### D. `RPSystemBroadcastPickerView` Setup in Main App
Embed `RPSystemBroadcastPickerView` pointing directly to the Broadcast Extension and hide the microphone toggle to avoid unnecessary mic permissions:

```swift
let picker = RPSystemBroadcastPickerView(frame: CGRect(x: 0, y: 0, width: 60, height: 60))
picker.preferredExtension = "com.trans2vn.app.BroadcastExtension"
picker.showsMicrophoneButton = false
```

### E. Automated IPA Build (XcodeGen + GitHub Actions `macos-latest`)
This directory ships with a complete [`project.yml`](project.yml) (XcodeGen) covering all 3 targets (`Trans2VN`, `Trans2VNBroadcastExtension`, `Trans2VNSafariExtension`) and a GitHub Actions workflow (`.github/workflows/build-ios-ipa.yml`) that builds two unsigned Release `.ipa` bundles on `macos-latest`:

- **`Trans2VN-v<ver>-ios-all-in-one-unsigned.ipa`**: Full 3-target bundle (Main App + ReplayKit Broadcast Extension + Safari Web Extension).
- **`Trans2VN-v<ver>-ios-lite-unsigned.ipa`**: 2-target bundle (Main App + ReplayKit Broadcast Extension only — consumes 2 App IDs so it fits free Apple ID sideloading via AltStore/SideStore).

To generate the Xcode project locally on macOS:

```bash
cd clients/ios
brew install xcodegen
xcodegen generate --spec project.yml
open Trans2VN.xcodeproj
```

---

## 3. Mandatory Build & Runtime Hard Invariants

1. **ReplayKit Jetsam Safety (`< 35 MB` RAM):**
   - `BroadcastExtension/SampleHandler.swift` must **NEVER** `import UIKit`, `SwiftUI`, `CoreML`, heavy `AVFoundation` codecs, or open TLS/`URLSession` sockets.
   - All `.video` and `.audioMic` frames return on the first line of `processSampleBuffer`.
   - All 16 kHz Mono resampling buffers and `MmapRingBuffer` are pre-allocated once (`0 dynamic heap allocations` on the hot path).
   - Always profile `Trans2VNBroadcastExtension` with **Xcode Instruments → Allocations / Memory Gauge** for 30 minutes to verify RSS stays `< 35 MB`.
2. **WebSocket Protocol Compliance (`contracts/protocol.schema.json`):**
   - Always use `wss://` over the Internet (`ws://127.0.0.1` allowed only for local debugging).
   - First frame after connect: `{"t":"auth","k":"<TOKEN>","v":1}` (never pass tokens in URL query parameters).
   - Heartbeat every **25 seconds** (`{"t":"p","ts":...}` ↔ `{"t":"q","ts":...}`) to prevent Cloudflare's 100s timeout.
   - Exact **6-byte audio binary header**:
     - Byte `0`: `0x01` (Opus 16–24 kbps) / `0x02` (End-of-utterance flush) / `0x03` (PCM16 local only)
     - Byte `1`: `lang_flags` (`0=auto, 1=en, 2=ja, 3=zh`)
     - Bytes `2..5`: `uint32_le` `seq_id`
3. **Automatic PiP Recovery:**
   - Handles `AVAudioSession.interruptionNotification` (incoming calls, Siri, alarms) and `AVSampleBufferDisplayLayer.status == .failed` (`flush()` + rebuild).

---

## 4. App Store Review Guideline 2.5.4 — Live Captioning Accessibility Checklist

Apple reviews apps using `UIBackgroundModes: audio`, `ReplayKit`, and `AVPictureInPictureController` strictly. To satisfy **App Store Guideline 2.5.4 (Multitasking)** transparently:

- [ ] **Clear Live Captioning Accessibility purpose:** State clearly in the App Store description, App Review Notes, and onboarding screens that the feature provides **Real-Time Live Captioning** for deaf/hard-of-hearing users and foreign-language viewers (EN/JA/ZH → VI).
- [ ] **No silent/stealth background execution:** Activate `AVAudioSession` (`.playback`, `.mixWithOthers`) and PiP only when the user explicitly starts a ReplayKit broadcast. Upon receiving `com.trans2vn.broadcast.stopped` or user stop, stop PiP and call `AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)`.
- [ ] **Visible, user-controlled PiP:** The `16:4` PiP banner clearly shows live subtitles, connection status, and standard system dismiss controls. Never render blank frames or abuse PiP for ads/keep-alive without captions.
- [ ] **Privacy transparency in App Review Notes:**
  - Document that `RPBroadcastSampleHandler` **discards 100% of video frames** (`sampleBufferType == .video`) immediately and never records or transmits screen pixels.
  - App audio (`.audioApp`) is passed locally to the Main App via the App Group `mmap` ring buffer, silence-trimmed via Client VAD, Opus-compressed, and sent to the user-configured translation server (or processed on-device).
- [ ] **Demo video for Apple Reviewer:** Attach a screen recording showing ReplayKit start → opening YouTube App/Safari → floating PiP live subtitles → tapping Stop → PiP cleanly closing.

---

## 5. FairPlay DRM Limitation (Mandatory User Notice)

Apps protected by hardware **Apple FairPlay DRM** (such as **Netflix, Apple TV+, Disney+, Amazon Prime Video**) cause iOS to inject digital silence (`RMS = 0`, all `0x00` bytes) into `ReplayKit`'s `.audioApp` stream.

- This is an OS-level security boundary and **cannot and must not** be bypassed.
- In `WSOpusClient.swift`: when `.audioApp` frames are flowing from ReplayKit yet every sample has `RMS == 0` continuously for **> 3.0 seconds**, the client emits a DRM silence event (`ERR_DRM_SILENCE`).
- In `LiveCaptionPiPManager.swift`: the PiP banner immediately displays an explicit warning so users understand why captions paused instead of assuming the app froze:
  > *"DRM-Protected Content (FairPlay DRM) — iOS blocks audio capture from Netflix / Apple TV+ / Disney+."*
