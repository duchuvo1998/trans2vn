# Trans2VN iOS All-in-One App (Safari Extension + ReplayKit + PiP)

Ứng dụng iOS hợp nhất (**All-in-One Bundle**) hỗ trợ cả **Mode A** (phụ đề web qua Safari Web Extension) và **Mode B** (ghi đè phụ đề trực tiếp lên mọi ứng dụng iOS như YouTube App, TikTok/Douyin, Bilibili, Zoom, Game... bằng ReplayKit + Picture-in-Picture).

---

## 1. Kiến Trúc 3 Target Trong 1 Xcode Project

| Target | Bundle ID gợi ý | Nhiệm vụ | Giới hạn hệ thống |
| :--- | :--- | :--- | :--- |
| **`Trans2VN` (Main App)** | `com.trans2vn.app` | UI điều khiển, đọc audio từ `MmapRingBuffer`, chạy Energy VAD + Opus + `WSOpusClient` (`wss://` failover `< 3s` từ CF Workers KV), render phụ đề nổi qua `LiveCaptionPiPManager` (và tùy chọn CoreML `.mlpackage` offline). | `UIBackgroundModes: audio` |
| **`Trans2VNBroadcastExtension`** | `com.trans2vn.app.BroadcastExtension` | `RPBroadcastSampleHandler`: **bỏ qua 100% `.video` frame**, chỉ nhận `.audioApp`, downsample 16 kHz Mono Int16 trong buffer cấp phát sẵn và ghi vào `MmapRingBuffer`. | **RAM < 35 MB** (xa trần Jetsam **50 MB** của iOS) |
| **`Trans2VNSafariExtension`** | `com.trans2vn.app.SafariExtension` | Chuyển đổi trực tiếp từ thư mục `extension/` qua `xcrun safari-web-extension-converter` (hỗ trợ Dual Renderer `video.addTextTrack`/`VTTCue` + Pseudo-Fullscreen cho Safari iOS). | Chia sẻ cấu hình qua App Group |

---

## 2. Cấu Hình Xcode & Entitlements

### A. Yêu Cầu Tối Thiểu
- **Xcode:** 15.0+ (Swift 5.9+)
- **Deployment Target:** **iOS 15.0+** (bắt buộc cho `AVPictureInPictureController.ContentSource(sampleBufferDisplayLayer:playbackDelegate:)`).
- **Thiết bị test:** Thiết bị iOS thật (iOS Simulator không hỗ trợ đầy đủ `ReplayKit` system audio `.audioApp` và `AVPictureInPictureController` đa ứng dụng).

### B. Tạo App Group Chung Cho Cả 3 Target
1. Vào **Signing & Capabilities** trên **cả 3 target** (`Trans2VN`, `Trans2VNBroadcastExtension`, `Trans2VNSafariExtension`).
2. Thêm capability **App Groups** và tick chọn:
   ```text
   group.com.trans2vn.shared
   ```
3. Đảm bảo `MmapRingBuffer.swift` được thêm vào **Target Membership** của cả `Trans2VN` và `Trans2VNBroadcastExtension`.

### C. Cấu Hình `Info.plist` Cho Main App
Bật chế độ chạy nền âm thanh để giữ `AVPictureInPictureController` và kết nối `URLSessionWebSocketTask` sống khi người dùng chuyển sang app xem video:

```xml
<key>UIBackgroundModes</key>
<array>
    <string>audio</string>
</array>
```

### D. Cấu Hình `RPSystemBroadcastPickerView` Trong Main App
Khi khởi chạy ghi âm hệ thống, nhúng `RPSystemBroadcastPickerView` trỏ thẳng tới Broadcast Extension của app và tắt nút micro để tránh xin quyền micro không cần thiết:

```swift
let picker = RPSystemBroadcastPickerView(frame: CGRect(x: 0, y: 0, width: 60, height: 60))
picker.preferredExtension = "com.trans2vn.app.BroadcastExtension"
picker.showsMicrophoneButton = false
```

### E. Tích Hợp Safari Web Extension Từ `extension/`
Chạy lệnh sau trên macOS từ thư mục gốc repo `trans2vn/`:

```bash
xcrun safari-web-extension-converter extension/ \
  --project-location clients/ios/SafariGenerated \
  --app-name Trans2VN \
  --bundle-identifier com.trans2vn.app \
  --ios-only \
  --swift
```

Sau đó gộp target `SafariExtension` sinh ra vào workspace chung với `MainApp` và `BroadcastExtension`.

---

## 3. Hard Invariants Bắt Buộc Khi Build & Kiểm Thử

1. **ReplayKit Jetsam Safety (`< 35 MB` RAM):**
   - `BroadcastExtension/SampleHandler.swift` **KHÔNG** được `import UIKit`, `SwiftUI`, `CoreML`, `AVFoundation` codec nặng, hay mở kết nối TLS/`URLSession`.
   - Mọi khung hình `.video` và `.audioMic` bị `return` ngay dòng đầu tiên của `processSampleBuffer`.
   - Toàn bộ bộ đệm chuyển đổi 16 kHz Mono và `MmapRingBuffer` được cấp phát cố định 1 lần (`0 dynamic heap allocations` trên hot path).
   - Luôn đo bằng **Xcode Instruments → Allocations / Memory Gauge** gắn vào process `Trans2VNBroadcastExtension` trong 30 phút liên tục để chắc chắn RSS `< 35 MB`.
2. **Giao Thức WebSocket Chuẩn (`contracts/protocol.schema.json`):**
   - Luôn dùng `wss://` ra Internet (chỉ dùng `ws://127.0.0.1` khi debug local).
   - Gói đầu tiên sau khi nối: `{"t":"auth","k":"<TOKEN>","v":1}` (không nhét token lên query URL).
   - Heartbeat mỗi **25 giây** (`{"t":"p","ts":...}` ↔ `{"t":"q","ts":...}`) chống timeout 100s của Cloudflare.
   - Header nhị phân audio đúng **6 bytes**:
     - Byte `0`: `0x01` (Opus 16–24 kbps) / `0x02` (Flush hết câu) / `0x03` (PCM16 local only)
     - Byte `1`: `lang_flags` (`0=auto, 1=en, 2=ja, 3=zh`)
     - Bytes `2..5`: `uint32_le` `seq_id`
3. **Phục Hồi PiP Tự Động:**
   - Tự xử lý `AVAudioSession.interruptionNotification` (cuộc gọi đến, Siri, báo thức) và lỗi giải mã `AVSampleBufferDisplayLayer.status == .failed` (`flush()` + rebuild).

---

## 4. App Store Review Guideline 2.5.4 — Live Captioning Accessibility Checklist

Apple kiểm duyệt rất chặt các ứng dụng dùng `UIBackgroundModes: audio`, `ReplayKit` và `AVPictureInPictureController`. Để vượt qua **App Store Guideline 2.5.4 (Multitasking)** minh bạch:

- [ ] **Mô tả đúng mục đích Trợ Năng (Live Captioning Accessibility):** Trong App Store Description, App Review Notes và màn hình Onboarding, nêu rõ tính năng phục vụ **phụ đề trực tiếp theo thời gian thực (Real-Time Live Captioning)** cho người nghe kém hoặc người xem nội dung ngoại ngữ (EN/JA/ZH → VI).
- [ ] **Không chạy nền lén lút:** Chỉ kích hoạt `AVAudioSession` (`.playback`, `.mixWithOthers`) và cửa sổ PiP khi người dùng chủ động nhấn bắt đầu phát Broadcast ReplayKit. Ngay khi nhận thông báo `com.trans2vn.broadcast.stopped` hoặc người dùng bấm Dừng, phải dừng PiP và gọi `AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)`.
- [ ] **Hiển thị PiP rõ ràng, không ẩn hay lạm dụng:** Khung PiP tỷ lệ `16:4` hiển thị chữ phụ đề trực quan, có trạng thái kết nối và nút tắt chuẩn của hệ thống. Không vẽ khung trống hoặc dùng PiP cho quảng cáo/giữ tiến trình chạy nền khi không có phụ đề.
- [ ] **Minh bạch quyền riêng tư trong App Review Notes:**
  - Nêu rõ `RPBroadcastSampleHandler` **loại bỏ 100% khung hình video** (`sampleBufferType == .video`) ngay lập tức và không lưu/truyền màn hình.
  - Âm thanh ứng dụng (`.audioApp`) chỉ truyền cục bộ sang Main App qua App Group `mmap` ring buffer, lọc im lặng bằng Client VAD, nén Opus và gửi tới máy chủ dịch do người dùng cấu hình (hoặc xử lý trên thiết bị).
- [ ] **Video Demo cho Apple Reviewer:** Đính kèm video quay màn hình thực tế bật ReplayKit → mở YouTube App/Safari → cửa sổ PiP hiện phụ đề tiếng Việt → bấm Dừng → PiP tự tắt.

---

## 5. Giới Hạn FairPlay DRM (Bắt Buộc Thông Báo Cho Người Dùng)

Các ứng dụng sử dụng bảo vệ bản quyền phần cứng **Apple FairPlay DRM** (như **Netflix, Apple TV+, Disney+, Amazon Prime Video**) khiến hệ điều hành iOS tự động chèn âm thanh im lặng (`RMS = 0`, toàn byte `0x00`) vào luồng `.audioApp` của `ReplayKit`.

- Đây là cơ chế bảo mật cấp hệ điều hành iOS, **không được và không thể** vượt qua.
- Trong `WSOpusClient.swift`: khi phát hiện luồng `.audioApp` đang chảy từ ReplayKit nhưng toàn bộ mẫu có `RMS == 0` liên tục **> 3.0 giây**, client phát sự kiện DRM silence (`ERR_DRM_SILENCE`).
- Trong `LiveCaptionPiPManager.swift`: cửa sổ PiP lập tức chuyển sang banner cảnh báo rõ ràng bằng tiếng Việt để người dùng biết lý do không có phụ đề thay vì nghĩ ứng dụng bị treo:
  > *"Nội dung có bảo vệ bản quyền (FairPlay DRM) — iOS không cho phép thu âm thanh từ ứng dụng này."*
