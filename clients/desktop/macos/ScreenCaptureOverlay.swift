//
//  ScreenCaptureOverlay.swift
//  Trans2VN Desktop System-Wide Client (macOS 13+)
//
//  Capabilities & Hard Invariants:
//  1. Audio capture via macOS 13+ `ScreenCaptureKit` (`SCStream`), strictly excluding
//     this app's own PID via `excludingApplications` AND `excludesCurrentProcessAudio = true`,
//     dropping 100% of video frames.
//  2. Click-through transparent fullscreen-safe `NSWindow`:
//     - `.borderless`, `ignoresMouseEvents = true`
//     - `level = .floating` (optional `.screenSaver` above native fullscreen video)
//     - `collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]`
//     - `NSApp.setActivationPolicy(.accessory)` (never steals focus or Space)
//  3. WebSocket streaming compliant with `contracts/protocol.schema.json`:
//     - Token Auth `{"t":"auth","k":...,"v":1}`
//     - Heartbeat 25s (`{"t":"p","ts":...}` <-> `{"t":"q","ts":...}`)
//     - 6-byte binary audio header (`0x03` PCM16 on ws://127.0.0.1, `0x02` flush, `0x01` Opus)
//

#if os(macOS)
import AppKit
import AVFoundation
import CoreMedia
import Foundation
import ScreenCaptureKit

// MARK: - Protocol Binary Frame Builder (`contracts/protocol.schema.json`)

@available(macOS 13.0, *)
public enum DesktopAudioFrameType: UInt8 {
    case opusAudio           = 0x01
    case endOfUtteranceFlush = 0x02
    case pcm16LocalOnly      = 0x03
}

@available(macOS 13.0, *)
public enum DesktopLangFlag: UInt8 {
    case auto = 0
    case en   = 1
    case ja   = 2
    case zh   = 3
}

@available(macOS 13.0, *)
public enum ProtocolFrameEncoder {
    /// Builds exact 6-byte header + payload matching `contracts/protocol.schema.json`:
    /// [0]: msg_type, [1]: lang_flags, [2..5]: uint32_le seq_id, [6..N]: payload
    public static func buildBinaryFrame(
        type: DesktopAudioFrameType,
        lang: DesktopLangFlag,
        seqID: UInt32,
        payload: Data
    ) -> Data {
        var data = Data(capacity: 6 + payload.count)
        data.append(type.rawValue)
        data.append(lang.rawValue)
        var leSeq = seqID.littleEndian
        withUnsafeBytes(of: &leSeq) { data.append(contentsOf: $0) }
        data.append(payload)
        return data
    }
}

// MARK: - Click-Through Fullscreen-Safe Subtitle Overlay Window

@available(macOS 13.0, *)
public final class SubtitleOverlayWindow: NSWindow {

    private let containerView = NSView()
    private let primaryLabel = NSTextField(labelWithString: "")
    private let secondaryLabel = NSTextField(labelWithString: "")

    public init(useScreenSaverLevel: Bool = false) {
        let initialFrame = Self.computeBottomBannerFrame(for: NSScreen.main)
        super.init(
            contentRect: initialFrame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )

        // HARD INVARIANT: Transparent, click-through, stays above macOS Fullscreen Spaces.
        self.isOpaque = false
        self.backgroundColor = .clear
        self.hasShadow = false
        self.ignoresMouseEvents = true
        self.isMovable = false
        self.isReleasedWhenClosed = false
        self.level = useScreenSaverLevel ? .screenSaver : .floating
        self.collectionBehavior = [
            .canJoinAllSpaces,
            .fullScreenAuxiliary,
            .stationary,
            .ignoresCycle,
        ]

        setupViews()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleScreenParametersChanged),
            name: NSApplication.didChangeScreenParametersNotification,
            object: nil
        )
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    private func setupViews() {
        let root = NSView(frame: NSRect(origin: .zero, size: frame.size))
        root.autoresizingMask = [.width, .height]
        self.contentView = root

        containerView.wantsLayer = true
        containerView.layer?.backgroundColor = NSColor(white: 0.05, alpha: 0.80).cgColor
        containerView.layer?.cornerRadius = 12.0
        containerView.layer?.borderColor = NSColor(white: 1.0, alpha: 0.16).cgColor
        containerView.layer?.borderWidth = 1.0
        containerView.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(containerView)

        primaryLabel.font = NSFont.systemFont(ofSize: 26, weight: .bold)
        primaryLabel.textColor = .white
        primaryLabel.alignment = .center
        primaryLabel.lineBreakMode = .byWordWrapping
        primaryLabel.maximumNumberOfLines = 2
        primaryLabel.translatesAutoresizingMaskIntoConstraints = false

        secondaryLabel.font = NSFont.systemFont(ofSize: 15, weight: .medium)
        secondaryLabel.textColor = NSColor(white: 0.80, alpha: 0.90)
        secondaryLabel.alignment = .center
        secondaryLabel.lineBreakMode = .byTruncatingTail
        secondaryLabel.maximumNumberOfLines = 1
        secondaryLabel.translatesAutoresizingMaskIntoConstraints = false

        let stack = NSStackView(views: [primaryLabel, secondaryLabel])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 4
        stack.translatesAutoresizingMaskIntoConstraints = false
        containerView.addSubview(stack)

        NSLayoutConstraint.activate([
            containerView.centerXAnchor.constraint(equalTo: root.centerXAnchor),
            containerView.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -16),
            containerView.widthAnchor.constraint(lessThanOrEqualTo: root.widthAnchor, constant: -32),
            containerView.widthAnchor.constraint(greaterThanOrEqualToConstant: 360),

            stack.topAnchor.constraint(equalTo: containerView.topAnchor, constant: 12),
            stack.bottomAnchor.constraint(equalTo: containerView.bottomAnchor, constant: -12),
            stack.leadingAnchor.constraint(equalTo: containerView.leadingAnchor, constant: 20),
            stack.trailingAnchor.constraint(equalTo: containerView.trailingAnchor, constant: -20),
        ])

        updateCaption(translated: "Trans2VN macOS Overlay đang chạy...", source: "", isFinal: true)
    }

    public func updateCaption(translated: String, source: String = "", isFinal: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.primaryLabel.stringValue = translated
            self.primaryLabel.textColor = isFinal
                ? .white
                : NSColor(white: 0.85, alpha: 0.88)
            self.secondaryLabel.stringValue = source
            self.secondaryLabel.isHidden = source.isEmpty
            self.orderFrontRegardless()
        }
    }

    @objc private func handleScreenParametersChanged() {
        let targetFrame = Self.computeBottomBannerFrame(for: NSScreen.main)
        self.setFrame(targetFrame, display: true)
    }

    private static func computeBottomBannerFrame(for screen: NSScreen?) -> NSRect {
        let bounds = screen?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1280, height: 800)
        let bannerWidth = min(bounds.width * 0.78, 1080)
        let bannerHeight: CGFloat = 140
        let originX = bounds.origin.x + (bounds.width - bannerWidth) / 2.0
        let originY = bounds.origin.y + 28.0
        return NSRect(x: originX, y: originY, width: bannerWidth, height: bannerHeight)
    }
}

// MARK: - Lightweight Local Sidecar / Remote WebSocket Client

@available(macOS 13.0, *)
public final class DesktopSidecarClient {
    private static let heartbeatIntervalSec: TimeInterval = 25.0

    private let endpointURL: URL
    private let authToken: String
    private let isLocalLoopback: Bool
    private let langFlag: DesktopLangFlag

    private let queue = DispatchQueue(label: "com.trans2vn.macos.ws")
    private let urlSession: URLSession
    private var wsTask: URLSessionWebSocketTask?
    private var heartbeatTimer: DispatchSourceTimer?
    private var isAuthenticated = false
    private var seqID: UInt32 = 0

    // Energy VAD state (20ms frames @ 16kHz = 320 samples)
    private let vadEnergyThreshold: Float = 0.008
    private let vadHangoverFrames = 20
    private var speechActive = false
    private var silentFrameStreak = 0

    public var onCaption: ((_ translated: String, _ source: String, _ isFinal: Bool) -> Void)?
    public var onStatus: ((_ status: String) -> Void)?

    public init(endpointURL: URL, authToken: String, lang: DesktopLangFlag = .auto) {
        self.endpointURL = endpointURL
        self.authToken = authToken
        self.langFlag = lang

        let host = endpointURL.host?.lowercased() ?? ""
        self.isLocalLoopback = (endpointURL.scheme?.lowercased() == "ws")
            && (host == "127.0.0.1" || host == "localhost" || host == "::1")

        let cfg = URLSessionConfiguration.default
        cfg.timeoutIntervalForRequest = 3.0
        self.urlSession = URLSession(configuration: cfg)
    }

    public func connect() {
        queue.async { [weak self] in
            guard let self = self else { return }
            let scheme = self.endpointURL.scheme?.lowercased() ?? ""
            guard scheme == "wss" || self.isLocalLoopback else {
                self.onStatus?("Từ chối ws:// không bảo mật ngoài 127.0.0.1")
                return
            }

            var req = URLRequest(url: self.endpointURL)
            req.setValue("trans2vn-macos/1.0", forHTTPHeaderField: "User-Agent")
            let task = self.urlSession.webSocketTask(with: req)
            self.wsTask = task
            self.isAuthenticated = false
            task.resume()

            // First frame: Token Auth per contracts/protocol.schema.json
            self.sendJSON(["t": "auth", "k": self.authToken, "v": 1])
            self.receiveLoop()
        }
    }

    public func disconnect() {
        queue.async { [weak self] in
            self?.heartbeatTimer?.cancel()
            self?.heartbeatTimer = nil
            self?.wsTask?.cancel(with: .normalClosure, reason: nil)
            self?.wsTask = nil
            self?.isAuthenticated = false
        }
    }

    /// Feeds 16 kHz Mono Int16 LE samples into Client Energy VAD + 6-byte binary sender.
    public func pushPCM16Samples(_ samples: [Int16]) {
        queue.async { [weak self] in
            guard let self = self, self.isAuthenticated, let task = self.wsTask else { return }
            let frameSize = 320 // 20 ms @ 16 kHz
            var offset = 0

            while offset + frameSize <= samples.count {
                let slice = samples[offset..<(offset + frameSize)]
                var sumSq: Double = 0.0
                for s in slice {
                    let v = Double(s) / 32768.0
                    sumSq += v * v
                }
                let rms = Float(sqrt(sumSq / Double(frameSize)))

                if rms >= self.vadEnergyThreshold {
                    self.speechActive = true
                    self.silentFrameStreak = 0
                    self.sendFrame(slice: slice, via: task)
                } else if self.speechActive {
                    self.silentFrameStreak += 1
                    if self.silentFrameStreak <= self.vadHangoverFrames {
                        self.sendFrame(slice: slice, via: task)
                    } else {
                        self.speechActive = false
                        self.silentFrameStreak = 0
                        self.seqID &+= 1
                        let flush = ProtocolFrameEncoder.buildBinaryFrame(
                            type: .endOfUtteranceFlush,
                            lang: self.langFlag,
                            seqID: self.seqID,
                            payload: Data()
                        )
                        task.send(.data(flush)) { _ in }
                    }
                }
                offset += frameSize
            }
        }
    }

    private func sendFrame(slice: ArraySlice<Int16>, via task: URLSessionWebSocketTask) {
        seqID &+= 1
        // On local loopback (ws://127.0.0.1), send raw PCM16 LE (0x03) for zero encoding latency.
        if isLocalLoopback {
            var payload = Data(capacity: slice.count * 2)
            for s in slice {
                var le = s.littleEndian
                withUnsafeBytes(of: &le) { payload.append(contentsOf: $0) }
            }
            let frame = ProtocolFrameEncoder.buildBinaryFrame(
                type: .pcm16LocalOnly,
                lang: langFlag,
                seqID: seqID,
                payload: payload
            )
            task.send(.data(frame)) { _ in }
        } else {
            // Remote Internet endpoints MUST receive Opus (0x01) — never raw PCM16.
            // Integrate AudioConverter kAudioFormatOpus here (same as iOS SystemOpusEncoder).
            onStatus?("Chế độ remote wss:// yêu cầu bộ nén Opus (khuyên dùng Local Sidecar 127.0.0.1)")
        }
    }

    private func sendJSON(_ obj: [String: Any]) {
        guard let task = wsTask,
              let data = try? JSONSerialization.data(withJSONObject: obj),
              let text = String(data: data, encoding: .utf8) else { return }
        task.send(.string(text)) { _ in }
    }

    private func startHeartbeat() {
        heartbeatTimer?.cancel()
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(
            deadline: .now() + Self.heartbeatIntervalSec,
            repeating: Self.heartbeatIntervalSec
        )
        timer.setEventHandler { [weak self] in
            guard let self = self, self.isAuthenticated else { return }
            let ts = Int64(Date().timeIntervalSince1970 * 1000.0)
            self.sendJSON(["t": "p", "ts": ts])
        }
        heartbeatTimer = timer
        timer.resume()
    }

    private func receiveLoop() {
        wsTask?.receive { [weak self] result in
            guard let self = self else { return }
            self.queue.async {
                switch result {
                case .failure(let err):
                    self.isAuthenticated = false
                    self.onStatus?("Mất kết nối WS: \(err.localizedDescription)")
                case .success(let msg):
                    if case .string(let text) = msg {
                        self.handleJSON(text)
                    }
                    self.receiveLoop()
                }
            }
        }
    }

    private func handleJSON(_ text: String) {
        guard let data = text.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = json["t"] as? String else { return }

        switch type {
        case "ok":
            isAuthenticated = true
            sendJSON(["t": "ctx", "sid": "macos_desktop", "dom": "general", "reg": "auto"])
            startHeartbeat()
            onStatus?("Đã kết nối Local Sidecar (Sẵn sàng)")

        case "cap":
            let translated = json["o"] as? String ?? ""
            let source = json["s"] as? String ?? ""
            let isFinal = (json["f"] as? Int ?? 1) == 1
            onCaption?(translated, source, isFinal)

        case "err":
            let code = json["code"] as? String ?? "ERR"
            let msg = json["msg"] as? String ?? ""
            onStatus?("[\(code)] \(msg)")

        default:
            break
        }
    }
}

// MARK: - ScreenCaptureKit System Audio Capture (Excludes Own PID)

@available(macOS 13.0, *)
public final class SystemAudioCaptureController: NSObject, SCStreamOutput, SCStreamDelegate {
    private var stream: SCStream?
    private let audioQueue = DispatchQueue(label: "com.trans2vn.macos.sck.audio", qos: .userInteractive)
    public var onPCM16Audio: (([Int16]) -> Void)?
    public var onError: ((Error) -> Void)?

    /// Starts capturing system audio (or a single target bundle identifier if specified)
    /// while ALWAYS excluding this app's own PID via `excludingApplications`.
    public func startCapture(targetBundleID: String? = nil) async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(
            false,
            onScreenWindowsOnly: false
        )
        guard let primaryDisplay = content.displays.first else {
            throw NSError(
                domain: "com.trans2vn.macos",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Không tìm thấy màn hình để gắn ScreenCaptureKit."]
            )
        }

        // HARD INVARIANT: Always exclude our own PID to prevent feedback loops.
        let selfPID = ProcessInfo.processInfo.processIdentifier
        let excludedApps = content.applications.filter { app in
            if app.processID == selfPID { return true }
            if let target = targetBundleID {
                return app.bundleIdentifier != target
            }
            return false
        }

        let filter = SCContentFilter(
            display: primaryDisplay,
            excludingApplications: excludedApps,
            exceptingWindows: []
        )

        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = 16_000
        config.channelCount = 1
        // Minimize video overhead since ScreenCaptureKit requires stream dimensions.
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let captureStream = SCStream(filter: filter, configuration: config, delegate: self)
        try captureStream.addStreamOutput(self, type: .audio, sampleHandlerQueue: audioQueue)
        try await captureStream.startCapture()
        self.stream = captureStream
    }

    public func stopCapture() async {
        try? await stream?.stopCapture()
        stream = nil
    }

    // MARK: - SCStreamOutput

    public func stream(
        _ stream: SCStream,
        didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
        of outputType: SCStreamOutputType
    ) {
        // Drop any video frames immediately.
        guard outputType == .audio else { return }
        guard CMSampleBufferIsValid(sampleBuffer),
              CMSampleBufferDataIsReady(sampleBuffer) else { return }

        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return
        }
        let asbd = asbdPtr.pointee
        let numFrames = Int(CMSampleBufferGetNumSamples(sampleBuffer))
        guard numFrames > 0 else { return }

        var blockBuffer: CMBlockBuffer?
        var abl = AudioBufferList()
        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: &abl,
            bufferListSize: MemoryLayout<AudioBufferList>.size,
            blockBufferAllocator: kCFAllocatorDefault,
            blockBufferMemoryAllocator: kCFAllocatorDefault,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr, let mData = abl.mBuffers.mData else { return }

        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        var pcm16 = [Int16](repeating: 0, count: numFrames)

        if isFloat && asbd.mBitsPerChannel == 32 {
            let fPtr = mData.assumingMemoryBound(to: Float.self)
            for i in 0..<numFrames {
                let clamped = max(-1.0, min(1.0, fPtr[i]))
                pcm16[i] = Int16(clamping: Int32(clamped * 32767.0))
            }
        } else if !isFloat && asbd.mBitsPerChannel == 16 {
            let sPtr = mData.assumingMemoryBound(to: Int16.self)
            for i in 0..<numFrames {
                pcm16[i] = sPtr[i]
            }
        } else {
            return
        }

        onPCM16Audio?(pcm16)
    }

    public func stream(_ stream: SCStream, didStopWithError error: Error) {
        onError?(error)
    }
}

// MARK: - Accessory App Entry Point

@available(macOS 13.0, *)
public final class Trans2VNMacAppDelegate: NSObject, NSApplicationDelegate {
    private var overlayWindow: SubtitleOverlayWindow?
    private var captureController: SystemAudioCaptureController?
    private var wsClient: DesktopSidecarClient?

    public func applicationDidFinishLaunching(_ notification: Notification) {
        // HARD INVARIANT: Run as accessory agent so overlay never steals Dock/Fullscreen Space.
        NSApp.setActivationPolicy(.accessory)

        let env = ProcessInfo.processInfo.environment
        let wsURLString = env["TRANS2VN_WS_URL"] ?? "ws://127.0.0.1:8765"
        let token = env["TRANS2VN_TOKEN"] ?? Self.loadSidecarToken() ?? "dev-local-token"
        let useScreenSaverLevel = (env["TRANS2VN_OVERLAY_LEVEL"] == "screenSaver")

        let overlay = SubtitleOverlayWindow(useScreenSaverLevel: useScreenSaverLevel)
        overlay.orderFrontRegardless()
        self.overlayWindow = overlay

        guard let wsURL = URL(string: wsURLString) else {
            overlay.updateCaption(translated: "URL WebSocket không hợp lệ", isFinal: true)
            return
        }

        let client = DesktopSidecarClient(endpointURL: wsURL, authToken: token, lang: .auto)
        client.onCaption = { [weak overlay] translated, source, isFinal in
            overlay?.updateCaption(translated: translated, source: source, isFinal: isFinal)
        }
        client.onStatus = { [weak overlay] status in
            overlay?.updateCaption(translated: status, isFinal: true)
        }
        client.connect()
        self.wsClient = client

        let capture = SystemAudioCaptureController()
        capture.onPCM16Audio = { [weak client] samples in
            client?.pushPCM16Samples(samples)
        }
        capture.onError = { [weak overlay] error in
            overlay?.updateCaption(
                translated: "Lỗi ScreenCaptureKit: \(error.localizedDescription)",
                isFinal: true
            )
        }
        self.captureController = capture

        Task {
            do {
                try await capture.startCapture(targetBundleID: env["TRANS2VN_TARGET_BUNDLE_ID"])
            } catch {
                overlay.updateCaption(
                    translated: "Cần cấp quyền Screen & System Audio Recording trong System Settings",
                    isFinal: true
                )
            }
        }
    }

    public func applicationWillTerminate(_ notification: Notification) {
        wsClient?.disconnect()
    }

    private static func loadSidecarToken() -> String? {
        let sidecarPath = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".trans2vn/sidecar.json")
        guard let data = try? Data(contentsOf: sidecarPath),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let token = json["token"] as? String else {
            return nil
        }
        return token
    }
}

#if !TRANS2VN_LIBRARY_BUILD
if #available(macOS 13.0, *) {
    let app = NSApplication.shared
    let delegate = Trans2VNMacAppDelegate()
    app.delegate = delegate
    app.run()
}
#endif
#endif
