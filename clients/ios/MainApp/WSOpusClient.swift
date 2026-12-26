//
//  WSOpusClient.swift
//  Trans2VN MainApp (iOS)
//
//  WebSocket + Client Energy/ZCR VAD + Opus (16-24 kbps) streaming client compliant with:
//  - `contracts/protocol.schema.json` (Token auth, 25s heartbeat p/q, 6-byte binary header)
//  - `contracts/endpoints.schema.json` (Cloudflare Workers KV multi-endpoint failover < 3s)
//  - FairPlay DRM silence detection (> 3.0s continuous RMS == 0 while ReplayKit active)
//

import AudioToolbox
import Foundation

// MARK: - Protocol Models (`contracts/protocol.schema.json` & `contracts/endpoints.schema.json`)

public struct EndpointEntry: Codable, Equatable {
    public let id: String
    public let url: String
    public let priority: Int
    public let lanes: [String]
    public let audioCodec: String?
    public let healthy: Bool?

    public var isHealthy: Bool { healthy ?? true }
    public var prefersPCM16: Bool { (audioCodec ?? "opus") == "pcm16" }
}

public struct EndpointRegistry: Codable, Equatable {
    public let version: Int
    public let ttlSec: Int
    public let endpoints: [EndpointEntry]
}

public enum SourceLanguageFlag: UInt8 {
    case auto = 0
    case en   = 1
    case ja   = 2
    case zh   = 3
}

public enum BinaryAudioFrameType: UInt8 {
    case opusAudio            = 0x01
    case endOfUtteranceFlush  = 0x02
    case pcm16LocalOnly       = 0x03
}

public struct AudioCaptionEvent: Equatable {
    public let seqID: UInt32
    public let isFinal: Bool
    public let detectedLang: SourceLanguageFlag
    public let sourceText: String
    public let translatedText: String
    public let asrMs: Double
    public let nmtMs: Double
}

public protocol WSOpusClientDelegate: AnyObject {
    func wsClient(_ client: WSOpusClient, didReceiveCaption caption: AudioCaptionEvent)
    func wsClient(_ client: WSOpusClient, didChangeConnectionState state: WSOpusClient.ConnectionState)
    func wsClientDidDetectFairPlayDRMSilence(_ client: WSOpusClient, silentSeconds: TimeInterval)
    func wsClientDidClearFairPlayDRMSilence(_ client: WSOpusClient)
    func wsClient(_ client: WSOpusClient, didReceiveServerError code: String, message: String)
}

// MARK: - Opus Encoder (Apple AudioToolbox 16 kHz Mono -> 20 kbps Opus)

/// Encodes 20 ms 16 kHz Mono Int16 PCM frames (320 samples) into Opus packets (16-24 kbps)
/// using iOS built-in `AudioToolbox` (`kAudioFormatOpus`).
public final class SystemOpusEncoder {
    private var converter: AudioConverterRef?
    private let sampleRate: Double = 16_000.0
    private let frameSamples: Int = 320 // 20 ms @ 16 kHz
    private var outputBuffer: [UInt8] = Array(repeating: 0, count: 512)

    public init(bitrateBps: UInt32 = 20_000) {
        var inDesc = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
            mBytesPerPacket: 2,
            mFramesPerPacket: 1,
            mBytesPerFrame: 2,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 16,
            mReserved: 0
        )

        var outDesc = AudioStreamBasicDescription(
            mSampleRate: sampleRate,
            mFormatID: kAudioFormatOpus,
            mFormatFlags: 0,
            mBytesPerPacket: 0,
            mFramesPerPacket: UInt32(frameSamples),
            mBytesPerFrame: 0,
            mChannelsPerFrame: 1,
            mBitsPerChannel: 0,
            mReserved: 0
        )

        var conv: AudioConverterRef?
        let status = AudioConverterNew(&inDesc, &outDesc, &conv)
        if status == noErr, let created = conv {
            var bitrate = max(16_000, min(24_000, bitrateBps))
            AudioConverterSetProperty(
                created,
                kAudioConverterEncodeBitRate,
                UInt32(MemoryLayout<UInt32>.size),
                &bitrate
            )
            self.converter = created
        }
    }

    deinit {
        if let conv = converter {
            AudioConverterDispose(conv)
        }
    }

    /// Encodes exactly 320 Int16 LE samples (20 ms) into an Opus packet.
    /// Returns nil if converter is unavailable or output is empty.
    public func encode(pcm20ms: UnsafePointer<Int16>, sampleCount: Int) -> Data? {
        guard let converter = converter, sampleCount == frameSamples else { return nil }

        struct InputContext {
            var ptr: UnsafePointer<Int16>
            var byteCount: UInt32
            var consumed: Bool
        }

        var ctx = InputContext(
            ptr: pcm20ms,
            byteCount: UInt32(sampleCount * MemoryLayout<Int16>.stride),
            consumed: false
        )

        var packetCount: UInt32 = 1
        var packetDesc = AudioStreamPacketDescription()

        let status: OSStatus = outputBuffer.withUnsafeMutableBytes { outRaw in
            var outList = AudioBufferList(
                mNumberBuffers: 1,
                mBuffers: AudioBuffer(
                    mNumberChannels: 1,
                    mDataByteSize: UInt32(outRaw.count),
                    mData: outRaw.baseAddress
                )
            )

            return withUnsafeMutablePointer(to: &ctx) { ctxPtr in
                AudioConverterFillComplexBuffer(
                    converter,
                    { _, ioNumberDataPackets, ioData, _, inUserData in
                        guard let userData = inUserData else { return -1 }
                        let input = userData.assumingMemoryBound(to: InputContext.self)
                        if input.pointee.consumed {
                            ioNumberDataPackets.pointee = 0
                            return noErr
                        }
                        input.pointee.consumed = true
                        ioNumberDataPackets.pointee = input.pointee.byteCount / 2
                        ioData.pointee.mNumberBuffers = 1
                        ioData.pointee.mBuffers.mNumberChannels = 1
                        ioData.pointee.mBuffers.mDataByteSize = input.pointee.byteCount
                        ioData.pointee.mBuffers.mData = UnsafeMutableRawPointer(mutating: input.pointee.ptr)
                        return noErr
                    },
                    ctxPtr,
                    &packetCount,
                    &outList,
                    &packetDesc
                )
            }
        }

        guard status == noErr, packetCount > 0, packetDesc.mDataByteSize > 0 else {
            return nil
        }

        return Data(outputBuffer[0..<Int(packetDesc.mDataByteSize)])
    }
}

// MARK: - Main WebSocket + Audio Streaming Client

public final class WSOpusClient {

    public enum ConnectionState: Equatable {
        case disconnected
        case connecting(endpointID: String)
        case authenticated(endpointID: String)
        case failingOver(reason: String)
    }

    public struct SessionContext {
        public var sessionID: String
        public var domain: String
        public var register: String
        public var glossary: [[String]]

        public init(
            sessionID: String = "ios_\(UUID().uuidString.prefix(8))",
            domain: String = "general",
            register: String = "auto",
            glossary: [[String]] = []
        ) {
            self.sessionID = sessionID
            self.domain = domain
            self.register = register
            self.glossary = glossary
        }
    }

    // MARK: - Configuration Constants

    /// Heartbeat interval strictly 25s (Cloudflare 100s timeout & mobile NAT keep-alive).
    public static let heartbeatIntervalSec: TimeInterval = 25.0
    /// Per-endpoint handshake timeout (< 1.2s so multi-endpoint failover completes in < 3s).
    public static let connectTimeoutSec: TimeInterval = 1.2
    /// Continuous digital zero threshold for FairPlay DRM warning.
    public static let drmSilenceThresholdSec: TimeInterval = 3.0

    private static let frameSamples20ms = 320 // 20 ms @ 16 kHz

    // MARK: - Dependencies & State

    public weak var delegate: WSOpusClientDelegate?
    public var sourceLanguage: SourceLanguageFlag = .auto
    public var sessionContext = SessionContext()

    private let authToken: String
    private let registryURL: URL?
    private let fallbackEndpoints: [EndpointEntry]

    private let queue = DispatchQueue(label: "com.trans2vn.wsclient", qos: .userInteractive)
    private let urlSession: URLSession
    private var wsTask: URLSessionWebSocketTask?

    private var cachedRegistry: EndpointRegistry?
    private var registryFetchedAt: Date = .distantPast
    private var activeEndpoints: [EndpointEntry] = []
    private var currentEndpointIndex: Int = 0
    private var currentEndpoint: EndpointEntry?

    private var isAuthenticated = false
    private var isRunning = false
    private var seqID: UInt32 = 0

    // Heartbeat state
    private var heartbeatTimer: DispatchSourceTimer?
    private var awaitingPongSince: Date?

    // Audio IPC & VAD state
    private var ringBuffer: MmapRingBuffer?
    private var audioPollTimer: DispatchSourceTimer?
    private let opusEncoder = SystemOpusEncoder(bitrateBps: 20_000)
    private let pcmFrameScratch: UnsafeMutablePointer<Int16>

    // Client Energy + ZCR VAD parameters
    private let vadEnergyThreshold: Float = 0.008
    private let vadHangoverFrames: Int = 20 // 20 * 20ms = 400ms
    private var speechActive = false
    private var trailingSilentFrames = 0

    // FairPlay DRM Silence Detection (> 3.0s continuous digital silence)
    private var continuousZeroSeconds: TimeInterval = 0.0
    private var drmWarningRaised = false

    // MARK: - Init / Deinit

    public init(
        authToken: String,
        registryURL: URL?,
        fallbackEndpoints: [EndpointEntry] = []
    ) {
        self.authToken = authToken
        self.registryURL = registryURL
        self.fallbackEndpoints = fallbackEndpoints

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = Self.connectTimeoutSec
        config.waitsForConnectivity = false
        self.urlSession = URLSession(configuration: config)

        self.pcmFrameScratch = UnsafeMutablePointer<Int16>.allocate(capacity: Self.frameSamples20ms)
    }

    deinit {
        stop()
        pcmFrameScratch.deallocate()
    }

    // MARK: - Public Control

    public func start() {
        queue.async { [weak self] in
            guard let self = self, !self.isRunning else { return }
            self.isRunning = true
            self.continuousZeroSeconds = 0.0
            self.drmWarningRaised = false
            self.openRingBufferAndStartPolling()
            self.refreshRegistryAndConnect()
        }
    }

    public func stop() {
        queue.async { [weak self] in
            guard let self = self else { return }
            self.isRunning = false
            self.stopAudioPolling()
            self.stopHeartbeat()
            self.disconnectCurrentSocket(code: .normalClosure)
            self.notifyState(.disconnected)
        }
    }

    // MARK: - 6-Byte Binary Frame Builder (`contracts/protocol.schema.json`)

    /// Builds binary audio frame with exact 6-byte header:
    ///   Byte 0: msg_type (`0x01`=Opus, `0x02`=Flush, `0x03`=PCM16_Local)
    ///   Byte 1: lang_flags (`0`=auto, `1`=en, `2`=ja, `3`=zh)
    ///   Bytes 2..5: uint32_le seq_id
    ///   Bytes 6..N: payload
    public static func buildBinaryFrame(
        type: BinaryAudioFrameType,
        lang: SourceLanguageFlag,
        seqID: UInt32,
        payload: Data
    ) -> Data {
        var frame = Data(capacity: 6 + payload.count)
        frame.append(type.rawValue)
        frame.append(lang.rawValue)
        var leSeq = seqID.littleEndian
        withUnsafeBytes(of: &leSeq) { frame.append(contentsOf: $0) }
        frame.append(payload)
        return frame
    }

    // MARK: - Multi-Endpoint Discovery & Failover (< 3s)

    private func refreshRegistryAndConnect() {
        let now = Date()
        if let cached = cachedRegistry,
           now.timeIntervalSince(registryFetchedAt) < TimeInterval(cached.ttlSec) {
            prepareEndpointsAndConnect(cached.endpoints)
            return
        }

        guard let registryURL = registryURL else {
            prepareEndpointsAndConnect(fallbackEndpoints)
            return
        }

        var req = URLRequest(url: registryURL, timeoutInterval: Self.connectTimeoutSec)
        req.cachePolicy = .reloadIgnoringLocalCacheData

        urlSession.dataTask(with: req) { [weak self] data, _, _ in
            guard let self = self else { return }
            self.queue.async {
                guard self.isRunning else { return }
                if let data = data,
                   let decoded = try? JSONDecoder().decode(EndpointRegistry.self, from: data),
                   !decoded.endpoints.isEmpty {
                    self.cachedRegistry = decoded
                    self.registryFetchedAt = Date()
                    self.prepareEndpointsAndConnect(decoded.endpoints)
                } else {
                    self.prepareEndpointsAndConnect(self.fallbackEndpoints)
                }
            }
        }.resume()
    }

    private func prepareEndpointsAndConnect(_ candidates: [EndpointEntry]) {
        // Filter for healthy endpoints supporting the Heavy Lane ("asr") and secure wss://
        // (allow ws:// strictly for loopback 127.0.0.1 / localhost).
        let eligible = candidates
            .filter { entry in
                guard entry.isHealthy, entry.lanes.contains("asr") else { return false }
                return Self.isAllowedEndpointURL(entry.url)
            }
            .sorted { $0.priority < $1.priority }

        self.activeEndpoints = eligible
        self.currentEndpointIndex = 0
        connectToCurrentEndpoint()
    }

    public static func isAllowedEndpointURL(_ urlString: String) -> Bool {
        guard let url = URL(string: urlString), let scheme = url.scheme?.lowercased() else {
            return false
        }
        if scheme == "wss" { return true }
        if scheme == "ws" {
            let host = url.host?.lowercased() ?? ""
            return host == "127.0.0.1" || host == "localhost" || host == "::1"
        }
        return false
    }

    private func connectToCurrentEndpoint() {
        guard isRunning else { return }
        guard currentEndpointIndex < activeEndpoints.count else {
            // Exhausted all endpoints; retry discovery after short backoff.
            notifyState(.failingOver(reason: "All fallback endpoints exhausted, retrying..."))
            queue.asyncAfter(deadline: .now() + 2.0) { [weak self] in
                guard let self = self, self.isRunning else { return }
                self.cachedRegistry = nil
                self.refreshRegistryAndConnect()
            }
            return
        }

        disconnectCurrentSocket(code: .goingAway)

        let endpoint = activeEndpoints[currentEndpointIndex]
        guard let url = URL(string: endpoint.url) else {
            failoverToNextEndpoint(reason: "Invalid URL: \(endpoint.id)")
            return
        }

        currentEndpoint = endpoint
        isAuthenticated = false
        notifyState(.connecting(endpointID: endpoint.id))

        // Note: Do NOT add Sec-WebSocket-Extensions: permessage-deflate (disabled per protocol spec).
        var request = URLRequest(url: url, timeoutInterval: Self.connectTimeoutSec)
        request.setValue("trans2vn-ios/1.0", forHTTPHeaderField: "User-Agent")

        let task = urlSession.webSocketTask(with: request)
        self.wsTask = task
        task.resume()

        // Enforce strict handshake + auth timeout so failover completes < 3s.
        let attemptIndex = currentEndpointIndex
        queue.asyncAfter(deadline: .now() + Self.connectTimeoutSec) { [weak self] in
            guard let self = self, self.isRunning else { return }
            if self.currentEndpointIndex == attemptIndex && !self.isAuthenticated {
                self.failoverToNextEndpoint(reason: "Handshake timeout (\(endpoint.id))")
            }
        }

        sendAuthFrame()
        receiveNextMessage()
    }

    private func failoverToNextEndpoint(reason: String) {
        guard isRunning else { return }
        stopHeartbeat()
        disconnectCurrentSocket(code: .goingAway)
        notifyState(.failingOver(reason: reason))
        currentEndpointIndex += 1
        connectToCurrentEndpoint()
    }

    private func disconnectCurrentSocket(code: URLSessionWebSocketTask.CloseCode) {
        isAuthenticated = false
        wsTask?.cancel(with: code, reason: nil)
        wsTask = nil
    }

    // MARK: - Protocol Control Frames

    private func sendAuthFrame() {
        let payload: [String: Any] = [
            "t": "auth",
            "k": authToken,
            "v": 1,
        ]
        sendJSONObject(payload)
    }

    private func sendContextInitFrame() {
        var payload: [String: Any] = [
            "t": "ctx",
            "sid": sessionContext.sessionID,
            "dom": sessionContext.domain,
            "reg": sessionContext.register,
        ]
        if !sessionContext.glossary.isEmpty {
            payload["gl"] = sessionContext.glossary
        }
        sendJSONObject(payload)
    }

    private func sendJSONObject(_ obj: [String: Any]) {
        guard let wsTask = wsTask,
              let data = try? JSONSerialization.data(withJSONObject: obj),
              let text = String(data: data, encoding: .utf8) else {
            return
        }
        wsTask.send(.string(text)) { [weak self] error in
            if let error = error {
                self?.queue.async {
                    self?.failoverToNextEndpoint(reason: "Frame send error: \(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: - Heartbeat (Strictly 25 Seconds)

    private func startHeartbeat() {
        stopHeartbeat()
        awaitingPongSince = nil

        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(
            deadline: .now() + Self.heartbeatIntervalSec,
            repeating: Self.heartbeatIntervalSec,
            leeway: .milliseconds(250)
        )
        timer.setEventHandler { [weak self] in
            guard let self = self, self.isRunning, self.isAuthenticated else { return }
            if let pending = self.awaitingPongSince,
               Date().timeIntervalSince(pending) > 10.0 {
                self.failoverToNextEndpoint(reason: "Missed heartbeat pong response")
                return
            }
            let nowMs = Int64(Date().timeIntervalSince1970 * 1000.0)
            self.awaitingPongSince = Date()
            self.sendJSONObject(["t": "p", "ts": nowMs])
        }
        heartbeatTimer = timer
        timer.resume()
    }

    private func stopHeartbeat() {
        heartbeatTimer?.cancel()
        heartbeatTimer = nil
        awaitingPongSince = nil
    }

    // MARK: - Receive Loop

    private func receiveNextMessage() {
        guard let task = wsTask else { return }
        task.receive { [weak self] result in
            guard let self = self else { return }
            self.queue.async {
                guard self.isRunning, self.wsTask === task else { return }
                switch result {
                case .failure(let err):
                    self.failoverToNextEndpoint(reason: err.localizedDescription)
                case .success(let message):
                    if case .string(let text) = message {
                        self.handleIncomingJSON(text)
                    }
                    self.receiveNextMessage()
                }
            }
        }
    }

    private func handleIncomingJSON(_ text: String) {
        guard let data = text.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = json["t"] as? String else {
            return
        }

        switch type {
        case "ok":
            isAuthenticated = true
            let endpointID = currentEndpoint?.id ?? "unknown"
            notifyState(.authenticated(endpointID: endpointID))
            sendContextInitFrame()
            startHeartbeat()

        case "q":
            awaitingPongSince = nil

        case "cap":
            guard let q = json["q"] as? Int,
                  let f = json["f"] as? Int,
                  let l = json["l"] as? Int,
                  let src = json["s"] as? String,
                  let out = json["o"] as? String else {
                return
            }
            let ams = (json["ams"] as? NSNumber)?.doubleValue ?? 0.0
            let nmtMs = (json["nms"] as? NSNumber)?.doubleValue ?? 0.0
            let event = AudioCaptionEvent(
                seqID: UInt32(max(0, q)),
                isFinal: f == 1,
                detectedLang: SourceLanguageFlag(rawValue: UInt8(l)) ?? .auto,
                sourceText: src,
                translatedText: out,
                asrMs: ams,
                nmtMs: nmtMs
            )
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                self.delegate?.wsClient(self, didReceiveCaption: event)
            }

        case "err":
            let code = json["code"] as? String ?? "ERR_INTERNAL"
            let msg = json["msg"] as? String ?? "Unknown server error"
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                self.delegate?.wsClient(self, didReceiveServerError: code, message: msg)
            }
            if code == "ERR_ASR_CAPACITY" || code == "ERR_INTERNAL" {
                failoverToNextEndpoint(reason: "Server reported \(code)")
            }

        default:
            break
        }
    }

    // MARK: - Mmap Ring Buffer Polling, VAD & FairPlay DRM Silence Check

    private func openRingBufferAndStartPolling() {
        do {
            let buffer = try MmapRingBuffer(role: .consumer)
            buffer.flushUnread()
            self.ringBuffer = buffer
        } catch {
            return
        }

        DarwinNotificationBridge.observe(.audioAvailable) { [weak self] in
            self?.queue.async {
                self?.drainRingBuffer()
            }
        }

        // Backup 20 ms polling timer in case Darwin notifications coalesce.
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .milliseconds(20), repeating: .milliseconds(20))
        timer.setEventHandler { [weak self] in
            self?.drainRingBuffer()
        }
        audioPollTimer = timer
        timer.resume()
    }

    private func stopAudioPolling() {
        DarwinNotificationBridge.removeObserver(.audioAvailable)
        audioPollTimer?.cancel()
        audioPollTimer = nil
        ringBuffer = nil
    }

    private func drainRingBuffer() {
        guard isRunning, let ringBuffer = ringBuffer else { return }
        let frameSize = Self.frameSamples20ms

        while ringBuffer.availableBytesToRead >= frameSize * MemoryLayout<Int16>.stride {
            let readCount = ringBuffer.read(into: pcmFrameScratch, maxSamples: frameSize)
            guard readCount == frameSize else { break }
            processAudioFrame20ms(pcmFrameScratch, count: readCount, producerActive: ringBuffer.isProducerActive)
        }
    }

    private func processAudioFrame20ms(
        _ samples: UnsafePointer<Int16>,
        count: Int,
        producerActive: Bool
    ) {
        // Compute RMS energy and Zero-Crossing Rate (ZCR).
        var sumSquares: Double = 0.0
        var zeroCrossings = 0
        var prevSample: Int16 = 0
        var exactZeroCount = 0

        for i in 0..<count {
            let s = Int16(littleEndian: samples[i])
            if s == 0 { exactZeroCount += 1 }
            let norm = Double(s) / 32768.0
            sumSquares += norm * norm
            if i > 0 && ((s >= 0 && prevSample < 0) || (s < 0 && prevSample >= 0)) {
                zeroCrossings += 1
            }
            prevSample = s
        }

        let rms = Float(sqrt(sumSquares / Double(count)))
        let zcr = Float(zeroCrossings) / Float(count)

        // 1. FairPlay DRM Silence Detection (> 3.0s continuous digital silence while ReplayKit is live).
        if producerActive && (exactZeroCount == count || rms < 1e-6) {
            continuousZeroSeconds += 0.020
            if continuousZeroSeconds >= Self.drmSilenceThresholdSec && !drmWarningRaised {
                drmWarningRaised = true
                let elapsed = continuousZeroSeconds
                DispatchQueue.main.async { [weak self] in
                    guard let self = self else { return }
                    self.delegate?.wsClientDidDetectFairPlayDRMSilence(self, silentSeconds: elapsed)
                }
            }
        } else {
            continuousZeroSeconds = 0.0
            if drmWarningRaised {
                drmWarningRaised = false
                DispatchQueue.main.async { [weak self] in
                    guard let self = self else { return }
                    self.delegate?.wsClientDidClearFairPlayDRMSilence(self)
                }
            }
        }

        guard isAuthenticated, let wsTask = wsTask else { return }

        // 2. Client Energy + ZCR VAD Gate (prevents sending silence to VPS).
        let isSpeechFrame = (rms >= vadEnergyThreshold) && (zcr < 0.45)

        if isSpeechFrame {
            speechActive = true
            trailingSilentFrames = 0
            sendAudioPayload(samples: samples, count: count, via: wsTask)
        } else if speechActive {
            trailingSilentFrames += 1
            if trailingSilentFrames <= vadHangoverFrames {
                sendAudioPayload(samples: samples, count: count, via: wsTask)
            } else {
                // End of utterance -> send 0x02 flush packet with 6-byte header.
                speechActive = false
                trailingSilentFrames = 0
                seqID &+= 1
                let flushFrame = Self.buildBinaryFrame(
                    type: .endOfUtteranceFlush,
                    lang: sourceLanguage,
                    seqID: seqID,
                    payload: Data()
                )
                wsTask.send(.data(flushFrame)) { _ in }
            }
        }
    }

    private func sendAudioPayload(
        samples: UnsafePointer<Int16>,
        count: Int,
        via wsTask: URLSessionWebSocketTask
    ) {
        seqID &+= 1
        let isLocalLoopback = (currentEndpoint?.url.hasPrefix("ws://127.0.0.1") == true)
            || (currentEndpoint?.url.hasPrefix("ws://localhost") == true)

        if isLocalLoopback && (currentEndpoint?.prefersPCM16 == true) {
            let pcmData = Data(bytes: samples, count: count * MemoryLayout<Int16>.stride)
            let frame = Self.buildBinaryFrame(
                type: .pcm16LocalOnly,
                lang: sourceLanguage,
                seqID: seqID,
                payload: pcmData
            )
            wsTask.send(.data(frame)) { _ in }
        } else if let opusPacket = opusEncoder.encode(pcm20ms: samples, sampleCount: count) {
            let frame = Self.buildBinaryFrame(
                type: .opusAudio,
                lang: sourceLanguage,
                seqID: seqID,
                payload: opusPacket
            )
            wsTask.send(.data(frame)) { _ in }
        }
    }

    private func notifyState(_ state: ConnectionState) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.delegate?.wsClient(self, didChangeConnectionState: state)
        }
    }
}
