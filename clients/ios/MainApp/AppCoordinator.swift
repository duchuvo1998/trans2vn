//
//  AppCoordinator.swift
//  Trans2VN MainApp (iOS 15+)
//
//  Coordinates ReplayKit broadcast lifecycle (via Darwin notifications + App Group mmap),
//  WSOpusClient streaming, and LiveCaptionPiPManager floating subtitles.
//

import Combine
import Foundation
import UIKit

public enum SourceLanguageOption: Int, CaseIterable, Identifiable {
    case auto = 0
    case en   = 1
    case ja   = 2
    case zh   = 3

    public var id: Int { rawValue }

    public var displayName: String {
        switch self {
        case .auto: return "Auto Detect"
        case .en:   return "English (EN)"
        case .ja:   return "Japanese (JA)"
        case .zh:   return "Chinese (ZH)"
        }
    }

    public var protocolFlag: SourceLanguageFlag {
        SourceLanguageFlag(rawValue: UInt8(rawValue)) ?? .auto
    }
}

@available(iOS 15.0, *)
@MainActor
public final class AppCoordinator: ObservableObject {

    // MARK: - User Settings (Persisted in App Group UserDefaults)

    @Published public var serverURL: String {
        didSet { saveString(serverURL, forKey: Keys.serverURL) }
    }
    @Published public var registryURL: String {
        didSet { saveString(registryURL, forKey: Keys.registryURL) }
    }
    @Published public var authToken: String {
        didSet { saveString(authToken, forKey: Keys.authToken) }
    }
    @Published public var sourceLanguage: SourceLanguageOption {
        didSet {
            defaults.set(sourceLanguage.rawValue, forKey: Keys.sourceLanguage)
            wsClient?.sourceLanguage = sourceLanguage.protocolFlag
        }
    }
    @Published public var domain: String {
        didSet { saveString(domain, forKey: Keys.domain) }
    }
    @Published public var register: String {
        didSet { saveString(register, forKey: Keys.register) }
    }

    // MARK: - Live Session State

    @Published public private(set) var isSessionActive: Bool = false
    @Published public private(set) var isBroadcastActive: Bool = false
    @Published public private(set) var connectionLabel: String = "Disconnected"
    @Published public private(set) var isConnected: Bool = false
    @Published public private(set) var latestTranslatedText: String = "Start Live Captions to see Vietnamese subtitles here."
    @Published public private(set) var latestSourceText: String = ""
    @Published public private(set) var isPartialCaption: Bool = false
    @Published public private(set) var drmSilenceDetected: Bool = false
    @Published public private(set) var lastErrorMessage: String?
    @Published public private(set) var latencySummary: String = ""

    // MARK: - Subsystems

    public let pipManager = LiveCaptionPiPManager()
    private var wsClient: WSOpusClient?
    private let defaults: UserDefaults

    private enum Keys {
        static let serverURL = "trans2vn.serverURL"
        static let registryURL = "trans2vn.registryURL"
        static let authToken = "trans2vn.authToken"
        static let sourceLanguage = "trans2vn.sourceLanguage"
        static let domain = "trans2vn.domain"
        static let register = "trans2vn.register"
    }

    public static let availableDomains = ["general", "vlog", "anime", "tech", "movie"]
    public static let availableRegisters = [
        "auto",
        "minh-ban",
        "toi-ban",
        "anh-em",
        "em-anh",
        "tao-may",
        "to-cau",
        "ta-nguoi",
    ]

    public init() {
        let suite = UserDefaults(suiteName: Trans2VNIPCConstants.resolvedAppGroupIdentifier) ?? .standard
        self.defaults = suite

        self.serverURL = suite.string(forKey: Keys.serverURL) ?? "ws://127.0.0.1:8765"
        self.registryURL = suite.string(forKey: Keys.registryURL) ?? ""
        self.authToken = suite.string(forKey: Keys.authToken) ?? ""
        let rawLang = suite.integer(forKey: Keys.sourceLanguage)
        self.sourceLanguage = SourceLanguageOption(rawValue: rawLang) ?? .auto
        self.domain = suite.string(forKey: Keys.domain) ?? "general"
        self.register = suite.string(forKey: Keys.register) ?? "auto"

        registerDarwinObservers()
    }

    deinit {
        DarwinNotificationBridge.removeObserver(.broadcastStarted)
        DarwinNotificationBridge.removeObserver(.broadcastStopped)
        DarwinNotificationBridge.removeObserver(.broadcastError)
    }

    // MARK: - Controls

    public func toggleSession() {
        if isSessionActive {
            stopSession()
        } else {
            startSession()
        }
    }

    public func startSession() {
        lastErrorMessage = nil
        drmSilenceDetected = false

        let trimmedServer = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedRegistry = registryURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedToken = authToken.trimmingCharacters(in: .whitespacesAndNewlines)

        var fallbacks: [EndpointEntry] = []
        if !trimmedServer.isEmpty {
            guard WSOpusClient.isAllowedEndpointURL(trimmedServer) else {
                lastErrorMessage = "Server URL must use wss:// (or ws://127.0.0.1 for local sidecar)."
                return
            }
            let isLocal = trimmedServer.hasPrefix("ws://127.0.0.1") || trimmedServer.hasPrefix("ws://localhost")
            fallbacks.append(
                EndpointEntry(
                    id: isLocal ? "local-sidecar" : "primary-vps",
                    url: trimmedServer,
                    priority: 1,
                    lanes: ["nmt", "asr"],
                    audioCodec: isLocal ? "pcm16" : "opus",
                    healthy: true
                )
            )
        }

        let regURL: URL? = trimmedRegistry.isEmpty ? nil : URL(string: trimmedRegistry)
        if fallbacks.isEmpty && regURL == nil {
            lastErrorMessage = "Enter a valid Server URL (wss://...) or Registry URL first."
            return
        }

        wsClient?.stop()

        let client = WSOpusClient(
            authToken: trimmedToken,
            registryURL: regURL,
            fallbackEndpoints: fallbacks
        )
        client.delegate = self
        client.sourceLanguage = sourceLanguage.protocolFlag
        client.sessionContext = WSOpusClient.SessionContext(
            domain: domain,
            register: register
        )
        self.wsClient = client

        isSessionActive = true
        connectionLabel = "Connecting..."
        isConnected = false
        pipManager.updateStatus("Trans2VN connecting...")
        pipManager.start()
        client.start()
    }

    public func stopSession() {
        isSessionActive = false
        isConnected = false
        drmSilenceDetected = false
        connectionLabel = "Disconnected"
        latencySummary = ""

        wsClient?.stop()
        wsClient = nil
        pipManager.stop()
    }

    public func attachPiPHost(_ view: UIView) {
        pipManager.attach(to: view)
    }

    // MARK: - ReplayKit Darwin IPC

    private func registerDarwinObservers() {
        DarwinNotificationBridge.observe(.broadcastStarted) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                self.isBroadcastActive = true
                if !self.isSessionActive {
                    self.startSession()
                }
            }
        }

        DarwinNotificationBridge.observe(.broadcastStopped) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                self.isBroadcastActive = false
                if self.isSessionActive {
                    self.stopSession()
                }
            }
        }

        DarwinNotificationBridge.observe(.broadcastError) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                self.isBroadcastActive = false
                self.lastErrorMessage = "Broadcast Extension failed to access shared App Group (\(Trans2VNIPCConstants.resolvedAppGroupIdentifier))."
            }
        }
    }

    private func saveString(_ value: String, forKey key: String) {
        defaults.set(value, forKey: key)
    }
}

// MARK: - WSOpusClientDelegate

@available(iOS 15.0, *)
extension AppCoordinator: WSOpusClientDelegate {
    public nonisolated func wsClient(_ client: WSOpusClient, didReceiveCaption caption: AudioCaptionEvent) {
        Task { @MainActor [weak self] in
            guard let self = self else { return }
            self.drmSilenceDetected = false
            self.latestTranslatedText = caption.translatedText
            self.latestSourceText = caption.sourceText
            self.isPartialCaption = !caption.isFinal
            self.latencySummary = String(
                format: "ASR %.0f ms | NMT %.0f ms",
                caption.asrMs,
                caption.nmtMs
            )
            self.pipManager.updateCaption(
                translated: caption.translatedText,
                source: caption.sourceText,
                isFinal: caption.isFinal
            )
        }
    }

    public nonisolated func wsClient(_ client: WSOpusClient, didChangeConnectionState state: WSOpusClient.ConnectionState) {
        Task { @MainActor [weak self] in
            guard let self = self else { return }
            switch state {
            case .disconnected:
                self.isConnected = false
                self.connectionLabel = "Disconnected"
            case .connecting(let endpointID):
                self.isConnected = false
                self.connectionLabel = "Connecting (\(endpointID))..."
                self.pipManager.updateStatus("Connecting to \(endpointID)...")
            case .authenticated(let endpointID):
                self.isConnected = true
                self.lastErrorMessage = nil
                self.connectionLabel = "Connected (\(endpointID))"
                self.pipManager.updateStatus("Trans2VN live captions active")
            case .failingOver(let reason):
                self.isConnected = false
                self.connectionLabel = "Reconnecting..."
                self.lastErrorMessage = reason
                self.pipManager.updateStatus("Reconnecting...")
            }
        }
    }

    public nonisolated func wsClientDidDetectFairPlayDRMSilence(_ client: WSOpusClient, silentSeconds: TimeInterval) {
        Task { @MainActor [weak self] in
            guard let self = self else { return }
            self.drmSilenceDetected = true
            self.pipManager.showFairPlayDRMWarning()
        }
    }

    public nonisolated func wsClientDidClearFairPlayDRMSilence(_ client: WSOpusClient) {
        Task { @MainActor [weak self] in
            guard let self = self else { return }
            self.drmSilenceDetected = false
            self.pipManager.updateStatus("Trans2VN live captions active")
        }
    }

    public nonisolated func wsClient(_ client: WSOpusClient, didReceiveServerError code: String, message: String) {
        Task { @MainActor [weak self] in
            guard let self = self else { return }
            self.lastErrorMessage = "[\(code)] \(message)"
            self.pipManager.updateStatus("Server: \(code)")
        }
    }
}
