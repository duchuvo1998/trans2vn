//
//  LiveCaptionPiPManager.swift
//  Trans2VN MainApp (iOS 15+)
//
//  Renders a 16:4 floating subtitle banner over ANY iOS app via
//  `AVPictureInPictureController` + `AVSampleBufferDisplayLayer` (1-2 fps CVPixelBuffer).
//
//  Reliability & Recovery:
//  - Handles `AVAudioSession.interruptionNotification` (phone call / Siri / alarm)
//    and automatically restores audio session + PiP rendering.
//  - Detects `sampleBufferDisplayLayer.status == .failed` and recovers via `flush()`
//    (plus full layer + PiP controller rebuild if needed).
//  - Displays clear FairPlay DRM silence warning banner when ReplayKit receives
//    muted DRM audio (Netflix, Apple TV+, Disney+).
//

import AVFoundation
import AVKit
import CoreMedia
import CoreVideo
import Foundation
import UIKit

@available(iOS 15.0, *)
public final class LiveCaptionPiPManager: NSObject {

    public enum BannerStyle {
        case normal
        case partial
        case status
        case drmWarning
    }

    // MARK: - Banner Geometry (16:4 Aspect Ratio)

    public static let renderWidth: Int = 800
    public static let renderHeight: Int = 200
    /// Target keep-alive cadence (1-2 fps saves CPU/GPU while keeping PiP responsive).
    private static let keepAliveIntervalSec: TimeInterval = 0.5 // 2 fps max

    // MARK: - AVKit / Display Layer Components

    private weak var hostContainerView: UIView?
    private var displayLayer: AVSampleBufferDisplayLayer?
    private var pipController: AVPictureInPictureController?
    private var pixelBufferPool: CVPixelBufferPool?

    // MARK: - State

    private var primaryText: String = "Trans2VN sẵn sàng phụ đề trực tiếp..."
    private var secondaryText: String = ""
    private var currentStyle: BannerStyle = .status
    private var isActiveSession = false
    private var isPausedByInterruption = false
    private var renderTimer: Timer?
    private var frameCounter: Int64 = 0

    // MARK: - Lifecycle

    public override init() {
        super.init()
        setupPixelBufferPool()
        registerNotifications()
    }

    deinit {
        stop()
        NotificationCenter.default.removeObserver(self)
    }

    // MARK: - Public API

    /// Attaches the `AVSampleBufferDisplayLayer` to a host view in MainApp and initializes PiP.
    public func attach(to containerView: UIView) {
        self.hostContainerView = containerView
        rebuildDisplayLayerAndPiP()
    }

    /// Activates audio session (`.mixWithOthers`) and starts the floating PiP caption banner.
    /// Call ONLY when the user explicitly starts a live captioning session (App Store 2.5.4).
    public func start() {
        guard AVPictureInPictureController.isPictureInPictureSupported() else { return }

        isActiveSession = true
        isPausedByInterruption = false
        configureAudioSession(active: true)

        if displayLayer == nil || pipController == nil {
            rebuildDisplayLayerAndPiP()
        }

        enqueueCurrentBannerFrame()
        startKeepAliveTimer()

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
            guard let self = self, self.isActiveSession else { return }
            if let pip = self.pipController, !pip.isPictureInPictureActive {
                pip.startPictureInPicture()
            }
        }
    }

    /// Stops PiP cleanly and deactivates background audio session.
    public func stop() {
        isActiveSession = false
        stopKeepAliveTimer()

        if let pip = pipController, pip.isPictureInPictureActive {
            pip.stopPictureInPicture()
        }
        displayLayer?.flushAndRemoveImage()
        configureAudioSession(active: false)
    }

    /// Updates subtitle banner with translated caption text.
    public func updateCaption(translated: String, source: String = "", isFinal: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.primaryText = translated.isEmpty ? "..." : translated
            self.secondaryText = source
            self.currentStyle = isFinal ? .normal : .partial
            if self.isActiveSession && !self.isPausedByInterruption {
                self.enqueueCurrentBannerFrame()
            }
        }
    }

    /// Displays an explicit FairPlay DRM silence warning on the floating banner.
    public func showFairPlayDRMWarning() {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.primaryText = "Nội dung bảo vệ bản quyền (FairPlay DRM)"
            self.secondaryText = "iOS chặn thu âm thanh từ Netflix / Apple TV+ / Disney+"
            self.currentStyle = .drmWarning
            if self.isActiveSession && !self.isPausedByInterruption {
                self.enqueueCurrentBannerFrame()
            }
        }
    }

    /// Updates connection/failover status message on the floating banner.
    public func updateStatus(_ message: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.primaryText = message
            self.secondaryText = ""
            self.currentStyle = .status
            if self.isActiveSession && !self.isPausedByInterruption {
                self.enqueueCurrentBannerFrame()
            }
        }
    }

    // MARK: - Display Layer & PiP Setup / Rebuild

    private func rebuildDisplayLayerAndPiP() {
        pipController?.stopPictureInPicture()
        pipController = nil
        displayLayer?.flushAndRemoveImage()
        displayLayer?.removeFromSuperlayer()

        let layer = AVSampleBufferDisplayLayer()
        layer.videoGravity = .resizeAspect
        layer.backgroundColor = UIColor.black.cgColor
        if let container = hostContainerView {
            layer.frame = container.bounds
            container.layer.addSublayer(layer)
        } else {
            layer.frame = CGRect(x: 0, y: 0, width: Self.renderWidth, height: Self.renderHeight)
        }

        // Control timebase so AVSampleBufferDisplayLayer accepts live presentation timestamps.
        var timebase: CMTimebase?
        if CMTimebaseCreateWithSourceClock(
            allocator: kCFAllocatorDefault,
            sourceClock: CMClockGetHostTimeClock(),
            timebaseOut: &timebase
        ) == noErr, let tb = timebase {
            CMTimebaseSetTime(tb, time: CMClockGetTime(CMClockGetHostTimeClock()))
            CMTimebaseSetRate(tb, rate: 1.0)
            layer.controlTimebase = tb
        }

        let contentSource = AVPictureInPictureController.ContentSource(
            sampleBufferDisplayLayer: layer,
            playbackDelegate: self
        )
        let controller = AVPictureInPictureController(contentSource: contentSource)
        controller.delegate = self
        controller.canStartPictureInPictureAutomaticallyFromInline = true
        // Hide playback skip/play controls on pure live caption banner where supported.
        controller.requiresLinearPlayback = true

        self.displayLayer = layer
        self.pipController = controller
    }

    // MARK: - Audio Session & Interruption Recovery

    private func configureAudioSession(active: Bool) {
        let session = AVAudioSession.sharedInstance()
        do {
            if active {
                try session.setCategory(
                    .playback,
                    mode: .spokenAudio,
                    options: [.mixWithOthers]
                )
                try session.setActive(true)
            } else {
                try session.setActive(false, options: .notifyOthersOnDeactivation)
            }
        } catch {
            // Non-fatal; interruption observer will retry when session becomes available.
        }
    }

    private func registerNotifications() {
        let nc = NotificationCenter.default
        nc.addObserver(
            self,
            selector: #selector(handleAudioInterruption(_:)),
            name: AVAudioSession.interruptionNotification,
            object: AVAudioSession.sharedInstance()
        )
        nc.addObserver(
            self,
            selector: #selector(handleRouteChange(_:)),
            name: AVAudioSession.routeChangeNotification,
            object: AVAudioSession.sharedInstance()
        )
        nc.addObserver(
            self,
            selector: #selector(handleDisplayLayerFailed(_:)),
            name: .AVSampleBufferDisplayLayerFailedToDecode,
            object: nil
        )
    }

    @objc private func handleAudioInterruption(_ notification: Notification) {
        guard let userInfo = notification.userInfo,
              let typeRaw = userInfo[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: typeRaw) else {
            return
        }

        switch type {
        case .began:
            isPausedByInterruption = true
            stopKeepAliveTimer()

        case .ended:
            isPausedByInterruption = false
            guard isActiveSession else { return }
            configureAudioSession(active: true)
            recoverDisplayLayerIfNeeded(forceFlush: true)
            startKeepAliveTimer()
            enqueueCurrentBannerFrame()
            pipController?.invalidatePlaybackState()

        @unknown default:
            break
        }
    }

    @objc private func handleRouteChange(_ notification: Notification) {
        guard isActiveSession, !isPausedByInterruption else { return }
        recoverDisplayLayerIfNeeded(forceFlush: false)
    }

    @objc private func handleDisplayLayerFailed(_ notification: Notification) {
        DispatchQueue.main.async { [weak self] in
            self?.recoverDisplayLayerIfNeeded(forceFlush: true)
        }
    }

    /// Checks `displayLayer.status == .failed` and recovers cleanly via `flush()` or full rebuild.
    private func recoverDisplayLayerIfNeeded(forceFlush: Bool) {
        guard let layer = displayLayer else {
            if isActiveSession { rebuildDisplayLayerAndPiP() }
            return
        }

        if layer.status == .failed || forceFlush {
            layer.flush()
            if layer.status == .failed {
                // Unrecoverable decode state -> rebuild displayLayer and PiP content source.
                rebuildDisplayLayerAndPiP()
                if isActiveSession {
                    pipController?.startPictureInPicture()
                }
            }
        }
    }

    // MARK: - 1-2 FPS Banner Rendering into CVPixelBuffer

    private func setupPixelBufferPool() {
        let poolAttrs: [String: Any] = [
            kCVPixelBufferPoolMinimumBufferCountKey as String: 3,
        ]
        let pixelBufferAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: Self.renderWidth,
            kCVPixelBufferHeightKey as String: Self.renderHeight,
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        CVPixelBufferPoolCreate(
            kCFAllocatorDefault,
            poolAttrs as CFDictionary,
            pixelBufferAttrs as CFDictionary,
            &pixelBufferPool
        )
    }

    private func startKeepAliveTimer() {
        stopKeepAliveTimer()
        renderTimer = Timer.scheduledTimer(
            withTimeInterval: Self.keepAliveIntervalSec,
            repeats: true
        ) { [weak self] _ in
            guard let self = self, self.isActiveSession, !self.isPausedByInterruption else { return }
            self.enqueueCurrentBannerFrame()
        }
    }

    private func stopKeepAliveTimer() {
        renderTimer?.invalidate()
        renderTimer = nil
    }

    private func enqueueCurrentBannerFrame() {
        recoverDisplayLayerIfNeeded(forceFlush: false)
        guard let layer = displayLayer, layer.status != .failed else { return }
        guard let pixelBuffer = renderBannerPixelBuffer() else { return }
        guard let sampleBuffer = makeSampleBuffer(from: pixelBuffer) else { return }

        if layer.isReadyForMoreMediaData {
            layer.enqueue(sampleBuffer)
        } else {
            layer.flush()
            layer.enqueue(sampleBuffer)
        }
        frameCounter += 1
    }

    private func renderBannerPixelBuffer() -> CVPixelBuffer? {
        guard let pool = pixelBufferPool else { return nil }
        var bufferOut: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &bufferOut)
        guard status == kCVReturnSuccess, let pixelBuffer = bufferOut else { return nil }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue
            | CGImageAlphaInfo.premultipliedFirst.rawValue

        guard let ctx = CGContext(
            data: baseAddress,
            width: Self.renderWidth,
            height: Self.renderHeight,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }

        let rect = CGRect(x: 0, y: 0, width: Self.renderWidth, height: Self.renderHeight)

        // Flip coordinate system for UIKit text drawing.
        UIGraphicsPushContext(ctx)
        defer { UIGraphicsPopContext() }
        ctx.translateBy(x: 0, y: rect.height)
        ctx.scaleBy(x: 1.0, y: -1.0)

        // Background fill depending on banner style.
        let bgColor: UIColor
        let borderColor: UIColor
        let primaryColor: UIColor
        switch currentStyle {
        case .normal:
            bgColor = UIColor(red: 0.06, green: 0.07, blue: 0.10, alpha: 0.94)
            borderColor = UIColor(white: 1.0, alpha: 0.18)
            primaryColor = .white
        case .partial:
            bgColor = UIColor(red: 0.06, green: 0.07, blue: 0.10, alpha: 0.92)
            borderColor = UIColor(red: 0.35, green: 0.65, blue: 1.0, alpha: 0.35)
            primaryColor = UIColor(white: 0.85, alpha: 0.92)
        case .status:
            bgColor = UIColor(red: 0.08, green: 0.10, blue: 0.14, alpha: 0.94)
            borderColor = UIColor(red: 0.40, green: 0.78, blue: 0.65, alpha: 0.45)
            primaryColor = UIColor(red: 0.82, green: 0.96, blue: 0.90, alpha: 1.0)
        case .drmWarning:
            bgColor = UIColor(red: 0.28, green: 0.08, blue: 0.06, alpha: 0.96)
            borderColor = UIColor(red: 1.0, green: 0.42, blue: 0.28, alpha: 0.85)
            primaryColor = UIColor(red: 1.0, green: 0.86, blue: 0.45, alpha: 1.0)
        }

        bgColor.setFill()
        UIRectFill(rect)

        let insetRect = rect.insetBy(dx: 4, dy: 4)
        let borderPath = UIBezierPath(roundedRect: insetRect, cornerRadius: 16)
        borderColor.setStroke()
        borderPath.lineWidth = 3.0
        borderPath.stroke()

        let paragraph = NSMutableParagraphStyle()
        paragraph.alignment = .center
        paragraph.lineBreakMode = .byWordWrapping

        let hasSecondary = !secondaryText.isEmpty
        let primaryFontSize: CGFloat = hasSecondary ? 34.0 : 40.0
        let primaryAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: primaryFontSize, weight: .bold),
            .foregroundColor: primaryColor,
            .paragraphStyle: paragraph,
        ]

        let primaryRect = CGRect(
            x: 24,
            y: hasSecondary ? 22 : 44,
            width: rect.width - 48,
            height: hasSecondary ? 104 : 116
        )
        (primaryText as NSString).draw(
            with: primaryRect,
            options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine],
            attributes: primaryAttrs,
            context: nil
        )

        if hasSecondary {
            let secondaryAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 22.0, weight: .medium),
                .foregroundColor: UIColor(white: 0.78, alpha: 0.90),
                .paragraphStyle: paragraph,
            ]
            let secondaryRect = CGRect(x: 28, y: 134, width: rect.width - 56, height: 48)
            (secondaryText as NSString).draw(
                with: secondaryRect,
                options: [.usesLineFragmentOrigin, .truncatesLastVisibleLine],
                attributes: secondaryAttrs,
                context: nil
            )
        }

        return pixelBuffer
    }

    private func makeSampleBuffer(from pixelBuffer: CVPixelBuffer) -> CMSampleBuffer? {
        var formatDesc: CMVideoFormatDescription?
        let descStatus = CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            formatDescriptionOut: &formatDesc
        )
        guard descStatus == noErr, let format = formatDesc else { return nil }

        let now = CMClockGetTime(CMClockGetHostTimeClock())
        var timing = CMSampleTimingInfo(
            duration: CMTime(seconds: Self.keepAliveIntervalSec, preferredTimescale: 600),
            presentationTimeStamp: now,
            decodeTimeStamp: .invalid
        )

        var sampleBuffer: CMSampleBuffer?
        let status = CMSampleBufferCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            dataReady: true,
            makeDataReadyCallback: nil,
            refcon: nil,
            formatDescription: format,
            sampleTiming: &timing,
            sampleBufferOut: &sampleBuffer
        )
        guard status == noErr, let buffer = sampleBuffer else { return nil }

        if let attachments = CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: true) {
            let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
            CFDictionarySetValue(
                dict,
                Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
                Unmanaged.passUnretained(kCFBooleanTrue).toOpaque()
            )
        }
        return buffer
    }
}

// MARK: - AVPictureInPictureSampleBufferPlaybackDelegate

@available(iOS 15.0, *)
extension LiveCaptionPiPManager: AVPictureInPictureSampleBufferPlaybackDelegate {
    public func pictureInPictureController(
        _ pictureInPictureController: AVPictureInPictureController,
        setPlaying playing: Bool
    ) {
        if playing && isActiveSession {
            enqueueCurrentBannerFrame()
        }
    }

    public func pictureInPictureControllerTimeRangeForPlayback(
        _ pictureInPictureController: AVPictureInPictureController
    ) -> CMTimeRange {
        return CMTimeRange(start: .zero, duration: .positiveInfinity)
    }

    public func pictureInPictureControllerIsPlaybackPaused(
        _ pictureInPictureController: AVPictureInPictureController
    ) -> Bool {
        return !isActiveSession || isPausedByInterruption
    }

    public func pictureInPictureController(
        _ pictureInPictureController: AVPictureInPictureController,
        didTransitionToRenderSize newRenderSize: CMVideoDimensions
    ) {
        if isActiveSession {
            enqueueCurrentBannerFrame()
        }
    }

    public func pictureInPictureController(
        _ pictureInPictureController: AVPictureInPictureController,
        skipByInterval skipInterval: CMTime,
        completion completionHandler: @escaping () -> Void
    ) {
        completionHandler()
    }
}

// MARK: - AVPictureInPictureControllerDelegate

@available(iOS 15.0, *)
extension LiveCaptionPiPManager: AVPictureInPictureControllerDelegate {
    public func pictureInPictureControllerDidStopPictureInPicture(
        _ pictureInPictureController: AVPictureInPictureController
    ) {
        stopKeepAliveTimer()
    }

    public func pictureInPictureController(
        _ pictureInPictureController: AVPictureInPictureController,
        failedToStartPictureInPictureWithError error: Error
    ) {
        recoverDisplayLayerIfNeeded(forceFlush: true)
    }
}
