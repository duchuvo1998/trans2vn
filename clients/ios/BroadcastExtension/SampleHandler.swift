//
//  SampleHandler.swift
//  Trans2VNBroadcastExtension (ReplayKit Broadcast Upload Extension)
//
//  HARD INVARIANTS (iOS ReplayKit Jetsam Safety — < 35 MB RAM, ceiling 50 MB):
//  1. DROP 100% of `.video` and `.audioMic` frames immediately on entry.
//  2. Keep dependencies minimal (no UI frameworks, ML runtimes, or TLS networking).
//  3. ZERO dynamic heap allocations inside `processSampleBuffer` hot path.
//  4. Downsample `.audioApp` to 16 kHz Mono Int16 LE inside pre-allocated fixed
//     scratch buffers and write directly into App Group `MmapRingBuffer`.
//

import CoreAudio
import CoreAudioTypes
import CoreMedia
import Darwin
import Foundation
import ReplayKit

public final class SampleHandler: RPBroadcastSampleHandler {

    // MARK: - Pre-Allocated Fixed Buffers (Zero Hot-Path Allocations)

    /// Max input samples per CMSampleBuffer callback (covers up to ~170ms @ 48kHz stereo).
    private static let maxMonoInputSamples = 16_384
    /// Max resampled 16 kHz mono output samples per callback.
    private static let maxOutputSamples = 8_192
    /// Storage for `AudioBufferList` supporting up to 8 non-interleaved channels.
    private static let audioBufferListByteSize =
        MemoryLayout<AudioBufferList>.size + 7 * MemoryLayout<AudioBuffer>.size

    private let monoFloatBuffer: UnsafeMutablePointer<Float>
    private let outputPCM16Buffer: UnsafeMutablePointer<Int16>
    private let audioBufferListRaw: UnsafeMutableRawPointer

    // MARK: - Resampler & IPC State

    private var ringBuffer: MmapRingBuffer?
    private var fractionalPosition: Double = 0.0
    private var lastSampleValue: Float = 0.0
    private var lowPassState: Float = 0.0
    private var samplesSinceLastNotify: Int = 0

    /// Notify MainApp roughly every 40 ms (640 samples @ 16 kHz) to avoid spamming notifyd.
    private let notifyWatermarkSamples = 640

    // MARK: - Lifecycle

    public override init() {
        self.monoFloatBuffer = UnsafeMutablePointer<Float>.allocate(
            capacity: Self.maxMonoInputSamples
        )
        self.outputPCM16Buffer = UnsafeMutablePointer<Int16>.allocate(
            capacity: Self.maxOutputSamples
        )
        self.audioBufferListRaw = UnsafeMutableRawPointer.allocate(
            byteCount: Self.audioBufferListByteSize,
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        super.init()
    }

    deinit {
        ringBuffer?.setProducerActive(false)
        ringBuffer = nil
        monoFloatBuffer.deallocate()
        outputPCM16Buffer.deallocate()
        audioBufferListRaw.deallocate()
    }

    public override func broadcastStarted(withSetupInfo setupInfo: [String: NSObject]?) {
        fractionalPosition = 0.0
        lastSampleValue = 0.0
        lowPassState = 0.0
        samplesSinceLastNotify = 0

        do {
            let buffer = try MmapRingBuffer(role: .producer)
            buffer.setProducerActive(true)
            self.ringBuffer = buffer
            DarwinNotificationBridge.post(.broadcastStarted)
        } catch {
            DarwinNotificationBridge.post(.broadcastError)
            let nsError = NSError(
                domain: "com.trans2vn.broadcast",
                code: -1001,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "Failed to initialize App Group mmap buffer (\(Trans2VNIPCConstants.appGroupIdentifier))."
                ]
            )
            finishBroadcastWithError(nsError)
        }
    }

    public override func broadcastPaused() {
        ringBuffer?.setProducerActive(false)
    }

    public override func broadcastResumed() {
        ringBuffer?.setProducerActive(true)
    }

    public override func broadcastFinished() {
        ringBuffer?.setProducerActive(false)
        DarwinNotificationBridge.post(.broadcastStopped)
        ringBuffer = nil
    }

    // MARK: - Audio Hot Path (0 Dynamic Heap Allocations)

    public override func processSampleBuffer(
        _ sampleBuffer: CMSampleBuffer,
        with sampleBufferType: RPSampleBufferType
    ) {
        // HARD INVARIANT: Drop 100% of `.video` (and `.audioMic`) frames immediately.
        guard sampleBufferType == .audioApp else { return }
        guard let ringBuffer = self.ringBuffer else { return }
        guard CMSampleBufferIsValid(sampleBuffer),
              CMSampleBufferDataIsReady(sampleBuffer) else { return }

        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return
        }

        let asbd = asbdPtr.pointee
        guard asbd.mFormatID == kAudioFormatLinearPCM,
              asbd.mSampleRate > 0,
              asbd.mChannelsPerFrame > 0 else {
            return
        }

        let numFrames = Int(CMSampleBufferGetNumSamples(sampleBuffer))
        guard numFrames > 0 else { return }

        var blockBuffer: CMBlockBuffer?
        let ablPtr = audioBufferListRaw.assumingMemoryBound(to: AudioBufferList.self)

        let status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: Self.audioBufferListByteSize,
            blockBufferAllocator: kCFAllocatorDefault,
            blockBufferMemoryAllocator: kCFAllocatorDefault,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer
        )
        guard status == noErr else { return }

        let framesToProcess = min(numFrames, Self.maxMonoInputSamples)
        let extractedCount = extractMonoFloat(
            ablPtr: ablPtr,
            asbd: asbd,
            frameCount: framesToProcess,
            outMono: monoFloatBuffer
        )
        guard extractedCount > 0 else { return }

        let outCount = downsampleTo16kHzPCM16(
            input: monoFloatBuffer,
            inputCount: extractedCount,
            inputSampleRate: asbd.mSampleRate,
            output: outputPCM16Buffer,
            maxOutputCount: Self.maxOutputSamples
        )
        guard outCount > 0 else { return }

        let written = ringBuffer.write(samples: outputPCM16Buffer, sampleCount: outCount)
        samplesSinceLastNotify &+= written
        if samplesSinceLastNotify >= notifyWatermarkSamples {
            samplesSinceLastNotify = 0
            DarwinNotificationBridge.post(.audioAvailable)
        }
    }

    // MARK: - PCM Format Normalization (Handles Big-Endian Int16 / Little-Endian Int16 / Float32)

    /// Converts ReplayKit `.audioApp` LPCM (commonly 44.1/48 kHz Stereo Big-Endian Int16
    /// or Non-Interleaved Float32) into mono normalized Float32 [-1.0, 1.0] without allocation.
    private func extractMonoFloat(
        ablPtr: UnsafeMutablePointer<AudioBufferList>,
        asbd: AudioStreamBasicDescription,
        frameCount: Int,
        outMono: UnsafeMutablePointer<Float>
    ) -> Int {
        let isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        let isBigEndian = (asbd.mFormatFlags & kAudioFormatFlagIsBigEndian) != 0
        let isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        let channels = Int(asbd.mChannelsPerFrame)
        let bitsPerChannel = Int(asbd.mBitsPerChannel)

        let bufferList = UnsafeMutableAudioBufferListPointer(ablPtr)
        guard !bufferList.isEmpty else { return 0 }

        if isFloat && bitsPerChannel == 32 {
            if isNonInterleaved {
                let bufCount = min(bufferList.count, channels)
                let invCh = 1.0 / Float(max(bufCount, 1))
                for i in 0..<frameCount {
                    var sum: Float = 0.0
                    for ch in 0..<bufCount {
                        if let raw = bufferList[ch].mData {
                            let fPtr = raw.assumingMemoryBound(to: Float.self)
                            sum += fPtr[i]
                        }
                    }
                    outMono[i] = sum * invCh
                }
                return frameCount
            } else if let raw = bufferList[0].mData {
                let fPtr = raw.assumingMemoryBound(to: Float.self)
                let invCh = 1.0 / Float(channels)
                for i in 0..<frameCount {
                    var sum: Float = 0.0
                    let base = i &* channels
                    for ch in 0..<channels {
                        sum += fPtr[base &+ ch]
                    }
                    outMono[i] = sum * invCh
                }
                return frameCount
            }
        } else if !isFloat && bitsPerChannel == 16 {
            let scale: Float = 1.0 / 32768.0
            if isNonInterleaved {
                let bufCount = min(bufferList.count, channels)
                let invCh = scale / Float(max(bufCount, 1))
                for i in 0..<frameCount {
                    var sum: Float = 0.0
                    for ch in 0..<bufCount {
                        if let raw = bufferList[ch].mData {
                            let sPtr = raw.assumingMemoryBound(to: Int16.self)
                            let rawVal = sPtr[i]
                            let hostVal = isBigEndian ? Int16(bigEndian: rawVal) : Int16(littleEndian: rawVal)
                            sum += Float(hostVal)
                        }
                    }
                    outMono[i] = sum * invCh
                }
                return frameCount
            } else if let raw = bufferList[0].mData {
                let sPtr = raw.assumingMemoryBound(to: Int16.self)
                let invCh = scale / Float(channels)
                for i in 0..<frameCount {
                    var sum: Float = 0.0
                    let base = i &* channels
                    for ch in 0..<channels {
                        let rawVal = sPtr[base &+ ch]
                        let hostVal = isBigEndian ? Int16(bigEndian: rawVal) : Int16(littleEndian: rawVal)
                        sum += Float(hostVal)
                    }
                    outMono[i] = sum * invCh
                }
                return frameCount
            }
        }

        return 0
    }

    // MARK: - Anti-Aliased Downsampling to 16 kHz Mono Int16 LE

    private func downsampleTo16kHzPCM16(
        input: UnsafeMutablePointer<Float>,
        inputCount: Int,
        inputSampleRate: Double,
        output: UnsafeMutablePointer<Int16>,
        maxOutputCount: Int
    ) -> Int {
        let targetRate = Double(Trans2VNIPCConstants.sampleRateHz)

        // Fast path: already 16 kHz.
        if abs(inputSampleRate - targetRate) < 1.0 {
            let count = min(inputCount, maxOutputCount)
            for i in 0..<count {
                output[i] = floatToInt16LE(input[i])
            }
            return count
        }

        // One-pole low-pass pre-filter (cutoff ~7.2 kHz for 16 kHz Nyquist 8 kHz)
        // to attenuate aliasing before linear resampling.
        let cutoffHz = 7_200.0
        let rc = 1.0 / (2.0 * Double.pi * cutoffHz)
        let dt = 1.0 / inputSampleRate
        let alpha = Float(dt / (rc + dt))
        var lp = lowPassState
        for i in 0..<inputCount {
            lp = lp + alpha * (input[i] - lp)
            input[i] = lp
        }
        lowPassState = lp

        let ratio = inputSampleRate / targetRate
        var pos = fractionalPosition
        var outIndex = 0

        while pos < Double(inputCount) && outIndex < maxOutputCount {
            let idx = Int(pos)
            let frac = Float(pos - Double(idx))
            let s0: Float = (idx == 0) ? lastSampleValue : input[idx - 1]
            let s1: Float = input[min(idx, inputCount - 1)]
            let interpolated = s0 + (s1 - s0) * frac
            output[outIndex] = floatToInt16LE(interpolated)
            outIndex &+= 1
            pos += ratio
        }

        fractionalPosition = pos - Double(inputCount)
        if inputCount > 0 {
            lastSampleValue = input[inputCount - 1]
        }
        return outIndex
    }

    @inline(__always)
    private func floatToInt16LE(_ value: Float) -> Int16 {
        let clamped = max(-1.0, min(1.0, value))
        let scaled = Int16(clamping: Int32(clamped * 32767.0))
        return scaled.littleEndian
    }
}
