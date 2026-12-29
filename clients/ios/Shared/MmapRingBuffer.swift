//
//  MmapRingBuffer.swift
//  Trans2VN Shared (BroadcastExtension <-> MainApp IPC)
//
//  Zero-allocation, lock-free Single-Producer Single-Consumer (SPSC) ring buffer
//  backed by an App Group mmap file (`group.com.trans2vn.shared`), paired with
//  a lightweight Darwin Notification helper.
//
//  Hard Invariants:
//  - ZERO dynamic heap allocations on read()/write() hot paths (keeps BroadcastExtension < 35 MB RSS).
//  - Power-of-2 ring capacity for branchless mask wrap-around.
//  - Cache-line aligned 64-byte header with explicit memory barriers.
//

import CoreFoundation
import Darwin
import Foundation

// MARK: - Constants

public enum Trans2VNIPCConstants {
    public static let appGroupIdentifier = "group.com.trans2vn.shared"
    public static var resolvedAppGroupIdentifier: String {
        if let custom = Bundle.main.object(forInfoDictionaryKey: "Trans2VNAppGroupID") as? String,
           !custom.isEmpty {
            return custom
        }
        return appGroupIdentifier
    }
    public static let ringBufferFilename = "trans2vn_audio_ring_v1.mmap"

    /// 256 KiB data region = 131,072 Int16 samples = ~8.19 seconds at 16 kHz mono.
    /// Must be a power of two.
    public static let defaultCapacityBytes: UInt32 = 262_144
    public static let headerSizeBytes: Int = 64
    public static let magicNumber: UInt32 = 0x5432_564E // "T2VN"
    public static let formatVersion: UInt32 = 1
    public static let sampleRateHz: UInt32 = 16_000
    public static let channelCount: UInt32 = 1
}

// MARK: - Darwin Notification Names & Helper

public enum Trans2VNDarwinNotification: String {
    case broadcastStarted = "com.trans2vn.broadcast.started"
    case broadcastStopped = "com.trans2vn.broadcast.stopped"
    case audioAvailable   = "com.trans2vn.audio.available"
    case broadcastError   = "com.trans2vn.broadcast.error"
}

/// Lightweight zero-allocation wrapper over `CFNotificationCenterGetDarwinNotifyCenter`.
public final class DarwinNotificationBridge {
    public typealias Handler = () -> Void

    private static var handlers: [String: Handler] = [:]
    private static let lock = NSLock()

    /// Posts a cross-process Darwin notification (safe to call from ReplayKit extension).
    @inline(__always)
    public static func post(_ notification: Trans2VNDarwinNotification) {
        let center = CFNotificationCenterGetDarwinNotifyCenter()
        let name = CFNotificationName(notification.rawValue as CFString)
        CFNotificationCenterPostNotification(center, name, nil, nil, true)
    }

    /// Registers an observer in the Main App process.
    public static func observe(_ notification: Trans2VNDarwinNotification, handler: @escaping Handler) {
        lock.lock()
        handlers[notification.rawValue] = handler
        lock.unlock()

        let center = CFNotificationCenterGetDarwinNotifyCenter()
        let cfName = notification.rawValue as CFString
        CFNotificationCenterAddObserver(
            center,
            nil,
            darwinCallback,
            cfName,
            nil,
            .deliverImmediately
        )
    }

    public static func removeObserver(_ notification: Trans2VNDarwinNotification) {
        lock.lock()
        handlers.removeValue(forKey: notification.rawValue)
        lock.unlock()

        let center = CFNotificationCenterGetDarwinNotifyCenter()
        let cfName = CFNotificationName(notification.rawValue as CFString)
        CFNotificationCenterRemoveObserver(center, nil, CFNotificationName(cfName), nil)
    }

    private static let darwinCallback: CFNotificationCallback = { _, _, name, _, _ in
        guard let rawName = name?.rawValue as String? else { return }
        DarwinNotificationBridge.lock.lock()
        let callback = DarwinNotificationBridge.handlers[rawName]
        DarwinNotificationBridge.lock.unlock()
        callback?()
    }
}

// MARK: - Mmap Ring Buffer Header Layout (64-byte cache-line aligned)

/// Fixed binary layout at offset 0 of the mmap region.
/// Offsets:
///  0: magic (UInt32)
///  4: version (UInt32)
///  8: capacityBytes (UInt32) — power of 2
/// 12: sampleRate (UInt32)
/// 16: channels (UInt32)
/// 20: producerActive (UInt32) — 0 or 1
/// 24: sequenceEpoch (UInt32) — incremented on each broadcast start
/// 28: reserved (UInt32)
/// 32: writeByteIndex (UInt64) — monotonic producer cursor
/// 40: readByteIndex (UInt64) — monotonic consumer cursor
/// 48: droppedBytes (UInt64) — overrun telemetry
/// 56: totalZeroSamples (UInt64) — DRM silence telemetry
private enum HeaderOffset {
    static let magic          = 0
    static let version        = 4
    static let capacityBytes  = 8
    static let sampleRate     = 12
    static let channels       = 16
    static let producerActive = 20
    static let sequenceEpoch  = 24
    static let reserved       = 28
    static let writeByteIndex = 32
    static let readByteIndex  = 40
    static let droppedBytes   = 48
    static let totalZeroCount = 56
}

public enum MmapRingBufferRole {
    case producer // BroadcastExtension
    case consumer // MainApp
}

public enum MmapRingBufferError: Error {
    case appGroupUnavailable(String)
    case invalidCapacity
    case openFailed(Int32)
    case truncateFailed(Int32)
    case mmapFailed(Int32)
}

/// Lock-free Single-Producer Single-Consumer (SPSC) mmap ring buffer for 16 kHz Mono Int16 PCM.
///
/// Memory ordering note:
/// On 64-bit Apple Silicon / ARM64 (all iOS 15+ devices), naturally aligned 32-bit and 64-bit
/// loads/stores are single-copy atomic. Pairing pointer loads/stores with `OSMemoryBarrier()`
/// enforces full release/acquire ordering across processes mapped to the same physical pages
/// (`MAP_SHARED`) with zero heap allocations and zero kernel locks on the audio hot path.
public final class MmapRingBuffer {
    private let fd: Int32
    private let mappedBase: UnsafeMutableRawPointer
    private let mappedLength: Int
    private let dataBase: UnsafeMutableRawPointer
    private let capacityMask: UInt64

    public let capacityBytes: UInt32
    public let role: MmapRingBufferRole

    // Direct pointers into header fields (avoid offset math on hot path)
    private let writeIndexPtr: UnsafeMutablePointer<UInt64>
    private let readIndexPtr: UnsafeMutablePointer<UInt64>
    private let droppedBytesPtr: UnsafeMutablePointer<UInt64>
    private let producerActivePtr: UnsafeMutablePointer<UInt32>
    private let sequenceEpochPtr: UnsafeMutablePointer<UInt32>

    public init(
        role: MmapRingBufferRole,
        appGroupID: String = Trans2VNIPCConstants.resolvedAppGroupIdentifier,
        filename: String = Trans2VNIPCConstants.ringBufferFilename,
        capacityBytes: UInt32 = Trans2VNIPCConstants.defaultCapacityBytes
    ) throws {
        // Capacity must be non-zero power of two and divisible by MemoryLayout<Int16>.size.
        guard capacityBytes >= 4096, (capacityBytes & (capacityBytes - 1)) == 0 else {
            throw MmapRingBufferError.invalidCapacity
        }
        guard let containerURL = FileManager.default.containerURL(
            forSecurityApplicationGroupIdentifier: appGroupID
        ) else {
            throw MmapRingBufferError.appGroupUnavailable(appGroupID)
        }

        let fileURL = containerURL.appendingPathComponent(filename, isDirectory: false)
        let totalLength = Trans2VNIPCConstants.headerSizeBytes + Int(capacityBytes)

        let openFlags = O_RDWR | O_CREAT
        let fileMode: mode_t = S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP
        let descriptor = fileURL.path.withCString { cPath in
            Darwin.open(cPath, openFlags, fileMode)
        }
        guard descriptor >= 0 else {
            throw MmapRingBufferError.openFailed(errno)
        }

        // Ensure backing file has exact size before mmap.
        var fileStat = stat()
        if fstat(descriptor, &fileStat) != 0 || Int(fileStat.st_size) != totalLength {
            if ftruncate(descriptor, off_t(totalLength)) != 0 {
                let err = errno
                Darwin.close(descriptor)
                throw MmapRingBufferError.truncateFailed(err)
            }
        }

        let mapped = Darwin.mmap(
            nil,
            totalLength,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            descriptor,
            0
        )
        guard mapped != MAP_FAILED, let base = mapped else {
            let err = errno
            Darwin.close(descriptor)
            throw MmapRingBufferError.mmapFailed(err)
        }

        self.fd = descriptor
        self.mappedBase = base
        self.mappedLength = totalLength
        self.dataBase = base.advanced(by: Trans2VNIPCConstants.headerSizeBytes)
        self.capacityBytes = capacityBytes
        self.capacityMask = UInt64(capacityBytes - 1)
        self.role = role

        self.writeIndexPtr = base.advanced(by: HeaderOffset.writeByteIndex)
            .assumingMemoryBound(to: UInt64.self)
        self.readIndexPtr = base.advanced(by: HeaderOffset.readByteIndex)
            .assumingMemoryBound(to: UInt64.self)
        self.droppedBytesPtr = base.advanced(by: HeaderOffset.droppedBytes)
            .assumingMemoryBound(to: UInt64.self)
        self.producerActivePtr = base.advanced(by: HeaderOffset.producerActive)
            .assumingMemoryBound(to: UInt32.self)
        self.sequenceEpochPtr = base.advanced(by: HeaderOffset.sequenceEpoch)
            .assumingMemoryBound(to: UInt32.self)

        initializeHeaderIfNeeded(role: role, capacityBytes: capacityBytes)
    }

    deinit {
        if role == .producer {
            setProducerActive(false)
        }
        Darwin.munmap(mappedBase, mappedLength)
        Darwin.close(fd)
    }

    private func initializeHeaderIfNeeded(role: MmapRingBufferRole, capacityBytes: UInt32) {
        let magicPtr = mappedBase.advanced(by: HeaderOffset.magic).assumingMemoryBound(to: UInt32.self)
        let versionPtr = mappedBase.advanced(by: HeaderOffset.version).assumingMemoryBound(to: UInt32.self)
        let capPtr = mappedBase.advanced(by: HeaderOffset.capacityBytes).assumingMemoryBound(to: UInt32.self)

        let needsInit = (magicPtr.pointee != Trans2VNIPCConstants.magicNumber)
            || (versionPtr.pointee != Trans2VNIPCConstants.formatVersion)
            || (capPtr.pointee != capacityBytes)

        if needsInit || role == .producer {
            if needsInit {
                memset(mappedBase, 0, Trans2VNIPCConstants.headerSizeBytes)
                versionPtr.pointee = Trans2VNIPCConstants.formatVersion
                capPtr.pointee = capacityBytes
                mappedBase.advanced(by: HeaderOffset.sampleRate)
                    .assumingMemoryBound(to: UInt32.self).pointee = Trans2VNIPCConstants.sampleRateHz
                mappedBase.advanced(by: HeaderOffset.channels)
                    .assumingMemoryBound(to: UInt32.self).pointee = Trans2VNIPCConstants.channelCount
                OSMemoryBarrier()
                magicPtr.pointee = Trans2VNIPCConstants.magicNumber
            }

            if role == .producer {
                // Reset stream cursors for a fresh broadcast session.
                readIndexPtr.pointee = 0
                writeIndexPtr.pointee = 0
                droppedBytesPtr.pointee = 0
                sequenceEpochPtr.pointee = sequenceEpochPtr.pointee &+ 1
                OSMemoryBarrier()
            }
        }
    }

    // MARK: - Atomic State Accessors

    @inline(__always)
    public var isProducerActive: Bool {
        OSMemoryBarrier()
        return producerActivePtr.pointee != 0
    }

    @inline(__always)
    public func setProducerActive(_ active: Bool) {
        OSMemoryBarrier()
        producerActivePtr.pointee = active ? 1 : 0
        OSMemoryBarrier()
    }

    @inline(__always)
    public var droppedByteCount: UInt64 {
        OSMemoryBarrier()
        return droppedBytesPtr.pointee
    }

    @inline(__always)
    public var availableBytesToRead: Int {
        OSMemoryBarrier()
        let writeIdx = writeIndexPtr.pointee
        let readIdx = readIndexPtr.pointee
        return writeIdx >= readIdx ? Int(writeIdx &- readIdx) : 0
    }

    /// Resets consumer cursor to current producer cursor (e.g. after reconnect or pause).
    public func flushUnread() {
        OSMemoryBarrier()
        let currentWrite = writeIndexPtr.pointee
        readIndexPtr.pointee = currentWrite
        OSMemoryBarrier()
    }

    // MARK: - Hot Path: Producer Write (Zero Allocations)

    /// Writes `sampleCount` Int16 PCM samples into the ring buffer.
    /// Never blocks, never allocates on the heap. If the consumer falls behind,
    /// excess samples are dropped and counted in `droppedBytes`.
    /// - Returns: Number of Int16 samples actually written.
    @discardableResult
    public func write(samples: UnsafePointer<Int16>, sampleCount: Int) -> Int {
        guard sampleCount > 0 else { return 0 }

        let bytesRequested = sampleCount &* MemoryLayout<Int16>.stride
        let writeIdx = writeIndexPtr.pointee
        OSMemoryBarrier() // Acquire consumer's readIndex
        let readIdx = readIndexPtr.pointee

        let usedBytes = writeIdx &- readIdx
        let cap = UInt64(capacityBytes)
        if usedBytes >= cap {
            droppedBytesPtr.pointee = droppedBytesPtr.pointee &+ UInt64(bytesRequested)
            return 0
        }

        let freeBytes = Int(cap &- usedBytes)
        // Align writable byte count to whole Int16 samples (2-byte boundary).
        let bytesToWrite = min(bytesRequested, freeBytes) & ~1
        if bytesToWrite <= 0 {
            droppedBytesPtr.pointee = droppedBytesPtr.pointee &+ UInt64(bytesRequested)
            return 0
        }

        let dropped = bytesRequested - bytesToWrite
        if dropped > 0 {
            droppedBytesPtr.pointee = droppedBytesPtr.pointee &+ UInt64(dropped)
        }

        let startOffset = Int(writeIdx & capacityMask)
        let firstChunk = min(bytesToWrite, Int(capacityBytes) - startOffset)
        let srcRaw = UnsafeRawPointer(samples)

        memcpy(dataBase.advanced(by: startOffset), srcRaw, firstChunk)
        let secondChunk = bytesToWrite - firstChunk
        if secondChunk > 0 {
            memcpy(dataBase, srcRaw.advanced(by: firstChunk), secondChunk)
        }

        // Release barrier: ensure sample bytes are visible before advancing writeIndex.
        OSMemoryBarrier()
        writeIndexPtr.pointee = writeIdx &+ UInt64(bytesToWrite)

        return bytesToWrite >> 1
    }

    // MARK: - Hot Path: Consumer Read (Zero Allocations)

    /// Reads up to `maxSamples` Int16 PCM samples into a caller-owned buffer.
    /// Never blocks, never allocates on the heap.
    /// - Returns: Number of Int16 samples read.
    public func read(into destination: UnsafeMutablePointer<Int16>, maxSamples: Int) -> Int {
        guard maxSamples > 0 else { return 0 }

        let readIdx = readIndexPtr.pointee
        OSMemoryBarrier() // Acquire producer's writeIndex
        let writeIdx = writeIndexPtr.pointee

        guard writeIdx > readIdx else { return 0 }

        let availableBytes = Int(writeIdx &- readIdx)
        let requestedBytes = maxSamples &* MemoryLayout<Int16>.stride
        let bytesToRead = min(availableBytes, requestedBytes) & ~1
        guard bytesToRead > 0 else { return 0 }

        let startOffset = Int(readIdx & capacityMask)
        let firstChunk = min(bytesToRead, Int(capacityBytes) - startOffset)
        let dstRaw = UnsafeMutableRawPointer(destination)

        memcpy(dstRaw, dataBase.advanced(by: startOffset), firstChunk)
        let secondChunk = bytesToRead - firstChunk
        if secondChunk > 0 {
            memcpy(dstRaw.advanced(by: firstChunk), dataBase, secondChunk)
        }

        // Release barrier: ensure reads complete before advancing readIndex.
        OSMemoryBarrier()
        readIndexPtr.pointee = readIdx &+ UInt64(bytesToRead)

        return bytesToRead >> 1
    }
}
