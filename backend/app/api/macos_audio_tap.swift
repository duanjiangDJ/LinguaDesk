// LinguaDesk macOS Native System Audio Capture Helper (Core Audio Process Tap)
// Requires macOS 14.2+ (Sonoma / Sequoia / Tahoe).
// Emits a single JSON metadata line on stderr:
//   {"sample_rate": 48000, "channels": 1, "format": "int16"}
// and streams raw mono little-endian Int16 PCM continuously to stdout.

import CoreAudio
import Darwin
import Foundation

private func writeStderr(_ line: String) {
    if let data = (line + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func writeAllStdout(_ ptr: UnsafeRawPointer, count: Int) -> Bool {
    var written = 0
    while written < count {
        let n = Darwin.write(STDOUT_FILENO, ptr.advanced(by: written), count - written)
        if n > 0 {
            written += n
        } else if n < 0 && errno == EINTR {
            continue
        } else {
            return false
        }
    }
    return true
}

@available(macOS 14.2, *)
final class SystemAudioTap {
    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var aggregateDeviceID: AudioObjectID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?
    private let queue = DispatchQueue(label: "com.linguadesk.audiotap.io", qos: .userInitiated)
    private var stopped = false
    private let stopSemaphore = DispatchSemaphore(value: 0)

    func run() -> Int32 {
        // 1. Describe a global system audio tap (unmuted so speakers/headphones continue playing).
        let tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        let tapUUID = UUID()
        tapDesc.uuid = tapUUID
        tapDesc.muteBehavior = .unmuted
        tapDesc.name = "LinguaDesk System Audio Tap"
        tapDesc.isPrivate = true
        tapDesc.isExclusive = true

        var rawTapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDesc, &rawTapID)
        guard tapStatus == noErr, rawTapID != kAudioObjectUnknown else {
            writeStderr("ERROR: AudioHardwareCreateProcessTap failed (\(tapStatus))")
            return 2
        }
        self.tapID = rawTapID

        // 2. Query tap stream format (sample rate & channel layout).
        var tapFormat = AudioStreamBasicDescription()
        var formatSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var formatAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let fmtStatus = AudioObjectGetPropertyData(tapID, &formatAddr, 0, nil, &formatSize, &tapFormat)
        var sampleRate = (fmtStatus == noErr && tapFormat.mSampleRate > 0) ? tapFormat.mSampleRate : 48000.0
        let isFloat = (tapFormat.mFormatFlags & kAudioFormatFlagIsFloat) != 0 || fmtStatus != noErr
        let isInt16 = (tapFormat.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0 && tapFormat.mBitsPerChannel == 16

        // 3. Wrap tap inside a private Core Audio Aggregate Device.
        let aggUID = "com.linguadesk.audiotap.agg.\(UUID().uuidString)"
        let tapConfig: [String: Any] = [
            kAudioSubTapUIDKey as String: tapUUID.uuidString,
            kAudioSubTapDriftCompensationKey as String: true,
        ]
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey as String: "LinguaDesk System Audio Tap",
            kAudioAggregateDeviceUIDKey as String: aggUID,
            kAudioAggregateDeviceIsPrivateKey as String: true,
            kAudioAggregateDeviceIsStackedKey as String: false,
            kAudioAggregateDeviceTapAutoStartKey as String: true,
            kAudioAggregateDeviceTapListKey as String: [tapConfig],
        ]

        var rawAggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &rawAggID)
        guard aggStatus == noErr, rawAggID != kAudioObjectUnknown else {
            writeStderr("ERROR: AudioHardwareCreateAggregateDevice failed (\(aggStatus))")
            cleanup()
            return 3
        }
        self.aggregateDeviceID = rawAggID

        // Refine sample rate from aggregate device if tap format reported 0.
        if fmtStatus != noErr || sampleRate <= 0 {
            var nominalRate: Float64 = 48000.0
            var rateSize = UInt32(MemoryLayout<Float64>.size)
            var rateAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyNominalSampleRate,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            if AudioObjectGetPropertyData(aggregateDeviceID, &rateAddr, 0, nil, &rateSize, &nominalRate) == noErr && nominalRate > 0 {
                sampleRate = nominalRate
            }
        }

        // 4. Register IOProc on our serial DispatchQueue and start IO.
        var procID: AudioDeviceIOProcID?
        let createIOStatus = AudioDeviceCreateIOProcIDWithBlock(&procID, aggregateDeviceID, queue) { [weak self] _, inInputData, _, _, _ in
            guard let self = self, !self.stopped else { return }
            let abl = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: inInputData))
            guard abl.count > 0 else { return }

            var monoOut: [Int16] = []

            if isFloat {
                if abl.count == 1 {
                    let buf = abl[0]
                    guard let mData = buf.mData, buf.mDataByteSize > 0 else { return }
                    let channels = max(1, Int(buf.mNumberChannels))
                    let totalSamples = Int(buf.mDataByteSize) / MemoryLayout<Float32>.size
                    let frames = totalSamples / channels
                    guard frames > 0 else { return }
                    let fptr = mData.assumingMemoryBound(to: Float32.self)
                    monoOut.reserveCapacity(frames)
                    let invCh = 1.0 / Float32(channels)
                    for i in 0..<frames {
                        var sum: Float32 = 0.0
                        let base = i * channels
                        for ch in 0..<channels {
                            sum += fptr[base + ch]
                        }
                        let s = max(-1.0, min(1.0, sum * invCh))
                        monoOut.append(Int16(s * 32767.0))
                    }
                } else {
                    // Non-interleaved Float32 buffers (one buffer per channel).
                    let buf0 = abl[0]
                    guard buf0.mData != nil, buf0.mDataByteSize > 0 else { return }
                    let frames = Int(buf0.mDataByteSize) / MemoryLayout<Float32>.size
                    guard frames > 0 else { return }
                    var ptrs: [UnsafePointer<Float32>] = []
                    ptrs.reserveCapacity(abl.count)
                    for b in abl {
                        if let d = b.mData, Int(b.mDataByteSize) >= frames * MemoryLayout<Float32>.size {
                            ptrs.append(UnsafePointer(d.assumingMemoryBound(to: Float32.self)))
                        }
                    }
                    guard !ptrs.isEmpty else { return }
                    let invCh = 1.0 / Float32(ptrs.count)
                    monoOut.reserveCapacity(frames)
                    for i in 0..<frames {
                        var sum: Float32 = 0.0
                        for p in ptrs {
                            sum += p[i]
                        }
                        let s = max(-1.0, min(1.0, sum * invCh))
                        monoOut.append(Int16(s * 32767.0))
                    }
                }
            } else if isInt16 {
                let buf = abl[0]
                guard let mData = buf.mData, buf.mDataByteSize > 0 else { return }
                let channels = max(1, Int(buf.mNumberChannels))
                let totalSamples = Int(buf.mDataByteSize) / MemoryLayout<Int16>.size
                let frames = totalSamples / channels
                guard frames > 0 else { return }
                let iptr = mData.assumingMemoryBound(to: Int16.self)
                monoOut.reserveCapacity(frames)
                for i in 0..<frames {
                    var sum: Int32 = 0
                    let base = i * channels
                    for ch in 0..<channels {
                        sum += Int32(iptr[base + ch])
                    }
                    monoOut.append(Int16(clamping: sum / Int32(channels)))
                }
            }

            if !monoOut.isEmpty {
                let ok = monoOut.withUnsafeBytes { rawBuf -> Bool in
                    guard let base = rawBuf.baseAddress else { return true }
                    return writeAllStdout(base, count: rawBuf.count)
                }
                if !ok {
                    self.requestStop()
                }
            }
        }

        guard createIOStatus == noErr, let validProcID = procID else {
            writeStderr("ERROR: AudioDeviceCreateIOProcIDWithBlock failed (\(createIOStatus))")
            cleanup()
            return 4
        }
        self.ioProcID = validProcID

        let startStatus = AudioDeviceStart(aggregateDeviceID, validProcID)
        guard startStatus == noErr else {
            writeStderr("ERROR: AudioDeviceStart failed (\(startStatus))")
            cleanup()
            return 5
        }

        // Notify parent Python process with exact negotiated stream metadata.
        writeStderr("{\"sample_rate\": \(Int(sampleRate.rounded())), \"channels\": 1, \"format\": \"int16\"}")

        // Wait until SIGINT / SIGTERM or stdout pipe closes.
        stopSemaphore.wait()
        cleanup()
        return 0
    }

    func requestStop() {
        if !stopped {
            stopped = true
            stopSemaphore.signal()
        }
    }

    private func cleanup() {
        if let procID = ioProcID, aggregateDeviceID != kAudioObjectUnknown {
            AudioDeviceStop(aggregateDeviceID, procID)
            AudioDeviceDestroyIOProcID(aggregateDeviceID, procID)
            ioProcID = nil
        }
        if aggregateDeviceID != kAudioObjectUnknown {
            AudioHardwareDestroyAggregateDevice(aggregateDeviceID)
            aggregateDeviceID = kAudioObjectUnknown
        }
        if tapID != kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = kAudioObjectUnknown
        }
    }
}

// Ignore SIGPIPE so a closed parent pipe exits gracefully instead of crashing.
signal(SIGPIPE, SIG_IGN)

if #available(macOS 14.2, *) {
    let tap = SystemAudioTap()
    let sigQueue = DispatchQueue(label: "com.linguadesk.audiotap.signals")
    let intSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: sigQueue)
    let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: sigQueue)
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    intSrc.setEventHandler { tap.requestStop() }
    termSrc.setEventHandler { tap.requestStop() }
    intSrc.resume()
    termSrc.resume()
    exit(tap.run())
} else {
    writeStderr("ERROR: macOS 14.2+ is required for Core Audio Process Taps")
    exit(1)
}
