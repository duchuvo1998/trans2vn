/**
 * Trans2VN Audio Capture & Binary Framing Controller.
 *
 * Protocol invariants (contracts/protocol.schema.json x-binary-frame-spec):
 * - Header: 6 bytes fixed:
 *     Byte 0: msg_type (1 = opus_audio, 2 = end_of_utterance_flush, 3 = pcm16_local_only)
 *     Byte 1: lang_flags (0 = auto, 1 = en, 2 = ja, 3 = zh)
 *     Bytes 2..5: seq_id (uint32 little-endian)
 *     Bytes 6..N: audio payload
 * - Audio sent over Internet (wss://) MUST use Client VAD + Opus (16-24 kbps).
 * - Raw PCM16 (msg_type = 3) is ONLY allowed when connected to ws://127.0.0.1 / localhost.
 * - Detects CORS / DRM silent audio (> 3 seconds of zero RMS while video plays).
 */
(function initTrans2VNAudioCapture(globalObj) {
  "use strict";

  const AUDIO_MSG_TYPE = {
    OPUS_AUDIO: 1,
    END_OF_UTTERANCE_FLUSH: 2,
    PCM16_LOCAL_ONLY: 3
  };

  const AUDIO_HEADER_BYTES = 6;
  const OPUS_TARGET_BITRATE = 20000; // 20 kbps (within 16-24 kbps spec)

  const extApi =
    typeof browser !== "undefined" && browser.runtime
      ? browser
      : typeof chrome !== "undefined" && chrome.runtime
        ? chrome
        : null;

  /**
   * Pack binary audio frame with the exact 6-byte protocol header.
   */
  function packAudioFrame(msgType, langCode, seqId, payloadBytes) {
    const payload = payloadBytes instanceof Uint8Array ? payloadBytes : new Uint8Array(payloadBytes || 0);
    const out = new Uint8Array(AUDIO_HEADER_BYTES + payload.byteLength);
    const view = new DataView(out.buffer);
    view.setUint8(0, msgType & 0xff);
    view.setUint8(1, langCode & 0xff);
    view.setUint32(2, seqId >>> 0, true); // little-endian uint32
    if (payload.byteLength > 0) {
      out.set(payload, AUDIO_HEADER_BYTES);
    }
    return out;
  }

  /**
   * Decode the 6-byte binary audio header for inspection/testing.
   */
  function unpackAudioHeader(buffer) {
    const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
    if (bytes.byteLength < AUDIO_HEADER_BYTES) {
      throw new Error(`Audio frame too short: ${bytes.byteLength} < ${AUDIO_HEADER_BYTES}`);
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    return {
      msgType: view.getUint8(0),
      langCode: view.getUint8(1),
      seqId: view.getUint32(2, true),
      payload: bytes.subarray(AUDIO_HEADER_BYTES)
    };
  }

  function isLocalhostEndpoint(url) {
    if (!url || typeof url !== "string") return false;
    return /^ws:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(url.trim());
  }

  function uint8ToBase64(bytes) {
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const slice = bytes.subarray(i, i + chunkSize);
      binary += String.fromCharCode.apply(null, slice);
    }
    return btoa(binary);
  }

  class AudioCaptureController {
    constructor(options = {}) {
      this.langCode = Number.isInteger(options.langCode) ? options.langCode : 0;
      this.allowPcm16Local = Boolean(options.allowPcm16Local);
      this.onFrame = typeof options.onFrame === "function" ? options.onFrame : () => {};
      this.onDrmSilence = typeof options.onDrmSilence === "function" ? options.onDrmSilence : () => {};
      this.onError = typeof options.onError === "function" ? options.onError : () => {};

      this._video = null;
      this._audioCtx = null;
      this._sourceNode = null;
      this._workletNode = null;
      this._opusEncoder = null;
      this._mediaRecorder = null;
      this._seqId = 0;
      this._frameTimestampUs = 0;
      this._running = false;
      this._isSpeechActive = false;
    }

    setEndpointMode({ langCode, endpointUrl }) {
      if (Number.isInteger(langCode)) {
        this.langCode = langCode;
      }
      if (endpointUrl !== undefined) {
        this.allowPcm16Local = isLocalhostEndpoint(endpointUrl);
      }
    }

    isRunning() {
      return this._running;
    }

    async start(videoElement) {
      if (this._running && this._video === videoElement) {
        return true;
      }
      this.stop();
      if (!videoElement) return false;

      const AudioCtx = globalObj.AudioContext || globalObj.webkitAudioContext;
      if (!AudioCtx) {
        this.onError("AudioContext unavailable in this browser.");
        return false;
      }

      try {
        this._video = videoElement;
        this._audioCtx = new AudioCtx();
        if (this._audioCtx.state === "suspended") {
          await this._audioCtx.resume().catch(() => {});
        }

        const workletUrl =
          extApi && extApi.runtime && typeof extApi.runtime.getURL === "function"
            ? extApi.runtime.getURL("src/content/pcm_worklet.js")
            : "src/content/pcm_worklet.js";

        await this._audioCtx.audioWorklet.addModule(workletUrl);

        // Prefer captureStream() to avoid single-MediaElementAudioSourceNode conflicts when possible
        let stream = null;
        if (typeof videoElement.captureStream === "function") {
          try {
            stream = videoElement.captureStream();
          } catch (_err) {
            stream = null;
          }
        } else if (typeof videoElement.mozCaptureStream === "function") {
          try {
            stream = videoElement.mozCaptureStream();
          } catch (_err) {
            stream = null;
          }
        }

        if (stream && stream.getAudioTracks && stream.getAudioTracks().length > 0) {
          this._sourceNode = this._audioCtx.createMediaStreamSource(stream);
        } else {
          this._sourceNode = this._audioCtx.createMediaElementSource(videoElement);
          // Reconnect to destination so user continues hearing audio
          this._sourceNode.connect(this._audioCtx.destination);
        }

        this._workletNode = new AudioWorkletNode(this._audioCtx, "trans2vn-pcm-processor", {
          processorOptions: { sampleRate: this._audioCtx.sampleRate }
        });

        this._sourceNode.connect(this._workletNode);
        await this._initOpusEncoderIfNeeded(stream);

        this._workletNode.port.onmessage = (ev) => this._handleWorkletMessage(ev.data);
        this._running = true;
        return true;
      } catch (err) {
        this.onError(`Audio capture init failed (possible CORS restriction): ${err && err.message ? err.message : err}`);
        this.stop();
        return false;
      }
    }

    async _initOpusEncoderIfNeeded(stream) {
      if (this.allowPcm16Local) {
        return;
      }
      // Prefer WebCodecs AudioEncoder for true 16kHz mono Opus frames at 20 kbps
      if (typeof globalObj.AudioEncoder === "function" && typeof globalObj.AudioData === "function") {
        try {
          const config = {
            codec: "opus",
            sampleRate: 16000,
            numberOfChannels: 1,
            bitrate: OPUS_TARGET_BITRATE
          };
          const support = await globalObj.AudioEncoder.isConfigSupported(config);
          if (support && support.supported) {
            this._opusEncoder = new globalObj.AudioEncoder({
              output: (chunk) => {
                const payload = new Uint8Array(chunk.byteLength);
                chunk.copyTo(payload);
                this._emitPackedFrame(AUDIO_MSG_TYPE.OPUS_AUDIO, payload);
              },
              error: (err) => {
                this.onError(`Opus encoder error: ${err && err.message ? err.message : err}`);
              }
            });
            this._opusEncoder.configure(config);
            return;
          }
        } catch (_err) {
          this._opusEncoder = null;
        }
      }

      // Fallback: MediaRecorder with audio/webm;codecs=opus gated by Client VAD
      if (stream && typeof globalObj.MediaRecorder === "function") {
        const mimeType = globalObj.MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : globalObj.MediaRecorder.isTypeSupported("audio/ogg;codecs=opus")
            ? "audio/ogg;codecs=opus"
            : "";
        if (mimeType) {
          try {
            const audioOnlyStream = new MediaStream(stream.getAudioTracks());
            this._mediaRecorder = new globalObj.MediaRecorder(audioOnlyStream, {
              mimeType,
              audioBitsPerSecond: OPUS_TARGET_BITRATE
            });
            this._mediaRecorder.ondataavailable = async (ev) => {
              if (!this._isSpeechActive || !ev.data || ev.data.size === 0) return;
              const buf = await ev.data.arrayBuffer();
              this._emitPackedFrame(AUDIO_MSG_TYPE.OPUS_AUDIO, new Uint8Array(buf));
            };
            this._mediaRecorder.start(200);
          } catch (_err) {
            this._mediaRecorder = null;
          }
        }
      }
    }

    _handleWorkletMessage(msg) {
      if (!msg || typeof msg !== "object") return;

      if (msg.type === "DRM_SILENCE") {
        if (this._video && !this._video.paused && !this._video.muted && this._video.volume > 0) {
          this.onDrmSilence(msg.durationMs || 3000);
        }
        return;
      }

      if (msg.type === "UTTERANCE_END") {
        this._isSpeechActive = false;
        this._emitPackedFrame(AUDIO_MSG_TYPE.END_OF_UTTERANCE_FLUSH, new Uint8Array(0));
        return;
      }

      if (msg.type === "SPEECH_FRAME" && msg.pcm16) {
        this._isSpeechActive = true;
        const pcmBytes = new Uint8Array(msg.pcm16);

        if (this.allowPcm16Local) {
          this._emitPackedFrame(AUDIO_MSG_TYPE.PCM16_LOCAL_ONLY, pcmBytes);
          return;
        }

        if (this._opusEncoder && this._opusEncoder.state === "configured") {
          try {
            const pcmInt16 = new Int16Array(msg.pcm16);
            const audioData = new globalObj.AudioData({
              format: "s16",
              sampleRate: 16000,
              numberOfFrames: pcmInt16.length,
              numberOfChannels: 1,
              timestamp: this._frameTimestampUs,
              data: pcmInt16
            });
            this._frameTimestampUs += 20000; // 20 ms in microseconds
            this._opusEncoder.encode(audioData);
            audioData.close();
          } catch (_err) {
            // Ignore transient encode failure.
          }
        }
        // Note: if MediaRecorder fallback is active, its ondataavailable emits Opus packets while _isSpeechActive.
      }
    }

    _emitPackedFrame(msgType, payloadBytes) {
      this._seqId = (this._seqId + 1) >>> 0;
      const frame = packAudioFrame(msgType, this.langCode, this._seqId, payloadBytes);
      this.onFrame(frame, {
        msgType,
        langCode: this.langCode,
        seqId: this._seqId,
        base64: uint8ToBase64(frame)
      });
    }

    stop() {
      this._running = false;
      this._isSpeechActive = false;
      if (this._mediaRecorder) {
        try {
          if (this._mediaRecorder.state !== "inactive") this._mediaRecorder.stop();
        } catch (_err) {
          // Ignore
        }
        this._mediaRecorder = null;
      }
      if (this._opusEncoder) {
        try {
          if (this._opusEncoder.state !== "closed") this._opusEncoder.close();
        } catch (_err) {
          // Ignore
        }
        this._opusEncoder = null;
      }
      if (this._workletNode) {
        try {
          this._workletNode.port.postMessage({ type: "CONFIG", active: false });
          this._workletNode.disconnect();
        } catch (_err) {
          // Ignore
        }
        this._workletNode = null;
      }
      if (this._sourceNode) {
        try {
          this._sourceNode.disconnect();
        } catch (_err) {
          // Ignore
        }
        this._sourceNode = null;
      }
      if (this._audioCtx) {
        try {
          this._audioCtx.close().catch(() => {});
        } catch (_err) {
          // Ignore
        }
        this._audioCtx = null;
      }
      this._video = null;
    }
  }

  const api = {
    AUDIO_MSG_TYPE,
    AUDIO_HEADER_BYTES,
    OPUS_TARGET_BITRATE,
    packAudioFrame,
    unpackAudioHeader,
    isLocalhostEndpoint,
    uint8ToBase64,
    AudioCaptureController
  };

  globalObj.Trans2VN = globalObj.Trans2VN || {};
  globalObj.Trans2VN.AudioCapture = api;

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
