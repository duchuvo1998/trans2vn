/**
 * Trans2VN AudioWorkletProcessor:
 * - Mixes input channels to Mono
 * - Applies anti-aliasing low-pass filter and downsamples to 16 kHz
 * - Runs Energy (RMS) + Zero-Crossing Rate (ZCR) Client VAD with hangover
 * - Emits 20 ms (320-sample) PCM16 frames during speech and UTTERANCE_END on silence
 * - Detects continuous zero/near-zero silence (> 3000 ms) for CORS/DRM warning
 */
(function initTrans2VNPcmWorklet(globalObj) {
  "use strict";

  const TARGET_SAMPLE_RATE = 16000;
  const FRAME_SAMPLES = 320; // 20 ms at 16 kHz
  const FRAME_DURATION_MS = 20;
  const DEFAULT_RMS_THRESHOLD = 0.008;
  const DEFAULT_ZCR_MAX = 0.45;
  const DEFAULT_HANGOVER_FRAMES = 15; // 300 ms hangover
  const DRM_SILENCE_RMS = 1e-6;
  const DRM_SILENCE_THRESHOLD_MS = 3000;

  const BaseProcessor =
    typeof AudioWorkletProcessor === "function"
      ? AudioWorkletProcessor
      : class MockAudioWorkletProcessor {
          constructor() {
            this.port = {
              postMessage: () => {},
              onmessage: null
            };
          }
        };

  class PCMResamplerVADProcessor extends BaseProcessor {
    constructor(options) {
      super(options);
      const procOpts = (options && options.processorOptions) || {};
      this.inputSampleRate =
        procOpts.sampleRate || (typeof sampleRate === "number" ? sampleRate : 48000);
      this.targetSampleRate = TARGET_SAMPLE_RATE;
      this.ratio = this.inputSampleRate / this.targetSampleRate;
      this.rmsThreshold = procOpts.rmsThreshold || DEFAULT_RMS_THRESHOLD;
      this.zcrMax = procOpts.zcrMax || DEFAULT_ZCR_MAX;
      this.hangoverFrames = procOpts.hangoverFrames || DEFAULT_HANGOVER_FRAMES;
      this.drmSilenceThresholdMs = procOpts.drmSilenceThresholdMs || DRM_SILENCE_THRESHOLD_MS;

      // Single-pole low-pass filter coefficient tuned near Nyquist of 16 kHz (~7.2 kHz cutoff)
      const rc = 1.0 / (2.0 * Math.PI * 7200.0);
      const dt = 1.0 / this.inputSampleRate;
      this._lpAlpha = dt / (rc + dt);
      this._lpState = 0.0;

      // Fractional resampler state
      this._resamplePos = 0.0;
      this._prevFiltered = 0.0;

      // 20 ms output accumulator
      this._frameBuf = new Float32Array(FRAME_SAMPLES);
      this._frameOffset = 0;

      // VAD & DRM silence state
      this._inSpeech = false;
      this._hangoverRemaining = 0;
      this._zeroSilenceMs = 0;
      this._drmReported = false;
      this._active = true;

      if (this.port) {
        this.port.onmessage = (ev) => {
          const msg = ev && ev.data;
          if (!msg || typeof msg !== "object") return;
          if (msg.type === "CONFIG") {
            if (typeof msg.rmsThreshold === "number") this.rmsThreshold = msg.rmsThreshold;
            if (typeof msg.active === "boolean") this._active = msg.active;
          } else if (msg.type === "RESET_DRM") {
            this._zeroSilenceMs = 0;
            this._drmReported = false;
          }
        };
      }
    }

    _computeFrameMetrics(samples) {
      let sumSq = 0.0;
      let zeroCrossings = 0;
      for (let i = 0; i < samples.length; i += 1) {
        const s = samples[i];
        sumSq += s * s;
        if (i > 0 && ((samples[i - 1] >= 0 && s < 0) || (samples[i - 1] < 0 && s >= 0))) {
          zeroCrossings += 1;
        }
      }
      const rms = Math.sqrt(sumSq / samples.length);
      const zcr = zeroCrossings / samples.length;
      return { rms, zcr };
    }

    _floatToInt16(samples) {
      const out = new Int16Array(samples.length);
      for (let i = 0; i < samples.length; i += 1) {
        const clamped = Math.max(-1.0, Math.min(1.0, samples[i]));
        out[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
      }
      return out;
    }

    _handleCompletedFrame() {
      const { rms, zcr } = this._computeFrameMetrics(this._frameBuf);

      // Track continuous pure silence (> 3 s) for CORS/DRM silent stream alert
      if (rms <= DRM_SILENCE_RMS) {
        this._zeroSilenceMs += FRAME_DURATION_MS;
        if (this._zeroSilenceMs >= this.drmSilenceThresholdMs && !this._drmReported) {
          this._drmReported = true;
          this.port.postMessage({
            type: "DRM_SILENCE",
            durationMs: this._zeroSilenceMs
          });
        }
      } else {
        this._zeroSilenceMs = 0;
        this._drmReported = false;
      }

      const isSpeech = rms >= this.rmsThreshold && zcr <= this.zcrMax;

      if (isSpeech) {
        this._inSpeech = true;
        this._hangoverRemaining = this.hangoverFrames;
      } else if (this._inSpeech) {
        this._hangoverRemaining -= 1;
        if (this._hangoverRemaining <= 0) {
          this._inSpeech = false;
          this.port.postMessage({ type: "UTTERANCE_END" });
          return;
        }
      }

      if (this._inSpeech) {
        const pcm16 = this._floatToInt16(this._frameBuf);
        this.port.postMessage(
          {
            type: "SPEECH_FRAME",
            pcm16: pcm16.buffer,
            rms,
            zcr
          },
          [pcm16.buffer]
        );
      }
    }

    process(inputs) {
      if (!this._active) return true;
      const input = inputs && inputs[0];
      if (!input || !input.length) return true;

      const ch0 = input[0];
      if (!ch0 || !ch0.length) return true;
      const ch1 = input.length > 1 ? input[1] : null;
      const len = ch0.length;

      for (let i = 0; i < len; i += 1) {
        const mono = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
        // Low-pass filter before decimation
        this._lpState += this._lpAlpha * (mono - this._lpState);
        const filtered = this._lpState;

        while (this._resamplePos < 1.0) {
          const frac = this._resamplePos;
          const interp = this._prevFiltered + frac * (filtered - this._prevFiltered);
          this._frameBuf[this._frameOffset] = interp;
          this._frameOffset += 1;
          if (this._frameOffset >= FRAME_SAMPLES) {
            this._handleCompletedFrame();
            this._frameOffset = 0;
          }
          this._resamplePos += this.ratio;
        }
        this._resamplePos -= 1.0;
        this._prevFiltered = filtered;
      }

      return true;
    }
  }

  if (typeof registerProcessor === "function") {
    registerProcessor("trans2vn-pcm-processor", PCMResamplerVADProcessor);
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      TARGET_SAMPLE_RATE,
      FRAME_SAMPLES,
      DRM_SILENCE_THRESHOLD_MS,
      PCMResamplerVADProcessor
    };
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
