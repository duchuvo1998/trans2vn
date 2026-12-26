/**
 * Trans2VN Background Service Worker — WebSocket Connection & Failover Manager.
 *
 * Protocol & Infrastructure Invariants (contracts/protocol.schema.json & endpoints.schema.json):
 * - Multi-endpoint discovery from Cloudflare Workers KV registry + ordered failover (< 3s).
 * - Circuit breaker + exponential backoff with jitter + lastSeq pending request replay.
 * - Heartbeat every 25 seconds ({"t":"p","ts":...} <-> {"t":"q","ts":...}) to avoid
 *   Cloudflare 100s idle timeout and Chrome MV3 30s service worker sleep.
 * - Auth handshake in first message: {"t":"auth","k":token,"v":1}.
 * - Session context init: {"t":"ctx","sid":...,"dom":...,"reg":...,"gl":...}.
 * - Batch translation {"t":"b"} sends ONLY [cueId, text] pairs (never timestamps).
 * - Audio frames enforce Opus over Internet (wss://); raw PCM16 (0x03) only on 127.0.0.1/localhost.
 * - Automatic offline Mode A fallback to Browser WASM INT8 translator (wasm_translator.js).
 */

import { WasmTranslator } from "../wasm/wasm_translator.js";

const extApi =
  typeof browser !== "undefined" && browser.runtime
    ? browser
    : typeof chrome !== "undefined" && chrome.runtime
      ? chrome
      : null;

const HEARTBEAT_INTERVAL_MS = 25000; // 25s strict invariant
const CONNECT_TIMEOUT_MS = 2500; // < 3s failover budget
const CIRCUIT_FAILURE_THRESHOLD = 3;
const CIRCUIT_COOLDOWN_MS = 30000;
const BACKOFF_BASE_MS = 500;
const BACKOFF_CAP_MS = 15000;
const LANG_CODE_TO_STR = { 0: "auto", 1: "en", 2: "ja", 3: "zh" };

const DEFAULT_CONFIG = {
  enabled: true,
  endpointUrl: "ws://127.0.0.1:8765/ws",
  discoveryUrl: "",
  apiToken: "dev-local-token",
  mode: "auto",
  srcLang: "auto",
  register: "auto",
  domain: "general",
  bilingual: false,
  fontSizePx: 22
};

function isLocalhostWs(url) {
  return typeof url === "string" && /^ws:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(url.trim());
}

function base64ToUint8(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

class Trans2VNWSManager {
  constructor() {
    this.config = { ...DEFAULT_CONFIG };
    this.wasmTranslator = new WasmTranslator();
    this.ports = new Set();

    this._ws = null;
    this._authenticated = false;
    this._connecting = false;
    this._activeEndpoint = null;
    this._lanes = ["nmt"];
    this._maxAsr = 0;
    this._lastLatencyMs = null;
    this._lastSeq = 0;

    // Endpoint discovery + circuit breaker state
    this._endpoints = [];
    this._discoveryExpiresAt = 0;
    this._circuitState = new Map(); // endpointUrl -> { failures, openUntil }
    this._reconnectAttempt = 0;
    this._reconnectTimer = null;
    this._heartbeatTimer = null;

    // Replay buffers for in-flight requests and session contexts
    this._pendingRequests = new Map(); // seq -> { frame, port, meta, createdAt }
    this._sessionContexts = new Map(); // sid -> ctx frame
    this._activeAudioPort = null;
  }

  async init() {
    await this._loadConfig();
    this._bindExtensionListeners();
    if (this.config.enabled) {
      this.connectWithFailover().catch(() => {});
    }
  }

  async _loadConfig() {
    if (!extApi || !extApi.storage || !extApi.storage.local) return;
    try {
      const saved = await new Promise((resolve) => {
        extApi.storage.local.get(Object.keys(DEFAULT_CONFIG), (res) => resolve(res || {}));
      });
      this.config = { ...DEFAULT_CONFIG, ...saved };
    } catch (_err) {
      // Keep defaults.
    }
  }

  _bindExtensionListeners() {
    if (!extApi || !extApi.runtime) return;

    if (extApi.runtime.onConnect) {
      extApi.runtime.onConnect.addListener((port) => {
        if (!port || port.name !== "trans2vn-content") return;
        this.ports.add(port);
        this._sendStatusToPort(port);

        port.onMessage.addListener((msg) => {
          this._handleContentMessage(port, msg).catch(() => {});
        });

        port.onDisconnect.addListener(() => {
          this.ports.delete(port);
          if (this._activeAudioPort === port) {
            this._activeAudioPort = null;
          }
        });
      });
    }

    if (extApi.runtime.onMessage) {
      extApi.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
        if (!msg || typeof msg !== "object") return false;

        if (msg.type === "GET_STATUS") {
          sendResponse(this.getStatusSnapshot());
          return false;
        }

        if (msg.type === "UPDATE_CONFIG") {
          this.config = { ...this.config, ...(msg.config || {}) };
          if (extApi.storage && extApi.storage.local) {
            extApi.storage.local.set(this.config);
          }
          this._discoveryExpiresAt = 0;
          this._broadcastToPorts({ type: "SETTINGS_UPDATED", settings: this.config });
          this.reconnectNow().then(() => sendResponse(this.getStatusSnapshot()));
          return true;
        }

        if (msg.type === "RECONNECT") {
          this._circuitState.clear();
          this._discoveryExpiresAt = 0;
          this.reconnectNow().then(() => sendResponse(this.getStatusSnapshot()));
          return true;
        }

        return false;
      });
    }
  }

  getStatusSnapshot() {
    const state = this._authenticated
      ? isLocalhostWs(this._activeEndpoint && this._activeEndpoint.url)
        ? "local"
        : "connected"
      : this._connecting
        ? "connecting"
        : "offline-wasm";

    return {
      state,
      endpointUrl: this._activeEndpoint ? this._activeEndpoint.url : "",
      endpointId: this._activeEndpoint ? this._activeEndpoint.id : "wasm-offline",
      lanes: this._authenticated ? this._lanes : ["nmt-wasm"],
      maxAsr: this._authenticated ? this._maxAsr : 0,
      latencyMs: this._lastLatencyMs,
      lastSeq: this._lastSeq,
      wasmStatus: this.wasmTranslator.getStatus()
    };
  }

  _sendStatusToPort(port) {
    const snap = this.getStatusSnapshot();
    const statusText =
      snap.state === "local"
        ? "Local Sidecar"
        : snap.state === "connected"
          ? snap.latencyMs !== null
            ? `${Math.round(snap.latencyMs)} ms • WS`
            : "WS Online"
          : snap.state === "connecting"
            ? "Connecting..."
            : "Offline WASM";

    try {
      port.postMessage({
        type: "WS_STATUS",
        statusText,
        transport: snap.state === "offline-wasm" ? "WASM" : snap.state === "local" ? "LOCAL" : "WS",
        endpointUrl: snap.endpointUrl,
        lanes: snap.lanes,
        maxAsr: snap.maxAsr,
        isError: false
      });
    } catch (_err) {
      // Ignore disconnected port.
    }
  }

  _broadcastToPorts(msg) {
    for (const port of this.ports) {
      try {
        port.postMessage(msg);
      } catch (_err) {
        this.ports.delete(port);
      }
    }
  }

  _broadcastStatus() {
    for (const port of this.ports) {
      this._sendStatusToPort(port);
    }
  }

  /**
   * Fetch and validate Cloudflare Workers KV endpoint registry (contracts/endpoints.schema.json).
   */
  async _resolveEndpoints() {
    const now = Date.now();
    if (this._endpoints.length && now < this._discoveryExpiresAt) {
      return this._endpoints;
    }

    const candidates = [];

    if (this.config.discoveryUrl && /^https?:\/\//i.test(this.config.discoveryUrl.trim())) {
      try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 2000);
        const resp = await fetch(this.config.discoveryUrl.trim(), {
          method: "GET",
          cache: "no-store",
          signal: controller.signal
        });
        clearTimeout(timer);
        if (resp.ok) {
          const data = await resp.json();
          if (data && Array.isArray(data.endpoints)) {
            const ttlSec = Math.max(10, Math.min(3600, Number(data.ttlSec) || 60));
            this._discoveryExpiresAt = now + ttlSec * 1000;
            for (const ep of data.endpoints) {
              if (!ep || ep.healthy === false || typeof ep.url !== "string" || !/^wss?:\/\//i.test(ep.url)) {
                continue;
              }
              candidates.push({
                id: String(ep.id || ep.url),
                url: ep.url.trim(),
                priority: Number(ep.priority) || 100,
                lanes: Array.isArray(ep.lanes) ? ep.lanes : ["nmt"],
                audioCodec: ep.audioCodec || (isLocalhostWs(ep.url) ? "pcm16" : "opus")
              });
            }
          }
        }
      } catch (_err) {
        // Fallback to manual endpointUrl below.
      }
    }

    if (this.config.endpointUrl && /^wss?:\/\//i.test(this.config.endpointUrl.trim())) {
      const manualUrl = this.config.endpointUrl.trim();
      if (!candidates.some((c) => c.url === manualUrl)) {
        candidates.push({
          id: isLocalhostWs(manualUrl) ? "local-sidecar" : "manual-ws",
          url: manualUrl,
          priority: 1,
          lanes: ["nmt", "asr"],
          audioCodec: isLocalhostWs(manualUrl) ? "pcm16" : "opus"
        });
      }
    }

    candidates.sort((a, b) => a.priority - b.priority);
    this._endpoints = candidates;
    return candidates;
  }

  _isCircuitOpen(url) {
    const st = this._circuitState.get(url);
    if (!st) return false;
    if (Date.now() < st.openUntil) return true;
    return false;
  }

  _recordEndpointFailure(url) {
    const st = this._circuitState.get(url) || { failures: 0, openUntil: 0 };
    st.failures += 1;
    if (st.failures >= CIRCUIT_FAILURE_THRESHOLD) {
      st.openUntil = Date.now() + CIRCUIT_COOLDOWN_MS;
    }
    this._circuitState.set(url, st);
  }

  _recordEndpointSuccess(url) {
    this._circuitState.delete(url);
  }

  async reconnectNow() {
    this._closeSocket();
    this._reconnectAttempt = 0;
    return this.connectWithFailover();
  }

  _closeSocket() {
    this._stopHeartbeat();
    if (this._reconnectTimer) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
    this._authenticated = false;
    this._connecting = false;
    if (this._ws) {
      try {
        this._ws.onopen = null;
        this._ws.onmessage = null;
        this._ws.onerror = null;
        this._ws.onclose = null;
        this._ws.close();
      } catch (_err) {
        // Ignore close errors.
      }
      this._ws = null;
    }
  }

  async connectWithFailover() {
    if (this._connecting || this._authenticated) return this._authenticated;
    this._connecting = true;
    this._broadcastStatus();

    const endpoints = await this._resolveEndpoints();
    for (const ep of endpoints) {
      if (this._isCircuitOpen(ep.url)) continue;
      const ok = await this._tryConnectEndpoint(ep);
      if (ok) {
        this._connecting = false;
        this._reconnectAttempt = 0;
        this._recordEndpointSuccess(ep.url);
        this._broadcastStatus();
        this._replaySessionsAndPending();
        return true;
      }
      this._recordEndpointFailure(ep.url);
    }

    this._connecting = false;
    this._activeEndpoint = null;
    this._broadcastStatus();
    this._scheduleReconnectWithJitter();
    return false;
  }

  _tryConnectEndpoint(ep) {
    return new Promise((resolve) => {
      let settled = false;
      const finish = (ok) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeoutId);
        resolve(ok);
      };

      let ws;
      try {
        ws = new WebSocket(ep.url);
        ws.binaryType = "arraybuffer";
      } catch (_err) {
        finish(false);
        return;
      }

      const timeoutId = setTimeout(() => {
        try {
          ws.close();
        } catch (_err) {
          // Ignore
        }
        finish(false);
      }, CONNECT_TIMEOUT_MS);

      ws.onopen = () => {
        // Auth handshake as first frame (never put token in URL)
        const authFrame = {
          t: "auth",
          k: this.config.apiToken || "dev-local-token",
          v: 1
        };
        try {
          ws.send(JSON.stringify(authFrame));
        } catch (_err) {
          finish(false);
        }
      };

      ws.onmessage = (ev) => {
        if (typeof ev.data !== "string") return;
        let frame;
        try {
          frame = JSON.parse(ev.data);
        } catch (_err) {
          return;
        }

        if (!this._authenticated && frame.t === "ok") {
          this._ws = ws;
          this._activeEndpoint = ep;
          this._authenticated = true;
          this._lanes = Array.isArray(frame.lanes) ? frame.lanes : ["nmt"];
          this._maxAsr = Number(frame.max_asr) || 0;
          this._attachRuntimeWsHandlers(ws);
          this._startHeartbeat();
          finish(true);
          return;
        }

        if (!this._authenticated && frame.t === "err") {
          try {
            ws.close();
          } catch (_err) {
            // Ignore
          }
          finish(false);
        }
      };

      ws.onerror = () => finish(false);
      ws.onclose = () => finish(false);
    });
  }

  _attachRuntimeWsHandlers(ws) {
    ws.onmessage = (ev) => this._handleServerFrame(ev.data);
    ws.onclose = () => {
      this._stopHeartbeat();
      this._authenticated = false;
      this._ws = null;
      this._broadcastStatus();
      this._scheduleReconnectWithJitter();
    };
    ws.onerror = () => {
      // Handled by onclose failover cycle.
    };
  }

  _startHeartbeat() {
    this._stopHeartbeat();
    this._heartbeatTimer = setInterval(() => {
      if (!this._ws || this._ws.readyState !== WebSocket.OPEN) return;
      try {
        this._ws.send(JSON.stringify({ t: "p", ts: Date.now() }));
      } catch (_err) {
        // Ignore transient send errors.
      }
    }, HEARTBEAT_INTERVAL_MS);
  }

  _stopHeartbeat() {
    if (this._heartbeatTimer) {
      clearInterval(this._heartbeatTimer);
      this._heartbeatTimer = null;
    }
  }

  _scheduleReconnectWithJitter() {
    if (this._reconnectTimer || !this.config.enabled) return;
    const exp = Math.min(BACKOFF_CAP_MS, BACKOFF_BASE_MS * Math.pow(2, this._reconnectAttempt));
    const jittered = Math.round(Math.random() * exp);
    this._reconnectAttempt = Math.min(this._reconnectAttempt + 1, 8);
    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      this.connectWithFailover().catch(() => {});
    }, Math.max(300, jittered));
  }

  _replaySessionsAndPending() {
    if (!this._ws || !this._authenticated || this._ws.readyState !== WebSocket.OPEN) return;
    for (const ctxFrame of this._sessionContexts.values()) {
      this._ws.send(JSON.stringify(ctxFrame));
    }
    const now = Date.now();
    for (const [seq, item] of this._pendingRequests.entries()) {
      if (now - item.createdAt > 15000) {
        this._pendingRequests.delete(seq);
        continue;
      }
      this._ws.send(JSON.stringify(item.frame));
    }
  }

  _nextSeq() {
    this._lastSeq = (this._lastSeq + 1) >>> 0;
    return this._lastSeq;
  }

  async _handleContentMessage(port, msg) {
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "CTX_INIT" && msg.sid) {
      const ctxFrame = {
        t: "ctx",
        sid: String(msg.sid).slice(0, 128),
        dom: msg.dom || this.config.domain || "general",
        reg: msg.reg || this.config.register || "auto"
      };
      if (Array.isArray(msg.gl) && msg.gl.length) {
        ctxFrame.gl = msg.gl.slice(0, 200);
      }
      this._sessionContexts.set(ctxFrame.sid, ctxFrame);
      if (this._ws && this._authenticated && this._ws.readyState === WebSocket.OPEN) {
        this._ws.send(JSON.stringify(ctxFrame));
      }
      return;
    }

    if (msg.type === "TRANSLATE_BATCH" && Array.isArray(msg.c) && msg.c.length) {
      // Strictly strip any extra fields — ONLY send [cueId, text] (never timestamps!)
      const sanitizedPairs = msg.c
        .slice(0, 128)
        .filter((pair) => Array.isArray(pair) && pair.length >= 2)
        .map((pair) => [Math.max(0, Math.round(Number(pair[0]) || 0)), String(pair[1] || "").slice(0, 2000)]);

      if (!sanitizedPairs.length) return;

      const seq = this._nextSeq();
      const frame = {
        t: "b",
        q: seq,
        l: Number.isInteger(msg.l) ? msg.l : 0,
        c: sanitizedPairs
      };
      if (msg.sid) frame.sid = String(msg.sid).slice(0, 128);

      if (this._ws && this._authenticated && this._ws.readyState === WebSocket.OPEN) {
        this._pendingRequests.set(seq, { frame, port, meta: { type: "batch" }, createdAt: Date.now() });
        this._ws.send(JSON.stringify(frame));
      } else {
        // Trigger background reconnect if server came online while offline fallback serves this batch
        if (this.config.enabled && !this._connecting) {
          this.connectWithFailover().catch(() => {});
        }
        // Automatic Mode A Offline Fallback -> Browser WASM INT8
        const res = await this.wasmTranslator.translateBatch(sanitizedPairs, {
          srcLang: LANG_CODE_TO_STR[frame.l] || "en",
          register: this.config.register || "auto"
        });
        this._lastLatencyMs = res.ms;
        try {
          port.postMessage({
            type: "TRANSLATE_BATCH_RESULT",
            q: seq,
            c: res.pairs,
            ms: res.ms,
            transport: "WASM"
          });
        } catch (_err) {
          // Port closed.
        }
      }
      return;
    }

    if (msg.type === "TRANSLATE_SINGLE" && msg.s) {
      const seq = this._nextSeq();
      const text = String(msg.s).slice(0, 2000);
      const frame = {
        t: "tr",
        q: seq,
        l: Number.isInteger(msg.l) ? msg.l : 0,
        s: text
      };
      if (msg.sid) frame.sid = String(msg.sid).slice(0, 128);
      if (msg.spk) frame.spk = msg.spk;

      if (this._ws && this._authenticated && this._ws.readyState === WebSocket.OPEN) {
        this._pendingRequests.set(seq, { frame, port, meta: { type: "single", s: text }, createdAt: Date.now() });
        this._ws.send(JSON.stringify(frame));
      } else {
        const res = await this.wasmTranslator.translate(text, {
          srcLang: LANG_CODE_TO_STR[frame.l] || "en",
          register: this.config.register || "auto"
        });
        this._lastLatencyMs = res.ms;
        try {
          port.postMessage({
            type: "TRANSLATE_SINGLE_RESULT",
            q: seq,
            s: text,
            o: res.text,
            ms: res.ms,
            transport: "WASM"
          });
        } catch (_err) {
          // Port closed.
        }
      }
      return;
    }

    if (msg.type === "AUDIO_FRAME" && msg.base64) {
      if (!this._ws || !this._authenticated || this._ws.readyState !== WebSocket.OPEN) {
        return;
      }
      const bytes = base64ToUint8(msg.base64);
      if (bytes.byteLength < 6) return;

      // Hard invariant: never transmit raw PCM16 (msg_type=3) over non-localhost Internet links
      const msgType = bytes[0];
      const epUrl = this._activeEndpoint ? this._activeEndpoint.url : "";
      if (msgType === 3 && !isLocalhostWs(epUrl)) {
        return;
      }
      this._activeAudioPort = port;
      this._ws.send(bytes.buffer);
    }
  }

  _handleServerFrame(rawData) {
    if (typeof rawData !== "string") return;
    let frame;
    try {
      frame = JSON.parse(rawData);
    } catch (_err) {
      return;
    }

    if (frame.t === "q") {
      if (typeof frame.ts === "number") {
        this._lastLatencyMs = Math.max(0, Date.now() - frame.ts);
      }
      return;
    }

    if (frame.t === "b") {
      const pending = this._pendingRequests.get(frame.q);
      this._pendingRequests.delete(frame.q);
      if (typeof frame.ms === "number") this._lastLatencyMs = frame.ms;
      if (pending && pending.port) {
        try {
          pending.port.postMessage({
            type: "TRANSLATE_BATCH_RESULT",
            q: frame.q,
            l: frame.l,
            c: frame.c,
            ms: frame.ms,
            transport: isLocalhostWs(this._activeEndpoint && this._activeEndpoint.url) ? "LOCAL" : "WS"
          });
        } catch (_err) {
          // Ignore closed port.
        }
      }
      return;
    }

    if (frame.t === "tr") {
      const pending = this._pendingRequests.get(frame.q);
      this._pendingRequests.delete(frame.q);
      if (typeof frame.ms === "number") this._lastLatencyMs = frame.ms;
      if (pending && pending.port) {
        try {
          pending.port.postMessage({
            type: "TRANSLATE_SINGLE_RESULT",
            q: frame.q,
            l: frame.l,
            s: pending.meta ? pending.meta.s : "",
            o: frame.o,
            ms: frame.ms,
            c: frame.c,
            transport: isLocalhostWs(this._activeEndpoint && this._activeEndpoint.url) ? "LOCAL" : "WS"
          });
        } catch (_err) {
          // Ignore closed port.
        }
      }
      return;
    }

    if (frame.t === "cap") {
      const targetPort = this._activeAudioPort || this.ports.values().next().value;
      if (targetPort) {
        try {
          targetPort.postMessage({
            type: "AUDIO_CAPTION_RESULT",
            q: frame.q,
            f: frame.f,
            l: frame.l,
            s: frame.s,
            o: frame.o,
            ams: frame.ams,
            nms: frame.nms,
            transport: "ASR"
          });
        } catch (_err) {
          // Ignore closed port.
        }
      }
      return;
    }

    if (frame.t === "err") {
      if (frame.q !== undefined) {
        this._pendingRequests.delete(frame.q);
      }
      this._broadcastToPorts({
        type: "WS_STATUS",
        statusText: `${frame.code}: ${frame.msg}`,
        isError: true
      });
    }
  }
}

export const wsManager = new Trans2VNWSManager();
if (extApi && extApi.runtime) {
  wsManager.init();
}

export { HEARTBEAT_INTERVAL_MS, CONNECT_TIMEOUT_MS, Trans2VNWSManager };
