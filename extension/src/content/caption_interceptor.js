/**
 * Trans2VN 4-Tier Subtitle & Audio Cascade Coordinator.
 *
 * Tier 1: HTML5 video.textTracks (sets source track mode = "hidden", NEVER suppresses cues).
 * Tier 2: MAIN-world network hook payloads (fetch/XHR response.clone().text()) + Safari script fallback.
 * Tier 3: DOM MutationObserver (YouTube Live, Google Meet, Zoom, Twitch, generic) with
 *         Prefix-Diff + LocalAgreement stabilization (ignores own Shadow DOM host).
 * Tier 4: AudioWorklet 16 kHz Mono + Client VAD + Opus capture.
 *
 * Handles SPA navigation (yt-navigate-finish), video.currentSrc change, seeked, ratechange, and ads.
 */
(function initTrans2VNCaptionInterceptor(globalObj) {
  "use strict";

  const extApi =
    typeof browser !== "undefined" && browser.runtime
      ? browser
      : typeof chrome !== "undefined" && chrome.runtime
        ? chrome
        : null;

  const MESSAGE_SOURCE = "trans2vn-network-hook";
  const CONTENT_SOURCE = "trans2vn-content";
  const OWN_ATTR = "data-trans2vn-own";
  const NATIVE_TRACK_LABEL = "Vietnamese (Trans2VN)";

  const DOM_CAPTION_SELECTORS = [
    ".ytp-caption-segment",
    ".caption-window .captions-text",
    "[jsname='tgaKEf']", // Google Meet live captions
    ".closed-captions-text",
    "[data-a-target='player-caption-line']", // Twitch
    ".vjs-text-track-cue"
  ];

  const DEFAULT_SETTINGS = {
    enabled: true,
    mode: "auto", // auto | caption | audio
    srcLang: "auto", // auto | en | ja | zh
    register: "auto",
    domain: "general",
    bilingual: false,
    fontSizePx: 22
  };

  /**
   * Prefix-Diff + LocalAgreement live caption stabilizer:
   * Prevents flickering live ASR captions from triggering redundant NMT requests.
   */
  class LiveCaptionStabilizer {
    constructor(options = {}) {
      this.commitDelayMs = options.commitDelayMs || 450;
      this.minAgreementObs = options.minAgreementObs || 2;
      this._committedText = "";
      this._lastRaw = "";
      this._candidatePrefix = "";
      this._agreementCount = 0;
      this._timer = null;
      this.onUpdate = typeof options.onUpdate === "function" ? options.onUpdate : () => {};
      this.onCommit = typeof options.onCommit === "function" ? options.onCommit : () => {};
    }

    reset() {
      this._committedText = "";
      this._lastRaw = "";
      this._candidatePrefix = "";
      this._agreementCount = 0;
      if (this._timer) {
        clearTimeout(this._timer);
        this._timer = null;
      }
    }

    _commonWordPrefix(a, b) {
      const wa = a.split(/\s+/).filter(Boolean);
      const wb = b.split(/\s+/).filter(Boolean);
      const common = [];
      const limit = Math.min(wa.length, wb.length);
      for (let i = 0; i < limit; i += 1) {
        if (wa[i] !== wb[i]) break;
        common.push(wa[i]);
      }
      return common.join(" ");
    }

    ingest(rawText) {
      const cleaned = String(rawText || "").replace(/\s+/g, " ").trim();
      if (!cleaned || cleaned === this._lastRaw) return;

      // Reset if a completely new utterance replaced the previous DOM caption
      if (this._committedText && !cleaned.startsWith(this._committedText)) {
        const overlap = this._commonWordPrefix(this._committedText, cleaned);
        if (!overlap) {
          this._committedText = "";
          this._candidatePrefix = "";
          this._agreementCount = 0;
        }
      }

      const common = this._lastRaw ? this._commonWordPrefix(this._lastRaw, cleaned) : "";
      this._lastRaw = cleaned;

      if (common && common.length > this._committedText.length) {
        if (common === this._candidatePrefix || common.startsWith(this._candidatePrefix)) {
          this._agreementCount += 1;
        } else {
          this._agreementCount = 1;
        }
        this._candidatePrefix = common;

        if (this._agreementCount >= this.minAgreementObs) {
          this._commitUpTo(common);
        }
      }

      const unstable = cleaned.slice(this._committedText.length).trim();
      this.onUpdate({ committed: this._committedText, unstable, raw: cleaned });

      if (this._timer) clearTimeout(this._timer);
      this._timer = setTimeout(() => {
        if (this._lastRaw && this._lastRaw.length > this._committedText.length) {
          this._commitUpTo(this._lastRaw);
        }
      }, this.commitDelayMs);
    }

    _commitUpTo(targetPrefix) {
      const delta = targetPrefix.slice(this._committedText.length).trim();
      if (!delta) return;
      this._committedText = targetPrefix;
      this._agreementCount = 0;
      this.onCommit(delta, this._committedText);
    }
  }

  /**
   * Safari fallback: if manifest world:"MAIN" did not inject network_hook.js,
   * inject it safely via <script src="..."> from web_accessible_resources.
   */
  function ensureMainWorldNetworkHook() {
    if (typeof document === "undefined") return;
    if (document.documentElement && document.documentElement.getAttribute("data-trans2vn-hook") === "1") {
      return;
    }
    if (!extApi || !extApi.runtime || typeof extApi.runtime.getURL !== "function") {
      return;
    }
    try {
      const script = document.createElement("script");
      script.src = extApi.runtime.getURL("src/injected/network_hook.js");
      script.async = false;
      script.setAttribute(OWN_ATTR, "1");
      script.onload = () => script.remove();
      script.onerror = () => script.remove();
      (document.head || document.documentElement).appendChild(script);
    } catch (_err) {
      // Ignore strict CSP pages where MAIN world manifest injection already handles it.
    }
  }

  function extractVideoId() {
    try {
      const u = new URL(globalObj.location.href);
      const ytId = u.searchParams.get("v");
      if (ytId) return `yt_${ytId}`;
      const bvid = /\/video\/(BV[a-zA-Z0-9]+)/.exec(u.pathname);
      if (bvid) return `bili_${bvid[1]}`;
      return `${u.hostname}_${u.pathname}`.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 80);
    } catch (_err) {
      return "video_default";
    }
  }

  function isAdPlaying() {
    if (typeof document === "undefined") return false;
    return Boolean(document.querySelector(".ad-showing, .ad-interrupting"));
  }

  class CaptionCascadeController {
    constructor() {
      const ns = globalObj.Trans2VN || {};
      this.parser = ns.SubtitleParser || null;
      this.timelineMod = ns.SubtitleTimeline || null;
      this.audioMod = ns.AudioCapture || null;
      this.overlayMod = ns.Overlay || null;

      this.settings = { ...DEFAULT_SETTINGS };
      this.activeTier = 0;
      this._video = null;
      this._lastSrc = "";
      this._sid = "";
      this._port = null;
      this._overlay = this.overlayMod ? new this.overlayMod.SubtitleOverlay() : null;
      this._timeline = this.timelineMod ? new this.timelineMod.SubtitleTimeline() : null;
      this._audioController = null;
      this._domObserver = null;
      this._videoScanObserver = null;
      this._audioFallbackTimer = null;
      this._lastLatencyMs = null;
      this._transportLabel = "WS";
      this._lastEndpointUrl = "";
      this._serverMaxAsr = null;
      this._liveTranslatedHistory = [];

      this._stabilizer = new LiveCaptionStabilizer({
        commitDelayMs: 450,
        onUpdate: ({ raw, unstable }) => {
          if (!this._overlay || !this.settings.enabled || isAdPlaying()) return;
          // Show live DOM text only as pending until current line's translation arrives (avoid stale old lines).
          if (this.activeTier === 3) {
            this._overlay.render({
              src: raw || unstable,
              tgt: "",
              unstable: unstable || raw
            });
          }
        },
        onCommit: (deltaText, fullCommitted) => {
          if (!this.settings.enabled || isAdPlaying()) return;
          if (this.activeTier === 3) {
            this._requestSingleTranslate(fullCommitted || deltaText);
          }
        }
      });
    }

    async init() {
      ensureMainWorldNetworkHook();
      await this._loadSettings();
      this._connectBackgroundPort();
      this._bindWindowListeners();
      // Ask MAIN-world network_hook.js to replay any subtitle payload captured at document_start.
      try {
        globalObj.postMessage({ source: CONTENT_SOURCE, type: "HOOK_READY" }, "*");
      } catch (_err) {
        // Ignore.
      }
      this._scanAndAttachVideo();
      this._startVideoDiscoveryObserver();
    }

    async _loadSettings() {
      if (!extApi || !extApi.storage || !extApi.storage.local) return;
      try {
        const saved = await new Promise((resolve) => {
          extApi.storage.local.get(Object.keys(DEFAULT_SETTINGS), (res) => resolve(res || {}));
        });
        this.settings = { ...DEFAULT_SETTINGS, ...saved };
        if (this._overlay) {
          this._overlay.updateConfig({
            bilingual: this.settings.bilingual,
            fontSizePx: this.settings.fontSizePx,
            visible: this.settings.enabled
          });
        }
      } catch (_err) {
        // Use defaults.
      }
    }

    _connectBackgroundPort() {
      if (!extApi || !extApi.runtime || typeof extApi.runtime.connect !== "function") return;
      try {
        this._port = extApi.runtime.connect({ name: "trans2vn-content" });
        this._port.onMessage.addListener((msg) => this._handleBackgroundMessage(msg));
        this._port.onDisconnect.addListener(() => {
          this._port = null;
          setTimeout(() => this._connectBackgroundPort(), 1500);
        });
      } catch (_err) {
        this._port = null;
      }
    }

    _postToBackground(payload) {
      if (!this._port) {
        this._connectBackgroundPort();
      }
      if (!this._port) return false;
      try {
        this._port.postMessage(payload);
        return true;
      } catch (_err) {
        return false;
      }
    }

    _handleBackgroundMessage(msg) {
      if (!msg || typeof msg !== "object") return;

      if (msg.type === "TRANSLATE_BATCH_RESULT") {
        if (this._timeline && Array.isArray(msg.c)) {
          this._timeline.applyTranslations(msg.c);
          this._renderCurrentTimelineCue();
        }
        if (typeof msg.ms === "number") {
          this._lastLatencyMs = msg.ms;
          this._transportLabel = msg.transport || "WS";
          if (this._overlay) this._overlay.setLatencyBadge(msg.ms, this._transportLabel);
        }
        this._dispatchNextBatches();
        return;
      }

      if (msg.type === "TRANSLATE_SINGLE_RESULT") {
        if (msg.o) {
          this._liveTranslatedHistory.push(msg.o);
          if (this._liveTranslatedHistory.length > 4) {
            this._liveTranslatedHistory.shift();
          }
          if (this._overlay && !isAdPlaying()) {
            this._overlay.render({
              src: msg.s || "",
              tgt: msg.o,
              unstable: ""
            });
          }
        }
        if (typeof msg.ms === "number" && this._overlay) {
          this._overlay.setLatencyBadge(msg.ms, msg.transport || "WS");
        }
        return;
      }

      if (msg.type === "AUDIO_CAPTION_RESULT") {
        // Ignore stale audio captions once Tier 1/2 synced subtitle tracks are active
        if (this.activeTier === 1 || this.activeTier === 2) {
          return;
        }
        if (this._overlay && !isAdPlaying()) {
          const isFinal = msg.f === 1;
          this._overlay.render({
            src: msg.s || "",
            tgt: isFinal ? msg.o || "" : "",
            unstable: isFinal ? "" : msg.o || msg.s || ""
          });
          const totalMs = (Number(msg.ams) || 0) + (Number(msg.nms) || 0);
          this._overlay.setLatencyBadge(totalMs, msg.transport || "ASR");
        }
        return;
      }

      if (msg.type === "WS_STATUS") {
        this._transportLabel = msg.transport || "WS";
        if (typeof msg.endpointUrl === "string" && msg.endpointUrl) {
          this._lastEndpointUrl = msg.endpointUrl;
        }
        if (typeof msg.maxAsr === "number") {
          this._serverMaxAsr = msg.maxAsr;
        }
        if (this._audioController && this._lastEndpointUrl) {
          this._audioController.setEndpointMode({
            endpointUrl: this._lastEndpointUrl,
            langCode: this._getLangCode()
          });
        }
        if (this._overlay && msg.statusText) {
          this._overlay.setStatusBadge(msg.statusText, Boolean(msg.isError));
        }
        return;
      }

      if (msg.type === "SETTINGS_UPDATED" && msg.settings) {
        const prevMode = this.settings.mode;
        this.settings = { ...this.settings, ...msg.settings };
        if (this._overlay) {
          this._overlay.updateConfig({
            bilingual: this.settings.bilingual,
            fontSizePx: this.settings.fontSizePx,
            visible: this.settings.enabled
          });
        }
        this._sendContextInit();
        if (this.settings.mode === "audio" && prevMode !== "audio") {
          this._activateAudioTier();
        } else if (this.settings.mode === "caption" && this._audioController) {
          this._audioController.stop();
        }
        return;
      }

      if (msg.type === "TOGGLE_PSEUDO_FS" && this._overlay) {
        this._overlay.togglePseudoFullscreen();
      }
    }

    _getLangCode() {
      const map = this.parser ? this.parser.LANG_TO_CODE : { auto: 0, en: 1, ja: 2, zh: 3 };
      return map[this.settings.srcLang] !== undefined ? map[this.settings.srcLang] : 0;
    }

    _sendContextInit() {
      if (!this._sid) {
        this._sid = `${extractVideoId()}_${Date.now().toString(36)}`;
      }
      this._postToBackground({
        type: "CTX_INIT",
        sid: this._sid,
        dom: this.settings.domain || "general",
        reg: this.settings.register || "auto"
      });
    }

    _bindWindowListeners() {
      // Tier 2: Receive subtitle payloads captured by MAIN-world network_hook.js
      globalObj.addEventListener("message", (ev) => {
        if (!ev || ev.source !== globalObj || !ev.data || ev.data.source !== MESSAGE_SOURCE) {
          return;
        }
        if (ev.data.type === "SUBTITLE_PAYLOAD" && ev.data.payload) {
          this._handleInterceptedSubtitlePayload(ev.data);
        }
      });

      // YouTube SPA & browser history navigation
      globalObj.addEventListener("yt-navigate-finish", () => this._handleNavigationReset());
      globalObj.addEventListener("popstate", () => this._handleNavigationReset());

      if (extApi && extApi.runtime && extApi.runtime.onMessage) {
        extApi.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
          if (msg && msg.type === "SETTINGS_UPDATED") {
            this._handleBackgroundMessage(msg);
            sendResponse({ ok: true });
          } else if (msg && msg.type === "TOGGLE_PSEUDO_FS") {
            const active = this._overlay ? this._overlay.togglePseudoFullscreen() : false;
            sendResponse({ ok: true, pseudoFullscreen: active });
          }
          return false;
        });
      }
    }

    _handleNavigationReset() {
      this._sid = `${extractVideoId()}_${Date.now().toString(36)}`;
      this._liveTranslatedHistory = [];
      this._stabilizer.reset();
      if (this._audioController && this._audioController.isRunning()) {
        this._audioController.stop();
      }
      if (this._timeline) this._timeline.reset({ videoId: extractVideoId() });
      if (this._overlay) this._overlay.clear();
      this.activeTier = 0;
      setTimeout(() => this._scanAndAttachVideo(), 300);
    }

    _startVideoDiscoveryObserver() {
      if (typeof MutationObserver !== "function" || typeof document === "undefined") return;
      this._videoScanObserver = new MutationObserver(() => {
        if (!this._video || !document.contains(this._video)) {
          this._scanAndAttachVideo();
        }
      });
      this._videoScanObserver.observe(document.documentElement || document.body, {
        childList: true,
        subtree: true
      });
    }

    _pickPrimaryVideo() {
      if (typeof document === "undefined") return null;
      const videos = Array.from(document.querySelectorAll("video"));
      if (!videos.length) return null;
      videos.sort((a, b) => {
        const ra = a.getBoundingClientRect();
        const rb = b.getBoundingClientRect();
        return rb.width * rb.height - ra.width * ra.height;
      });
      return videos[0];
    }

    _scanAndAttachVideo() {
      const video = this._pickPrimaryVideo();
      if (!video) return;

      const srcChanged = this._video === video && video.currentSrc && video.currentSrc !== this._lastSrc;
      if (this._video === video && !srcChanged) {
        return;
      }

      if (this._video !== video) {
        this._video = video;
        this._bindVideoEvents(video);
      }

      this._lastSrc = video.currentSrc || "";
      this._sid = `${extractVideoId()}_${Date.now().toString(36)}`;
      if (this._overlay) {
        this._overlay.attach(video);
      }
      this._sendContextInit();

      // Start 4-tier cascade
      if (this.settings.mode === "audio") {
        this._activateAudioTier();
      } else {
        this._probeTier1TextTracks(video);
        this._startTier3DomObserver();
        if (this.settings.mode === "auto") {
          this._scheduleTier4AudioFallback();
        }
      }
    }

    _bindVideoEvents(video) {
      video.addEventListener("timeupdate", () => {
        if (!this.settings.enabled || isAdPlaying()) {
          if (this._overlay) this._overlay.clear();
          return;
        }
        if (this._timeline && this._timeline.size > 0) {
          this._renderCurrentTimelineCue();
        }
      });

      video.addEventListener("seeked", () => {
        if (this._timeline && this._timeline.size > 0) {
          this._renderCurrentTimelineCue();
          this._dispatchNextBatches();
        }
      });

      video.addEventListener("ratechange", () => {
        if (this._timeline && this._timeline.size > 0) {
          this._renderCurrentTimelineCue();
        }
      });

      video.addEventListener("loadedmetadata", () => {
        if (video.currentSrc && video.currentSrc !== this._lastSrc) {
          this._lastSrc = video.currentSrc;
          this._handleNavigationReset();
        } else {
          this._probeTier1TextTracks(video);
        }
      });
    }

    /**
     * Tier 1: HTML5 video.textTracks.
     * Hard Invariant: Sets original source track mode = "hidden" (never suppresses browser cue updates).
     */
    _probeTier1TextTracks(video) {
      if (!video || !video.textTracks) return false;
      const tracks = video.textTracks;
      let attached = false;

      const bindTrack = (track) => {
        if (!track || track.label === NATIVE_TRACK_LABEL) return;
        if (track.kind !== "subtitles" && track.kind !== "captions") return;

        // Keep browser actively populating track.cues while hiding native rendering
        track.mode = "hidden";
        attached = true;

        const harvestTrackCues = () => {
          if (!track.cues || !track.cues.length || !this._timeline) return;
          const irCues = [];
          for (let i = 0; i < track.cues.length; i += 1) {
            const c = track.cues[i];
            const cleaned = this.parser ? this.parser.stripSubtitleNoise(c.text) : String(c.text || "").trim();
            if (!cleaned) continue;
            irCues.push({
              id: i,
              startMs: Math.round(c.startTime * 1000),
              endMs: Math.round(c.endTime * 1000),
              text: cleaned,
              isRolling: false,
              speaker: "N"
            });
          }
          if (irCues.length) {
            this.activeTier = 1;
            this._cancelAudioFallback();
            this._loadCuesIntoTimeline(irCues, track.language || this.settings.srcLang);
          }
        };

        track.addEventListener("cuechange", () => {
          if (this._timeline && this._timeline.size === 0 && track.cues && track.cues.length > 0) {
            harvestTrackCues();
            return;
          }
          if (track.activeCues && track.activeCues.length > 0 && this._timeline && this._timeline.size === 0) {
            const text = Array.from(track.activeCues)
              .map((c) => c.text || "")
              .join(" ")
              .trim();
            if (text) {
              this.activeTier = 1;
              this._cancelAudioFallback();
              this._requestSingleTranslate(text);
            }
          }
        });

        harvestTrackCues();
      };

      for (let i = 0; i < tracks.length; i += 1) {
        bindTrack(tracks[i]);
      }

      if (typeof tracks.addEventListener === "function") {
        tracks.addEventListener("addtrack", (ev) => {
          if (ev && ev.track) bindTrack(ev.track);
        });
      }

      return attached;
    }

    /**
     * Tier 2: Handle parsed subtitle payload captured by MAIN-world network_hook.js.
     */
    async _handleInterceptedSubtitlePayload(data) {
      if (!this.parser || !this._timeline || this.settings.mode === "audio") return;
      try {
        // Ignore hover-preview timedtext responses from other videos on the same page (e.g. YouTube watch page).
        const curVideoId = extractVideoId();
        if (
          data.videoIdHint &&
          curVideoId.startsWith("yt_") &&
          curVideoId !== `yt_${data.videoIdHint}`
        ) {
          return;
        }
        const ir = this.parser.parseSubtitle(data.payload, data.format || "auto", {
          videoId: data.videoIdHint ? `yt_${data.videoIdHint}` : curVideoId,
          srcLang: this.settings.srcLang !== "auto" ? this.settings.srcLang : data.langHint || "auto"
        });
        if (!ir || !ir.cues || !ir.cues.length) return;

        this.activeTier = 2;
        this._cancelAudioFallback();
        // Stop Tier 4 audio capture & Tier 3 stabilizer so synced captions are never overwritten.
        if (this._audioController && this._audioController.isRunning()) {
          this._audioController.stop();
        }
        this._stabilizer.reset();
        await this._loadCuesIntoTimeline(ir.cues, ir.srcLang, ir.videoId);
      } catch (_err) {
        // Ignore unparseable non-subtitle payloads.
      }
    }

    async _loadCuesIntoTimeline(cues, srcLang, videoId) {
      if (!this._timeline) return;
      if (this._audioController && this._audioController.isRunning()) {
        this._audioController.stop();
      }
      const resolvedLang = this.settings.srcLang !== "auto" ? this.settings.srcLang : srcLang || "auto";
      this._timeline.loadCues(cues, {
        videoId: videoId || extractVideoId(),
        srcLang: resolvedLang,
        register: this.settings.register || "auto"
      });
      await this._timeline.hydrateFromCache();
      this._renderCurrentTimelineCue();
      this._dispatchNextBatches();
    }

    _renderCurrentTimelineCue() {
      if (!this._video || !this._timeline || !this._overlay) return;
      if (!this.settings.enabled || isAdPlaying()) {
        this._overlay.clear();
        return;
      }
      const nowMs = Math.round((this._video.currentTime || 0) * 1000);
      const cue = this._timeline.getActiveCue(nowMs);
      if (!cue) {
        this._overlay.clear();
        return;
      }
      this._overlay.render({
        src: cue.src,
        tgt: cue.tgt || "",
        unstable: cue.tgt ? "" : cue.src,
        startMs: cue.startMs,
        endMs: cue.endMs
      });
    }

    _dispatchNextBatches() {
      if (!this._timeline || !this.settings.enabled) return;
      const nowMs = this._video ? Math.round((this._video.currentTime || 0) * 1000) : 0;
      const batches = this._timeline.getPriorityBatches(nowMs, {
        batchSize: 32,
        nearWindowMs: 60000,
        midWindowMs: 300000,
        markInflight: true
      });
      if (!batches.length) return;

      // Send up to 2 highest-priority batches concurrently (only [cueId, text], never timestamps)
      const toSend = batches.slice(0, 2);
      const langCode = this._getLangCode();
      for (const batch of toSend) {
        this._postToBackground({
          type: "TRANSLATE_BATCH",
          sid: this._sid,
          l: langCode,
          c: batch.pairs
        });
      }
    }

    _requestSingleTranslate(text) {
      const cleaned = this.parser ? this.parser.stripSubtitleNoise(text) : String(text || "").trim();
      if (!cleaned) return;
      this._postToBackground({
        type: "TRANSLATE_SINGLE",
        sid: this._sid,
        l: this._getLangCode(),
        s: cleaned
      });
    }

    /**
     * Tier 3: DOM MutationObserver for Live Captions (YouTube Live, Meet, Zoom, Twitch).
     * Strictly ignores mutations originating inside our own Shadow DOM host.
     */
    _startTier3DomObserver() {
      if (this._domObserver || typeof MutationObserver !== "function" || typeof document === "undefined") {
        return;
      }
      const root = document.body || document.documentElement;
      if (!root) return;

      this._domObserver = new MutationObserver((mutations) => {
        if (!this.settings.enabled || this.settings.mode === "audio" || this.activeTier === 1 || this.activeTier === 2) {
          return;
        }
        let hasExternalChange = false;
        for (const m of mutations) {
          const target = m.target;
          if (target && target.nodeType === 1 && target.closest && target.closest(`[${OWN_ATTR}="1"]`)) {
            continue;
          }
          hasExternalChange = true;
          break;
        }
        if (!hasExternalChange) return;

        for (const selector of DOM_CAPTION_SELECTORS) {
          const nodes = document.querySelectorAll(selector);
          if (!nodes.length) continue;
          const parts = [];
          for (const node of nodes) {
            if (node.closest && node.closest(`[${OWN_ATTR}="1"]`)) continue;
            const txt = (node.textContent || "").trim();
            if (txt) parts.push(txt);
          }
          const combined = parts.join(" ").trim();
          if (combined) {
            this.activeTier = 3;
            this._cancelAudioFallback();
            this._stabilizer.ingest(combined);
            return;
          }
        }
      });

      this._domObserver.observe(root, {
        childList: true,
        characterData: true,
        subtree: true
      });
    }

    /**
     * Tier 4: AudioWorklet fallback when no captions are detected after playback starts.
     */
    _scheduleTier4AudioFallback() {
      this._cancelAudioFallback();
      this._audioFallbackTimer = setTimeout(() => {
        if (!this.settings.enabled || this.settings.mode !== "auto") return;
        if (this.activeTier === 0 && this._video && !this._video.paused) {
          this._activateAudioTier();
        }
      }, 6000);
    }

    _cancelAudioFallback() {
      if (this._audioFallbackTimer) {
        clearTimeout(this._audioFallbackTimer);
        this._audioFallbackTimer = null;
      }
    }

    async _activateAudioTier() {
      if (!this.audioMod || !this._video) return;
      // Do not stream audio when the connected server has no real ASR model loaded (maxAsr === 0).
      if (this._serverMaxAsr === 0) {
        if (this._overlay) {
          this._overlay.setStatusBadge("Turn on CC (No ASR)", false);
        }
        return;
      }
      if (!this._audioController) {
        this._audioController = new this.audioMod.AudioCaptureController({
          langCode: this._getLangCode(),
          allowPcm16Local: this.audioMod.isLocalhostEndpoint(this._lastEndpointUrl),
          onFrame: (_bytes, meta) => {
            this._postToBackground({
              type: "AUDIO_FRAME",
              sid: this._sid,
              base64: meta.base64,
              msgType: meta.msgType
            });
          },
          onDrmSilence: (durationMs) => {
            if (this._overlay) {
              this._overlay.setStatusBadge(
                `Silent audio (${Math.round(durationMs / 1000)}s — DRM/CORS)`,
                true
              );
            }
          },
          onError: (errText) => {
            if (this._overlay) {
              this._overlay.setStatusBadge(errText, true);
            }
          }
        });
      } else if (this._lastEndpointUrl) {
        this._audioController.setEndpointMode({
          endpointUrl: this._lastEndpointUrl,
          langCode: this._getLangCode()
        });
      }
      const started = await this._audioController.start(this._video);
      if (started) {
        this.activeTier = 4;
        if (this._overlay) {
          this._overlay.setStatusBadge("Audio ASR", false);
        }
      }
    }
  }

  // Auto-boot in browser content script context
  if (typeof window !== "undefined" && typeof document !== "undefined") {
    const controller = new CaptionCascadeController();
    globalObj.Trans2VN = globalObj.Trans2VN || {};
    globalObj.Trans2VN.CaptionInterceptor = controller;
    controller.init();
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      LiveCaptionStabilizer,
      CaptionCascadeController,
      DOM_CAPTION_SELECTORS
    };
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
