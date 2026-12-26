/**
 * Trans2VN Dual Subtitle Renderer:
 * 1) Shadow DOM Overlay (normal playback & container fullscreen via automatic re-parenting
 *    into document.fullscreenElement / document.webkitFullscreenElement).
 * 2) Native HTML5 TextTrack + VTTCue (bare <video> fullscreen, Picture-in-Picture,
 *    and Safari iOS native fullscreen `webkitbeginfullscreen`).
 * 3) Pseudo-Fullscreen (100dvw x 100dvh + playsInline) for Safari iOS Live / Audio mode.
 *
 * Security invariant: Strictly uses DOM APIs (createElement + textContent), zero unsafe HTML injection.
 */
(function initTrans2VNOverlay(globalObj) {
  "use strict";

  const NATIVE_TRACK_LABEL = "Vietnamese (Trans2VN)";
  const HOST_ATTR = "data-trans2vn-own";
  const PSEUDO_FS_CLASS = "trans2vn-pseudo-fs-active";

  const OVERLAY_CSS = `
    :host {
      position: absolute;
      inset: 0;
      pointer-events: none;
      z-index: 2147483646;
      display: flex;
      flex-direction: column;
      justify-content: flex-end;
      align-items: center;
      padding: 0 4% 54px;
      box-sizing: border-box;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", sans-serif;
    }
    :host(.fixed-viewport) {
      position: fixed;
    }
    .t2vn-toolbar {
      position: absolute;
      top: 10px;
      right: 12px;
      display: flex;
      align-items: center;
      gap: 6px;
      pointer-events: auto;
      opacity: 0.72;
      transition: opacity 160ms ease;
    }
    .t2vn-toolbar:hover {
      opacity: 1;
    }
    .t2vn-badge {
      background: rgba(15, 23, 42, 0.78);
      color: #e2e8f0;
      border: 1px solid rgba(148, 163, 184, 0.35);
      border-radius: 999px;
      padding: 3px 9px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.2px;
      backdrop-filter: blur(6px);
    }
    .t2vn-badge.warn {
      background: rgba(153, 27, 27, 0.88);
      color: #fef2f2;
      border-color: rgba(248, 113, 113, 0.6);
    }
    .t2vn-btn {
      appearance: none;
      background: rgba(15, 23, 42, 0.78);
      color: #f8fafc;
      border: 1px solid rgba(148, 163, 184, 0.4);
      border-radius: 6px;
      padding: 3px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .t2vn-btn:hover {
      background: rgba(37, 99, 235, 0.85);
      border-color: rgba(147, 197, 253, 0.8);
    }
    .t2vn-cue-box {
      max-width: 86%;
      text-align: center;
      background: rgba(10, 12, 18, 0.78);
      color: #ffffff;
      border-radius: 10px;
      padding: 8px 16px;
      line-height: 1.42;
      text-shadow: 0 1px 3px rgba(0, 0, 0, 0.92);
      box-shadow: 0 4px 18px rgba(0, 0, 0, 0.35);
      display: none;
      flex-direction: column;
      gap: 4px;
    }
    .t2vn-cue-box.visible {
      display: flex;
    }
    .t2vn-src-line {
      font-size: 0.78em;
      color: #cbd5e1;
      opacity: 0.92;
      display: none;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .t2vn-src-line.visible {
      display: block;
    }
    .t2vn-tgt-line {
      font-weight: 600;
      color: #ffffff;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .t2vn-unstable-tail {
      color: #93c5fd;
      opacity: 0.76;
      font-style: italic;
    }
  `;

  const PSEUDO_FS_PAGE_CSS = `
    .${PSEUDO_FS_CLASS} {
      position: fixed !important;
      inset: 0 !important;
      width: 100dvw !important;
      height: 100dvh !important;
      max-width: 100dvw !important;
      max-height: 100dvh !important;
      z-index: 2147483645 !important;
      background: #000000 !important;
      margin: 0 !important;
      padding: 0 !important;
    }
    .${PSEUDO_FS_CLASS} video {
      width: 100% !important;
      height: 100% !important;
      object-fit: contain !important;
    }
  `;

  function ensurePseudoFsStyle() {
    if (typeof document === "undefined") return;
    if (document.getElementById("trans2vn-pseudo-fs-style")) return;
    const style = document.createElement("style");
    style.id = "trans2vn-pseudo-fs-style";
    style.setAttribute(HOST_ATTR, "1");
    style.textContent = PSEUDO_FS_PAGE_CSS;
    (document.head || document.documentElement).appendChild(style);
  }

  class SubtitleOverlay {
    constructor(options = {}) {
      this.bilingual = Boolean(options.bilingual);
      this.fontSizePx = Number(options.fontSizePx) || 22;
      this.visible = true;

      this._video = null;
      this._container = null;
      this._host = null;
      this._shadow = null;
      this._cueBox = null;
      this._srcLine = null;
      this._tgtCommitted = null;
      this._tgtUnstable = null;
      this._badge = null;
      this._pseudoFsBtn = null;

      this._nativeTrack = null;
      this._useNativeTrack = false;
      this._isPseudoFs = false;
      this._lastRendered = { src: "", tgt: "", unstable: "" };
      this._boundHandlers = {};
      this._resizeObserver = null;
      this._geometryRaf = null;
    }

    attach(videoElement) {
      if (!videoElement || typeof document === "undefined") return;
      if (this._video === videoElement && this._host) {
        this._syncParentContainer();
        this._syncOverlayGeometry();
        return;
      }
      this.detach();
      this._video = videoElement;

      // Enable inline playback for Safari iOS Pseudo-Fullscreen compatibility
      try {
        videoElement.playsInline = true;
        videoElement.setAttribute("playsinline", "");
        videoElement.setAttribute("webkit-playsinline", "");
      } catch (_err) {
        // Ignore read-only attributes.
      }

      this._buildShadowDom();
      this._syncParentContainer();
      this._syncOverlayGeometry();
      this._bindEvents();
    }

    _buildShadowDom() {
      const host = document.createElement("div");
      host.id = "trans2vn-overlay-host";
      host.setAttribute(HOST_ATTR, "1");

      const shadow = host.attachShadow({ mode: "open" });

      const styleEl = document.createElement("style");
      styleEl.textContent = OVERLAY_CSS;

      const toolbar = document.createElement("div");
      toolbar.className = "t2vn-toolbar";

      const badge = document.createElement("span");
      badge.className = "t2vn-badge";
      badge.textContent = "Trans2VN";

      const pseudoFsBtn = document.createElement("button");
      pseudoFsBtn.type = "button";
      pseudoFsBtn.className = "t2vn-btn";
      pseudoFsBtn.textContent = "Pseudo-FS";
      pseudoFsBtn.title = "Toggle Pseudo-Fullscreen (100dvw x 100dvh, keeps Shadow DOM subtitles on iOS)";
      pseudoFsBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.togglePseudoFullscreen();
      });

      toolbar.appendChild(badge);
      toolbar.appendChild(pseudoFsBtn);

      const cueBox = document.createElement("div");
      cueBox.className = "t2vn-cue-box";
      cueBox.style.fontSize = `${this.fontSizePx}px`;

      const srcLine = document.createElement("div");
      srcLine.className = "t2vn-src-line";

      const tgtLine = document.createElement("div");
      tgtLine.className = "t2vn-tgt-line";

      const tgtCommitted = document.createElement("span");
      tgtCommitted.className = "t2vn-committed";

      const tgtUnstable = document.createElement("span");
      tgtUnstable.className = "t2vn-unstable-tail";

      tgtLine.appendChild(tgtCommitted);
      tgtLine.appendChild(tgtUnstable);

      cueBox.appendChild(srcLine);
      cueBox.appendChild(tgtLine);

      shadow.appendChild(styleEl);
      shadow.appendChild(toolbar);
      shadow.appendChild(cueBox);

      this._host = host;
      this._shadow = shadow;
      this._cueBox = cueBox;
      this._srcLine = srcLine;
      this._tgtCommitted = tgtCommitted;
      this._tgtUnstable = tgtUnstable;
      this._badge = badge;
      this._pseudoFsBtn = pseudoFsBtn;
    }

    _getBestContainer() {
      if (!this._video) return document.body || document.documentElement;
      const fsEl = document.fullscreenElement || document.webkitFullscreenElement || null;
      if (fsEl && fsEl !== this._video) {
        return fsEl;
      }

      // Prefer known player containers that wrap the video with real non-zero layout boxes
      // (avoids collapsed height:0 wrappers such as YouTube's .html5-video-container).
      if (typeof this._video.closest === "function") {
        const knownPlayer = this._video.closest(
          "#movie_player, .html5-video-player, .bpx-player-video-area, [data-a-target='video-player'], .video-js"
        );
        if (knownPlayer && knownPlayer !== this._video && knownPlayer !== document.body) {
          return knownPlayer;
        }
      }

      const vRect = typeof this._video.getBoundingClientRect === "function" ? this._video.getBoundingClientRect() : null;
      const minW = vRect && vRect.width > 0 ? Math.max(120, vRect.width * 0.7) : 120;
      const minH = vRect && vRect.height > 0 ? Math.max(80, vRect.height * 0.7) : 80;

      let node = this._video.parentElement;
      let fallbackParent = null;
      for (let depth = 0; depth < 6 && node && node !== document.body && node !== document.documentElement; depth += 1) {
        if (!fallbackParent) fallbackParent = node;
        if (typeof node.getBoundingClientRect === "function") {
          const r = node.getBoundingClientRect();
          if (r.width >= minW && r.height >= minH) {
            return node;
          }
        }
        node = node.parentElement;
      }

      return fallbackParent || document.body || document.documentElement;
    }

    _syncParentContainer() {
      if (!this._host || !this._video) return;
      const target = this._getBestContainer();
      if (!target) return;

      if (target === document.body || target === document.documentElement) {
        this._host.classList.add("fixed-viewport");
      } else {
        this._host.classList.remove("fixed-viewport");
        try {
          const pos = globalObj.getComputedStyle(target).position;
          if (pos === "static") {
            target.style.position = "relative";
          }
        } catch (_err) {
          // Ignore style restrictions.
        }
      }

      if (this._host.parentNode !== target) {
        target.appendChild(this._host);
      }
      this._container = target;
    }

    _syncOverlayGeometry() {
      if (!this._host || !this._video || !this._container || this._useNativeTrack) return;
      if (typeof this._video.getBoundingClientRect !== "function") return;

      const vRect = this._video.getBoundingClientRect();
      if (vRect.width < 20 || vRect.height < 20) {
        return;
      }

      const isViewportFixed =
        this._container === document.body || this._container === document.documentElement;
      if (isViewportFixed) {
        this._host.classList.add("fixed-viewport");
        this._host.style.left = `${Math.round(vRect.left)}px`;
        this._host.style.top = `${Math.round(vRect.top)}px`;
        this._host.style.width = `${Math.round(vRect.width)}px`;
        this._host.style.height = `${Math.round(vRect.height)}px`;
        this._host.style.right = "auto";
        this._host.style.bottom = "auto";
        return;
      }

      const cRect =
        typeof this._container.getBoundingClientRect === "function"
          ? this._container.getBoundingClientRect()
          : null;
      if (!cRect || cRect.width < 20 || cRect.height < 20) {
        // Ancestor container is collapsed (height:0); pin overlay to the video's viewport rect.
        this._host.classList.add("fixed-viewport");
        this._host.style.left = `${Math.round(vRect.left)}px`;
        this._host.style.top = `${Math.round(vRect.top)}px`;
        this._host.style.width = `${Math.round(vRect.width)}px`;
        this._host.style.height = `${Math.round(vRect.height)}px`;
        this._host.style.right = "auto";
        this._host.style.bottom = "auto";
        return;
      }

      this._host.classList.remove("fixed-viewport");
      const relLeft = Math.round(vRect.left - cRect.left);
      const relTop = Math.round(vRect.top - cRect.top);
      this._host.style.left = `${relLeft}px`;
      this._host.style.top = `${relTop}px`;
      this._host.style.width = `${Math.round(vRect.width)}px`;
      this._host.style.height = `${Math.round(vRect.height)}px`;
      this._host.style.right = "auto";
      this._host.style.bottom = "auto";
    }

    _scheduleGeometrySync() {
      if (this._geometryRaf !== null) return;
      const raf = typeof globalObj.requestAnimationFrame === "function" ? globalObj.requestAnimationFrame : null;
      if (raf) {
        this._geometryRaf = raf(() => {
          this._geometryRaf = null;
          this._syncParentContainer();
          this._syncOverlayGeometry();
        });
      } else {
        this._syncParentContainer();
        this._syncOverlayGeometry();
      }
    }

    _ensureNativeTextTrack() {
      if (!this._video || typeof this._video.addTextTrack !== "function") {
        return null;
      }
      if (this._nativeTrack) {
        return this._nativeTrack;
      }
      // Reuse existing Trans2VN native track if present
      if (this._video.textTracks) {
        for (let i = 0; i < this._video.textTracks.length; i += 1) {
          const tr = this._video.textTracks[i];
          if (tr && tr.label === NATIVE_TRACK_LABEL) {
            this._nativeTrack = tr;
            break;
          }
        }
      }
      if (!this._nativeTrack) {
        this._nativeTrack = this._video.addTextTrack("subtitles", NATIVE_TRACK_LABEL, "vi");
      }
      return this._nativeTrack;
    }

    _setRendererMode(useNative) {
      this._useNativeTrack = Boolean(useNative);
      if (this._useNativeTrack) {
        const track = this._ensureNativeTextTrack();
        if (track) {
          track.mode = "showing";
        }
        if (this._host) {
          this._host.style.display = "none";
        }
        // Push currently displayed subtitle into native VTTCue immediately
        if (this._lastRendered.tgt) {
          this._pushNativeCue(this._lastRendered.tgt, this._lastRendered.src);
        }
      } else {
        if (this._nativeTrack) {
          this._nativeTrack.mode = "hidden";
          this._clearNativeCues();
        }
        if (this._host) {
          this._host.style.display = this.visible ? "flex" : "none";
        }
      }
    }

    _clearNativeCues() {
      if (!this._nativeTrack || !this._nativeTrack.cues) return;
      try {
        while (this._nativeTrack.cues.length > 0) {
          this._nativeTrack.removeCue(this._nativeTrack.cues[0]);
        }
      } catch (_err) {
        // Ignore WebKit cue removal quirks.
      }
    }

    _pushNativeCue(tgtText, srcText, startSec, endSec) {
      const track = this._ensureNativeTextTrack();
      if (!track || typeof globalObj.VTTCue !== "function") return;
      const now = this._video && Number.isFinite(this._video.currentTime) ? this._video.currentTime : 0;
      const s = Number.isFinite(startSec) ? Math.max(0, startSec) : Math.max(0, now - 0.1);
      const e = Number.isFinite(endSec) ? Math.max(s + 0.5, endSec) : s + 4.5;
      const combined = this.bilingual && srcText ? `${srcText}\n${tgtText}` : tgtText;
      if (!combined) {
        this._clearNativeCues();
        return;
      }
      this._clearNativeCues();
      try {
        const cue = new globalObj.VTTCue(s, e, combined);
        track.addCue(cue);
      } catch (_err) {
        // Ignore VTTCue constraint errors.
      }
    }

    _handleFullscreenChange() {
      const fsEl = document.fullscreenElement || document.webkitFullscreenElement || null;
      const isBareVideoFs = Boolean(fsEl && fsEl === this._video);
      const isPiP = Boolean(document.pictureInPictureElement && document.pictureInPictureElement === this._video);

      if (isBareVideoFs || isPiP) {
        this._setRendererMode(true);
      } else {
        this._setRendererMode(false);
        this._syncParentContainer();
        this._syncOverlayGeometry();
      }
    }

    _bindEvents() {
      const onFs = () => this._handleFullscreenChange();
      const onEnterPiP = () => this._setRendererMode(true);
      const onLeavePiP = () => this._handleFullscreenChange();
      const onWebkitBeginFs = () => this._setRendererMode(true);
      const onWebkitEndFs = () => this._handleFullscreenChange();
      const onLayoutChange = () => this._scheduleGeometrySync();

      document.addEventListener("fullscreenchange", onFs);
      document.addEventListener("webkitfullscreenchange", onFs);
      globalObj.addEventListener("resize", onLayoutChange, { passive: true });
      globalObj.addEventListener("scroll", onLayoutChange, { passive: true });
      if (this._video) {
        this._video.addEventListener("enterpictureinpicture", onEnterPiP);
        this._video.addEventListener("leavepictureinpicture", onLeavePiP);
        this._video.addEventListener("webkitbeginfullscreen", onWebkitBeginFs);
        this._video.addEventListener("webkitendfullscreen", onWebkitEndFs);
        this._video.addEventListener("loadedmetadata", onLayoutChange);
        this._video.addEventListener("playing", onLayoutChange);
      }

      if (typeof globalObj.ResizeObserver === "function" && this._video) {
        try {
          this._resizeObserver = new globalObj.ResizeObserver(onLayoutChange);
          this._resizeObserver.observe(this._video);
          if (this._container && this._container !== document.body && this._container !== document.documentElement) {
            this._resizeObserver.observe(this._container);
          }
        } catch (_err) {
          this._resizeObserver = null;
        }
      }

      this._boundHandlers = { onFs, onEnterPiP, onLeavePiP, onWebkitBeginFs, onWebkitEndFs, onLayoutChange };
    }

    togglePseudoFullscreen() {
      if (!this._video || typeof document === "undefined") return false;
      ensurePseudoFsStyle();
      const target =
        this._video.parentElement &&
        this._video.parentElement !== document.body &&
        this._video.parentElement !== document.documentElement
          ? this._video.parentElement
          : this._video;

      this._isPseudoFs = !this._isPseudoFs;
      if (this._isPseudoFs) {
        target.classList.add(PSEUDO_FS_CLASS);
        this._video.playsInline = true;
        this._setRendererMode(false);
        this._syncParentContainer();
        if (this._pseudoFsBtn) this._pseudoFsBtn.textContent = "Exit FS";
      } else {
        target.classList.remove(PSEUDO_FS_CLASS);
        this._syncParentContainer();
        if (this._pseudoFsBtn) this._pseudoFsBtn.textContent = "Pseudo-FS";
      }
      return this._isPseudoFs;
    }

    updateConfig(cfg = {}) {
      if (typeof cfg.bilingual === "boolean") {
        this.bilingual = cfg.bilingual;
      }
      if (typeof cfg.fontSizePx === "number" && cfg.fontSizePx >= 12 && cfg.fontSizePx <= 48) {
        this.fontSizePx = cfg.fontSizePx;
        if (this._cueBox) {
          this._cueBox.style.fontSize = `${this.fontSizePx}px`;
        }
      }
      if (typeof cfg.visible === "boolean") {
        this.visible = cfg.visible;
        if (this._host && !this._useNativeTrack) {
          this._host.style.display = this.visible ? "flex" : "none";
        }
      }
      this._syncParentContainer();
      this._syncOverlayGeometry();
      this._refreshDisplay();
    }

    setStatusBadge(text, isWarning = false) {
      if (!this._badge) return;
      this._badge.textContent = String(text || "Trans2VN");
      if (isWarning) {
        this._badge.classList.add("warn");
      } else {
        this._badge.classList.remove("warn");
      }
    }

    setLatencyBadge(ms, transportLabel = "WS") {
      const rounded = Number.isFinite(Number(ms)) ? Math.round(Number(ms)) : null;
      const label = rounded !== null ? `${rounded} ms • ${transportLabel}` : transportLabel;
      this.setStatusBadge(label, false);
    }

    render({ src = "", tgt = "", unstable = "", startMs = null, endMs = null } = {}) {
      this._lastRendered = {
        src: String(src || "").trim(),
        tgt: String(tgt || "").trim(),
        unstable: String(unstable || "").trim()
      };

      if (this._useNativeTrack) {
        const mergedTgt = [this._lastRendered.tgt, this._lastRendered.unstable].filter(Boolean).join(" ");
        const startSec = startMs !== null ? startMs / 1000 : undefined;
        const endSec = endMs !== null ? endMs / 1000 : undefined;
        this._pushNativeCue(mergedTgt, this._lastRendered.src, startSec, endSec);
        return;
      }

      this._syncParentContainer();
      this._syncOverlayGeometry();
      this._refreshDisplay();
    }

    _refreshDisplay() {
      if (!this._cueBox) return;
      const { src, tgt, unstable } = this._lastRendered;
      const hasContent = Boolean(tgt || unstable || (this.bilingual && src));

      if (!hasContent || !this.visible) {
        this._cueBox.classList.remove("visible");
        return;
      }

      if (this._srcLine) {
        if (this.bilingual && src) {
          this._srcLine.textContent = src;
          this._srcLine.classList.add("visible");
        } else {
          this._srcLine.textContent = "";
          this._srcLine.classList.remove("visible");
        }
      }

      if (this._tgtCommitted) {
        this._tgtCommitted.textContent = tgt;
      }
      if (this._tgtUnstable) {
        this._tgtUnstable.textContent = unstable ? (tgt ? ` ${unstable}` : unstable) : "";
      }

      this._cueBox.classList.add("visible");
    }

    clear() {
      this._lastRendered = { src: "", tgt: "", unstable: "" };
      if (this._cueBox) {
        this._cueBox.classList.remove("visible");
      }
      this._clearNativeCues();
    }

    detach() {
      const h = this._boundHandlers;
      if (typeof document !== "undefined" && h.onFs) {
        document.removeEventListener("fullscreenchange", h.onFs);
        document.removeEventListener("webkitfullscreenchange", h.onFs);
      }
      if (h.onLayoutChange) {
        globalObj.removeEventListener("resize", h.onLayoutChange);
        globalObj.removeEventListener("scroll", h.onLayoutChange);
      }
      if (this._resizeObserver) {
        try {
          this._resizeObserver.disconnect();
        } catch (_err) {
          // Ignore.
        }
        this._resizeObserver = null;
      }
      if (this._geometryRaf !== null && typeof globalObj.cancelAnimationFrame === "function") {
        globalObj.cancelAnimationFrame(this._geometryRaf);
        this._geometryRaf = null;
      }
      if (this._video && h.onEnterPiP) {
        this._video.removeEventListener("enterpictureinpicture", h.onEnterPiP);
        this._video.removeEventListener("leavepictureinpicture", h.onLeavePiP);
        this._video.removeEventListener("webkitbeginfullscreen", h.onWebkitBeginFs);
        this._video.removeEventListener("webkitendfullscreen", h.onWebkitEndFs);
        if (h.onLayoutChange) {
          this._video.removeEventListener("loadedmetadata", h.onLayoutChange);
          this._video.removeEventListener("playing", h.onLayoutChange);
        }
      }
      if (this._isPseudoFs) {
        this.togglePseudoFullscreen();
      }
      if (this._host && this._host.parentNode) {
        this._host.parentNode.removeChild(this._host);
      }
      this._clearNativeCues();
      this._nativeTrack = null;
      this._host = null;
      this._shadow = null;
      this._video = null;
      this._boundHandlers = {};
    }
  }

  const api = {
    NATIVE_TRACK_LABEL,
    HOST_ATTR,
    SubtitleOverlay
  };

  globalObj.Trans2VN = globalObj.Trans2VN || {};
  globalObj.Trans2VN.Overlay = api;

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
