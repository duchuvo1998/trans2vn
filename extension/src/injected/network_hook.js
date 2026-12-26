/**
 * Trans2VN MAIN-world network interceptor (document_start).
 *
 * Security & compatibility invariants:
 * - Hooks window.fetch and XMLHttpRequest passively without blocking media playback.
 * - Always clones fetch responses via response.clone().text() asynchronously.
 * - NEVER forwards raw subtitle URLs, PoTokens, signatures, or cookies to any server
 *   or even outside the MAIN world — only posts the subtitle text payload + sanitized hints.
 */
(function installTrans2VNNetworkHook() {
  "use strict";

  if (typeof window === "undefined") {
    return;
  }
  if (window.__TRANS2VN_NETWORK_HOOK_INSTALLED__) {
    return;
  }
  window.__TRANS2VN_NETWORK_HOOK_INSTALLED__ = true;

  const MESSAGE_SOURCE = "trans2vn-network-hook";
  const CONTENT_SOURCE = "trans2vn-content";
  const MAX_PAYLOAD_BYTES = 5 * 1024 * 1024; // 5 MB safety cap
  const MAX_REPLAY_BUFFER = 5;
  const recentPayloads = [];

  const markHookInstalled = () => {
    try {
      if (document.documentElement) {
        document.documentElement.setAttribute("data-trans2vn-hook", "1");
      }
    } catch (_err) {
      // Ignore restricted document contexts.
    }
  };

  markHookInstalled();
  if (typeof document !== "undefined" && !document.documentElement) {
    document.addEventListener("DOMContentLoaded", markHookInstalled, { once: true });
  }

  /**
   * Inspect a URL string locally to determine if it likely points to a subtitle resource.
   * Returns only sanitized metadata (never returns raw URL, query tokens, or cookies).
   */
  function inspectSubtitleUrl(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") {
      return null;
    }

    let parsed;
    try {
      parsed = new URL(rawUrl, window.location.href);
    } catch (_err) {
      return null;
    }

    const pathname = (parsed.pathname || "").toLowerCase();
    const host = (parsed.hostname || "").toLowerCase();
    const params = parsed.searchParams;
    const fmtParam = (params.get("fmt") || params.get("format") || "").toLowerCase();

    // Extract safe non-sensitive hints only (no pot, signature, expire, auth, cookie).
    const rawLang = (params.get("tlang") || params.get("lang") || "").toLowerCase().slice(0, 5);
    // Ignore already-Vietnamese subtitle tracks so we do not overwrite foreign tracks.
    if (rawLang === "vi" || rawLang.startsWith("vi-")) {
      return null;
    }
    let langHint = "auto";
    if (rawLang.startsWith("en")) langHint = "en";
    else if (rawLang.startsWith("ja") || rawLang.startsWith("jp")) langHint = "ja";
    else if (rawLang.startsWith("zh") || rawLang.startsWith("cmn")) langHint = "zh";

    const videoIdHint = (params.get("v") || params.get("bvid") || params.get("cid") || "")
      .replace(/[^a-zA-Z0-9_-]/g, "")
      .slice(0, 64);

    if (pathname.includes("/api/timedtext") || pathname.endsWith("/timedtext")) {
      let format = "json3";
      if (fmtParam === "vtt" || fmtParam === "webvtt") format = "vtt";
      else if (fmtParam === "ttml" || fmtParam === "srv1" || fmtParam === "srv2" || fmtParam === "srv3") format = "ttml";
      else if (fmtParam === "srt") format = "srt";
      return { format, langHint, videoIdHint };
    }

    if (host.includes("hdslb.com") || host.includes("bilibili.com")) {
      if (pathname.includes("subtitle") || pathname.endsWith(".bcc") || pathname.endsWith(".json")) {
        return { format: "bcc", langHint: langHint === "auto" ? "zh" : langHint, videoIdHint };
      }
    }

    if (pathname.endsWith(".vtt") || pathname.includes(".vtt?")) {
      return { format: "vtt", langHint, videoIdHint };
    }
    if (pathname.endsWith(".srt")) {
      return { format: "srt", langHint, videoIdHint };
    }
    if (pathname.endsWith(".ttml") || pathname.endsWith(".dfxp")) {
      return { format: "ttml", langHint, videoIdHint };
    }
    if (pathname.endsWith(".ass") || pathname.endsWith(".ssa")) {
      return { format: "ass", langHint, videoIdHint };
    }
    if (pathname.includes("subtitle") || pathname.includes("caption") || pathname.includes("timedtext")) {
      return { format: "auto", langHint, videoIdHint };
    }

    return null;
  }

  /**
   * Check Content-Type header for subtitle MIME types.
   */
  function inspectContentType(contentType) {
    if (!contentType || typeof contentType !== "string") {
      return null;
    }
    const ct = contentType.toLowerCase();
    if (ct.includes("text/vtt")) return { format: "vtt", langHint: "auto", videoIdHint: "" };
    if (ct.includes("application/x-subrip") || ct.includes("text/srt")) {
      return { format: "srt", langHint: "auto", videoIdHint: "" };
    }
    if (ct.includes("application/ttml+xml") || ct.includes("application/ttaf+xml")) {
      return { format: "ttml", langHint: "auto", videoIdHint: "" };
    }
    if (ct.includes("text/x-ssa") || ct.includes("text/x-ass")) {
      return { format: "ass", langHint: "auto", videoIdHint: "" };
    }
    return null;
  }

  /**
   * Verify payload actually looks like a supported subtitle track before forwarding.
   */
  function refineFormatFromBody(text, initialFormat) {
    if (!text || typeof text !== "string") {
      return null;
    }
    if (text.length > MAX_PAYLOAD_BYTES) {
      return null;
    }
    const head = text.replace(/^\uFEFF/, "").trimStart().slice(0, 512);
    if (!head) {
      return null;
    }

    if (head.startsWith("WEBVTT")) {
      return "vtt";
    }
    if (head.includes("[Events]") || head.includes("[Script Info]")) {
      return "ass";
    }
    if (head.startsWith("{")) {
      if (head.includes('"events"') || head.includes('"wireMagic"')) {
        return "json3";
      }
      if (head.includes('"body"') && (head.includes('"content"') || head.includes('"from"'))) {
        return "bcc";
      }
      return initialFormat === "json3" || initialFormat === "bcc" ? initialFormat : null;
    }
    if (head.startsWith("<")) {
      if (head.includes("<tt") || head.includes("<timedtext") || head.includes("<transcript")) {
        return "ttml";
      }
      return null;
    }
    if (/\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}/.test(head)) {
      return initialFormat === "vtt" ? "vtt" : "srt";
    }
    return null;
  }

  function emitSubtitlePayload(text, meta) {
    const resolvedFormat = refineFormatFromBody(text, meta ? meta.format : "auto");
    if (!resolvedFormat) {
      return;
    }
    const msg = {
      source: MESSAGE_SOURCE,
      type: "SUBTITLE_PAYLOAD",
      format: resolvedFormat,
      payload: text,
      langHint: (meta && meta.langHint) || "auto",
      videoIdHint: (meta && meta.videoIdHint) || "",
      receivedAt: Date.now()
    };
    recentPayloads.push(msg);
    if (recentPayloads.length > MAX_REPLAY_BUFFER) {
      recentPayloads.shift();
    }
    try {
      window.postMessage(msg, "*");
    } catch (_err) {
      // Never disrupt host page execution.
    }
  }

  // Replay buffered subtitle payloads captured at document_start once content script loads at document_idle.
  window.addEventListener("message", (ev) => {
    if (!ev || ev.source !== window || !ev.data || ev.data.source !== CONTENT_SOURCE) {
      return;
    }
    if (ev.data.type === "HOOK_READY" && recentPayloads.length > 0) {
      for (const buffered of recentPayloads) {
        try {
          window.postMessage(buffered, "*");
        } catch (_err) {
          // Ignore.
        }
      }
    }
  });

  // --- 1. Non-blocking window.fetch hook ---
  if (typeof window.fetch === "function") {
    const origFetch = window.fetch;
    window.fetch = function trans2vnFetch(input, init) {
      let urlStr = "";
      try {
        if (typeof input === "string") {
          urlStr = input;
        } else if (input && typeof input.url === "string") {
          urlStr = input.url;
        } else if (input instanceof URL) {
          urlStr = input.href;
        }
      } catch (_err) {
        urlStr = "";
      }

      const urlMeta = inspectSubtitleUrl(urlStr);
      const promise = origFetch.apply(this, arguments);

      try {
        promise.then(
          (response) => {
            if (!response || !response.ok || response.type === "opaque") {
              return;
            }
            const ct = response.headers ? response.headers.get("content-type") : "";
            const meta = urlMeta || inspectContentType(ct);
            if (!meta) {
              return;
            }
            // Non-blocking clone so the player's response body stream is never disturbed.
            const cloned = response.clone();
            cloned
              .text()
              .then((bodyText) => emitSubtitlePayload(bodyText, meta))
              .catch(() => {});
          },
          () => {}
        );
      } catch (_err) {
        // Ignore hook errors.
      }

      return promise;
    };
  }

  // --- 2. Non-blocking XMLHttpRequest hook ---
  if (typeof window.XMLHttpRequest === "function") {
    const xhrMetaMap = new WeakMap();
    const origOpen = XMLHttpRequest.prototype.open;
    const origSend = XMLHttpRequest.prototype.send;

    XMLHttpRequest.prototype.open = function trans2vnXhrOpen(method, url) {
      try {
        const urlStr = typeof url === "string" ? url : url ? String(url) : "";
        const meta = inspectSubtitleUrl(urlStr);
        if (meta) {
          xhrMetaMap.set(this, meta);
        } else {
          xhrMetaMap.delete(this);
        }
      } catch (_err) {
        // Ignore.
      }
      return origOpen.apply(this, arguments);
    };

    XMLHttpRequest.prototype.send = function trans2vnXhrSend() {
      const xhr = this;
      try {
        xhr.addEventListener(
          "load",
          function onTrans2vnXhrLoad() {
            try {
              if (xhr.status < 200 || xhr.status >= 300) {
                return;
              }
              const ct = xhr.getResponseHeader ? xhr.getResponseHeader("content-type") : "";
              const meta = xhrMetaMap.get(xhr) || inspectContentType(ct);
              if (!meta) {
                return;
              }
              let text = "";
              if (!xhr.responseType || xhr.responseType === "text") {
                text = xhr.responseText || "";
              } else if (xhr.responseType === "json" && xhr.response && typeof xhr.response === "object") {
                text = JSON.stringify(xhr.response);
              } else if (xhr.responseType === "arraybuffer" && xhr.response instanceof ArrayBuffer) {
                if (xhr.response.byteLength <= MAX_PAYLOAD_BYTES) {
                  text = new TextDecoder("utf-8").decode(xhr.response);
                }
              }
              if (text) {
                emitSubtitlePayload(text, meta);
              }
            } catch (_err) {
              // Passive listener must never throw.
            }
          },
          { once: true, passive: true }
        );
      } catch (_err) {
        // Ignore.
      }
      return origSend.apply(this, arguments);
    };
  }
})();
