/**
 * Trans2VN Canonical Caption IR Parsers & Clause Merging (JS mirror of src/trans2vn/data/subtitle_parser.py).
 *
 * Supports:
 * - WebVTT (including HLS X-TIMESTAMP-MAP offset)
 * - SRT (SubRip)
 * - YouTube json3 (with rolling ASR prefix & overlap deduplication)
 * - Bilibili BCC JSON
 * - TTML / DFXP (respecting ttp:tickRate)
 * - ASS / SSA
 * - Clause Merging + proportional word-boundary split + WebVTT serializer
 * - Fast Unicode-range language detection (EN / JA / ZH)
 */
(function initTrans2VNSubtitleParser(globalObj) {
  "use strict";

  const RE_VTT_TS =
    /(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})/;
  const RE_HLS_TS_MAP =
    /X-TIMESTAMP-MAP\s*=\s*.*?(?:LOCAL:(\d{2}:\d{2}:\d{2}\.\d{3})).*?(?:MPEGTS:(\d+))|X-TIMESTAMP-MAP\s*=\s*.*?(?:MPEGTS:(\d+)).*?(?:LOCAL:(\d{2}:\d{2}:\d{2}\.\d{3}))/i;
  const RE_ASS_TIME = /(\d+):(\d{2}):(\d{2})\.(\d{2,3})/;
  const RE_SPEAKER_DASH = /^\s*[-–—]\s*/;
  const SENTENCE_END_CHARS = new Set([".", "?", "!", "。", "？", "！", "…", '"', "'", "」", "』", "”"]);

  const LANG_TO_CODE = { auto: 0, en: 1, ja: 2, zh: 3 };
  const CODE_TO_LANG = { 0: "auto", 1: "en", 2: "ja", 3: "zh" };

  function normalizeVietnameseNfc(text) {
    if (!text) return "";
    return String(text).normalize("NFC");
  }

  function stripSubtitleNoise(raw) {
    if (!raw) return "";
    let text = String(raw);
    // Strip ASS override tags {...}
    text = text.replace(/\{[^}]*\}/g, " ");
    // Replace ASS hard/soft line breaks
    text = text.replace(/\\[Nnh]/g, " ");
    // Strip HTML / WebVTT tags
    text = text.replace(/<[^>]+>/g, " ");
    // Strip bracketed sound effects e.g. [Music], (Applause), 【BGM】
    text = text.replace(/\[[^\]]{1,40}\]|\([^)]{1,40}\)|【[^】]{1,40}】/g, (m) => {
      const lower = m.toLowerCase();
      if (
        /music|applause|laughter|laugh|cheer|bgm|sfx|sound|sigh|gasp|cough|silence|音楽|拍手|笑|音乐|掌声/.test(
          lower
        )
      ) {
        return " ";
      }
      return m;
    });
    // Strip musical notes
    text = text.replace(/[♪♫♬♩]+/g, " ");
    // Collapse whitespace and normalize NFC
    text = text.replace(/\s+/g, " ").trim();
    return normalizeVietnameseNfc(text);
  }

  function detectLang(text, defaultLang = "en") {
    if (!text) return defaultLang;
    let cjkCount = 0;
    let latinCount = 0;

    for (let i = 0; i < text.length; i += 1) {
      const cp = text.charCodeAt(i);
      if ((cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x31f0 && cp <= 0x31ff) || (cp >= 0xff66 && cp <= 0xff9f)) {
        return "ja";
      }
      if ((cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf)) {
        cjkCount += 1;
      } else if ((cp >= 0x0041 && cp <= 0x005a) || (cp >= 0x0061 && cp <= 0x007a)) {
        latinCount += 1;
      }
    }

    if (cjkCount > 0 && cjkCount >= latinCount * 0.25) return "zh";
    if (latinCount > 0) return "en";
    return defaultLang;
  }

  function hmsToMs(h, m, s, ms) {
    const hours = h ? parseInt(h, 10) : 0;
    const millis = parseInt(String(ms).padEnd(3, "0").slice(0, 3), 10);
    return (hours * 3600 + parseInt(m, 10) * 60 + parseInt(s, 10)) * 1000 + millis;
  }

  function parseLocalTsMs(ts) {
    const [h, m, rest] = ts.split(":");
    const [s, ms] = rest.split(".");
    return hmsToMs(h, m, s, ms);
  }

  function formatVttMs(ms) {
    const safe = Math.max(0, Math.round(ms));
    const hours = Math.floor(safe / 3600000);
    const rem1 = safe % 3600000;
    const minutes = Math.floor(rem1 / 60000);
    const rem2 = rem1 % 60000;
    const seconds = Math.floor(rem2 / 1000);
    const millis = rem2 % 1000;
    const p2 = (n) => String(n).padStart(2, "0");
    const p3 = (n) => String(n).padStart(3, "0");
    return `${p2(hours)}:${p2(minutes)}:${p2(seconds)}.${p3(millis)}`;
  }

  function detectSpeaker(rawText, toggleState) {
    if (RE_SPEAKER_DASH.test(rawText)) {
      toggleState.last = toggleState.last === "A" ? "B" : "A";
      return {
        speaker: toggleState.last,
        body: rawText.replace(RE_SPEAKER_DASH, "").trim()
      };
    }
    return { speaker: "N", body: rawText };
  }

  function makeCue(id, startMs, endMs, text, isRolling = false, speaker = "N") {
    return {
      id,
      startMs: Math.max(0, Math.round(startMs)),
      endMs: Math.max(Math.max(0, Math.round(startMs)), Math.round(endMs)),
      text,
      isRolling: Boolean(isRolling),
      speaker: speaker || "N"
    };
  }

  function parseVtt(content, options = {}) {
    if (!content) return [];
    const text = String(content).replace(/^\uFEFF/, "").replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    const hlsBaseMpegts =
      options && options.hlsBaseMpegts !== undefined && options.hlsBaseMpegts !== null
        ? Number(options.hlsBaseMpegts)
        : null;

    let offsetMs = 0;
    if (hlsBaseMpegts !== null && Number.isFinite(hlsBaseMpegts)) {
      const mMap = RE_HLS_TS_MAP.exec(text);
      if (mMap) {
        const localStr = mMap[1] || mMap[4];
        const mpegtsStr = mMap[2] || mMap[3];
        if (localStr && mpegtsStr) {
          const localMs = parseLocalTsMs(localStr);
          const mpegtsMs = Math.round((Number(mpegtsStr) - hlsBaseMpegts) / 90.0);
          offsetMs = mpegtsMs - localMs;
        }
      }
    }

    const cues = [];
    const blocks = text.split(/\n{2,}/);
    const speakerToggle = { last: "B" };
    let cueId = 0;

    for (const block of blocks) {
      const lines = block
        .split("\n")
        .map((ln) => ln.trim())
        .filter(Boolean);
      if (!lines.length) continue;

      const first = lines[0].toUpperCase();
      if (
        first.startsWith("WEBVTT") ||
        first.startsWith("NOTE") ||
        first.startsWith("STYLE") ||
        first.startsWith("REGION") ||
        first.startsWith("X-TIMESTAMP-MAP")
      ) {
        continue;
      }

      let tsIdx = -1;
      let tsMatch = null;
      const limit = Math.min(2, lines.length);
      for (let idx = 0; idx < limit; idx += 1) {
        const m = RE_VTT_TS.exec(lines[idx]);
        if (m) {
          tsIdx = idx;
          tsMatch = m;
          break;
        }
      }
      if (!tsMatch) continue;

      const startMs = Math.max(0, hmsToMs(tsMatch[1], tsMatch[2], tsMatch[3], tsMatch[4]) + offsetMs);
      const endMs = Math.max(startMs, hmsToMs(tsMatch[5], tsMatch[6], tsMatch[7], tsMatch[8]) + offsetMs);
      const rawBody = lines.slice(tsIdx + 1).join(" ");
      const { speaker, body } = detectSpeaker(rawBody, speakerToggle);
      const cleaned = stripSubtitleNoise(body);
      if (cleaned) {
        cues.push(makeCue(cueId, startMs, endMs, cleaned, false, speaker));
        cueId += 1;
      }
    }
    return cues;
  }

  function parseSrt(content) {
    return parseVtt(content);
  }

  function parseYoutubeJson3(payload) {
    const data = typeof payload === "string" ? JSON.parse(payload) : payload;
    const events = data && Array.isArray(data.events) ? data.events : [];

    const rawCues = [];
    let cueId = 0;
    for (const ev of events) {
      if (!ev || !Array.isArray(ev.segs) || !ev.segs.length) continue;
      const joined = ev.segs.map((seg) => (seg && seg.utf8 ? String(seg.utf8) : "")).join("");
      const cleaned = stripSubtitleNoise(joined);
      if (!cleaned) continue;

      const startMs = Number.isFinite(Number(ev.tStartMs)) ? Math.round(Number(ev.tStartMs)) : 0;
      const durMs = Number.isFinite(Number(ev.dDurationMs)) ? Math.round(Number(ev.dDurationMs)) : 2500;
      const endMs = Math.max(startMs, startMs + durMs);
      const isRolling = Boolean(ev.aAppend || (ev.wWinId !== undefined && ev.wWinId !== null));
      rawCues.push(makeCue(cueId, startMs, endMs, cleaned, isRolling, "N"));
      cueId += 1;
    }

    // Deduplicate overlapping YouTube rolling ASR cues
    const deduped = [];
    for (let cue of rawCues) {
      if (deduped.length) {
        const prev = deduped[deduped.length - 1];
        if (cue.text === prev.text && cue.startMs <= prev.endMs + 300) {
          prev.endMs = Math.max(prev.endMs, cue.endMs);
          continue;
        }
        if (cue.isRolling && cue.text.startsWith(prev.text) && cue.text.length > prev.text.length) {
          const tail = cue.text.slice(prev.text.length).trim();
          if (tail) {
            cue = makeCue(cue.id, cue.startMs, cue.endMs, tail, true, cue.speaker);
          } else {
            continue;
          }
        }
      }
      deduped.push(cue);
    }

    for (let i = 0; i < deduped.length; i += 1) {
      deduped[i].id = i;
    }
    return deduped;
  }

  function parseBilibiliBcc(payload) {
    const data = typeof payload === "string" ? JSON.parse(payload) : payload;
    const body = data && Array.isArray(data.body) ? data.body : [];
    const cues = [];
    for (const item of body) {
      if (!item) continue;
      const cleaned = stripSubtitleNoise(String(item.content || ""));
      if (!cleaned) continue;
      const startMs = Math.round(Number(item.from || 0) * 1000);
      const endMs = Math.max(startMs, Math.round(Number(item.to || 0) * 1000));
      cues.push(makeCue(cues.length, startMs, endMs, cleaned, false, "N"));
    }
    return cues;
  }

  function decodeXmlEntities(str) {
    return str
      .replace(/&#x([0-9a-fA-F]+);/g, (_m, hex) => String.fromCodePoint(parseInt(hex, 16)))
      .replace(/&#(\d+);/g, (_m, dec) => String.fromCodePoint(parseInt(dec, 10)))
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&quot;/g, '"')
      .replace(/&apos;/g, "'")
      .replace(/&amp;/g, "&");
  }

  function parseTtmlTime(val, tickRate) {
    const trimmed = String(val || "").trim();
    if (!trimmed) return 0;
    if (trimmed.endsWith("t")) {
      return Math.round((parseFloat(trimmed.slice(0, -1)) / tickRate) * 1000);
    }
    if (trimmed.endsWith("ms")) {
      return Math.round(parseFloat(trimmed.slice(0, -2)));
    }
    if (trimmed.endsWith("s")) {
      return Math.round(parseFloat(trimmed.slice(0, -1)) * 1000);
    }
    const m = RE_VTT_TS.exec(`${trimmed} --> ${trimmed}`);
    if (m) {
      return hmsToMs(m[1], m[2], m[3], m[4]);
    }
    const parts = trimmed.split(":");
    if (parts.length === 3) {
      const secPart = parts[2].replace(",", ".");
      return Math.round((parseInt(parts[0], 10) * 3600 + parseInt(parts[1], 10) * 60 + parseFloat(secPart)) * 1000);
    }
    return 0;
  }

  function parseTtml(content) {
    if (!content) return [];
    const text = String(content).replace(/^\uFEFF/, "");
    let tickRate = 10000000;
    const tickMatch = /tickRate\s*=\s*["']([^"']+)["']/i.exec(text);
    if (tickMatch) {
      const parsedRate = parseFloat(tickMatch[1]);
      if (Number.isFinite(parsedRate) && parsedRate > 0) {
        tickRate = parsedRate;
      }
    }

    const cues = [];
    // Matches both TTML <p begin="..." end="..."> and YouTube XML <text start="..." dur="...">
    const pRegex = /<(?:[a-zA-Z0-9_-]+:)?(?:p|text)\b([^>]*)>([\s\S]*?)<\/(?:[a-zA-Z0-9_-]+:)?(?:p|text)>/gi;
    let m;
    while ((m = pRegex.exec(text)) !== null) {
      const attrs = m[1] || "";
      const inner = m[2] || "";
      const getAttr = (name) => {
        const am = new RegExp(`\\b${name}\\s*=\\s*["']([^"']+)["']`, "i").exec(attrs);
        return am ? am[1] : null;
      };
      const begin = getAttr("begin") || getAttr("start") || getAttr("t");
      if (!begin) continue;
      const end = getAttr("end");
      const dur = getAttr("dur") || getAttr("d");

      const isSrv3Ms = !getAttr("begin") && !getAttr("start") && Boolean(getAttr("t")) && /^\d+(\.\d+)?$/.test(begin);
      const isStartSecOnly = !getAttr("begin") && Boolean(getAttr("start")) && /^\d+(\.\d+)?$/.test(begin);
      const startMs = isSrv3Ms
        ? Math.round(parseFloat(begin))
        : isStartSecOnly
          ? Math.round(parseFloat(begin) * 1000)
          : parseTtmlTime(begin, tickRate);
      let endMs;
      if (end) {
        endMs = parseTtmlTime(end, tickRate);
      } else if (dur) {
        let durMs;
        if (isSrv3Ms && /^\d+(\.\d+)?$/.test(dur)) {
          durMs = Math.round(parseFloat(dur));
        } else if (/^\d+(\.\d+)?$/.test(dur)) {
          durMs = Math.round(parseFloat(dur) * 1000);
        } else {
          durMs = parseTtmlTime(dur, tickRate);
        }
        endMs = startMs + durMs;
      } else {
        endMs = startMs + 2500;
      }

      const rawText = decodeXmlEntities(inner.replace(/<br\s*\/?>/gi, " ").replace(/<[^>]+>/g, " "));
      const cleaned = stripSubtitleNoise(rawText);
      if (cleaned) {
        cues.push(makeCue(cues.length, startMs, Math.max(startMs, endMs), cleaned, false, "N"));
      }
    }
    return cues;
  }

  function parseAssTime(val) {
    const m = RE_ASS_TIME.exec(String(val || "").trim());
    if (!m) return 0;
    const h = parseInt(m[1], 10);
    const mn = parseInt(m[2], 10);
    const s = parseInt(m[3], 10);
    const cs = m[4];
    const ms = cs.length === 2 ? parseInt(cs, 10) * 10 : parseInt(cs, 10);
    return (h * 3600 + mn * 60 + s) * 1000 + ms;
  }

  function parseAss(content) {
    if (!content) return [];
    const text = String(content).replace(/^\uFEFF/, "").replace(/\r\n/g, "\n");
    const cues = [];
    let inEvents = false;
    let fieldOrder = [];

    for (const line of text.split("\n")) {
      const stripped = line.trim();
      if (!stripped) continue;
      if (stripped.startsWith("[")) {
        inEvents = stripped.toLowerCase() === "[events]";
        continue;
      }
      if (!inEvents) continue;

      if (stripped.toLowerCase().startsWith("format:")) {
        fieldOrder = stripped
          .slice(stripped.indexOf(":") + 1)
          .split(",")
          .map((f) => f.trim().toLowerCase());
        continue;
      }

      if (stripped.toLowerCase().startsWith("dialogue:")) {
        const raw = stripped.slice(stripped.indexOf(":") + 1).trimStart();
        const numFields = fieldOrder.length || 10;
        const parts = [];
        let cursor = 0;
        for (let i = 0; i < numFields - 1; i += 1) {
          const commaIdx = raw.indexOf(",", cursor);
          if (commaIdx === -1) break;
          parts.push(raw.slice(cursor, commaIdx));
          cursor = commaIdx + 1;
        }
        parts.push(raw.slice(cursor));
        if (parts.length < 4) continue;

        const startIdx = fieldOrder.includes("start") ? fieldOrder.indexOf("start") : 1;
        const endIdx = fieldOrder.includes("end") ? fieldOrder.indexOf("end") : 2;
        const textIdx = fieldOrder.includes("text") ? fieldOrder.indexOf("text") : parts.length - 1;
        if (Math.max(startIdx, endIdx, textIdx) >= parts.length) continue;

        const startMs = parseAssTime(parts[startIdx]);
        const endMs = Math.max(startMs, parseAssTime(parts[endIdx]));
        const cleaned = stripSubtitleNoise(parts[textIdx]);
        if (cleaned) {
          cues.push(makeCue(cues.length, startMs, endMs, cleaned, false, "N"));
        }
      }
    }
    return cues;
  }

  function detectFormat(content) {
    const stripped = String(content || "").replace(/^\uFEFF/, "").trimStart();
    if (stripped.startsWith("{")) {
      try {
        const parsed = JSON.parse(stripped);
        if (parsed && Array.isArray(parsed.events)) return "json3";
        if (parsed && Array.isArray(parsed.body)) return "bcc";
      } catch (_err) {
        // Fall through
      }
    }
    if (stripped.startsWith("<")) return "ttml";
    if (content.includes("[Events]") || content.includes("[Script Info]")) return "ass";
    if (stripped.startsWith("WEBVTT")) return "vtt";
    return "srt";
  }

  function parseSubtitle(content, fmt = "auto", options = {}) {
    const resolvedFmt = !fmt || fmt.toLowerCase() === "auto" ? detectFormat(content) : fmt.toLowerCase();
    let cues;
    switch (resolvedFmt) {
      case "vtt":
        cues = parseVtt(content, options);
        break;
      case "srt":
        cues = parseSrt(content);
        break;
      case "json3":
        cues = parseYoutubeJson3(content);
        break;
      case "bcc":
        cues = parseBilibiliBcc(content);
        break;
      case "ttml":
        cues = parseTtml(content);
        break;
      case "ass":
        cues = parseAss(content);
        break;
      default:
        throw new Error(`Unsupported subtitle format: ${resolvedFmt}`);
    }

    const sampleText = cues
      .slice(0, 12)
      .map((c) => c.text)
      .join(" ");
    const srcLang = options.srcLang && options.srcLang !== "auto" ? options.srcLang : detectLang(sampleText, "en");

    const ir = {
      format: resolvedFmt,
      srcLang,
      cues
    };
    if (options.videoId) {
      ir.videoId = String(options.videoId);
    }
    return ir;
  }

  function serializeVtt(cues, useTranslated = false) {
    const lines = ["WEBVTT", ""];
    for (const cue of cues || []) {
      const text = useTranslated && cue.tgt ? cue.tgt : cue.text;
      if (!text) continue;
      lines.push(`${formatVttMs(cue.startMs)} --> ${formatVttMs(cue.endMs)}`);
      lines.push(text);
      lines.push("");
    }
    return lines.join("\n");
  }

  function isCjkText(str) {
    for (let i = 0; i < str.length; i += 1) {
      const cp = str.charCodeAt(i);
      if (cp >= 0x3040 && cp <= 0x9fff) return true;
    }
    return false;
  }

  function mergeClauses(cues, options = {}) {
    if (!Array.isArray(cues) || !cues.length) return [];
    const maxGapMs = options.maxGapMs !== undefined ? options.maxGapMs : 800;
    const maxCues = options.maxCues !== undefined ? options.maxCues : 3;
    const maxChars = options.maxChars !== undefined ? options.maxChars : 180;

    const merged = [];
    let buf = [];

    const flush = () => {
      if (!buf.length) return;
      const texts = buf.map((c) => c.text);
      const sep = isCjkText(texts[0]) ? "" : " ";
      merged.push({
        cueIds: buf.map((c) => c.id),
        weights: buf.map((c) => Math.max(1, c.text.length)),
        text: texts.join(sep),
        speaker: buf[0].speaker || "N",
        startMs: buf[0].startMs,
        endMs: buf[buf.length - 1].endMs,
        rawTexts: texts
      });
      buf = [];
    };

    for (const cue of cues) {
      if (!buf.length) {
        buf.push(cue);
        continue;
      }
      const prev = buf[buf.length - 1];
      const gap = cue.startMs - prev.endMs;
      const curChars = buf.reduce((acc, c) => acc + c.text.length, 0) + cue.text.length;
      const trimmedPrev = prev.text.trimEnd();
      const prevEnded = trimmedPrev.length > 0 && SENTENCE_END_CHARS.has(trimmedPrev[trimmedPrev.length - 1]);
      const speakerChanged = cue.speaker !== "N" && cue.speaker !== prev.speaker;

      if (prevEnded || speakerChanged || gap > maxGapMs || buf.length >= maxCues || curChars > maxChars) {
        flush();
      }
      buf.push(cue);
    }
    flush();
    return merged;
  }

  function splitTranslatedClauses(clause, translatedText) {
    const clean = String(translatedText || "").trim();
    if (!clause || !Array.isArray(clause.cueIds) || !clause.cueIds.length) {
      return [];
    }
    if (clause.cueIds.length === 1) {
      return [[clause.cueIds[0], clean]];
    }

    const words = clean ? clean.split(/\s+/) : [];
    const n = clause.cueIds.length;
    if (words.length <= n) {
      return clause.cueIds.map((cid, idx) => [cid, idx < words.length ? words[idx] : ""]);
    }

    const totalWeight = clause.weights.reduce((acc, w) => acc + w, 0) || n;
    const result = [];
    let cursor = 0;
    for (let idx = 0; idx < n; idx += 1) {
      const cid = clause.cueIds[idx];
      const w = clause.weights[idx];
      let chunk;
      if (idx === n - 1) {
        chunk = words.slice(cursor);
      } else {
        const remainingCues = n - idx - 1;
        let targetLen = Math.max(1, Math.round((w / totalWeight) * words.length));
        targetLen = Math.min(targetLen, words.length - cursor - remainingCues);
        chunk = words.slice(cursor, cursor + targetLen);
        cursor += targetLen;
      }
      result.push([cid, chunk.join(" ")]);
    }
    return result;
  }

  const api = {
    LANG_TO_CODE,
    CODE_TO_LANG,
    normalizeVietnameseNfc,
    stripSubtitleNoise,
    detectLang,
    parseVtt,
    parseSrt,
    parseYoutubeJson3,
    parseBilibiliBcc,
    parseTtml,
    parseAss,
    parseSubtitle,
    serializeVtt,
    mergeClauses,
    splitTranslatedClauses,
    formatVttMs
  };

  globalObj.Trans2VN = globalObj.Trans2VN || {};
  globalObj.Trans2VN.SubtitleParser = api;

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
