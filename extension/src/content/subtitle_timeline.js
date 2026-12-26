/**
 * Trans2VN Local Subtitle Timeline Manager.
 *
 * Hard Invariants:
 * - Keeps `cueId -> { startMs, endMs, src, tgt }` strictly local in the browser.
 * - NEVER sends startMs/endMs timestamps to the server (batches contain ONLY [cueId, text]).
 * - O(log N) binary search lookup by video.currentTime (ms).
 * - Sliding-window priority batching: [t, t+60s] -> [t+60s, t+300s] -> remaining cues.
 * - IndexedDB cache keyed by (videoId, cueHash, srcLang, register), with in-memory fallback.
 */
(function initTrans2VNSubtitleTimeline(globalObj) {
  "use strict";

  const DB_NAME = "trans2vn_sub_cache_v1";
  const STORE_NAME = "translations";
  const DEFAULT_NEAR_WINDOW_MS = 60000;
  const DEFAULT_MID_WINDOW_MS = 300000;
  const DEFAULT_BATCH_SIZE = 32;
  const MAX_PROTOCOL_BATCH_SIZE = 64;

  /**
   * Fast FNV-1a 32-bit hash for cue text cache keys.
   */
  function hashCueText(text) {
    const str = String(text || "");
    let hash = 0x811c9dc5;
    for (let i = 0; i < str.length; i += 1) {
      hash ^= str.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
    return (hash >>> 0).toString(16).padStart(8, "0");
  }

  function makeCacheKey(videoId, cueHash, srcLang, register = "auto") {
    return `${videoId || "default"}::${cueHash}::${srcLang || "auto"}::${register || "auto"}`;
  }

  /**
   * IndexedDB wrapper with automatic in-memory fallback (for Node tests or restricted iframes).
   */
  class SubtitleCacheStore {
    constructor(options = {}) {
      this._memory = new Map();
      this._maxMemoryEntries = options.maxMemoryEntries || 5000;
      this._dbPromise = null;
      this._useIdb = options.useIndexedDB !== false && typeof indexedDB !== "undefined";
    }

    _openDb() {
      if (!this._useIdb) {
        return Promise.resolve(null);
      }
      if (this._dbPromise) {
        return this._dbPromise;
      }
      this._dbPromise = new Promise((resolve) => {
        try {
          const req = indexedDB.open(DB_NAME, 1);
          req.onupgradeneeded = (ev) => {
            const db = ev.target.result;
            if (!db.objectStoreNames.contains(STORE_NAME)) {
              const store = db.createObjectStore(STORE_NAME, { keyPath: "key" });
              store.createIndex("updatedAt", "updatedAt", { unique: false });
            }
          };
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => resolve(null);
        } catch (_err) {
          resolve(null);
        }
      });
      return this._dbPromise;
    }

    async get(videoId, cueHash, srcLang, register = "auto") {
      const key = makeCacheKey(videoId, cueHash, srcLang, register);
      if (this._memory.has(key)) {
        return this._memory.get(key);
      }
      const db = await this._openDb();
      if (!db) return null;

      return new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, "readonly");
          const req = tx.objectStore(STORE_NAME).get(key);
          req.onsuccess = () => {
            const val = req.result ? req.result.tgt : null;
            if (val !== null) {
              this._setMemory(key, val);
            }
            resolve(val);
          };
          req.onerror = () => resolve(null);
        } catch (_err) {
          resolve(null);
        }
      });
    }

    async put(videoId, cueHash, srcLang, tgt, register = "auto") {
      if (!tgt) return;
      const key = makeCacheKey(videoId, cueHash, srcLang, register);
      this._setMemory(key, tgt);

      const db = await this._openDb();
      if (!db) return;

      await new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, "readwrite");
          tx.objectStore(STORE_NAME).put({
            key,
            videoId: videoId || "default",
            cueHash,
            srcLang: srcLang || "auto",
            register: register || "auto",
            tgt,
            updatedAt: Date.now()
          });
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch (_err) {
          resolve();
        }
      });
    }

    async getMany(videoId, entries, srcLang, register = "auto") {
      const hits = new Map();
      const tasks = entries.map(async ({ id, hash }) => {
        const val = await this.get(videoId, hash, srcLang, register);
        if (val !== null && val !== undefined) {
          hits.set(id, val);
        }
      });
      await Promise.all(tasks);
      return hits;
    }

    async putMany(videoId, entries, srcLang, register = "auto") {
      if (!entries.length) return;
      for (const { hash, tgt } of entries) {
        if (tgt) {
          this._setMemory(makeCacheKey(videoId, hash, srcLang, register), tgt);
        }
      }
      const db = await this._openDb();
      if (!db) return;

      await new Promise((resolve) => {
        try {
          const tx = db.transaction(STORE_NAME, "readwrite");
          const store = tx.objectStore(STORE_NAME);
          const now = Date.now();
          for (const { hash, tgt } of entries) {
            if (!tgt) continue;
            const key = makeCacheKey(videoId, hash, srcLang, register);
            store.put({
              key,
              videoId: videoId || "default",
              cueHash: hash,
              srcLang: srcLang || "auto",
              register: register || "auto",
              tgt,
              updatedAt: now
            });
          }
          tx.oncomplete = () => resolve();
          tx.onerror = () => resolve();
        } catch (_err) {
          resolve();
        }
      });
    }

    _setMemory(key, value) {
      if (this._memory.size >= this._maxMemoryEntries) {
        const firstKey = this._memory.keys().next().value;
        if (firstKey !== undefined) {
          this._memory.delete(firstKey);
        }
      }
      this._memory.set(key, value);
    }
  }

  class SubtitleTimeline {
    constructor(options = {}) {
      this.videoId = options.videoId || "default";
      this.srcLang = options.srcLang || "auto";
      this.register = options.register || "auto";
      this.cache = options.cache || new SubtitleCacheStore({ useIndexedDB: options.useIndexedDB });
      this._cues = []; // Sorted by startMs ascending
      this._byId = new Map(); // cueId -> cue record
      this._inflight = new Set(); // cueIds currently being translated
      this._maxCueDurationMs = 0;
    }

    reset(meta = {}) {
      if (meta.videoId !== undefined) this.videoId = String(meta.videoId || "default");
      if (meta.srcLang !== undefined) this.srcLang = String(meta.srcLang || "auto");
      if (meta.register !== undefined) this.register = String(meta.register || "auto");
      this._cues = [];
      this._byId.clear();
      this._inflight.clear();
      this._maxCueDurationMs = 0;
    }

    get size() {
      return this._cues.length;
    }

    getCues() {
      return this._cues;
    }

    getCueById(cueId) {
      return this._byId.get(cueId) || null;
    }

    /**
     * Load Canonical IR cues into the local timeline table.
     */
    loadCues(cues, meta = {}) {
      this.reset(meta);
      if (!Array.isArray(cues) || !cues.length) {
        return 0;
      }

      const normalized = [];
      for (let i = 0; i < cues.length; i += 1) {
        const c = cues[i];
        if (!c || !c.text) continue;
        const id = Number.isInteger(c.id) && c.id >= 0 ? c.id : i;
        const startMs = Math.max(0, Math.round(Number(c.startMs) || 0));
        const endMs = Math.max(startMs, Math.round(Number(c.endMs) || startMs + 2000));
        const src = String(c.text);
        const rec = {
          id,
          startMs,
          endMs,
          src,
          tgt: c.tgt ? String(c.tgt) : null,
          speaker: c.speaker || "N",
          hash: hashCueText(src)
        };
        normalized.push(rec);
        const dur = endMs - startMs;
        if (dur > this._maxCueDurationMs) {
          this._maxCueDurationMs = dur;
        }
      }

      normalized.sort((a, b) => a.startMs - b.startMs || a.endMs - b.endMs || a.id - b.id);
      this._cues = normalized;
      this._byId.clear();
      for (const rec of this._cues) {
        this._byId.set(rec.id, rec);
      }
      return this._cues.length;
    }

    /**
     * Hydrate translations from IndexedDB / memory cache for matching (videoId, cueHash, srcLang, register).
     */
    async hydrateFromCache() {
      if (!this._cues.length) return 0;
      const pending = this._cues.filter((c) => !c.tgt).map((c) => ({ id: c.id, hash: c.hash }));
      if (!pending.length) return 0;
      const hits = await this.cache.getMany(this.videoId, pending, this.srcLang, this.register);
      let count = 0;
      for (const [id, tgt] of hits.entries()) {
        const rec = this._byId.get(id);
        if (rec && !rec.tgt) {
          rec.tgt = tgt;
          count += 1;
        }
      }
      return count;
    }

    /**
     * O(log N) binary search to find all cues active at currentTimeMs.
     */
    getActiveCues(currentTimeMs) {
      const n = this._cues.length;
      if (!n) return [];
      const t = Math.round(Number(currentTimeMs) || 0);

      // Upper-bound binary search: rightmost cue with startMs <= t
      let lo = 0;
      let hi = n - 1;
      let idx = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (this._cues[mid].startMs <= t) {
          idx = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }

      if (idx === -1) return [];

      // Scan backward while cues could still overlap t (bounded by maxCueDurationMs)
      const active = [];
      const minStart = t - Math.max(this._maxCueDurationMs, 1000);
      for (let i = idx; i >= 0; i -= 1) {
        const c = this._cues[i];
        if (c.startMs < minStart) break;
        if (c.startMs <= t && t <= c.endMs) {
          active.push(c);
        }
      }
      active.reverse();
      return active;
    }

    getActiveCue(currentTimeMs) {
      const active = this.getActiveCues(currentTimeMs);
      if (!active.length) return null;
      if (active.length === 1) return active[0];
      // Keep at most the 2 most recent overlapping cues (prevents stale YouTube rolling lines piling up)
      const recent = active.length > 2 ? active.slice(-2) : active;
      return {
        id: recent[recent.length - 1].id,
        startMs: recent[0].startMs,
        endMs: Math.max(...recent.map((c) => c.endMs)),
        src: recent.map((c) => c.src).join("\n"),
        tgt: recent.every((c) => c.tgt) ? recent.map((c) => c.tgt).join("\n") : recent.map((c) => c.tgt || c.src).join("\n"),
        translated: recent.some((c) => Boolean(c.tgt)),
        cues: recent
      };
    }

    /**
     * Build sliding-window priority translation batches around currentTimeMs:
     *   Priority 1: [t - 2s, t + 60s]
     *   Priority 2: (t + 60s, t + 300s]
     *   Priority 3: remaining cues (> t + 300s, then earlier cues < t - 2s)
     *
     * Strictly returns ONLY [cueId, text] pairs — NEVER includes timestamps!
     */
    getPriorityBatches(currentTimeMs, options = {}) {
      const t = Math.max(0, Math.round(Number(currentTimeMs) || 0));
      const nearWindowMs = options.nearWindowMs || DEFAULT_NEAR_WINDOW_MS;
      const midWindowMs = options.midWindowMs || DEFAULT_MID_WINDOW_MS;
      const batchSize = Math.max(1, Math.min(MAX_PROTOCOL_BATCH_SIZE, options.batchSize || DEFAULT_BATCH_SIZE));
      const markInflight = Boolean(options.markInflight);

      const tier1 = [];
      const tier2 = [];
      const tier3After = [];
      const tier3Before = [];

      const nearStart = Math.max(0, t - 2000);
      const nearEnd = t + nearWindowMs;
      const midEnd = t + midWindowMs;

      for (const cue of this._cues) {
        if (cue.tgt !== null || this._inflight.has(cue.id)) continue;
        if (cue.endMs >= nearStart && cue.startMs <= nearEnd) {
          tier1.push(cue);
        } else if (cue.startMs > nearEnd && cue.startMs <= midEnd) {
          tier2.push(cue);
        } else if (cue.startMs > midEnd) {
          tier3After.push(cue);
        } else {
          tier3Before.push(cue);
        }
      }

      const chunkTier = (list, priority) => {
        const batches = [];
        for (let i = 0; i < list.length; i += batchSize) {
          const slice = list.slice(i, i + batchSize);
          const pairs = slice.map((c) => {
            if (markInflight) this._inflight.add(c.id);
            return [c.id, c.src];
          });
          batches.push({ priority, pairs });
        }
        return batches;
      };

      return [
        ...chunkTier(tier1, 1),
        ...chunkTier(tier2, 2),
        ...chunkTier([...tier3After, ...tier3Before], 3)
      ];
    }

    releaseInflight(cueIds) {
      for (const id of cueIds || []) {
        this._inflight.delete(id);
      }
    }

    /**
     * Apply server/WASM translation response pairs [[cueId, translatedText], ...].
     */
    applyTranslations(pairs, options = {}) {
      const cacheEntries = [];
      let updated = 0;
      for (const pair of pairs || []) {
        if (!Array.isArray(pair) || pair.length < 2) continue;
        const cueId = Number(pair[0]);
        const tgt = String(pair[1] || "").normalize("NFC").trim();
        this._inflight.delete(cueId);
        const rec = this._byId.get(cueId);
        if (!rec) continue;
        if (tgt) {
          rec.tgt = tgt;
          updated += 1;
          cacheEntries.push({ hash: rec.hash, tgt });
        }
      }
      if (cacheEntries.length && options.persistCache !== false) {
        this.cache.putMany(this.videoId, cacheEntries, this.srcLang, this.register).catch(() => {});
      }
      return updated;
    }

    getStats() {
      let translated = 0;
      for (const c of this._cues) {
        if (c.tgt !== null) translated += 1;
      }
      return {
        total: this._cues.length,
        translated,
        inflight: this._inflight.size
      };
    }
  }

  const api = {
    hashCueText,
    makeCacheKey,
    SubtitleCacheStore,
    SubtitleTimeline
  };

  globalObj.Trans2VN = globalObj.Trans2VN || {};
  globalObj.Trans2VN.SubtitleTimeline = api;

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : self);
