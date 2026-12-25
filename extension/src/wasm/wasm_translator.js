/**
 * Trans2VN Offline Mode A Fallback — Browser WASM INT8 Translator Adapter.
 *
 * Lazily downloads and caches a single quantized ONNX INT8 model pair (10-20 MB)
 * in IndexedDB and runs inference via onnxruntime-web (WASM SIMD) when all
 * WebSocket servers (Local Sidecar / PC Tunnel / Oracle VPS) are offline.
 */

const MODEL_DB_NAME = "trans2vn_wasm_models_v1";
const MODEL_STORE_NAME = "models";
const MAX_DECODE_STEPS = 128;

const DEFAULT_MODEL_REGISTRY = {
  en: {
    id: "desd-en-vi-int8-v1",
    modelUrl: "",
    vocabUrl: "",
    approxSizeMb: 14
  },
  ja: {
    id: "desd-ja-vi-int8-v1",
    modelUrl: "",
    vocabUrl: "",
    approxSizeMb: 16
  },
  zh: {
    id: "desd-zh-vi-int8-v1",
    modelUrl: "",
    vocabUrl: "",
    approxSizeMb: 16
  }
};

function hasWasmSimdSupport() {
  try {
    // Minimal valid WASM v128 SIMD feature probe module
    const simdProbe = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
      0x03, 0x02, 0x01, 0x00, 0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0x0b
    ]);
    return typeof WebAssembly === "object" && WebAssembly.validate(simdProbe);
  } catch (_err) {
    return false;
  }
}

class ModelCacheIDB {
  constructor() {
    this._memory = new Map();
    this._dbPromise = null;
  }

  _open() {
    if (typeof indexedDB === "undefined") {
      return Promise.resolve(null);
    }
    if (this._dbPromise) return this._dbPromise;
    this._dbPromise = new Promise((resolve) => {
      try {
        const req = indexedDB.open(MODEL_DB_NAME, 1);
        req.onupgradeneeded = (ev) => {
          const db = ev.target.result;
          if (!db.objectStoreNames.contains(MODEL_STORE_NAME)) {
            db.createObjectStore(MODEL_STORE_NAME, { keyPath: "id" });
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

  async get(id) {
    if (this._memory.has(id)) return this._memory.get(id);
    const db = await this._open();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(MODEL_STORE_NAME, "readonly");
        const req = tx.objectStore(MODEL_STORE_NAME).get(id);
        req.onsuccess = () => {
          const rec = req.result || null;
          if (rec) this._memory.set(id, rec);
          resolve(rec);
        };
        req.onerror = () => resolve(null);
      } catch (_err) {
        resolve(null);
      }
    });
  }

  async put(id, payload) {
    const rec = { id, ...payload, cachedAt: Date.now() };
    this._memory.set(id, rec);
    const db = await this._open();
    if (!db) return;
    await new Promise((resolve) => {
      try {
        const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
        tx.objectStore(MODEL_STORE_NAME).put(rec);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch (_err) {
        resolve();
      }
    });
  }

  async clear() {
    this._memory.clear();
    const db = await this._open();
    if (!db) return;
    await new Promise((resolve) => {
      try {
        const tx = db.transaction(MODEL_STORE_NAME, "readwrite");
        tx.objectStore(MODEL_STORE_NAME).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch (_err) {
        resolve();
      }
    });
  }
}

export class WasmTranslator {
  constructor(options = {}) {
    this.registry = { ...DEFAULT_MODEL_REGISTRY, ...(options.registry || {}) };
    this.cache = new ModelCacheIDB();
    this.simdSupported = hasWasmSimdSupport();
    this._loadedPair = null;
    this._session = null;
    this._vocab = null;
    this._loadingPromise = null;
  }

  getStatus() {
    return {
      ready: Boolean(this._session),
      loadedPair: this._loadedPair,
      simdSupported: this.simdSupported,
      runtimeDetected: typeof globalThis.ort !== "undefined"
    };
  }

  /**
   * Lazily load at most 1 quantized ONNX INT8 pair (~10-20 MB) to stay lean in browser RAM.
   */
  async loadPair(srcLang = "en", customModelUrl = "") {
    const lang = ["en", "ja", "zh"].includes(srcLang) ? srcLang : "en";
    if (this._loadedPair === lang && this._session) {
      return true;
    }
    if (this._loadingPromise) {
      return this._loadingPromise;
    }

    this._loadingPromise = (async () => {
      const entry = this.registry[lang];
      const modelUrl = customModelUrl || (entry && entry.modelUrl) || "";
      const modelId = (entry && entry.id) || `desd-${lang}-vi-int8`;

      // Release previous pair before loading another to cap memory footprint
      if (this._session && typeof this._session.release === "function") {
        await this._session.release().catch(() => {});
      }
      this._session = null;
      this._vocab = null;
      this._loadedPair = null;

      let cached = await this.cache.get(modelId);
      if (!cached && modelUrl) {
        try {
          const resp = await fetch(modelUrl);
          if (resp.ok) {
            const bytes = new Uint8Array(await resp.arrayBuffer());
            let vocab = null;
            if (entry && entry.vocabUrl) {
              const vResp = await fetch(entry.vocabUrl);
              if (vResp.ok) vocab = await vResp.json();
            }
            await this.cache.put(modelId, { bytes, vocab });
            cached = { bytes, vocab };
          }
        } catch (_err) {
          cached = null;
        }
      }

      if (cached && cached.bytes && typeof globalThis.ort !== "undefined" && globalThis.ort.InferenceSession) {
        try {
          if (globalThis.ort.env && globalThis.ort.env.wasm) {
            globalThis.ort.env.wasm.simd = this.simdSupported;
            globalThis.ort.env.wasm.numThreads = 1;
          }
          this._session = await globalThis.ort.InferenceSession.create(cached.bytes, {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all"
          });
          this._vocab = cached.vocab || null;
          this._loadedPair = lang;
          return true;
        } catch (_err) {
          this._session = null;
          return false;
        }
      }

      this._loadedPair = lang;
      return false;
    })();

    try {
      return await this._loadingPromise;
    } finally {
      this._loadingPromise = null;
    }
  }

  /**
   * Translate a single subtitle string offline.
   * Uses loaded ONNX INT8 WASM session when present, or returns a clean offline fallback.
   */
  async translate(text, options = {}) {
    const t0 = performance.now();
    const cleaned = String(text || "").trim().normalize("NFC");
    if (!cleaned) {
      return { text: "", ms: 0, engine: "wasm" };
    }

    const srcLang = options.srcLang || "en";
    if (this._loadedPair !== srcLang) {
      await this.loadPair(srcLang, options.modelUrl || "");
    }

    if (this._session && this._vocab) {
      const output = await this._runGreedyOnnxDecode(cleaned, options);
      return {
        text: output.normalize("NFC"),
        ms: Math.max(0.1, Number((performance.now() - t0).toFixed(2))),
        engine: "wasm-onnx"
      };
    }

    // Graceful degradation when offline and ONNX weight bundle is not yet cached locally
    return {
      text: `[Offline] ${cleaned}`,
      ms: Math.max(0.1, Number((performance.now() - t0).toFixed(2))),
      engine: "wasm-fallback"
    };
  }

  async translateBatch(pairs, options = {}) {
    const t0 = performance.now();
    const out = [];
    for (const pair of pairs || []) {
      if (!Array.isArray(pair) || pair.length < 2) continue;
      const cueId = Number(pair[0]);
      const res = await this.translate(pair[1], options);
      out.push([cueId, res.text]);
    }
    return {
      pairs: out,
      ms: Math.max(0.1, Number((performance.now() - t0).toFixed(2))),
      engine: this._session ? "wasm-onnx" : "wasm-fallback"
    };
  }

  async _runGreedyOnnxDecode(text, options = {}) {
    const tokenToId = (this._vocab && this._vocab.tokenToId) || {};
    const idToToken = (this._vocab && this._vocab.idToToken) || {};
    const bosId = Number(tokenToId["<s>"] ?? 1);
    const eosId = Number(tokenToId["</s>"] ?? 2);
    const unkId = Number(tokenToId["<unk>"] ?? 0);

    const prefixTokens = [];
    if (options.register && options.register !== "auto" && tokenToId[`<reg:${options.register}>`] !== undefined) {
      prefixTokens.push(tokenToId[`<reg:${options.register}>`]);
    }
    const words = text.split(/\s+/).filter(Boolean);
    const srcIds = [...prefixTokens, ...words.map((w) => tokenToId[w] ?? unkId), eosId];

    const ort = globalThis.ort;
    const srcTensor = new ort.Tensor("int64", BigInt64Array.from(srcIds.map((x) => BigInt(x))), [1, srcIds.length]);
    const generated = [bosId];
    const recentTrigrams = new Set();

    for (let step = 0; step < MAX_DECODE_STEPS; step += 1) {
      const tgtTensor = new ort.Tensor(
        "int64",
        BigInt64Array.from(generated.map((x) => BigInt(x))),
        [1, generated.length]
      );
      const outputs = await this._session.run({ input_ids: srcTensor, decoder_input_ids: tgtTensor });
      const logitsTensor = outputs.logits || Object.values(outputs)[0];
      if (!logitsTensor || !logitsTensor.data) break;

      const dims = logitsTensor.dims;
      const vocabSize = dims[dims.length - 1];
      const offset = (generated.length - 1) * vocabSize;

      let bestId = eosId;
      let bestScore = -Infinity;
      for (let v = 0; v < vocabSize; v += 1) {
        const score = logitsTensor.data[offset + v];
        if (score > bestScore) {
          bestScore = score;
          bestId = v;
        }
      }

      if (bestId === eosId) break;

      // Repetition guard (prevents greedy 3-gram loops)
      if (generated.length >= 2) {
        const trigram = `${generated[generated.length - 2]}_${generated[generated.length - 1]}_${bestId}`;
        if (recentTrigrams.has(trigram)) break;
        recentTrigrams.add(trigram);
      }

      generated.push(bestId);
    }

    return generated
      .slice(1)
      .map((id) => idToToken[String(id)] || "")
      .join(" ")
      .replace(/\s+/g, " ")
      .trim();
  }

  async clearCache() {
    await this.cache.clear();
  }
}

export default WasmTranslator;
