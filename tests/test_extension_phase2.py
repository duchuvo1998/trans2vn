"""Phase 2 Verification Tests — Browser Extension (Chrome MV3 + Safari macOS/iOS).

Verifies:
1. `node --check` passes on every `.js` file in `extension/`.
2. Static security scan confirms ZERO `innerHTML` / unsafe HTML injection across `extension/`.
3. `extension/manifest.json` satisfies Chrome MV3 + Safari invariants (`all_frames: true`,
   `wasm-unsafe-eval`, `world: "MAIN"` `document_start`, `web_accessible_resources`).
4. Hard invariants in `network_hook.js`, `caption_interceptor.js` (`mode = "hidden"` only),
   `overlay.js` (Dual Renderer + Pseudo-Fullscreen), `ws_manager.js` (25s heartbeat + auth +
   no-timestamp batch + WASM fallback), and `popup.html` (pronoun register controls).
5. Node.js functional unit tests for `subtitle_parser.js` (6 formats + HLS X-TIMESTAMP-MAP +
   YouTube json3 rolling dedup + Clause Merging + proportional split + VTT serializer +
   JSON Schema validation against `contracts/caption_ir.schema.json`).
6. Node.js functional unit tests for `subtitle_timeline.js` (O(log N) binary search,
   sliding-window priority batches without timestamps, cache hydration), `audio_capture.js`
   (6-byte binary header), and `pcm_worklet.js` (16kHz downsample + VAD + DRM silence).
"""

from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "extension"
CONTRACTS_DIR = ROOT / "contracts"

EXPECTED_JS_FILES = [
    "src/injected/network_hook.js",
    "src/content/subtitle_parser.js",
    "src/content/subtitle_timeline.js",
    "src/content/audio_capture.js",
    "src/content/pcm_worklet.js",
    "src/content/overlay.js",
    "src/content/caption_interceptor.js",
    "src/background/ws_manager.js",
    "src/wasm/wasm_translator.js",
    "src/popup/popup.js",
]


def _run_node(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class TestExtensionStaticInvariants(unittest.TestCase):
    def test_all_js_files_exist_and_pass_node_check(self) -> None:
        discovered = sorted(EXT_DIR.rglob("*.js"))
        self.assertGreaterEqual(len(discovered), len(EXPECTED_JS_FILES))

        rel_discovered = {p.relative_to(EXT_DIR).as_posix() for p in discovered}
        for rel in EXPECTED_JS_FILES:
            self.assertIn(rel, rel_discovered, f"Missing expected extension file: {rel}")

        for js_file in discovered:
            proc = subprocess.run(
                ["node", "--check", str(js_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"node --check failed for {js_file}:\n{proc.stderr}",
            )

    def test_zero_innerhtml_and_unsafe_dom_in_extension(self) -> None:
        forbidden_patterns = [
            re.compile(r"\binnerHTML\b"),
            re.compile(r"\bouterHTML\b"),
            re.compile(r"\binsertAdjacentHTML\b"),
            re.compile(r"\bdocument\.write\b"),
        ]
        files = list(EXT_DIR.rglob("*.js")) + list(EXT_DIR.rglob("*.html"))
        self.assertTrue(files)

        for path in files:
            content = path.read_text(encoding="utf-8")
            for pat in forbidden_patterns:
                self.assertIsNone(
                    pat.search(content),
                    f"Forbidden DOM API {pat.pattern!r} found in {path.relative_to(ROOT)}",
                )

    def test_manifest_v3_chrome_and_safari_invariants(self) -> None:
        manifest_path = EXT_DIR / "manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["manifest_version"], 3)

        # CSP must include wasm-unsafe-eval for offline WASM INT8 fallback
        csp = manifest.get("content_security_policy", {}).get("extension_pages", "")
        self.assertIn("wasm-unsafe-eval", csp)

        # Background service worker
        bg = manifest.get("background", {})
        self.assertEqual(bg.get("service_worker"), "src/background/ws_manager.js")
        self.assertTrue((EXT_DIR / bg["service_worker"]).exists())

        # Action popup exists
        popup_path = manifest.get("action", {}).get("default_popup", "")
        self.assertEqual(popup_path, "src/popup/popup.html")
        self.assertTrue((EXT_DIR / popup_path).exists())

        # Content scripts: all_frames true + MAIN world document_start for network_hook.js
        content_scripts = manifest.get("content_scripts", [])
        self.assertGreaterEqual(len(content_scripts), 2)
        found_main_hook = False
        for cs in content_scripts:
            self.assertTrue(cs.get("all_frames"), f"all_frames must be true in {cs}")
            for js_rel in cs.get("js", []):
                self.assertTrue((EXT_DIR / js_rel).exists(), f"Missing content script: {js_rel}")
            if "src/injected/network_hook.js" in cs.get("js", []):
                found_main_hook = True
                self.assertEqual(cs.get("world"), "MAIN")
                self.assertEqual(cs.get("run_at"), "document_start")
        self.assertTrue(found_main_hook, "network_hook.js must be registered in MAIN world at document_start")

        # web_accessible_resources must expose network_hook.js & pcm_worklet.js
        war = manifest.get("web_accessible_resources", [])
        exposed: set[str] = set()
        for entry in war:
            exposed.update(entry.get("resources", []))
        self.assertIn("src/injected/network_hook.js", exposed)
        self.assertIn("src/content/pcm_worklet.js", exposed)

    def test_protocol_and_browser_hard_invariants(self) -> None:
        # 1. network_hook.js uses non-blocking response.clone().text()
        net_hook = (EXT_DIR / "src/injected/network_hook.js").read_text(encoding="utf-8")
        self.assertIn("response.clone()", net_hook)
        self.assertIn(".text()", net_hook)
        self.assertIn("window.postMessage", net_hook)

        # 2. caption_interceptor.js sets track.mode = "hidden" and NEVER "disabled"
        interceptor = (EXT_DIR / "src/content/caption_interceptor.js").read_text(encoding="utf-8")
        self.assertRegex(interceptor, r"""mode\s*=\s*["']hidden["']""")
        self.assertNotRegex(interceptor, r"""mode\s*=\s*["']disabled["']""")
        self.assertIn("yt-navigate-finish", interceptor)
        self.assertIn("LiveCaptionStabilizer", interceptor)

        # 3. overlay.js implements Dual Renderer (Shadow DOM re-parent + Native VTTCue + Pseudo-FS)
        overlay = (EXT_DIR / "src/content/overlay.js").read_text(encoding="utf-8")
        self.assertIn("attachShadow", overlay)
        self.assertIn("fullscreenchange", overlay)
        self.assertIn("webkitfullscreenchange", overlay)
        self.assertIn("fullscreenElement", overlay)
        self.assertIn("addTextTrack", overlay)
        self.assertIn("VTTCue", overlay)
        self.assertIn("webkitbeginfullscreen", overlay)
        self.assertIn("playsInline", overlay)
        self.assertIn("100dvw", overlay)
        self.assertIn("100dvh", overlay)

        # 4. ws_manager.js enforces 25s heartbeat, auth handshake, batch [cueId, text], WASM fallback
        ws_mgr = (EXT_DIR / "src/background/ws_manager.js").read_text(encoding="utf-8")
        self.assertIn("25000", ws_mgr)
        self.assertIn('t: "p"', ws_mgr)
        self.assertIn('frame.t === "q"', ws_mgr)
        self.assertIn('t: "auth"', ws_mgr)
        self.assertIn('t: "ctx"', ws_mgr)
        self.assertIn('t: "b"', ws_mgr)
        self.assertIn("WasmTranslator", ws_mgr)

        # 5. popup.html includes Vietnamese pronoun register selector options
        popup_html = (EXT_DIR / "src/popup/popup.html").read_text(encoding="utf-8")
        for reg in ("auto", "minh-ban", "toi-ban", "anh-em", "tao-may", "ta-nguoi"):
            self.assertIn(f'value="{reg}"', popup_html)
        self.assertIn("bilingualToggle", popup_html)


class TestNodeExtensionModules(unittest.TestCase):
    def test_subtitle_parser_all_formats_clause_merging_and_ir_schema(self) -> None:
        node_script = r"""
const assert = require("assert");
const parser = require("./extension/src/content/subtitle_parser.js");

// 1. WebVTT + HLS X-TIMESTAMP-MAP offset + speaker alternation + serializeVtt round-trip
const vtt = [
  "WEBVTT",
  "X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:900000",
  "",
  "00:00:01.000 --> 00:00:03.500",
  "- Hello there!",
  "",
  "00:00:04.000 --> 00:00:06.000",
  "- Hi!"
].join("\n");

const vttIr = parser.parseSubtitle(vtt, "vtt", { hlsBaseMpegts: 0, videoId: "hls_test" });
assert.strictEqual(vttIr.format, "vtt");
assert.strictEqual(vttIr.srcLang, "en");
assert.strictEqual(vttIr.cues.length, 2);
assert.strictEqual(vttIr.cues[0].startMs, 11000);
assert.strictEqual(vttIr.cues[0].endMs, 13500);
assert.strictEqual(vttIr.cues[0].speaker, "A");
assert.strictEqual(vttIr.cues[1].speaker, "B");

const serialized = parser.serializeVtt(vttIr.cues);
assert.ok(serialized.startsWith("WEBVTT"));
const reparsed = parser.parseVtt(serialized);
assert.strictEqual(reparsed.length, 2);
assert.strictEqual(reparsed[0].startMs, 11000);
assert.strictEqual(reparsed[0].text, "Hello there!");

// 2. SRT
const srt = "1\n00:00:01,250 --> 00:00:03,750\n<i>Welcome back</i>\n\n2\n00:00:04,000 --> 00:00:06,100\nLet's begin.\n";
const srtCues = parser.parseSrt(srt);
assert.strictEqual(srtCues.length, 2);
assert.strictEqual(srtCues[0].startMs, 1250);
assert.strictEqual(srtCues[0].text, "Welcome back");

// 3. YouTube json3 rolling ASR dedup
const json3 = JSON.stringify({
  events: [
    { tStartMs: 1000, dDurationMs: 2000, wWinId: 1, segs: [{ utf8: "Hello" }] },
    { tStartMs: 1500, dDurationMs: 2000, wWinId: 1, segs: [{ utf8: "Hello world" }] },
    { tStartMs: 4000, dDurationMs: 1500, segs: [{ utf8: "Next line." }] }
  ]
});
const j3Ir = parser.parseSubtitle(json3, "auto");
assert.strictEqual(j3Ir.format, "json3");
assert.deepStrictEqual(j3Ir.cues.map(c => c.text), ["Hello", "world", "Next line."]);

// 4. Bilibili BCC
const bcc = JSON.stringify({ body: [{ from: 1.5, to: 4.2, content: "大家好" }] });
const bccIr = parser.parseSubtitle(bcc, "auto");
assert.strictEqual(bccIr.format, "bcc");
assert.strictEqual(bccIr.srcLang, "zh");
assert.strictEqual(bccIr.cues[0].startMs, 1500);
assert.strictEqual(bccIr.cues[0].endMs, 4200);

// 5. TTML with ttp:tickRate
const ttml = '<tt xmlns:ttp="http://www.w3.org/ns/ttml#parameter" ttp:tickRate="1000"><body><div><p begin="1500t" end="3500t">Hello &amp; TTML</p></div></body></tt>';
const ttmlIr = parser.parseSubtitle(ttml, "auto");
assert.strictEqual(ttmlIr.format, "ttml");
assert.strictEqual(ttmlIr.cues[0].startMs, 1500);
assert.strictEqual(ttmlIr.cues[0].endMs, 3500);
assert.strictEqual(ttmlIr.cues[0].text, "Hello & TTML");

// 5b. YouTube srv3 XML (<p t="..." d="..."> in milliseconds)
const srv3 = '<?xml version="1.0" encoding="utf-8"?><timedtext format="3"><body><p t="2400" d="3100"><s>Hello</s><s> YouTube</s></p></body></timedtext>';
const srv3Ir = parser.parseSubtitle(srv3, "auto");
assert.strictEqual(srv3Ir.format, "ttml");
assert.strictEqual(srv3Ir.cues.length, 1);
assert.strictEqual(srv3Ir.cues[0].startMs, 2400);
assert.strictEqual(srv3Ir.cues[0].endMs, 5500);
assert.strictEqual(srv3Ir.cues[0].text, "Hello YouTube");

// 6. ASS / SSA with override tags
const ass = [
  "[Events]",
  "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
  "Dialogue: 0,0:00:02.50,0:00:05.00,Default,,0,0,0,,{\\an8}皆さんこんにちは"
].join("\n");
const assIr = parser.parseSubtitle(ass, "auto");
assert.strictEqual(assIr.format, "ass");
assert.strictEqual(assIr.srcLang, "ja");
assert.strictEqual(assIr.cues[0].startMs, 2500);
assert.strictEqual(assIr.cues[0].endMs, 5000);
assert.strictEqual(assIr.cues[0].text, "皆さんこんにちは");

// 7. Clause Merging + proportional word split
const fragCues = parser.parseSrt(
  "1\n00:00:01,000 --> 00:00:02,000\nWait until you see\n\n" +
  "2\n00:00:02,100 --> 00:00:03,500\nwhat happens next.\n\n" +
  "3\n00:00:04,000 --> 00:00:05,500\nIt is amazing!\n"
);
const clauses = parser.mergeClauses(fragCues);
assert.strictEqual(clauses.length, 2);
assert.deepStrictEqual(clauses[0].cueIds, [0, 1]);
assert.strictEqual(clauses[0].text, "Wait until you see what happens next.");
const split = parser.splitTranslatedClauses(clauses[0], "Hãy đợi xem chuyện gì sẽ xảy ra tiếp theo.");
assert.deepStrictEqual(split.map(([id]) => id), [0, 1]);
assert.ok(split.every(([, txt]) => txt.length > 0));

// Emit JSON IR samples so Python validates them against contracts/caption_ir.schema.json
console.log(JSON.stringify([vttIr, j3Ir, bccIr, ttmlIr, assIr]));
"""
        proc = _run_node(node_script)
        self.assertEqual(proc.returncode, 0, f"Node parser test failed:\n{proc.stderr}\n{proc.stdout}")

        ir_schema = json.loads((CONTRACTS_DIR / "caption_ir.schema.json").read_text(encoding="utf-8"))
        ir_samples = json.loads(proc.stdout.strip())
        self.assertEqual(len(ir_samples), 5)
        for sample in ir_samples:
            jsonschema.validate(instance=sample, schema=ir_schema)

    def test_subtitle_timeline_audio_header_and_worklet_vad(self) -> None:
        node_script = r"""
const assert = require("assert");
const { SubtitleTimeline } = require("./extension/src/content/subtitle_timeline.js");
const {
  AUDIO_MSG_TYPE,
  AUDIO_HEADER_BYTES,
  packAudioFrame,
  unpackAudioHeader,
  isLocalhostEndpoint
} = require("./extension/src/content/audio_capture.js");
const { PCMResamplerVADProcessor } = require("./extension/src/content/pcm_worklet.js");

(async () => {
  // 1. SubtitleTimeline O(log N) binary search on 2000 cues
  const tl = new SubtitleTimeline({ useIndexedDB: false });
  const cues = [];
  for (let i = 0; i < 2000; i++) {
    cues.push({
      id: i,
      startMs: i * 1000,
      endMs: i * 1000 + 800,
      text: `Sentence number ${i}.`
    });
  }
  tl.loadCues(cues, { videoId: "vid_2000", srcLang: "en", register: "minh-ban" });
  assert.strictEqual(tl.size, 2000);

  const hit = tl.getActiveCue(1500400);
  assert.ok(hit && hit.id === 1500);
  const gap = tl.getActiveCue(1500900);
  assert.strictEqual(gap, null);

  // 2. Sliding-window priority batching around t = 100,000 ms (100s)
  // Priority 1: [98s, 160s], Priority 2: (160s, 400s], Priority 3: rest
  const batches = tl.getPriorityBatches(100000, { batchSize: 16, markInflight: false });
  assert.ok(batches.length > 0);
  assert.strictEqual(batches[0].priority, 1);
  // First batch must start near playhead (cue 98..113)
  assert.ok(batches[0].pairs[0][0] >= 97 && batches[0].pairs[0][0] <= 100);

  // Hard invariant: every batch pair is strictly [cueId, text] (length 2, NO timestamps!)
  for (const b of batches) {
    for (const pair of b.pairs) {
      assert.strictEqual(Array.isArray(pair), true);
      assert.strictEqual(pair.length, 2);
      assert.strictEqual(typeof pair[0], "number");
      assert.strictEqual(typeof pair[1], "string");
    }
  }

  // 3. Apply translations + cache hydrate across reload
  const updated = tl.applyTranslations([[1500, "Câu số 1500."]]);
  assert.strictEqual(updated, 1);
  assert.strictEqual(tl.getActiveCue(1500400).tgt, "Câu số 1500.");

  // Reload cues without tgt -> hydrateFromCache must restore cue 1500
  tl.loadCues(cues, { videoId: "vid_2000", srcLang: "en", register: "minh-ban" });
  assert.strictEqual(tl.getActiveCue(1500400).tgt, null);
  const hydrated = await tl.hydrateFromCache();
  assert.strictEqual(hydrated, 1);
  assert.strictEqual(tl.getActiveCue(1500400).tgt, "Câu số 1500.");

  // 4. Audio 6-byte binary header packing & unpacking
  const payload = new Uint8Array([0xaa, 0xbb, 0xcc, 0xdd]);
  const packed = packAudioFrame(AUDIO_MSG_TYPE.OPUS_AUDIO, 2, 0x01020304, payload);
  assert.strictEqual(packed.byteLength, AUDIO_HEADER_BYTES + payload.byteLength);
  // Verify little-endian uint32 layout at bytes 2..5
  assert.strictEqual(packed[0], 1);
  assert.strictEqual(packed[1], 2);
  assert.strictEqual(packed[2], 0x04);
  assert.strictEqual(packed[3], 0x03);
  assert.strictEqual(packed[4], 0x02);
  assert.strictEqual(packed[5], 0x01);

  const decoded = unpackAudioHeader(packed);
  assert.strictEqual(decoded.msgType, 1);
  assert.strictEqual(decoded.langCode, 2);
  assert.strictEqual(decoded.seqId, 0x01020304);
  assert.deepStrictEqual(Array.from(decoded.payload), [0xaa, 0xbb, 0xcc, 0xdd]);

  assert.strictEqual(isLocalhostEndpoint("ws://127.0.0.1:8765/ws"), true);
  assert.strictEqual(isLocalhostEndpoint("wss://vps.example.com/ws"), false);

  // 5. PCMResamplerVADProcessor: 48kHz -> 16kHz + speech VAD + utterance end + DRM silence (>3s)
  const events = [];
  const proc = new PCMResamplerVADProcessor({
    processorOptions: { sampleRate: 48000, hangoverFrames: 2, drmSilenceThresholdMs: 3000 }
  });
  proc.port.postMessage = (msg) => events.push(msg);

  // Feed 60ms of 440Hz sine wave at 48kHz (2880 samples in 128-sample blocks) -> speech frames
  const toneBlock = new Float32Array(128);
  let sampleIdx = 0;
  for (let b = 0; b < 25; b++) {
    for (let i = 0; i < 128; i++, sampleIdx++) {
      toneBlock[i] = 0.25 * Math.sin((2 * Math.PI * 440 * sampleIdx) / 48000);
    }
    proc.process([[toneBlock]]);
  }
  assert.ok(events.some(e => e.type === "SPEECH_FRAME"), "Expected SPEECH_FRAME during tone");

  // Feed > 3.2 seconds of pure silence (48000 * 3.2 / 128 = 1200 blocks) -> UTTERANCE_END + DRM_SILENCE
  const silentBlock = new Float32Array(128);
  for (let b = 0; b < 1250; b++) {
    proc.process([[silentBlock]]);
  }
  assert.ok(events.some(e => e.type === "UTTERANCE_END"), "Expected UTTERANCE_END after speech stops");
  assert.ok(events.some(e => e.type === "DRM_SILENCE"), "Expected DRM_SILENCE after >3s zero RMS");

  console.log("ALL_NODE_TIMELINE_AUDIO_TESTS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
        proc = _run_node(node_script)
        self.assertEqual(proc.returncode, 0, f"Node timeline/audio test failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("ALL_NODE_TIMELINE_AUDIO_TESTS_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
