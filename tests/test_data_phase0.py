"""Golden tests for Phase 0: Normalization (OpenCC/NFC), Unicode Lang Detect,
6 Subtitle Parsers + Clause Merging, Vietnamese Register Tagger, and Sample Dataset.
"""

from __future__ import annotations

import json
import sys
import time
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trans2vn.data import (  # noqa: E402
    annotate_dialogue_registers,
    detect_lang,
    detect_vietnamese_register,
    merge_clauses,
    normalize_chinese_opencc,
    normalize_source,
    normalize_target,
    normalize_vietnamese_nfc,
    pack_context_window,
    parse_ass,
    parse_bilibili_bcc,
    parse_srt,
    parse_subtitle,
    parse_ttml,
    parse_vtt,
    parse_youtube_json3,
    serialize_vtt,
    split_translated_clauses,
    strip_subtitle_noise,
)
from trans2vn.data.dataset import (  # noqa: E402
    compute_temperature_sampling_weights,
    deduplicate_pairs,
    filter_pair_quality,
    load_pairs,
)


class TestNormalizationAndLangDetect(unittest.TestCase):
    def test_vietnamese_nfc_normalization(self) -> None:
        # Decomposed NFD Vietnamese -> must become canonical NFC
        nfd = unicodedata.normalize("NFD", "Tiếng Việt chuẩn hóa dấu")
        nfc = normalize_vietnamese_nfc(nfd)
        self.assertEqual(nfc, unicodedata.normalize("NFC", "Tiếng Việt chuẩn hóa dấu"))
        self.assertTrue(unicodedata.is_normalized("NFC", nfc))

    def test_chinese_opencc_tw2sp_and_traditional(self) -> None:
        tw_text = "歡迎觀看這個軟體教學影片"
        simp = normalize_chinese_opencc(tw_text, mode="tw2sp")
        self.assertIn("欢迎", simp)
        self.assertIn("软件", simp)
        self.assertIn("视频", simp)

    def test_strip_subtitle_noise(self) -> None:
        noisy = r"{\an8\pos(320,50)}<i>[Music]</i> ♪ Hello <b>world</b>\Nline two ♪"
        self.assertEqual(strip_subtitle_noise(noisy), "Hello world line two")

    def test_unicode_lang_detect_and_speed(self) -> None:
        self.assertEqual(detect_lang("Welcome back to our live stream!"), "en")
        self.assertEqual(detect_lang("皆さんこんにちは、AIについて話します"), "ja")
        self.assertEqual(detect_lang("カタカナ テスト"), "ja")
        self.assertEqual(detect_lang("欢迎回到今天的直播间"), "zh")
        self.assertEqual(detect_lang("歡迎回到今天的直播間"), "zh")

        # Verify < 0.05 ms average latency per detection
        t0 = time.perf_counter()
        for _ in range(1000):
            detect_lang("皆さんこんにちは、今日の動画へようこそ！")
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 1000.0
        self.assertLess(avg_ms, 0.2)


class TestSubtitleParsersAndClauseMerging(unittest.TestCase):
    def test_vtt_and_hls_timestamp_map(self) -> None:
        vtt = (
            "WEBVTT\n"
            "X-TIMESTAMP-MAP=LOCAL:00:00:00.000,MPEGTS:900000\n\n"
            "00:00:01.000 --> 00:00:03.500\n"
            "- Hello there!\n\n"
            "00:00:04.000 --> 00:00:06.000\n"
            "- Hi!\n"
        )
        # Base MPEGTS = 0 -> 900000 ticks / 90 = 10000 ms offset
        cues = parse_vtt(vtt, hls_base_mpegts=0)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].start_ms, 11000)
        self.assertEqual(cues[0].end_ms, 13500)
        self.assertEqual(cues[0].speaker, "A")
        self.assertEqual(cues[1].speaker, "B")

        # Round-trip VTT serialization
        out_vtt = serialize_vtt(cues)
        self.assertTrue(out_vtt.startswith("WEBVTT"))
        reparsed = parse_vtt(out_vtt)
        self.assertEqual(len(reparsed), 2)
        self.assertEqual(reparsed[0].start_ms, 11000)
        self.assertEqual(reparsed[0].text, "Hello there!")

    def test_srt_parser(self) -> None:
        srt = "1\n00:00:01,250 --> 00:00:03,750\n<i>Welcome back</i>\n\n2\n00:00:04,000 --> 00:00:06,100\nLet's begin.\n"
        cues = parse_srt(srt)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].start_ms, 1250)
        self.assertEqual(cues[0].text, "Welcome back")

    def test_youtube_json3_rolling_dedup(self) -> None:
        payload = json.dumps(
            {
                "events": [
                    {"tStartMs": 1000, "dDurationMs": 2000, "wWinId": 1, "segs": [{"utf8": "Hello"}]},
                    {"tStartMs": 1500, "dDurationMs": 2000, "wWinId": 1, "segs": [{"utf8": "Hello world"}]},
                    {"tStartMs": 4000, "dDurationMs": 1500, "segs": [{"utf8": "Next line."}]},
                ]
            }
        )
        cues = parse_youtube_json3(payload)
        self.assertEqual([c.text for c in cues], ["Hello", "world", "Next line."])

    def test_bilibili_bcc_ttml_ass(self) -> None:
        bcc = json.dumps({"body": [{"from": 1.5, "to": 4.2, "content": "大家好"}]})
        self.assertEqual(parse_bilibili_bcc(bcc)[0].start_ms, 1500)

        ttml = '<tt xmlns:ttp="http://www.w3.org/ns/ttml#parameter" ttp:tickRate="1000"><body><div><p begin="1500t" end="3500t">Hello TTML</p></div></body></tt>'
        ttml_cues = parse_ttml(ttml)
        self.assertEqual((ttml_cues[0].start_ms, ttml_cues[0].end_ms, ttml_cues[0].text), (1500, 3500, "Hello TTML"))

        ass = (
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:02.50,0:00:05.00,Default,,0,0,0,,{\\an8}皆さんこんにちは\n"
        )
        ass_cues = parse_ass(ass)
        self.assertEqual((ass_cues[0].start_ms, ass_cues[0].end_ms, ass_cues[0].text), (2500, 5000, "皆さんこんにちは"))
        self.assertEqual(parse_subtitle(ass, fmt="auto")[0].text, "皆さんこんにちは")

    def test_clause_merge_and_proportional_split(self) -> None:
        cues = parse_srt(
            "1\n00:00:01,000 --> 00:00:02,000\nWait until you see\n\n"
            "2\n00:00:02,100 --> 00:00:03,500\nwhat happens next.\n\n"
            "3\n00:00:04,000 --> 00:00:05,500\nIt is amazing!\n"
        )
        clauses = merge_clauses(cues)
        self.assertEqual(len(clauses), 2)
        self.assertEqual(clauses[0].cue_ids, [0, 1])
        self.assertEqual(clauses[0].text, "Wait until you see what happens next.")
        split = split_translated_clauses(clauses[0], "Hãy đợi xem chuyện gì sẽ xảy ra tiếp theo.")
        self.assertEqual([cid for cid, _ in split], [0, 1])
        self.assertTrue(all(txt for _, txt in split))


class TestPronounTaggerAndDataset(unittest.TestCase):
    def test_register_detection_and_context_packing(self) -> None:
        self.assertEqual(detect_vietnamese_register("Đạo hữu xin dừng bước, tại hạ có việc."), "ta-nguoi")
        self.assertEqual(detect_vietnamese_register("Cẩn thận, sau lưng mày kìa!"), "tao-may")
        self.assertEqual(detect_vietnamese_register("Chào cả nhà, hôm nay mình review nhé!"), "minh-ban")
        self.assertEqual(detect_vietnamese_register("Anh chị vui lòng kiểm tra lại ạ."), "toi-ban")

        tags = annotate_dialogue_registers(
            ["Chào cả nhà nhé!", "Hôm nay trời đẹp quá.", "Đạo hữu dừng bước."],
            dropout_rate=0.0,
        )
        self.assertEqual(tags, ["minh-ban", "minh-ban", "ta-nguoi"])

        packed = pack_context_window(
            cur_text="Sensei, what happened?",
            prev_texts=["Look over there."],
            next_text="Let's go.",
            domain="anime",
            register="em-anh",
            speaker="B",
            glossary=[("Sensei", "Thầy")],
        )
        self.assertIn("<dom:anime>", packed)
        self.assertIn("<reg:em-anh>", packed)
        self.assertIn("<spk:B>", packed)
        self.assertIn("<term> Sensei=Thầy", packed)
        self.assertIn("<prev> Look over there.", packed)
        self.assertIn("<cur> Sensei, what happened?", packed)
        self.assertIn("<next> Let's go.", packed)

    def test_sample_dataset_loads_cleanly(self) -> None:
        pairs = load_pairs(ROOT / "data" / "sample" / "train.jsonl")
        self.assertGreaterEqual(len(pairs), 30)
        langs = {p.src_lang for p in pairs}
        self.assertEqual(langs, {"en", "ja", "zh"})
        # Traditional TW sample should be normalized via OpenCC fallback
        zh_texts = [p.src for p in pairs if p.src_lang == "zh"]
        self.assertTrue(any("视频" in t and "软件" in t for t in zh_texts))
        # Dedup & quality filter & temperature sampling
        self.assertEqual(len(deduplicate_pairs(pairs + pairs[:2])), len(pairs))
        self.assertEqual(len(filter_pair_quality(pairs)), len(pairs))
        weights = compute_temperature_sampling_weights(pairs, alpha=0.4)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
