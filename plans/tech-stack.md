# Chi Tiết Công Nghệ, Framework & Kỹ Thuật Sử Dụng (`trans2vn`)

Tài liệu này liệt kê **chính xác** từng công nghệ, thư viện và kỹ thuật được chọn cho dự án, kèm lý do chọn để mọi thành viên và AI coding agent triển khai thống nhất.

---

## 1. Tầng Model Dịch (Pure NMT — Thuần Dịch, Không Dùng LLM Chạy Realtime)

| Thành phần | Công nghệ / Framework | Chi tiết kỹ thuật & Lý do chọn |
| :--- | :--- | :--- |
| **Model v1 (Ra sản phẩm nhanh)** | `Helsinki-NLP/opus-mt-{en,ja,zh}-vi` (kiến trúc MarianMT) | Giấy phép **Apache-2.0** (thương mại thoải mái, tránh NLLB bị khóa CC-BY-NC). Nhẹ (~74M params, ~75–85 MB sau INT8), fine-tune dễ trên PC thường. |
| **Model v2 (Siêu nhẹ mục tiêu)** | **DESD Transformer** (*Deep-Encoder Shallow-Decoder*: 6 tầng Encoder + 1 hoặc 2 tầng Decoder) | Giảm mạnh thời gian giải mã tuần tự trên CPU. Chỉ **10M–19M params** (**10–20 MB** sau INT8), tốc độ **5–14 ms/câu** trên CPU. |
| **Chia mô hình theo ngôn ngữ** | **3 model riêng biệt** (`en→vi`, `ja→vi`, `zh→vi`) + **Lazy-load LRU** | Chất lượng JA/ZH cao hơn model gộp ở cỡ nhỏ; người dùng web chỉ tải đúng ngôn ngữ đang xem (~10–20 MB). |
| **Tối ưu Vocabulary & Softmax** | **SentencePiece Unigram** + **Asymmetric 2-way Tying** + **`vmap` Lexical Shortlist** | • `en→vi`: dùng chung vocab 16k (3-way tied).<br/>• `ja→vi`, `zh→vi`: `src=16k`, **`tgt=8k–12k` thuần tiếng Việt** (`tgt_emb == lm_head`) để không phí phép tính Softmax cho chữ Hán/Nhật.<br/>• `vmap` shortlist giới hạn từ ứng viên mỗi câu xuống 1.5k–3k → tăng tốc CPU thêm 2–3×. |
| **Thuật toán giải mã (Decoding)** | **Greedy Decoding (`beam_size=1`)** + **KV-Cache** + **Repetition Guard** | Nhanh gấp ~4× so với `beam_size=4`. Chống lặp từ bằng `repetition_penalty=1.05–1.1`, `no_repeat_ngram_size=3`, và giới hạn độ dài `min(128, 2.5*src_len + 10)`. |
| **Chuẩn hóa văn bản** | **OpenCC** (`t2s` / `tw2sp`) + **Unicode NFC** + **Unicode Range Lang Detect** | • OpenCC đưa Trung phồn thể về giản thể đồng nhất ở cả train và inference.<br/>• NFC chống tách dấu tiếng Việt.<br/>• Nhận diện EN/JA/ZH bằng dải mã Unicode tốn `< 0.05 ms` (không cần model phụ). |
| **Ngữ cảnh dài & Văn phong Xưng hô Việt (Long-Context & Register Control)** | **Clause Merging** + **Sliding-Window Context Encoder** (`3–5` câu) + **Control Tokens (`<dom>`, `<reg>`, `<spk>`)** + **Auto-Tagging + Tag Dropout** + **Session Memory** + **Document-Level Seq-KD** | • Ghép cue bị ngắt giữa câu trước khi dịch, rồi tách lại đúng mốc thời gian.<br/>• Train phân tách rõ các hệ xưng hô Việt (`minh-ban`, `toi-ban`, `anh-em`, `tao-may`, `ta-nguoi`, `auto`) bằng cách tự gán nhãn ngược từ câu đích tiếng Việt (tránh nhiễu `I/you`) + thẻ đổi vai `<spk:A/B>`.<br/>• Giữ bộ nhớ phiên (~10 KB/video) khóa xưng hô & thuật ngữ suốt cả video; chưng cất văn phong khẩu ngữ từ Teacher dịch đoạn dài 10–20 câu. |

---

## 2. Tầng Custom Training & Distillation (Chạy Trên PC Thường / VGA Yếu)

| Thành phần | Công nghệ / Framework | Chi tiết kỹ thuật & Lý do chọn |
| :--- | :--- | :--- |
| **Framework huấn luyện** | **PyTorch** (chỉ dùng ở máy train, **cấm** mang vào server production) | Tự động nhận phần cứng: `CUDA` → `Apple MPS` → `CPU`. |
| **Teacher sinh dữ liệu (Offline)** | `MADLAD-400-3B` hoặc `Qwen2.5-1.5B` (**Apache-2.0**) | Chạy offline trên **Kaggle / Google Colab Free (T4 16GB)** để dịch sạch tập phụ đề gốc, tạo dữ liệu cho **Sequence-Level Knowledge Distillation (Seq-KD)** dạy lại DESD v2. |
| **Chống tràn VRAM (OOM)** | **Dynamic Token-Budget Batching** + **Gradient Accumulation** | Gom batch theo tổng số token (`max_tokens=1536–3072`) thay vì số câu cố định; chạy mượt trên GPU 4–8 GB VRAM (GTX 1660, RTX 3050/3060) hoặc Mac 8–16 GB RAM. |
| **Tối ưu Precision theo phần cứng** | Auto-select: `bf16` (RTX 30xx+), `fp16` + NaN-guard (GTX 16xx), `mps fp16` (Mac, tắt `bitsandbytes`), `fp32` (CPU) | Tránh lỗi NaN trên GTX 1660 và tránh lỗi thiếu `bitsandbytes` trên macOS. |
| **Chống mất tiến độ train** | **Atomic Checkpoint** (`.tmp → fsync → os.replace`) + **OS Wake-Lock** | Lưu đủ model + optimizer + vị trí dữ liệu + RNG state để tắt máy mở lại train tiếp đúng bước cũ. |
| **Lọc dữ liệu & Đánh giá** | **MinHash Dedup**, **FastText `lid.176`**, **Temperature Sampling**, **`sacrebleu` (`chrF++`)** | Lọc câu rác/trùng/sai ngôn ngữ; cân bằng dữ liệu EN/JA/ZH; đánh giá bằng `chrF++` (chuẩn hơn BLEU với tiếng Việt). Gate kiểm định INT8 bắt buộc `ΔchrF++ <= 0.5`. |

---

## 3. Tầng Suy Luận (Inference) & Nhận Diện Giọng Nói (ASR)

| Thành phần | Công nghệ / Framework | Chi tiết kỹ thuật & Lý do chọn |
| :--- | :--- | :--- |
| **Engine dịch trên Server / Desktop** | **CTranslate2 (`compute_type="int8"`)** | Viết bằng C++, hỗ trợ AVX2/AVX-512 (x86) và ARM NEON (Oracle A1), hỗ trợ `vmap` shortlist và length bucketing, không cần PyTorch. |
| **Engine dịch trên Trình duyệt** | **ONNX Runtime Web (`onnxruntime-web`, WASM SIMD)** *(hoặc Bergamot WASM)* | Chạy trực tiếp file INT8 (`10–20 MB`) trong trình duyệt khi mất mạng/sập VPS. |
| **Engine dịch trên iOS Native** | **Apple CoreML (`.mlpackage`, FP16/INT8)** qua `coremltools` | Tận dụng Apple Neural Engine trên iPhone/iPad cho độ trễ `3–10 ms`. |
| **Streaming ASR (Audio → Text)** | **`sherpa-onnx` INT8** (mô hình streaming **Zipformer** / **SenseVoiceSmall**) | Chạy C++/ONNX nhẹ trên CPU ARM/x86, hỗ trợ streaming từng đoạn ngắn mà không cần GPU đắt tiền như Whisper lớn. |
| **VAD (Cắt khoảng lặng)** | **Silero VAD** (WASM/ONNX ~1.8 MB) hoặc Energy + ZCR pre-gate | Chạy ngay phía Client để không gửi khoảng lặng lên server (tiết kiệm 60–80% băng thông & CPU). |
| **Nén âm thanh mạng** | **Opus (16–24 kbps, 16kHz Mono)** (Internet) / **PCM16** (Local `127.0.0.1`) | Nhỏ hơn 10–15× so với PCM16 thô (2–3 KB/s so với 32 KB/s). |

---

## 4. Tầng Server, Giao Thức & Hạ Tầng Free

| Thành phần | Công nghệ / Framework | Chi tiết kỹ thuật & Lý do chọn |
| :--- | :--- | :--- |
| **WebSocket Server (MVP)** | **Python 3.12 + `uvloop` + `websockets`** (1 worker, không FastAPI/Pydantic/Torch) | Tổng RAM Mode A chỉ **~110–220 MB**, độ trễ overhead cực thấp. *(Tùy chọn nâng cấp Phase 4+: **Rust `tokio-tungstenite` + C++ FFI** hạ RAM xuống `< 110 MB`).* |
| **Kỹ thuật chống nghẽn & rớt WS** | **Bulkhead 2 làn** (Fast Lane NMT / Heavy Lane ASR), **Heartbeat 25s**, **Tắt `permessage-deflate`**, **Bounded LRU Cache (50k mục)** | • Không cho ASR làm treo dịch phụ đề.<br/>• Ping 25s né 100s timeout Cloudflare & 30s sleep Chrome SW.<br/>• Tắt nén WS cho frame nhỏ giảm CPU & RAM. |
| **Định dạng gói tin** | **Binary Header 6 bytes** (Audio/Control) + **Short-key JSON** (Batch `[cueId, text]`) | Không gửi timestamp `[start, end]` dư thừa lên server (Client tự giữ cục bộ) → giảm 40–60% kích thước request. |
| **VPS Free 24/7** | **Oracle Cloud Always Free ARM (A1)** (2 OCPU / 12 GB RAM, 10 TB egress) | Đóng gói Docker multi-arch (`amd64` + `arm64`). |
| **Mở `wss://` miễn phí từ PC nhà** | **Cloudflare Named Tunnel (`cloudflared`)** | Miễn phí SSL/TLS `wss://`, xuyên CGNAT không cần mở port router. |
| **Control Plane / Discovery** | **Cloudflare Workers + KV** (100k req/ngày free) | Trả danh sách endpoint sống để Client tự failover trong `< 3 giây`. |
| **Reverse Proxy (nếu dùng IP public)** | **Caddy** (tự cấp SSL) hoặc **Nginx** (`proxy_read_timeout 3600s`) | Đảm bảo kết nối `wss://` hợp lệ với trang HTTPS (YouTube/Safari). |

---

## 5. Tầng Client (Browser Extension, iOS & Desktop System-Wide)

| Nền tảng | Công nghệ / API cốt lõi | Vai trò cụ thể |
| :--- | :--- | :--- |
| **Browser Extension (Chrome & Safari)** | **Manifest V3**, Vanilla JS/CSS (`all_frames: true`, `"wasm-unsafe-eval"`), `xcrun safari-web-extension-converter` | Nhẹ (~50 KB), không dùng framework UI nặng, tương thích Chrome + Safari macOS/iOS. |
| **Chặn phụ đề web** | **`MAIN` world `fetch`/`XHR` Hook** (`response.clone().text()`), `video.textTracks` (`mode='hidden'`), `MutationObserver` + **Prefix-Diff**, **IndexedDB** | Bắt được 6 kiểu player web (HTML5, YouTube `json3`, Bilibili `bcc`, TTML, HLS `.m3u8`, ASS Canvas, Live DOM) mà không làm chết player hay lộ PoToken. |
| **Bắt audio web** | **`AudioWorklet`** (16kHz + low-pass + VAD + Opus); Chrome desktop có thêm `chrome.tabCapture` (Offscreen Document) | Dùng khi web không có phụ đề (hardsub/livestream). |
| **Hiển thị phụ đề Web (Dual Renderer)** | **Shadow DOM** (`textContent` 0 XSS, tự re-parent theo `fullscreenchange`) + **Native `video.addTextTrack` / `VTTCue`** + **Pseudo-Fullscreen CSS** | Đảm bảo phụ đề không biến mất khi phóng to toàn màn hình trên Desktop, PiP và Safari iOS. |
| **iOS Toàn Hệ Thống** | **Swift**: `ReplayKit` (`RPBroadcastSampleHandler`, chỉ lấy `.audioApp`, `< 35 MB` RAM) + **App Group `mmap` ring buffer** + **`AVPictureInPictureController`** (`AVSampleBufferDisplayLayer`) | Bắt âm thanh và vẽ cửa sổ phụ đề nổi đè lên mọi app iOS (YouTube, TikTok, Bilibili, Game...) đúng chuẩn App Store. |
| **macOS Toàn Hệ Thống** | **Swift**: `ScreenCaptureKit` + `NSWindow` click-through (`.fullScreenAuxiliary`, `.canJoinAllSpaces`) | Bắt âm thanh theo app và vẽ phụ đề đè cả không gian Fullscreen macOS. |
| **Windows Toàn Hệ Thống** | **C++/Rust/C#**: `WASAPI Process Loopback` (QPC silence clock) + Layered Click-Through Window (`Per-Monitor V2` DPI) | Bắt âm thanh đúng tiến trình video và vẽ phụ đề trong suốt đè lên màn hình. |

---

## 6. Tầng Kiểm Thử & Chất Lượng

| Công cụ | Mục đích |
| :--- | :--- |
| **`pytest` + `pytest-asyncio`** | Unit test chuẩn hóa CJK/VN, parser phụ đề, contract schema, WebSocket server, failover. |
| **`jsonschema`** | Kiểm tra hợp đồng dữ liệu dùng chung giữa Python, JavaScript và Swift. |
| **`sacrebleu` (`chrF++`)** | Đánh giá chất lượng dịch và làm cổng kiểm định chống tụt chất lượng sau INT8. |
| **Benchmark Harness (`src/trans2vn/benchmark/`)** | Đo `P50 / P95 / P99` latency (ms), RAM RSS (MB), băng thông (KB/s) và soak test WS > 100s. |
