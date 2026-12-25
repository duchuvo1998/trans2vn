# 01. Kiến Trúc Tổng Thể (Ngắn Gọn & Dễ Hình Dung)

## 1. Hai Chế Độ Hoạt Động (Dual-Mode)

Hệ thống luôn ưu tiên **Mode A** (nhanh hơn, nhẹ hơn 10–20×) và chỉ bật **Mode B** khi không có phụ đề gốc hoặc chạy ngoài trình duyệt.

```mermaid
flowchart TB
    subgraph ModeA["Mode A: Có phụ đề gốc (Web)"]
        A1["Bắt file/track phụ đề gốc<br/>(VTT / SRT / json3 / bcc / ASS / track)"] --> A2["Chuẩn hóa thành danh sách<br/>[cueId, startMs, endMs, text]"]
        A2 --> A3["Gửi batch [cueId, text] theo cửa sổ 60s<br/>(KHÔNG gửi timestamp lên server)"]
        A3 --> A4["Server dịch nhanh (~5–14ms/câu)<br/>Client ghép lại mốc time + Cache IndexedDB"]
        A4 --> A5["Hiển thị khớp video.currentTime<br/>Độ trễ cảm nhận: < 1 ms"]
    end

    subgraph ModeB["Mode B: Bắt Audio live (Web không sub / App iOS & Desktop)"]
        B1["Bắt luồng âm thanh 16kHz"] --> B2["Cắt im lặng (Client VAD)<br/>+ Nén Opus 16–24 kbps"]
        B2 --> B3["Gửi Binary Frame (6B header)<br/>qua WebSocket"]
        B3 --> B4["Server: sherpa-onnx ASR<br/>→ Pure NMT (~5–14ms)"]
        B4 --> B5["Đẩy chữ partial/final về Overlay / PiP"]
    end
```

---

## 2. Tách 2 Làn Xử Lý Trên Server (Chống Nghẽn VPS Yếu)

Oracle A1 chỉ có **2 OCPU**. Nếu chạy chung ASR nặng và dịch phụ đề trong cùng hàng đợi, ASR sẽ làm treo phụ đề. Vì vậy server tách cứng 2 làn:

- **Fast Lane (Ưu tiên cao):** Nhận `translate` & `translate_track` → kiểm tra LRU Cache (`< 0.05 ms`) → chạy CTranslate2 INT8 (`5–14 ms`).
- **Heavy Lane (Giới hạn slot):** Nhận audio Opus → giới hạn tối đa `1–2` phiên ASR đồng thời trên Oracle A1 (hoặc `4–8` phiên trên PC nhà). Nếu đầy, trả mã `ERR_ASR_CAPACITY` để client tự nhảy sang server dự phòng.

---

## 3. Thứ Tự Kết Nối & Tự Chuyển Dự Phòng (Failover `< 3 giây`)

Client lấy danh sách server từ **Cloudflare Workers KV** (cache 5 phút) và thử lần lượt:

1. **Local Sidecar (`ws://127.0.0.1`)** — trên Desktop nếu có bật (0 ms mạng, 0 băng thông).
2. **PC Cá Nhân (`wss://home.<domain>`)** — qua Cloudflare Named Tunnel (mạnh nhất cho Audio ASR).
3. **Oracle Cloud Free (`wss://oci.<domain>`)** — chạy 24/7, ổn định nhất cho Mode A & ASR nhẹ.
4. **In-Browser WASM (`onnxruntime-web`)** — chạy offline ngay trong trình duyệt cho Mode A nếu mất toàn bộ server.

---

## 4. Cấu Trúc Thư Mục Monorepo

```text
trans2vn/
├── AGENTS.md                 # Quy tắc cho mọi AI Coding Agent
├── plans/                    # Tài liệu kế hoạch, tech-stack & roadmap
├── contracts/                # JSON Schema dùng chung (WS protocol, Caption IR, Endpoints)
├── configs/                  # File cấu hình train (PC yếu) & serve (Oracle A1 / PC)
├── data/sample/              # Dữ liệu mẫu EN/JA/ZH → VI để test end-to-end
├── src/trans2vn/
│   ├── data/                 # OpenCC, NFC, lang_detect, subtitle parsers, dataset
│   ├── model/                # SentencePiece, DESD Transformer, Marian wrapper
│   ├── train/                # Trainer chống OOM + auto-resume + Seq-KD teacher
│   ├── export/               # Xuất CTranslate2 INT8, ONNX INT8, CoreML + Quality Gate
│   ├── inference/            # Engine Zero-PyTorch + LRU Cache
│   ├── serve/                # WebSocket Server (Fast/Heavy Lane, Auth, Opus, sherpa-onnx)
│   └── benchmark/            # Đo P50/P95/P99 latency, RAM RSS, ΔchrF++
├── extension/                # Extension Chrome MV3 + Safari (MAIN hook, Dual Renderer, WASM)
├── clients/
│   ├── ios/                  # Swift: ReplayKit (<35MB mmap) + Main App PiP
│   └── desktop/              # macOS ScreenCaptureKit + Windows WASAPI + Local Sidecar
├── deploy/                   # Dockerfile (amd64/arm64), compose, Caddy, Nginx, CF Worker
└── tests/                    # Contract tests, unit tests, soak & failover tests
```
