# 03. Hạ Tầng Free VPS & Giao Thức WebSocket Siêu Nhẹ

## 1. Chọn Nền Tảng Free Nào? Bỏ Nền Tảng Nào? (Thực Tế 2025–2026)

| Nền tảng | Dùng làm gì? | Lý do ngắn gọn |
| :--- | :--- | :--- |
| **Oracle Cloud Always Free A1** *(2 OCPU ARM / 12 GB RAM, 10 TB egress)* | **Server 24/7 chính** (Mode A NMT + 1–2 slot ASR nhẹ) | Miễn phí bền nhất, đủ RAM chạy Zero-PyTorch NMT + `sherpa-onnx` (~2.5–3.2 GB RAM, tự vượt mức >20% RAM nên không bị Oracle thu hồi do idle). |
| **PC cá nhân + Cloudflare Named Tunnel** | **Server mạnh cho Audio ASR / Burst** | Miễn phí SSL `wss://`, xuyên mạng nhà không cần mở port. *Bắt buộc dùng Named Tunnel cố định, không dùng Quick-tunnel.* |
| **Cloudflare Workers + KV** | **Danh bạ Endpoint (Control Plane)** | 100k req/ngày free; giúp client biết server nào đang sống để tự failover. |
| **Browser WASM (`onnxruntime-web`)** | **Dự phòng offline cho Mode A** | Tải 1 file `10–20 MB` khi cả VPS lẫn PC nhà đều tắt. |
| **Render / Fly / Koyeb / HF Spaces Free** | **KHÔNG dùng chạy model chính** | Render chỉ 512 MB RAM & ngủ sau 15 phút; Koyeb đã ngừng free; Fly tính credit; HF Spaces siết app động & tự ngủ. |

---

## 2. Giao Thức WebSocket Tối Giản (Giảm Độ Trễ & Băng Thông)

Mọi kết nối ra Internet bắt buộc dùng **`wss://`** (trang HTTPS như YouTube/Safari sẽ chặn `ws://` ngoài localhost).

### 4 Quy Tắc Tối Ưu Đường Truyền
1. **Xác thực bằng Token ở gói đầu tiên:** `{"t":"auth","k":"<TOKEN>","v":1}` (không nhét token lên URL tránh lộ log proxy).
2. **Heartbeat 25 giây (`{"t":"p"}` ↔ `{"t":"q"}`):** Vừa tránh Cloudflare cắt kết nối sau **100s im lặng**, vừa giữ Chrome MV3 Service Worker không ngủ sau **30s**.
3. **Tắt `permessage-deflate`:** Không bật nén WS mặc định cho frame nhỏ (`< 256 B`) để giảm độ trễ CPU và tiết kiệm ~200–300 KB RAM mỗi kết nối.
4. **Không gửi thừa dữ liệu:**
   - **Mode A (Batch phụ đề):** Client giữ bảng `cueId → [startMs, endMs]` ở máy mình, chỉ gửi cặp `[cueId, text]` lên server → cắt **40–60% kích thước gói tin**.
   - **Mode B (Audio):** Chạy **Client VAD** cắt khoảng lặng + nén **Opus 16–24 kbps** (chỉ 2–3 KB/s thay vì 32 KB/s PCM16 thô). Riêng khi nối `ws://127.0.0.1` (Local Sidecar) mới gửi PCM16 thô để đỡ tốn bước nén.

### Định Dạng Gói Tin Chuẩn

```text
[0] Khởi tạo ngữ cảnh phiên video (1 lần mỗi video — tạo Session Memory ~10 KB trên server):
    Client → {"t":"ctx","sid":"yt_abc123","dom":"anime","reg":"anh-em","gl":[["Sensei","Thầy"]]}
    Server → {"t":"ctx","sid":"yt_abc123","ok":1}

[1] Dịch 1 câu live (Server tự ghép 3–5 câu trước trong Session Memory + gl/reg):
    Client → {"t":"tr","q":42,"l":0,"sid":"yt_abc123","s":"Welcome back."}
    Server → {"t":"tr","q":42,"l":1,"o":"Chào mừng mọi người quay lại nha.","ms":9.1,"c":0}

[2] Dịch batch theo cửa sổ 16–64 cue (KHÔNG gửi timestamp; Server giữ mạch cả đoạn + Session Memory):
    Client → {"t":"b","q":43,"l":2,"sid":"yt_abc123","c":[[101,"皆さんこんにちは"],[102,"始めましょう"]]}
    Server → {"t":"b","q":43,"l":2,"c":[[101,"Chào cả nhà nhé"],[102,"Mình bắt đầu thôi nào"]],"ms":21.5}

[3] Audio Binary Frame (Header cố định 6 bytes + Payload):
    [Byte 0: type 0x01=Opus, 0x02=Flush, 0x03=PCM16_Local]
    [Byte 1: lang_flags (0=auto, 1=en, 2=ja, 3=zh)]
    [Byte 2..5: uint32 seq_id]
    [Byte 6..N: audio payload]
    Server → {"t":"cap","q":108,"f":1,"l":3,"s":"大家好","o":"Chào mọi người nha","ams":135,"nms":8.4}
```

---

## 3. Footprint Server Nhẹ Nhất Có Thể

| Thành phần Server | RAM ước tính (RSS) | Ghi chú |
| :--- | :---: | :--- |
| **MVP (Phase 1–3):** `Python 3.12 + uvloop + websockets + ctranslate2 INT8` (1 worker, 0 PyTorch, 0 FastAPI) | **~110–150 MB** (1 cặp) / **~160–220 MB** (3 cặp) | Cực gọn, dễ viết, có LRU Cache 50k câu (~15 MB RAM, `< 0.05 ms` hit). |
| **Nâng cấp tùy chọn (Phase 4+):** Gateway **Rust (`tokio-tungstenite`) / Go + C++ FFI** | **~60–110 MB** (1 cặp) | Chịu tải nhiều kết nối đồng thời hơn, không có Python GIL. |
| **Khi bật thêm ASR (`sherpa-onnx` INT8)** | +150–400 MB / ngôn ngữ | Chạy trên Oracle A1 (12 GB RAM), PC nhà hoặc Local Sidecar. |
