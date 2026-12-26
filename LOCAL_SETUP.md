# Hướng Dẫn Cài Đặt & Chạy Server Trans2VN Trên Máy Local (EN / JA / ZH → VI)

Hướng dẫn này giúp bạn tự cài **server dịch phụ đề Zero-PyTorch** + tải đủ **3 model INT8 (EN / JA / ZH → VI)** trực tiếp trên máy cá nhân (**macOS / Windows / Linux**, chỉ cần CPU, không cần GPU rời).

- **Dung lượng sau khi nén INT8:** ~230 MB cho cả 3 model (~75 MB/model, script tự xóa file `.zip` thô sau khi nén).
- **RAM khi chạy:** ~300–500 MB (Zero PyTorch, dùng `CTranslate2 INT8 + uvloop + websockets`).
- **Yêu cầu:** Python `3.10` – `3.13` (khuyến nghị `3.12` hoặc `3.13`).

---

## Bước 1: Tải & giải nén mã nguồn (bản ZIP)

1. Trên GitHub repo `duchuvo1998/trans2vn`, bấm **Code → Download ZIP** (hoặc tải `https://github.com/duchuvo1998/trans2vn/archive/refs/heads/main.zip`).
2. Giải nén ra thư mục (ví dụ `trans2vn-main`) và mở Terminal / PowerShell đi vào thư mục đó:

```bash
cd trans2vn-main
```

---

## Bước 2: Tạo môi trường ảo & cài gói Server (Zero-PyTorch)

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[serve]"
```

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[serve]"
```

*(Nếu PowerShell chặn chạy script kích hoạt venv, chạy 1 lần: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)*

---

## Bước 3: Tải & nén 3 model EN / JA / ZH → VI sang CTranslate2 INT8

Chạy đúng 1 lệnh (tự tải 3 model Helsinki-NLP Tatoeba-MT sạch bản quyền, nén `int8` vào `models/ct2/{en,ja,zh}-vi-int8`, tự xóa file `.zip` tạm):

```bash
python scripts/setup_models.py
```

Các tùy chọn hữu ích:
- Chỉ tải trước tiếng Anh (`en→vi`): `python scripts/setup_models.py --langs en`
- Tải 2 ngôn ngữ: `python scripts/setup_models.py --langs en ja`
- Giữ lại file `.zip` gốc trong `models/_downloads/`: `python scripts/setup_models.py --keep-zips`

Kiểm tra sau khi chạy xong sẽ có đủ 3 thư mục:
```text
models/ct2/en-vi-int8/model.bin
models/ct2/ja-vi-int8/model.bin
models/ct2/zh-vi-int8/model.bin
```

---

## Bước 4: Chạy Server Local (`ws://127.0.0.1:8765`)

### macOS / Linux

```bash
TRANS2VN_AUTH_TOKEN=dev-local-token \
python -m trans2vn.serve.ws_server --config configs/serve_local.yaml
```

### Windows (PowerShell)

```powershell
$env:TRANS2VN_AUTH_TOKEN = "dev-local-token"
python -m trans2vn.serve.ws_server --config configs/serve_local.yaml
```

Khi server lên thành công sẽ in:
```text
Trans2VN WS server listening on ws://127.0.0.1:8765 (compression=None, max_asr=2, heartbeat=25s, models=['en', 'ja', 'zh'])
```

*(Ghi chú: Bạn nên đổi `dev-local-token` thành chuỗi bí mật riêng nếu mở ra mạng ngoài / Cloudflare Tunnel.)*

---

## Bước 5: Kiểm tra nhanh Server đang hoạt động

Mở **1 cửa sổ Terminal / PowerShell mới** (đã kích hoạt `.venv`):

### 1. Kiểm tra HTTP Health Check

```bash
curl http://127.0.0.1:8765/health
```

Kết quả mong đợi:
```json
{"status":"ok","service":"trans2vn","ws_path":"/ws","models":["en","ja","zh"],"backend":"ct2-int8","lanes":["nmt","asr"]}
```

### 2. Test dịch WebSocket thật (EN / JA / ZH → VI)

```bash
python -c '
import asyncio, json, websockets

async def test():
    async with websockets.connect("ws://127.0.0.1:8765/ws", compression=None) as ws:
        await ws.send(json.dumps({"t": "auth", "k": "dev-local-token", "v": 1}))
        print("AUTH:", await ws.recv())
        for q, lang, text in [
            (1, 1, "Welcome back to my channel, today we will build a fast translator."),
            (2, 2, "皆さんこんにちは、今日はよろしくお願いします。"),
            (3, 3, "這個軟體非常好用，而且速度很快。"),
        ]:
            await ws.send(json.dumps({"t": "tr", "q": q, "l": lang, "s": text}))
            print("TR:", await ws.recv())

asyncio.run(test())
'
```

---

## Bước 6: Kết nối Chrome / Edge / Brave Extension

1. Mở trình duyệt vào `chrome://extensions`
2. Bật **Developer mode** (góc trên bên phải)
3. Bấm **Load unpacked** → chọn thư mục `extension/` bên trong thư mục vừa giải nén
4. Bấm icon **Trans2VN** trên thanh công cụ trình duyệt, điền:
   - **Endpoint URL:** `ws://127.0.0.1:8765/ws`
   - **API Token:** `dev-local-token` (khớp với `TRANS2VN_AUTH_TOKEN` ở Bước 4)
   - Bấm **Save** → đèn trạng thái chuyển xanh **Local Sidecar**
5. Mở một video YouTube có phụ đề EN / JA / ZH (hoặc bật CC) để thấy phụ đề tiếng Việt hiển thị đè trực tiếp!

---

## Xử lý nhanh lỗi thường gặp

| Lỗi | Cách xử lý |
| :--- | :--- |
| `ctranslate2` không cài được trên Python 3.14 | Dùng Python `3.12` hoặc `3.13` khi tạo `.venv` (`py -3.12 -m venv .venv` hoặc `python3.12 -m venv .venv`). |
| `models=['sample-fallback']` | Server chưa thấy `models/ct2/*/model.bin` — đảm bảo bạn chạy lệnh từ đúng thư mục gốc `trans2vn-main` và đã chạy Bước 3. |
| Extension báo `Offline WASM` | Kiểm tra Bước 4 còn đang chạy và token trong popup khớp với `TRANS2VN_AUTH_TOKEN`. |
| Muốn dùng thêm Safari macOS/iOS | Chạy `xcrun safari-web-extension-converter extension/` trên macOS (xem thêm `clients/ios/README.md`). |
