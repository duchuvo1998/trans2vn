# Kế Hoạch Dự Án `trans2vn`

**Mục tiêu:** Dịch phụ đề video trực tiếp từ **Anh / Nhật / Trung (giản & phồn thể) → Tiếng Việt**, đạt **độ trễ siêu thấp**, chạy được trên **VPS Free**, **tự train được trên PC thường** (không cần VGA mạnh), và **hiển thị đè lên toàn hệ thống** (cả trình duyệt lẫn app ngoài).

---

## Hệ Thống Hoạt Động Như Thế Nào? (Tóm Tắt 30 Giây)

1. **Khi xem web có phụ đề gốc** (YouTube, Bilibili, Coursera, HTML5...):
   - Extension chặn trực tiếp file/request phụ đề gốc → gửi danh sách câu lên server dịch trước → hiển thị khớp từng mili-giây theo `video.currentTime` (**độ trễ cảm nhận `< 1 ms`**).
2. **Khi xem web không có phụ đề hoặc xem trên App khác** (YouTube App, TikTok, Game...):
   - Client bắt âm thanh phát ra → cắt khoảng lặng (VAD) → nén Opus siêu nhẹ → gửi lên server tách chữ (ASR) + dịch nhanh (**riêng bước dịch chỉ `5–14 ms`**) → hiện phụ đề nổi đè lên màn hình.
3. **Khi mạng/VPS chết:**
   - Trình duyệt tự chuyển sang chạy file model siêu nhỏ (`10–20 MB`) ngay bằng **WASM** để vẫn dịch được phụ đề gốc offline.

```mermaid
flowchart LR
    C["Client<br/>Chrome / Safari / iOS / Desktop"] -->|"1. Ưu tiên"| L["Local máy tính<br/>ws://127.0.0.1"]
    C -->|"2. Dự phòng"| H["PC cá nhân<br/>Cloudflare Tunnel (wss://)"]
    C -->|"3. Dự phòng 24/7"| O["Oracle Cloud Free<br/>ARM 2 CPU / 12GB RAM"]
    C -.->|"4. Khi mất mạng (Web)"| W["Browser WASM<br/>Chạy offline 10–20 MB"]
```

---

## Danh Sách Tài Liệu

| File | Đọc để biết gì? |
| :--- | :--- |
| [tech-stack.md](./tech-stack.md) | **Danh sách đầy đủ công nghệ, framework, thư viện và kỹ thuật** ở từng tầng |
| [01-architecture.md](./01-architecture.md) | **Sơ đồ kiến trúc**, luồng chạy 2 chế độ, cách tách tải server & cấu trúc thư mục |
| [02-model-and-training.md](./02-model-and-training.md) | **Model thuần dịch siêu nhẹ** & cách tự train trên PC thường (không tràn VRAM) |
| [03-free-vps-and-protocol.md](./03-free-vps-and-protocol.md) | **Deploy Free VPS / Cloudflare Tunnel** & định dạng gói tin WebSocket siêu gọn |
| [04-clients-browser-and-system-wide.md](./04-clients-browser-and-system-wide.md) | **Extension Chrome/Safari** (bắt caption + Fullscreen) & **App đè toàn hệ thống** (iOS/Desktop) |
| [05-risks-and-roadmap.md](./05-risks-and-roadmap.md) | **Các lỗi hay gặp + cách tránh** & **Roadmap 7 Phase** (không timeline) |
| [../AGENTS.md](../AGENTS.md) | **Quy tắc dành cho AI Coding Agents** khi viết code cho repo này |
