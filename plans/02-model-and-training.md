# 02. Model Siêu Nhẹ & Custom Training Trên PC Thường

## 1. Tại Sao Model Nhẹ Được Tới `10–20 MB` & Chạy `5–14 ms`?

Điểm chậm nhất của model dịch trên CPU nằm ở **Decoder chạy từng từ một** và **lớp Output Softmax nhân trên toàn bộ từ vựng**. Ta cắt gọn đồng thời cả 2 chỗ:

1. **DESD (6 tầng Encoder + 1–2 tầng Decoder):** Encoder xử lý song song rất nhanh; Decoder cực nông giúp sinh từng chữ nhanh gấp 3–5×.
2. **Tách 3 model riêng (`en→vi`, `ja→vi`, `zh→vi`) + Lazy-load:** Tránh tranh dung lượng giữa CJK và Latin; web chỉ tải đúng 1 cặp đang xem.
3. **Tying thông minh:**
   - `en→vi`: dùng chung vocab 16k (3-way tied).
   - `ja→vi` & `zh→vi`: dùng **Asymmetric 2-way tying** (`src=16k`, **`tgt=8k–12k` thuần tiếng Việt**) để không lãng phí Softmax tính cho chữ Hán/Nhật và không bị rò ký tự CJK ra bản dịch.
4. **CTranslate2 INT8 + `vmap` Lexical Shortlist + `beam_size=1`:** Giảm ~4× dung lượng file, thu hẹp Softmax xuống 1.5k–3k từ ứng viên và gắn chốt chống lặp (`no_repeat_ngram_size=3`).

| Thế hệ | Kiến trúc | Tham số | File INT8 / cặp | Tốc độ CPU | Cách dùng |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1 (Làm trước)** | Fine-tune `OPUS-MT` (Marian, Apache-2.0) | ~74M | ~75–85 MB | ~15–30 ms | Ra sản phẩm nhanh, dễ fine-tune trên PC thường |
| **v2 (Tối ưu sâu)** | **DESD 6-Enc / 1–2 Dec** (Seq-KD từ Teacher Apache-2.0) | **10M–19M** | **10–20 MB** | **5–14 ms** | Nhẹ nhất cho VPS Free, Browser WASM & CoreML iOS |

> **Lưu ý bản quyền:** Dùng 100% nguồn **Apache-2.0** (`OPUS-MT`, `MADLAD-400-3B`, `Qwen2.5-1.5B`). Không dùng `NLLB-200` hay `SeamlessM4T` vì bị khóa **phi thương mại (CC-BY-NC)**.

---

## 2. Chuẩn Hóa Dữ Liệu Bắt Buộc (Train & Inference Phải Giống Hệt Nhau)

- **Tiếng Trung (Giản & Phồn thể):** Chạy **OpenCC (`t2s` / `tw2sp`)** để gộp về 1 dạng chuẩn (không làm bước này sẽ vỡ 20–30% từ vựng khi xem kênh Đài Loan/Hồng Kông).
- **Tiếng Việt:** Ép chuẩn **Unicode NFC** (chống lỗi tách dấu tổ hợp).
- **Làm sạch phụ đề:** Xóa thẻ ASS (`{\an8}`), `[Music]`, dòng quảng cáo subteam, lọc trùng bằng MinHash và kiểm tra đúng ngôn ngữ bằng `lid.176`.
- **Tokenizer:** **SentencePiece Unigram** (`byte_fallback=True`, `character_coverage=0.9995`, `split_digits=True`) — xử lý chuẩn tiếng Nhật/Trung không có dấu cách.
- **Giữ ngữ cảnh dài & Chống dịch ngang ("không giống Google Dịch"):**
  1. **Clause Merging (Gộp mệnh đề bị cắt):** Với Mode A, gộp các cue không có dấu kết câu (`. ? ! 。 ？ ！`) thành câu hoàn chỉnh rồi mới dịch, sau đó chia lại dòng về đúng mốc `[startMs, endMs]`.
  2. **Sliding-Window Context Encoder (3–5 câu liền kề):** Encoder nhận `<dom:...> <reg:...> <prev> c_{t-3} | c_{t-2} | c_{t-1} <cur> c_t <next> c_{t+1}` và **chỉ decode `c_t`**. Vì Encoder chạy song song, thêm ngữ cảnh chỉ tốn **+1–3 ms** nhưng giải quyết triệt để ẩn chủ ngữ (JA/ZH pro-drop) và đoán đúng nghĩa từ đa nghĩa.
  3. **Session Memory xuyên suốt cả video (~10 KB/video):** Khóa **cặp xưng hô** và **Glossary tên riêng/thuật ngữ** (tự trích xuất + cho phép người dùng chỉnh) truyền qua control tag / placeholder injection.
  4. **Document-Level Seq-KD (Bí quyết dịch mượt ở kích thước 15–20 MB):** Khi chạy Teacher Apache-2.0 (`Qwen2.5-7B` / `MADLAD`) offline trên Kaggle/Colab Free, **cho Teacher dịch cả đoạn hội thoại dài 10–20 câu** theo văn phong khẩu ngữ tiếng Việt tự nhiên (đúng trợ từ *nhé/nha/đấy/ạ*, thoáng ý, không word-by-word) rồi chưng cất xuống DESD Student.
  5. **2-Pass Refinement (tùy chọn cho VOD trên PC nhà):** Pass 1 DESD dịch tức thì để xem ngay; Pass 2 chạy nền bằng `Qwen2.5-1.5B` INT4 cập nhật bộ nhớ thuật ngữ/xưng hô và chuốt các đoạn khó trước khi video phát tới.

### Huấn Luyện Riêng Văn Phong & Xưng Hô Tiếng Việt (Pronoun & Register Control)

Để 1 câu tiếng Anh như `"What are you doing?"` được dịch đúng sắc thái mà không làm nhiễu model lúc học, dữ liệu train bắt buộc áp dụng 3 kỹ thuật:

1. **Gắn Control Token Xưng Hô (`<reg:...>`) & Chủ Đề (`<dom:...>`):**
   - `<reg:minh-ban>` *(mình – các bạn / mọi người)* → Vlog, YouTube, Review: *"Bạn đang làm gì thế?"*
   - `<reg:toi-ban>` *(tôi – anh/chị / các bạn + ạ)* → Tin tức, công việc, học thuật: *"Anh/chị đang làm gì ạ?"*
   - `<reg:anh-em>` / `<reg:em-anh>` *(anh – em, trên – dưới)* → Phim, hội thoại thân mật: *"Em đang làm gì đấy?"*
   - `<reg:tao-may>` / `<reg:to-cau>` *(bạn bè suồng sã / game / reaction)* → *"Mày đang làm cái gì vậy?"*
   - `<reg:ta-nguoi>` *(cổ trang / tiên hiệp / anime fantasy)* → *"Ngươi đang làm gì thế?"*
   - `<reg:auto>` → Tự suy từ ngữ cảnh `<prev>` và manh mối JA/ZH (`俺/僕/先輩/先生/朕/道友`).
2. **Tự động gán nhãn ngược từ câu tiếng Việt (Auto-Tagging — không cần dán tay):**
   - Script tiền xử lý quét đại từ & trợ từ trong **câu đích tiếng Việt** để tự gắn nhãn `<reg:...>` cho hàng trăm nghìn câu song ngữ; câu không có đại từ thì kế thừa nhãn của 2–3 câu trước trong cùng đoạn.
   - Áp dụng **Tag Dropout (20–30% đổi thành `<reg:auto>`)** để khi người dùng không chọn preset thủ công, model vẫn tự đoán xưng hô tự nhiên từ ngữ cảnh.
3. **Đánh dấu đổi vai hội thoại (`<spk:A>`, `<spk:B>`):**
   - Khi phụ đề có dấu đổi người nói (`- `) hoặc nhận diện đổi giọng (diarization ở Mode B), gắn thẻ đổi vai để model tự đảo chiều xưng hô (*A xưng anh–em → B đáp lại em–anh*, tránh cả hai cùng xưng *anh*).

---

## 3. Cách Tự Train Trên PC Thường (Không Cần VGA Mạnh)

Bộ trainer tự nhận phần cứng và bảo vệ VRAM/tiến độ tự động:

| Máy của bạn | Cấu hình tự động | Trải nghiệm thực tế |
| :--- | :--- | :--- |
| **GPU 4–8 GB (GTX 1660, RTX 3050/3060)** | `bf16` (RTX 30xx+) hoặc `fp16` có NaN-guard (GTX 16xx) + `max_tokens=1536–3072` + `grad_accum` | Fine-tune v1 và train DESD v2 mượt, tốn chỉ ~2–4 GB VRAM. |
| **Mac Apple Silicon (8–16 GB RAM)** | PyTorch `mps` (`fp16`), tự tắt `bitsandbytes`, dọn cache định kỳ | Chạy tốt cả fine-tune lẫn DESD. |
| **PC chỉ có CPU** | `fp32`, batch nhỏ | Chạy smoke test nhanh trên bộ mẫu; fine-tune tập chuyên ngành nhỏ (1k–20k câu). |
| **Kaggle / Colab Free (T4 16 GB)** | `fp16` + sync checkpoint | Dùng để chạy Teacher tạo dữ liệu Seq-KD cho bản v2 (≥ 500k câu). |

**3 cơ chế an toàn bắt buộc trong code training:**
1. **Dynamic Token-Budget Batching:** Gom batch theo tổng số token (không gom theo số câu cố định) → **không bao giờ dính `CUDA OOM`** dù gặp câu phụ đề lỗi siêu dài.
2. **Atomic Auto-Resume:** Ghi checkpoint kiểu `.tmp → fsync → os.replace` kèm vị trí dataloader + bật wake-lock chống máy tự ngủ → tắt máy mở lại train tiếp đúng bước cũ.
3. **Fine-tune tiếp (`--resume-from`) + Quality Gate:** Khi có thêm dữ liệu chuyên ngành (anime, IT, phim...), fine-tune tiếp từ `best.pt` (trộn 20–30% dữ liệu chung chống quên); chỉ xuất file INT8 khi **`ΔchrF++ <= 0.5`**.
