# Tài Liệu Thiết Kế Hệ Thế AI Flashcard Tự Động Cho Môn Trí Tuệ Nhân Tạo

## 1. Thông Tin Chung
* **Tên đề tài:** Nghiên cứu và xây dựng hệ thống tự động sinh flashcard hỗ trợ ôn tập môn Trí tuệ nhân tạo sử dụng mô hình ngôn ngữ lớn tiếng Việt.
* **Ngày lập:** 29-06-2026
* **Trạng thái:** Đã phê duyệt thiết kế sơ bộ (Draft Approved)
* **Đối tượng sử dụng:** Sinh viên và Giảng viên Khoa Công nghệ Thông tin, Trường Đại học Kỹ thuật – Công nghệ Cần Thơ (CTUT).

---

## 2. Bối Cảnh & Mục Tiêu

### 2.1. Bối cảnh (Lý do đề xuất)
Sinh viên ngành Công nghệ thông tin khi học môn Trí tuệ nhân tạo phải tiếp thu một lượng lớn kiến thức lý thuyết và thực hành chuyên sâu trong khi quỹ thời gian ôn tập lại hạn chế. Phương pháp flashcard kết hợp với đường cong quên lãng của Ebbinghaus là giải pháp hiệu quả, nhưng việc biên soạn thủ công tốn nhiều thời gian. Đề tài hướng tới việc tự động hóa quy trình này bằng Generative AI tiếng Việt để tạo ra công cụ tự học thông minh và cá nhân hóa.

### 2.2. Mục tiêu
1. **Mục tiêu tổng quát:** Xây dựng ứng dụng AI tự động tạo flashcard học tập cho môn Trí tuệ nhân tạo, giúp người học củng cố kiến thức nhanh, chính xác và hiệu quả.
2. **Mục tiêu cụ thể:**
   * Phát triển pipeline xử lý ngôn ngữ tự nhiên (NLP) phân tích, trích xuất và sinh câu hỏi từ tài liệu học tập AI.
   * Fine-tune mô hình ngôn ngữ tiếng Việt (**ViT5** và **ViBART**) cho tác vụ sinh flashcard.
   * Xây dựng giao diện web ứng dụng thuật toán ôn tập ngắt quãng (Spaced Repetition).
   * Đề xuất phương pháp đánh giá định lượng (ROUGE, BLEU, BERTScore) và định tính (thử nghiệm thực tế với sinh viên bằng kiểm định thống kê t-test).

---

## 3. Luồng Xử Lý Dữ Liệu & NLP Pipeline

Hệ thống áp dụng luồng **"Concept-focused Answer-aware Generation"** (Sinh câu hỏi hướng khái niệm dựa trên từ khóa trích xuất trước) để đảm bảo độ chính xác kiến thức chuyên ngành và sự đa dạng của câu hỏi.

```mermaid
graph TD
    A[Tài liệu đầu vào: PDF, Slide, Giáo trình AI] --> B[Tiền xử lý & Phân đoạn văn bản - Text Chunking]
    B --> C[Trích xuất khái niệm & Từ khóa trọng tâm - Concept Extraction]
    C -->|Cách 1: Thuật ngữ - Định nghĩa| D1[Lấy Định nghĩa trực tiếp từ ngữ cảnh]
    C -->|Cách 2: Câu hỏi - Đáp| D2[Mô hình ViT5 sinh Câu hỏi từ Từ khóa + Ngữ cảnh]
    D2 --> E[Mô hình ViBART trích xuất/sinh Câu trả lời chi tiết]
    D1 --> F[Bộ lọc & Xếp hạng chất lượng - Filtering & Ranking]
    E --> F
    F --> G[Bộ Flashcard hoàn chỉnh: Câu hỏi/Thuật ngữ + Câu trả lời/Định nghĩa]
    G --> H[Giao diện Web: Sinh viên ôn tập & Giảng viên đánh giá]
    H -->|Phản hồi của người dùng: Sửa/Xóa/Đánh giá| I[Cơ sở dữ liệu Feedback]
    I -->|Dữ liệu để tiếp tục Fine-tune| D2
```

### Chi tiết các bước xử lý:
1. **Tiền xử lý (Preprocessing):** Trích xuất văn bản từ slide bài giảng (`.pptx`) hoặc giáo trình (`.pdf`). Làm sạch ký tự đặc biệt, lọc bỏ các thành phần rác (header, footer, số trang). Tách văn bản thành các đoạn (chunks) có độ dài từ 200 - 300 từ.
2. **Trích xuất khái niệm (Concept Extraction):** Sử dụng các luật heuristic (cụm danh từ viết hoa, thuật ngữ tiếng Anh trong ngoặc đơn) kết hợp với mô hình rút trích từ khóa (như KeyBERT hoặc PhoNLP) để xác định các khái niệm AI cốt lõi trong đoạn văn (ví dụ: *Gradient Descent*, *Mạng Nơ-ron*, *Thuật toán A**).
3. **Sinh Flashcard song song:**
   * **Dạng Thuật ngữ - Định nghĩa (Term - Definition):** Từ khóa được trích xuất ở Bước 2 làm *Thuật ngữ* (Mặt trước), câu chứa từ khóa đó trong ngữ cảnh làm *Định nghĩa* (Mặt sau).
   * **Dạng Câu hỏi - Đáp (Q&A):**
     * **Sinh câu hỏi (QG):** Đưa đoạn văn gốc và từ khóa vào mô hình **ViT5-base** đã được fine-tune để sinh câu hỏi tương ứng với từ khóa đó.
     * **Sinh câu trả lời (QA/AE):** Đưa đoạn văn gốc và câu hỏi vừa sinh vào mô hình **ViBART-base** để trích xuất hoặc sinh câu trả lời chi tiết.
4. **Lọc & Xếp hạng (Filtering & Ranking):** Loại bỏ các câu hỏi quá ngắn, mơ hồ hoặc trùng lặp ý dựa trên độ tương đồng ngữ nghĩa.

---

## 4. Kiến Trúc Hệ Thống & Cơ Sở Dữ Liệu

### 4.1. Công nghệ triển khai (Tech Stack)
* **Backend:** Python + FastAPI (tối ưu cho việc tải và phục vụ mô hình học máy PyTorch/Hugging Face).
* **Frontend:** React / Next.js (giao diện web tương thích tốt trên cả máy tính và thiết bị di động).
* **Database:** PostgreSQL (lưu trữ thông tin người dùng, học phần, flashcard và lịch sử ôn tập).

### 4.2. Thuật toán ôn tập ngắt quãng (Spaced Repetition)
Hệ thống sử dụng thuật toán **SM-2 (SuperMemo-2)** để tính toán lịch ôn tập tối ưu cho sinh viên dựa trên độ cong quên lãng của Ebbinghaus. Khi lật thẻ, sinh viên tự đánh giá mức độ nhớ từ 0 đến 5 điểm. Khoảng thời gian ôn tập tiếp theo ($I$) được tính như sau:
* Lần đầu tiên: $I(1) = 1$ ngày.
* Lần thứ hai: $I(2) = 6$ ngày.
* Từ lần thứ 3 trở đi: $I(i) = I(i-1) \times EF$ (với $EF$ là hệ số độ dễ - Ease Factor, mặc định ban đầu là 2.5 và được cập nhật sau mỗi lần đánh giá).

### 4.3. Thiết kế Cơ sở Dữ liệu (Database Schema)

```mermaid
erDiagram
    USERS ||--o{ MATERIALS : "uploads"
    USERS ||--o{ REVIEW_LOGS : "performs"
    MATERIALS ||--o{ FLASHCARDS : "contains"
    FLASHCARDS ||--o{ REVIEW_LOGS : "tracked_in"
    FLASHCARDS ||--o{ FEEDBACKS : "receives"
    USERS ||--o{ FEEDBACKS : "gives"

    USERS {
        int id PK
        string username
        string password_hash
        string role "student / lecturer / admin"
        string email
    }

    MATERIALS {
        int id PK
        int user_id FK
        string title "Tên chương/bài giảng"
        string file_path "Đường dẫn file"
        text raw_content "Văn bản thô đã trích xuất"
        datetime uploaded_at
    }

    FLASHCARDS {
        int id PK
        int material_id FK
        string card_type "QA hoặc Term-Def"
        text front_content "Mặt trước: Câu hỏi / Thuật ngữ"
        text back_content "Mặt sau: Câu trả lời / Định nghĩa"
        string status "draft / approved"
        datetime created_at
    }

    REVIEW_LOGS {
        int id PK
        int user_id FK
        int flashcard_id FK
        int repetitions "Số lần ôn tập thành công"
        float ease_factor "Hệ số độ dễ (mặc định 2.5)"
        int interval_days "Số ngày chờ tới lần ôn tiếp theo"
        datetime next_review_date "Ngày ôn tập tiếp theo"
        datetime last_reviewed_at
    }

    FEEDBACKS {
        int id PK
        int user_id FK
        int flashcard_id FK
        int rating "1: Tốt, 0: Cần sửa, -1: Sai/Rác"
        text edited_front "Đề xuất sửa mặt trước"
        text edited_back "Đề xuất sửa mặt sau"
        text comment "Ghi chú của người dùng"
        datetime created_at
    }
```

---

## 5. Chiến Lược Huấn Luyện & Đánh Giá (Evaluation)

### 5.1. Tạo dữ liệu và Fine-tuning
* **Sinh dữ liệu tự động (Bootstrapping):** Sử dụng các mô hình ngôn ngữ lớn (như Gemini) để sinh các cặp Q&A mẫu từ giáo trình AI tiếng Việt làm tập dữ liệu thô.
* **Duyệt chuẩn (Gold Standard):** Nhóm nghiên cứu và giảng viên chọn lọc, sửa đổi để tạo tập dữ liệu huấn luyện chuẩn đạt từ 2.000 đến 5.000 mẫu.
* **Huấn luyện:** Thực hiện fine-tune mô hình **ViT5-base** (cho tác vụ QG) và **ViBART-base** (cho tác vụ QA) sử dụng thư viện `transformers` với thuật toán tối ưu hóa AdamW.

### 5.2. Đánh giá chất lượng mô hình (Model Evaluation)
* **Chỉ số tự động:** Đo lường trên tập dữ liệu kiểm thử (test set) bằng các chỉ số:
  * **ROUGE (1, 2, L)** và **BLEU (1-4)**: Đánh giá độ trùng khớp từ vựng.
  * **BERTScore (với PhoBERT)**: Đánh giá độ tương đồng ngữ nghĩa cấp độ từ/câu.
* **Đánh giá thủ công (Human Evaluation):** Hội đồng gồm 3 giảng viên chuyên ngành AI đánh giá ngẫu nhiên 200 thẻ flashcard sinh ra theo thang điểm 1-5 về 3 tiêu chí: *Tính chính xác khoa học*, *Độ rõ ràng & Ngắn gọn*, và *Tính trọng tâm của kiến thức*.

### 5.3. Đánh giá hiệu quả thực tế với sinh viên (User Study)
* **Thực nghiệm A/B Testing:**
  * Chia ngẫu nhiên 60 sinh viên lớp Trí tuệ nhân tạo thành 2 nhóm:
    * **Nhóm A (Đối chứng):** Tự ôn tập bằng giáo trình/slide truyền thống.
    * **Nhóm B (Thử nghiệm):** Ôn tập bằng hệ thống AI Flashcard có tích hợp thuật toán SM-2.
  * Tổ chức làm bài kiểm tra đánh giá kiến thức sau 1 tuần và 3 tuần.
* **Phân tích thống kê:** Sử dụng kiểm định giả thuyết **Independent t-test** trên phần mềm thống kê để so sánh điểm số trung bình của hai nhóm nhằm kết luận hiệu quả ghi nhớ thực tế ($p < 0.05$).
* **Đánh giá trải nghiệm:** Sử dụng thang đo độ hữu dụng của hệ thống **SUS (System Usability Scale)** để thu thập ý kiến sinh viên nhóm B.

---

## 6. Thiết Kế Sơ Bộ Giao Diện (UI/UX)

### 6.1. Trang quản lý của Giảng viên (Tải tài liệu & Duyệt thẻ)
* Cho phép tải tài liệu dạng kéo thả.
* Hiển thị danh sách các flashcard do AI sinh dưới dạng bảng/danh sách. Giảng viên có thể nhấn nhanh: `[Duyệt]` (để đưa vào hệ thống học tập), `[Sửa]` (chỉnh sửa trực tiếp nội dung), hoặc `[Xóa]` (nếu câu hỏi bị sai hoặc trùng lặp).

### 6.2. Trang ôn tập của Sinh viên (Giao diện thẻ lật)
* **Mặt trước:** Hiển thị câu hỏi hoặc thuật ngữ một cách trực quan, tối giản để tăng sự tập trung.
* **Nút bấm:** `[Xem đáp án]`.
* **Mặt sau:** Hiển thị câu trả lời hoặc định nghĩa chi tiết.
* **Thang đánh giá độ nhớ:** 6 nút bấm trực quan từ `0` (Chưa nhớ) đến `5` (Rất dễ) để hệ thống tự động tính ngày ôn tập tiếp theo.
* **Nút báo cáo:** Biểu tượng thùng rác/báo lỗi để sinh viên gửi phản hồi khi phát hiện lỗi kiến thức.
