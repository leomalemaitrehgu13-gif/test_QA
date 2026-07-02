# Tài Liệu Thiết Kế: Hệ Thống Sinh Q&A Tiếng Việt (ViQAG-Style)

## 1. Thông Tin Chung
* **Tên tài liệu:** Thiết kế chi tiết hệ thống sinh câu hỏi và đáp án tự động hỗ trợ học tập môn Trí tuệ nhân tạo.
* **Ngày lập:** 02-07-2026
* **Trạng thái:** Chờ phê duyệt (Pending Approval)
* **Tác giả:** Antigravity (AI Assistant)

---

## 2. Bối Cảnh & Mục Tiêu

Hệ thống sinh Flashcard tự động cho môn Trí tuệ nhân tạo cần tạo ra các thẻ học tập chất lượng cao và đa dạng từ tài liệu đầu vào (PDF/PPTX). 
Thay vì chỉ dựa vào mô hình Answer Extraction (AE) vốn sinh ra lượng câu hỏi rất hạn chế, hệ thống này thiết kế luồng sinh Q&A dựa trên việc trích xuất các từ khóa/khái niệm quan trọng trước (Concept/Keyword Extraction), sau đó sử dụng mô hình T5 QG để tạo câu hỏi và thực hiện chấm điểm, xếp hạng để lưu lại các câu hỏi chất lượng nhất.

Hệ thống đồng thời hỗ trợ cả 2 dạng thẻ học:
1. **Dạng Thuật ngữ - Định nghĩa (Term - Definition):** Trích xuất trực tiếp thuật ngữ và định nghĩa tương ứng của nó từ ngữ cảnh.
2. **Dạng Câu hỏi - Đáp (Q&A):** Sinh câu hỏi tự động bằng mô hình ViT5, sau đó xếp hạng lọc câu hỏi chất lượng và lưu kèm câu trả lời tương ứng.

---

## 3. Kiến Trúc Hệ Thống & Phân Định Component

Hệ thống được tổ chức thành các module Python độc lập, dễ bảo trì và kiểm thử:

```
├── requirements.txt            # Quản lý thư viện phụ thuộc (torch, transformers, underthesea, pytest, datasets)
├── data
│   └── examples_ai_flashcard   # Chứa các file train.jsonl, validation.jsonl, test.jsonl từ repo tác giả
├── src
│   ├── preprocessing
│   │   ├── cleaner.py          # Làm sạch text thô (bỏ số trang, header, footer)
│   │   ├── extractor.py        # Rút trích text từ slide (.pptx) và giáo trình (.pdf)
│   │   ├── chunker.py          # Phân đoạn văn bản (200-300 từ) dựa trên ranh giới câu
│   │   └── sentence_splitter.py # Tách câu tiếng Việt không phụ thuộc spaCy
│   └── generation
│       ├── __init__.py
│       ├── extractor.py        # Trích xuất từ khóa/cụm danh từ tiếng Việt (Keyword Extractor)
│       ├── generator.py        # Bộ tạo Q&A bằng mô hình ViT5 QG kết hợp Ranker
│       └── finetune.py         # Script fine-tune mô hình ViT5 QG trên tập dữ liệu chuyên ngành
└── tests
    ├── preprocessing
    │   ├── test_cleaner.py
    │   ├── test_extractor.py
    │   ├── test_chunker.py
    │   └── test_sentence_splitter.py
    └── generation
        └── test_generator.py   # Test cho bộ generator sử dụng Mocking
```

---

## 4. Luồng Xử Lý Chi Tiết (Data Flow)

Luồng xử lý từ tài liệu thô đầu vào đến khi ra bộ Flashcards hoàn chỉnh được thể hiện qua sơ đồ dưới đây:

```mermaid
graph TD
    A[Tài liệu đầu vào: PDF, PPTX] -->|extractor.py| B[Text thô]
    B -->|cleaner.py| C[Text sạch]
    C -->|chunker.py| D[Các đoạn văn 200-300 từ]
    D -->|sentence_splitter.py| E[Tách thành các câu đơn]
    E --> F[generation/extractor.py: Trích xuất Từ khóa/Khái niệm]
    F -->|Dạng 1| G[Thuật ngữ - Định nghĩa]
    F -->|Dạng 2| H[Sinh Câu hỏi - Đáp Q&A]
    
    G -->|Từ khóa làm Thuật ngữ| G1[Mặt trước: Từ khóa]
    G -->|Câu chứa từ khóa làm Định nghĩa| G2[Mặt sau: Định nghĩa]
    
    H -->|Đóng tag hl quanh từ khóa trong context| H1[Input cho ViT5]
    H1 -->|ViT5-QG sinh câu hỏi| H2[Câu hỏi thô]
    H2 -->|Bộ lọc Ranker| H3[Lọc & Xếp hạng Câu hỏi tốt nhất]
    H3 -->|Flashcard Q&A| H4[Mặt trước: Câu hỏi tốt nhất / Mặt sau: Từ khóa trả lời]
```

---

## 5. Thiết Kế Các Module

### 5.1. Module Tách câu tiếng Việt (`sentence_splitter.py`)
* **Mục tiêu:** Tách đoạn văn thành các câu đơn để phục vụ phân đoạn (chunking) và trích xuất ngữ cảnh. Không sử dụng spaCy (để giảm nhẹ dung lượng thư viện tải về).
* **Giải pháp:** Sử dụng Regular Expression để chia câu dựa trên dấu câu cuối câu (`.`, `?`, `!`, dòng mới) đồng thời xử lý ngoại lệ cho các từ viết tắt phổ biến trong tiếng Việt (như `TS.`, `ThS.`, `đ/c.`, `NXB.`, `Vd.`, `câu.`).

### 5.2. Module Phân đoạn văn bản (`chunker.py`)
* **Mục tiêu:** Nhóm các câu thành các đoạn văn (chunks) có độ dài tối ưu (từ 200 đến 300 từ) để đưa vào mô hình ngôn ngữ lớn (không vượt quá 512 tokens).
* **Giải pháp:** Duyệt qua danh sách câu từ bộ tách câu, tính toán tổng số từ hiện tại. Nếu thêm câu tiếp theo vượt quá `max_words` (300 từ) và độ dài hiện tại đạt trên `min_words` (200 từ), ta sẽ đóng chunk và bắt đầu chunk mới (có hỗ trợ chồng lấp `overlap` nếu cần).

### 5.3. Module Trích xuất Từ khóa (`generation/extractor.py`)
* **Mục tiêu:** Trích xuất các khái niệm chính trong đoạn văn làm cơ sở để sinh câu hỏi và định nghĩa.
* **Giải pháp:** Sử dụng thư viện `underthesea` để thực hiện gán nhãn từ loại (POS Tagging) và phân tách cụm từ (Chunking). Lọc lấy các cụm danh từ (Noun Phrases - NP) làm từ khóa/khái niệm mục tiêu. Loại bỏ các từ khóa quá ngắn (dưới 2 ký tự) hoặc quá dài (trên 6 từ).

### 5.4. Module Sinh Q&A và Bộ lọc Xếp hạng (`generation/generator.py`)
* **Mục tiêu:** Sinh câu hỏi tiếng Việt bằng mô hình ViT5 và lọc bỏ các câu hỏi kém chất lượng.
* **Chi tiết sinh Q&A:**
  * Sử dụng mô hình Hugging Face `namngo/pipeline-vit5-viquad-qg`.
  * Khai báo `<hl>` là special token trong Tokenizer.
  * Với mỗi từ khóa được trích xuất trong đoạn văn:
    * Thay thế từ khóa đầu tiên tìm thấy bằng `<hl> từ_khóa <hl>` trong đoạn văn.
    * Thêm tiền tố nhiệm vụ: `generate question: <hl> từ_khóa <hl> đoạn_văn`.
    * Đưa qua mô hình Seq2Seq để generate ra câu hỏi.
* **Bộ lọc và Xếp hạng (QAG Ranker):**
  * Mỗi câu hỏi sinh ra sẽ được chấm điểm chất lượng thông qua các quy tắc heuristic:
    1. **Sự hiện diện của từ để hỏi (Interrogative Word check):** Điểm cộng nếu câu hỏi chứa các từ như `là gì`, `tại sao`, `như thế nào`, `gì`, `ở đâu`, `khi nào`.
    2. **Độ dài câu hỏi (Length penalty):** Câu hỏi tối ưu nên từ 6 đến 25 từ. Phạt điểm nếu câu hỏi quá ngắn (dưới 4 từ) hoặc quá dài (trên 35 từ).
    3. **Tính trùng lặp (Repetition check):** Điểm trừ nếu câu hỏi lặp lại nguyên văn quá nhiều từ trong ngữ cảnh mà không có sự biến đổi cấu trúc câu hỏi.
  * Chỉ giữ lại các câu hỏi đạt điểm chất lượng tối thiểu và xếp hạng lấy các câu hỏi hàng đầu.

### 5.5. Script Huấn luyện/Finetune mô hình (`generation/finetune.py`)
* **Mục tiêu:** Fine-tune mô hình `namngo/pipeline-vit5-viquad-qg` trên tập dữ liệu câu hỏi học phần Trí tuệ nhân tạo từ file `train.jsonl` và `validation.jsonl`.
* **Cơ chế tiền xử lý dữ liệu (Data Preprocessing):**
  * Đọc các file `.jsonl` để lấy `context`, `question`, và `answer`.
  * Định dạng input đầu vào cho mô hình ViT5: Tìm vị trí của `answer` đầu tiên trong `context` và bao quanh bằng từ khóa đặc biệt `<hl>`: `generate question: {context_trước_answer} <hl> {answer} <hl> {context_sau_answer}`.
  * Định dạng target đầu ra cho mô hình: `{question}`.
  * Tokenize input và target bằng `AutoTokenizer`, đặt độ dài tối đa (max_length) cho input là 512 và target là 64.
* **Tham số huấn luyện (Hyperparameters):**
  * **Learning rate:** `5e-5` đến `1e-4` sử dụng bộ tối ưu hóa AdamW.
  * **Batch size:** 8 hoặc 16 (tùy thuộc vào bộ nhớ GPU).
  * **Epochs:** 5 - 10 epochs.
  * **FP16:** Bật để tăng tốc độ huấn luyện trên GPU NVIDIA hỗ trợ Tensor Cores.
  * **Evaluation:** Đánh giá điểm loss và ROUGE/BLEU trên tập validation sau mỗi epoch để chọn checkpoint tốt nhất.
* **Đầu ra:** Lưu trữ model checkpoint tốt nhất vào thư mục `checkpoints/best_vit5_qg_model` để module `generator.py` có thể load và sử dụng trực tiếp cho tác vụ sinh câu hỏi thực tế.

---

## 6. Chiến Lược Kiểm Thử (Testing Strategy)

Do các mô hình Hugging Face (`namngo/pipeline-vit5-viquad-qg`) có dung lượng lớn (~1.5GB) và cần thời gian download lâu, toàn bộ các bài test cho module `generation/generator.py` sẽ sử dụng kỹ thuật **Mocking** (`unittest.mock.patch`).
* Giả lập hàm load model và tokenizer để trả về các đối tượng mock.
* Giả lập phương thức `generate` của model để trả về các kết quả định sẵn tương ứng với đầu vào.
* Đảm bảo kiểm thử được chạy nhanh chóng trong CI/CD mà không phụ thuộc vào kết nối mạng hay bộ nhớ GPU.

Dữ liệu kiểm thử mẫu sẽ được tham chiếu trực tiếp từ thư mục `data/examples_ai_flashcard` (cụ thể là file `test.jsonl`) trong repository của tác giả để làm chuẩn đánh giá độ khớp định dạng đầu ra.

---

## 7. Kế Hoạch Triển Khai (Next Steps)

Sau khi tài liệu thiết kế này được duyệt, các bước tiếp theo sẽ là:
1. **Thiết lập Kế hoạch thực hiện chi tiết (Implementation Plan):** Khai báo các bước lập trình, cấu hình cụ thể.
2. **Hoàn thiện Preprocessing Pipeline:** Lập trình `sentence_splitter.py` và `chunker.py` cùng các test đi kèm.
3. **Cài đặt thư viện phụ thuộc:** Thêm `underthesea`, `transformers`, `torch`, `sentencepiece` vào project.
4. **Lập trình Generator & Ranker:** Viết mã nguồn cho module trích xuất từ khóa và sinh Q&A bằng ViT5, sau đó viết bộ test hoàn chỉnh sử dụng mock.
5. **Chạy thử nghiệm:** Chạy thử nghiệm trên dữ liệu thực tế và lưu kết quả ra database.
