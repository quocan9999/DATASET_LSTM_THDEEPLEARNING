# Vietnamese Sentiment Analysis Dataset Cleaning

Công cụ làm sạch dataset phân loại cảm xúc tiếng Việt cho bài toán LSTM.

## Cấu trúc thư mục

```
final-dataset/
├── README.md
├── requirements.txt
├── clean_dataset.py
├── origin-dataset/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── outputs/
    ├── clean-dataset/
    │   ├── train.csv
    │   ├── validation.csv
    │   └── test.csv
    └── docs/
        ├── train_cleaning_summary.csv
        ├── train_label_distribution.csv
        ├── validation_cleaning_summary.csv
        ├── validation_label_distribution.csv
        ├── test_cleaning_summary.csv
        ├── test_label_distribution.csv
        ├── all_cleaning_summary.csv
        └── all_label_distribution.csv
```

## Yêu cầu

- Python 3.8+
- pip

## Hướng dẫn cài đặt và chạy

### Bước 1: Khởi tạo virtual environment

**Trên Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Trên Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Trên macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Bước 2: Cài đặt các thư viện phụ thuộc

```bash
pip install -r requirements.txt
```

### Bước 3: Chuẩn bị dữ liệu

Đặt các file CSV vào thư mục `origin-dataset/`:

- `train.csv`
- `validation.csv`
- `test.csv`

Mỗi file phải có ít nhất 2 cột: `sentence` (văn bản) và `sentiment` (nhãn cảm xúc)

### Bước 4: Chạy script làm sạch

```bash
python clean_dataset.py
```

### Bước 5: Kiểm tra kết quả

Sau khi chạy thành công, bạn sẽ thấy:

**Dataset sạch:**

- `outputs/clean-dataset/train.csv`
- `outputs/clean-dataset/validation.csv`
- `outputs/clean-dataset/test.csv`

**Báo cáo thống kê:**

- `outputs/docs/all_cleaning_summary.csv` - Tóm tắt số dòng trước/sau làm sạch
- `outputs/docs/all_label_distribution.csv` - Phân phối nhãn cảm xúc trước/sau
- Các file riêng cho từng dataset: `train_*`, `validation_*`, `test_*`

## Các bước xử lý dữ liệu

Script thực hiện các bước sau:

1. Đọc file CSV
2. Bỏ dòng thiếu `sentence` hoặc `sentiment`
3. Xóa trùng lặp
4. Chuyển text về lowercase
5. Xóa khoảng trắng thừa (cả trước dấu câu)
6. Chuẩn hóa token `wzjwz\d+` thành `<MENTION>`
7. Giữ nguyên dấu câu cơ bản
8. Giữ nguyên từ tiếng Anh
9. Không xóa stopwords
10. Không stemming
11. Tách từ tiếng Việt bằng `underthesea`

## Tắt virtual environment

Khi hoàn thành, tắt virtual environment bằng:

```bash
deactivate
```

## Ghi chú

- Script dùng đường dẫn tương đối, nên có thể di chuyển toàn bộ thư mục sang ổ đĩa khác mà không cần sửa code
- Tất cả file output được mã hóa UTF-8 với BOM cho tương thích tốt nhất
- Báo cáo CSV chi tiết giúp theo dõi quá trình xử lý từng bước

## Lỗi thường gặp

### `ModuleNotFoundError: No module named 'underthesea'`

→ Chạy `pip install -r requirements.txt` để cài đặt đầy đủ

### `Không tìm thấy file: origin-dataset/train.csv`

→ Kiểm tra dữ liệu đã được đặt vào thư mục `origin-dataset/` chưa

### Lỗi encoding

→ Đảm bảo file CSV được lưu với encoding UTF-8

## Liên hệ

Nếu gặp vấn đề, vui lòng kiểm tra lại:

- Cấu trúc thư mục
- File CSV có cột `sentence` và `sentiment` không
- Python version >= 3.8
