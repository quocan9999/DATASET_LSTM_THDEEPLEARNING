"""
Script làm sạch dataset phân loại cảm xúc tiếng Việt cho bài toán LSTM.

Chức năng:
1. Đọc các file CSV trong thư mục origin-dataset (train.csv, validation.csv, test.csv)
2. Bỏ các dòng thiếu sentence hoặc sentiment
3. Xóa trùng lặp
4. Chuyển sentence về lowercase
5. Xóa khoảng trắng thừa, đồng thời xóa khoảng trắng thừa trước dấu câu
6. Chuẩn hóa token dạng wzjwz\d+ thành <MENTION>
7. Giữ nguyên dấu câu cơ bản
8. Giữ nguyên từ tiếng Anh
9. Không xóa stopwords
10. Không stemming
11. Tách từ tiếng Việt bằng underthesea
12. Lưu dataset đã làm sạch và các báo cáo thống kê dạng CSV

Đầu ra được lưu vào các thư mục tương đối:
- outputs/clean-dataset
- outputs/docs

Cấu trúc thư mục khuyến nghị:
final-dataset/
├── clean_dataset.py
├── origin-dataset/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── outputs/
    ├── clean-dataset/
    └── docs/

Lưu ý:
- Script dùng đường dẫn tương đối theo vị trí file script, nên có thể di chuyển cả thư mục sang ổ khác mà không cần sửa code.
- Script KHÔNG tự chạy huấn luyện mô hình, chỉ xử lý và lưu dataset sạch.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from underthesea import word_tokenize


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "origin-dataset"
OUTPUT_DIR = BASE_DIR / "outputs" / "clean-dataset"
DOCS_DIR = BASE_DIR / "outputs" / "docs"
EXPECTED_FILES = ["train.csv", "validation.csv", "test.csv"]

TEXT_COLUMN = "sentence"
LABEL_COLUMN = "sentiment"
MENTION_PATTERN = re.compile(r"\bwzjwz\d+\b", flags=re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")
SPACE_BEFORE_PUNCT_PATTERN = re.compile(r"\s+([,.;:!?])")
SPACE_AFTER_OPEN_BRACKET_PATTERN = re.compile(r"([\(\[\{])\s+")
SPACE_BEFORE_CLOSE_BRACKET_PATTERN = re.compile(r"\s+([\)\]\}])")


def normalize_text(text: str) -> str:
    """Làm sạch text theo yêu cầu của bài toán."""
    text = str(text).lower().strip()
    text = MENTION_PATTERN.sub("<MENTION>", text)
    text = WHITESPACE_PATTERN.sub(" ", text)
    text = SPACE_BEFORE_PUNCT_PATTERN.sub(r"\1", text)
    text = SPACE_AFTER_OPEN_BRACKET_PATTERN.sub(r"\1", text)
    text = SPACE_BEFORE_CLOSE_BRACKET_PATTERN.sub(r"\1", text)
    text = text.strip()

    # Word segmentation tiếng Việt, giữ dạng token nối bằng dấu gạch dưới.
    text = word_tokenize(text, format="text")

    # Chuẩn hóa lại khoảng trắng sau khi tách từ.
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    text = SPACE_BEFORE_PUNCT_PATTERN.sub(r"\1", text)
    return text


def build_label_distribution(df: pd.DataFrame, stage: str, file_name: str) -> pd.DataFrame:
    if LABEL_COLUMN not in df.columns or df.empty:
        return pd.DataFrame(columns=["file_name", "stage", "sentiment", "count"])

    label_counts = (
        df[LABEL_COLUMN]
        .value_counts(dropna=False)
        .sort_index()
        .rename_axis("sentiment")
        .reset_index(name="count")
    )
    label_counts.insert(0, "stage", stage)
    label_counts.insert(0, "file_name", file_name)
    return label_counts



def clean_dataframe(df: pd.DataFrame, file_name: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    required_columns = {TEXT_COLUMN, LABEL_COLUMN}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Thiếu cột bắt buộc: {sorted(missing_columns)}")

    stats: dict[str, int | str] = {
        "file_name": file_name,
        "original_rows": len(df),
    }

    label_reports = [build_label_distribution(df, stage="before_clean", file_name=file_name)]

    cleaned_df = df.copy()

    # Bỏ dòng thiếu sentence hoặc sentiment.
    rows_before = len(cleaned_df)
    cleaned_df = cleaned_df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN])
    stats["removed_missing_sentence_or_sentiment"] = rows_before - len(cleaned_df)

    # Loại bỏ các sentence rỗng sau khi ép kiểu chuỗi và trim.
    cleaned_df[TEXT_COLUMN] = cleaned_df[TEXT_COLUMN].astype(str)
    rows_before = len(cleaned_df)
    cleaned_df = cleaned_df[cleaned_df[TEXT_COLUMN].str.strip() != ""]
    stats["removed_empty_sentence"] = rows_before - len(cleaned_df)

    # Chuẩn hóa nhãn về dạng số nếu có thể, nếu không thì giữ nguyên.
    try:
        cleaned_df[LABEL_COLUMN] = cleaned_df[LABEL_COLUMN].astype(int)
        stats["removed_empty_sentiment_after_cast"] = 0
    except ValueError:
        cleaned_df[LABEL_COLUMN] = cleaned_df[LABEL_COLUMN].astype(str).str.strip()
        rows_before = len(cleaned_df)
        cleaned_df = cleaned_df[cleaned_df[LABEL_COLUMN] != ""]
        stats["removed_empty_sentiment_after_cast"] = rows_before - len(cleaned_df)

    # Xóa trùng lặp trước khi clean text.
    rows_before = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    stats["removed_duplicates_before_clean"] = rows_before - len(cleaned_df)

    # Clean text.
    cleaned_df[TEXT_COLUMN] = cleaned_df[TEXT_COLUMN].apply(normalize_text)

    # Xóa các dòng bị rỗng sau khi clean.
    rows_before = len(cleaned_df)
    cleaned_df = cleaned_df[cleaned_df[TEXT_COLUMN].str.strip() != ""]
    stats["removed_empty_sentence_after_clean"] = rows_before - len(cleaned_df)

    # Xóa trùng lặp lần nữa sau khi clean để gom các câu trở nên giống nhau.
    rows_before = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates()
    stats["removed_duplicates_after_clean"] = rows_before - len(cleaned_df)

    cleaned_df = cleaned_df.reset_index(drop=True)
    stats["cleaned_rows"] = len(cleaned_df)
    stats["total_removed_rows"] = stats["original_rows"] - stats["cleaned_rows"]

    label_reports.append(build_label_distribution(cleaned_df, stage="after_clean", file_name=file_name))
    label_report_df = pd.concat(label_reports, ignore_index=True)

    return cleaned_df, stats, label_report_df



def save_report_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")



def save_file_reports(file_name: str, stats: dict, label_report_df: pd.DataFrame) -> None:
    stats_df = pd.DataFrame([stats])
    file_stem = Path(file_name).stem

    save_report_csv(stats_df, DOCS_DIR / f"{file_stem}_cleaning_summary.csv")
    save_report_csv(label_report_df, DOCS_DIR / f"{file_stem}_label_distribution.csv")



def save_combined_reports(all_stats: list[dict], all_label_reports: list[pd.DataFrame]) -> None:
    if all_stats:
        combined_stats_df = pd.DataFrame(all_stats)
        save_report_csv(combined_stats_df, DOCS_DIR / "all_cleaning_summary.csv")

    if all_label_reports:
        combined_label_df = pd.concat(all_label_reports, ignore_index=True)
        save_report_csv(combined_label_df, DOCS_DIR / "all_label_distribution.csv")



def process_file(file_name: str) -> tuple[dict, pd.DataFrame]:
    input_path = INPUT_DIR / file_name
    output_path = OUTPUT_DIR / file_name

    if not input_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {input_path}\n"
            f"Hãy đặt {file_name} vào thư mục: {INPUT_DIR}"
        )

    df = pd.read_csv(input_path)
    cleaned_df, stats, label_report_df = clean_dataframe(df, file_name=file_name)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    save_file_reports(file_name, stats, label_report_df)

    print(f"[DONE] {file_name}")
    print(f"  - Dòng ban đầu : {stats['original_rows']}")
    print(f"  - Dòng sau clean: {stats['cleaned_rows']}")
    print(f"  - Dòng đã bỏ   : {stats['total_removed_rows']}")
    print(f"  - File output  : {output_path}")
    print(f"  - Report stats : {DOCS_DIR / (Path(file_name).stem + '_cleaning_summary.csv')}")
    print(f"  - Report label : {DOCS_DIR / (Path(file_name).stem + '_label_distribution.csv')}")

    return stats, label_report_df



def main() -> None:
    print("=== CLEAN DATASET FOR VIETNAMESE SENTIMENT ANALYSIS ===")
    print(f"Input folder : {INPUT_DIR}")
    print(f"Output folder: {OUTPUT_DIR}")
    print()

    all_stats: list[dict] = []
    all_label_reports: list[pd.DataFrame] = []

    for file_name in EXPECTED_FILES:
        stats, label_report_df = process_file(file_name)
        all_stats.append(stats)
        all_label_reports.append(label_report_df)
        print()

    save_combined_reports(all_stats, all_label_reports)
    print(f"Report folder: {DOCS_DIR}")
    print("Hoàn tất làm sạch dataset.")


if __name__ == "__main__":
    main()
