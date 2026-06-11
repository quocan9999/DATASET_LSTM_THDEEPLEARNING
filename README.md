# Phân loại cảm xúc tiếng Việt bằng LSTM

![Phân phối nhãn](ket-qua/train-lan-2-bo-sung-neutral/dataset_label_distribution.png)

![Lịch sử huấn luyện](ket-qua/train-lan-2-bo-sung-neutral/training_history.png)

![Confusion matrix và F1-score](ket-qua/train-lan-2-bo-sung-neutral/confusion_matrix_f1.png)

Dự án phân loại cảm xúc tiếng Việt bằng mô hình LSTM với 3 nhãn:

- `0` - negative
- `1` - neutral
- `2` - positive

Dataset gốc nằm trong `origin-dataset/`. Script hỗ trợ làm sạch dataset nằm trong `script-ho-tro/`. Dataset đã làm sạch được xuất ra `outputs/clean-dataset/` để dùng cho notebook huấn luyện hoặc upload lên Kaggle.

## Cấu Trúc Project

```text
DATASET_LSTM_THDEEPLEARNING/
+-- README.md
+-- lstm-sentiment-training.ipynb
+-- sentiment_gui.py
+-- run_GUI.bat
+-- requirements_gui.txt
+-- origin-dataset/
|   +-- train.csv
|   +-- validation.csv
|   +-- test.csv
+-- script-ho-tro/
|   +-- clean_dataset.py
|   +-- run-clean-dataset.bat
|   +-- requirements.txt
+-- outputs/
|   +-- clean-dataset/
|   |   +-- train.csv
|   |   +-- validation.csv
|   |   +-- test.csv
|   |   +-- lstm-dataset.rar
|   +-- docs/
|       +-- all_cleaning_summary.csv
|       +-- all_label_distribution.csv
|       +-- train_cleaning_summary.csv
|       +-- train_label_distribution.csv
|       +-- validation_cleaning_summary.csv
|       +-- validation_label_distribution.csv
|       +-- test_cleaning_summary.csv
|       +-- test_label_distribution.csv
+-- ket-qua/
```

## Dataset

Ba file dữ liệu chính:

- `origin-dataset/train.csv`
- `origin-dataset/validation.csv`
- `origin-dataset/test.csv`

Mỗi file cần có các cột:

- `sentence`: câu văn bản
- `sentiment`: nhãn dạng số, gồm `0`, `1`, `2`
- `sentiment_name`: tên nhãn, gồm `negative`, `neutral`, `positive`

Dataset neutral bổ sung đã được phân bổ vào `train.csv`, `validation.csv`, `test.csv`. Sau khi bổ sung, tỉ lệ chia dữ liệu xấp xỉ `70/10/20`.

## Làm Sạch Dataset

Chạy trên Windows:

```bat
script-ho-tro\run-clean-dataset.bat
```

Hoặc chạy thủ công:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r script-ho-tro\requirements.txt
python script-ho-tro\clean_dataset.py
```

`script-ho-tro\clean_dataset.py` đọc input từ:

```text
origin-dataset/train.csv
origin-dataset/validation.csv
origin-dataset/test.csv
```

và ghi output vào:

```text
outputs/clean-dataset/train.csv
outputs/clean-dataset/validation.csv
outputs/clean-dataset/test.csv
```

Script clean hiện thực hiện:

- Bỏ dòng thiếu `sentence` hoặc `sentiment`
- Bỏ dòng có `sentence` rỗng
- Chuẩn hóa `sentiment` về dạng số nếu có thể
- Xóa trùng lặp trước và sau khi clean text
- Chuyển `sentence` về lowercase
- Chuẩn hóa khoảng trắng
- Xóa khoảng trắng thừa trước dấu câu và quanh dấu ngoặc
- Chuẩn hóa token dạng `wzjwz123` thành `<MENTION>`
- Tách từ tiếng Việt bằng `underthesea.word_tokenize`
- Không xóa stopwords
- Không stemming
- Không tự động train model

Lưu ý: requirements của script clean không có TensorFlow. TensorFlow chỉ cần cho notebook huấn luyện.

## Huấn Luyện Model

Notebook huấn luyện:

```text
lstm-sentiment-training.ipynb
```

Notebook hiện đọc dataset từ các Kaggle path:

```python
Path("/kaggle/input/datasets/trnhqucan/lstm-dataset")
Path("/kaggle/input/lstm-dataset")
```

Nếu train trên Kaggle, upload 3 file trong `outputs/clean-dataset/` làm Kaggle dataset:

- `train.csv`
- `validation.csv`
- `test.csv`

Nếu train local, thêm local path vào `CANDIDATE_DIRS` trong notebook:

```python
CANDIDATE_DIRS = [
    Path("outputs/clean-dataset"),
    Path("origin-dataset"),
    Path("/kaggle/input/datasets/trnhqucan/lstm-dataset"),
    Path("/kaggle/input/lstm-dataset"),
]
```

Nên ưu tiên `outputs/clean-dataset` vì đây là dataset đã qua script clean.

## Train Bằng GPU

Có thể train trên GPU Kaggle P100. Để tận dụng GPU tốt hơn với LSTM, nên tránh dùng `recurrent_dropout` trong layer `LSTM`, vì tuy giúp chống overfitting nhưng có thể làm mất kernel GPU tối ưu.

Model gợi ý nếu bị overfitting:

```python
model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(input_dim=vocab_size, output_dim=64),
    Dropout(0.3),
    LSTM(64, dropout=0.3),
    Dense(32, activation="relu"),
    Dropout(0.5),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

Callback gợi ý để giảm overfitting:

```python
callbacks = [
    LearningRateLogger(),
    EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-6, verbose=1),
    ModelCheckpoint(str(WORKING_DIR / "best_lstm.keras"), monitor="val_loss", save_best_only=True, verbose=0),
]
```

## GUI Dự Đoán

File GUI:

```text
sentiment_gui.py
```

Chạy trên Windows:

```bat
run_GUI.bat
```

Dependency GUI nằm trong:

```text
requirements_gui.txt
```

## Kết Quả Và Báo Cáo

Thư mục `outputs/docs/` chứa báo cáo sau khi clean:

- `*_cleaning_summary.csv`: số dòng trước/sau clean và số dòng bị loại
- `*_label_distribution.csv`: phân bố nhãn trước/sau clean
- `all_cleaning_summary.csv`: tổng hợp cho train/validation/test
- `all_label_distribution.csv`: tổng hợp phân bố nhãn

Thư mục `ket-qua/` dùng để lưu kết quả train, hình ảnh history, report, confusion matrix và model artifacts theo từng lần train.

## Lỗi Thường Gặp

### Không cài được TensorFlow khi chạy clean dataset

Script clean không cần TensorFlow. Hãy dùng:

```powershell
pip install -r script-ho-tro\requirements.txt
```

Không đưa TensorFlow vào requirements của script clean. Nếu cần train notebook local, nên dùng Python phù hợp với TensorFlow, thường là Python 3.10 hoặc 3.11.

### Notebook không tìm thấy train.csv/validation.csv/test.csv

Kiểm tra `CANDIDATE_DIRS` trong notebook. Nếu chạy local, thêm:

```python
Path("outputs/clean-dataset")
```

### ModuleNotFoundError: underthesea

Chạy:

```powershell
pip install -r script-ho-tro\requirements.txt
```

### File CSV bị lỗi font

Các file output được ghi với encoding `utf-8-sig`. Nếu mở bằng Excel, nên ưu tiên file trong `outputs/clean-dataset/` hoặc import CSV với UTF-8.
