import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


LABEL_MAP = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

DISPLAY_ORDER = ["positive", "negative", "neutral"]

LABEL_VI = {
    "negative": "Tiêu cực",
    "neutral": "Trung tính",
    "positive": "Tích cực",
}


class SentimentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vietnamese Sentiment Recognition - GUI v2")
        self.root.geometry("760x560")
        self.root.minsize(720, 520)

        self.model = None
        self.tokenizer = None
        self.max_len = None
        self.model_path = None
        self.tokenizer_path = None

        self._build_ui()
        self._update_status()

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(
            container,
            text="Nhận diện cảm xúc tiếng Việt",
            font=("Segoe UI", 18, "bold"),
        )
        title.pack(anchor=tk.W)

        subtitle = ttk.Label(
            container,
            text="Upload model Keras và tokenizer trước khi nhập câu để dự đoán.",
            font=("Segoe UI", 10),
        )
        subtitle.pack(anchor=tk.W, pady=(4, 16))

        file_frame = ttk.LabelFrame(container, text="Tệp mô hình", padding=12)
        file_frame.pack(fill=tk.X)

        self.model_label = ttk.Label(file_frame, text="Model: chưa chọn")
        self.model_label.grid(row=0, column=0, sticky=tk.W, padx=(0, 8), pady=4)
        ttk.Button(file_frame, text="Upload model .keras/.h5", command=self.load_model).grid(
            row=0, column=1, sticky=tk.E, pady=4
        )

        self.tokenizer_label = ttk.Label(file_frame, text="Tokenizer: chưa chọn")
        self.tokenizer_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 8), pady=4)
        ttk.Button(file_frame, text="Upload tokenizer.json", command=self.load_tokenizer).grid(
            row=1, column=1, sticky=tk.E, pady=4
        )

        file_frame.columnconfigure(0, weight=1)

        input_frame = ttk.LabelFrame(container, text="Câu cần nhận diện", padding=12)
        input_frame.pack(fill=tk.BOTH, expand=True, pady=(14, 0))

        self.text_input = tk.Text(input_frame, height=5, wrap=tk.WORD, font=("Segoe UI", 11))
        self.text_input.pack(fill=tk.X)

        action_row = ttk.Frame(input_frame)
        action_row.pack(fill=tk.X, pady=(10, 0))

        self.predict_button = ttk.Button(action_row, text="Nhận diện", command=self.predict)
        self.predict_button.pack(side=tk.LEFT)

        ttk.Button(action_row, text="Xóa", command=self.clear).pack(side=tk.LEFT, padx=(8, 0))

        self.status_label = ttk.Label(action_row, text="")
        self.status_label.pack(side=tk.LEFT, padx=(16, 0))

        result_frame = ttk.LabelFrame(container, text="Kết quả", padding=12)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=(14, 0))

        self.result_label = ttk.Label(
            result_frame,
            text="Chưa có kết quả",
            font=("Segoe UI", 14, "bold"),
        )
        self.result_label.pack(anchor=tk.W)

        self.confidence_label = ttk.Label(result_frame, text="")
        self.confidence_label.pack(anchor=tk.W, pady=(4, 10))

        prob_title = ttk.Label(
            result_frame,
            text="Xác suất từng nhãn:",
            font=("Segoe UI", 11, "bold"),
        )
        prob_title.pack(anchor=tk.W, pady=(8, 4))

        self.prob_rows = {}
        for label in DISPLAY_ORDER:
            row = ttk.Frame(result_frame)
            row.pack(fill=tk.X, pady=3)

            name = ttk.Label(row, text=LABEL_VI[label], width=12)
            name.pack(side=tk.LEFT)

            value = ttk.Label(row, text="0.00%", width=12, anchor=tk.W, font=("Segoe UI", 10, "bold"))
            value.pack(side=tk.LEFT)

            self.prob_rows[label] = value

    def _update_status(self, text=None):
        if text:
            self.status_label.config(text=text)
        elif self.model is None:
            self.status_label.config(text="Cần upload model.")
        elif self.tokenizer is None:
            self.status_label.config(text="Cần upload tokenizer.")
        else:
            self.status_label.config(text=f"Sẵn sàng. MAX_LEN = {self.max_len}")

        self.predict_button.config(
            state=tk.NORMAL if self.model is not None and self.tokenizer is not None else tk.DISABLED
        )

    def load_model(self):
        path = filedialog.askopenfilename(
            title="Chọn model Keras",
            filetypes=[("Keras model", "*.keras *.h5"), ("All files", "*.*")],
        )
        if not path:
            return

        self._update_status("Đang tải model...")
        threading.Thread(target=self._load_model_worker, args=(path,), daemon=True).start()

    def _load_model_worker(self, path):
        try:
            model = tf.keras.models.load_model(path)
            max_len = self._infer_max_len(model)
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Lỗi tải model", str(exc)))
            self.root.after(0, self._update_status)
            return

        def done():
            self.model = model
            self.max_len = max_len
            self.model_path = Path(path)
            self.model_label.config(text=f"Model: {self.model_path.name}")
            self._update_status()

        self.root.after(0, done)

    def _infer_max_len(self, model):
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        if len(input_shape) >= 2 and input_shape[1] is not None:
            return int(input_shape[1])
        raise ValueError("Không xác định được MAX_LEN từ model. Hãy dùng model có Input(shape=(MAX_LEN,)).")

    def load_tokenizer(self):
        path = filedialog.askopenfilename(
            title="Chọn tokenizer.json",
            filetypes=[("JSON file", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                tokenizer = tokenizer_from_json(f.read())
        except Exception as exc:
            messagebox.showerror("Lỗi tải tokenizer", str(exc))
            return

        self.tokenizer = tokenizer
        self.tokenizer_path = Path(path)
        self.tokenizer_label.config(text=f"Tokenizer: {self.tokenizer_path.name}")
        self._update_status()

    def predict(self):
        if self.model is None:
            messagebox.showwarning("Thiếu model", "Vui lòng upload model Keras trước.")
            return
        if self.tokenizer is None:
            messagebox.showwarning("Thiếu tokenizer", "Vui lòng upload tokenizer.json trước.")
            return

        text = self.text_input.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Thiếu câu nhập", "Vui lòng nhập một câu cần nhận diện.")
            return

        self.predict_button.config(state=tk.DISABLED)
        self._update_status("Đang nhận diện...")
        threading.Thread(target=self._predict_worker, args=(text,), daemon=True).start()

    def _predict_worker(self, text):
        try:
            seq = self.tokenizer.texts_to_sequences([text])
            padded = pad_sequences(seq, maxlen=self.max_len, padding="post", truncating="post")
            probs = self.model.predict(padded, verbose=0)[0]
            pred_id = int(np.argmax(probs))
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Lỗi nhận diện", str(exc)))
            self.root.after(0, self._update_status)
            return

        self.root.after(0, lambda: self._show_prediction(pred_id, probs))

    def _show_prediction(self, pred_id, probs):
        pred_label = LABEL_MAP.get(pred_id, str(pred_id))
        pred_label_vi = LABEL_VI.get(pred_label, pred_label)
        confidence = float(probs[pred_id])

        self.result_label.config(text=f"Cảm xúc dự đoán: {pred_label_vi} ({pred_label})")
        self.confidence_label.config(text=f"Độ tin cậy: {confidence:.2%}")

        for label_id, label in LABEL_MAP.items():
            value = float(probs[label_id]) if label_id < len(probs) else 0.0
            value_label = self.prob_rows[label]
            value_label.config(text=f"{value:.2%}")

        self._update_status()

    def clear(self):
        self.text_input.delete("1.0", tk.END)
        self.result_label.config(text="Chưa có kết quả")
        self.confidence_label.config(text="")
        for value_label in self.prob_rows.values():
            value_label.config(text="0.00%")
        self._update_status()


def main():
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    SentimentApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
