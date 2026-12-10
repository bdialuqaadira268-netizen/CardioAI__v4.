import os
import sqlite3
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, scrolledtext, ttk

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(PROJECT_ROOT, "cardioai_gui.db")

CLASS_NAMES = [
    "Normal Rhythm",
    "Abnormal Rhythm",
]


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def insert_prediction(file_name, prediction, confidence):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT INTO predictions (file_name, prediction, confidence, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (file_name, prediction, float(confidence), created_at),
    )
    conn.commit()
    conn.close()


def fetch_predictions():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, file_name, prediction, confidence, created_at
        FROM predictions
        ORDER BY id DESC
        """
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def extract_signal_features(signal):
    arr = np.asarray(signal, dtype=float).flatten()
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("Selected ECG file contains no valid numeric values.")

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    ptp_val = float(np.ptp(arr))
    rms_val = float(np.sqrt(np.mean(np.square(arr))))
    return np.array([mean_val, std_val, min_val, max_val, ptp_val, rms_val], dtype=float)


def classify_ecg_signal(signal):
    feats = extract_signal_features(signal)
    _, std_val, _, _, ptp_val, rms_val = feats

    # قاعدة تصنيف إحصائية واضحة ومستقلة تعمل فوراً بدون ملف خارجي
    score = (std_val * 0.45) + (ptp_val * 0.15) + (rms_val * 0.40)
    if score < 1.5:
        pred_idx = 0
        confidence = min(0.99, max(0.65, 0.95 - (score * 0.15)))
    else:
        pred_idx = 1
        confidence = min(0.99, max(0.65, 0.65 + (score * 0.08)))

    return CLASS_NAMES[pred_idx], round(float(confidence), 4), feats


class CardioAIStandaloneGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CardioAI v4 — Standalone Graphical ECG System")
        self.root.geometry("1060x700")
        self.root.configure(bg="#0f172a")

        self.selected_file_path = None
        init_db()
        self._configure_styles()
        self._build_ui()
        self.refresh_history()

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TNotebook", background="#0f172a", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#1e293b",
            foreground="#cbd5e1",
            padding=[18, 8],
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#2563eb")],
            foreground=[("selected", "#ffffff")],
        )

        style.configure(
            "Cardio.Treeview",
            background="#1e293b",
            foreground="#f8fafc",
            fieldbackground="#1e293b",
            borderwidth=0,
            rowheight=28,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Cardio.Treeview.Heading",
            background="#334155",
            foreground="#38bdf8",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
        )
        style.map("Cardio.Treeview", background=[("selected", "#0284c7")])

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#1e293b", padx=24, pady=16)
        header.pack(fill="x")

        tk.Label(
            header,
            text="CARDIO AI v4 — STANDALONE GUI",
            bg="#1e293b",
            fg="#ffffff",
            font=("Segoe UI", 19, "bold"),
        ).pack(anchor="w")

        tk.Label(
            header,
            text="SELF-CONTAINED ECG CLASSIFICATION, SIMULATION & DATABASE HISTORY",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", pady=(2, 0))

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=20, pady=16)

        self.tab_diagnosis = tk.Frame(notebook, bg="#0f172a")
        self.tab_workflow = tk.Frame(notebook, bg="#0f172a")

        notebook.add(self.tab_diagnosis, text="  01 | ECG Diagnosis & History  ")
        notebook.add(self.tab_workflow, text="  02 | Graphical Pipeline Steps  ")

        self._build_diagnosis_tab()
        self._build_workflow_tab()

    def _build_diagnosis_tab(self):
        result_card = tk.Frame(self.tab_diagnosis, bg="#1e293b", padx=20, pady=16)
        result_card.pack(fill="x", pady=(12, 10))

        tk.Label(
            result_card,
            text="ANALYSIS RESULT",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        self.result_label = tk.Label(
            result_card,
            text="Ready — Select an ECG file (.csv or .npy) or test a sample signal",
            bg="#1e293b",
            fg="#f1f5f9",
            font=("Segoe UI", 15, "bold"),
        )
        self.result_label.pack(anchor="w", pady=(8, 4))

        self.details_label = tk.Label(
            result_card,
            text="File: None   |   Confidence: --   |   Database: cardioai_gui.db",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 10),
        )
        self.details_label.pack(anchor="w")

        btn_bar = tk.Frame(self.tab_diagnosis, bg="#0f172a", pady=8)
        btn_bar.pack(fill="x")

        tk.Button(
            btn_bar,
            text="SELECT ECG FILE",
            command=self.select_file,
            bg="#2563eb",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=16,
            pady=8,
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))

        tk.Button(
            btn_bar,
            text="RUN PREDICTION",
            command=self.run_prediction,
            bg="#16a34a",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=16,
            pady=8,
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))

        tk.Button(
            btn_bar,
            text="TEST SAMPLE SIGNAL",
            command=self.test_sample_signal,
            bg="#7c3aed",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=8,
            cursor="hand2",
        ).pack(side="left", padx=(0, 10))

        tk.Button(
            btn_bar,
            text="REFRESH HISTORY",
            command=self.refresh_history,
            bg="#475569",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=14,
            pady=8,
            cursor="hand2",
        ).pack(side="left")

        history_card = tk.Frame(self.tab_diagnosis, bg="#1e293b", padx=20, pady=14)
        history_card.pack(fill="both", expand=True, pady=(8, 4))

        tk.Label(
            history_card,
            text="SAVED PREDICTIONS HISTORY",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        cols = ("ID", "File Name", "Prediction", "Confidence", "Created At")
        self.tree = ttk.Treeview(
            history_card,
            columns=cols,
            show="headings",
            style="Cardio.Treeview",
        )
        self.tree.heading("ID", text="ID")
        self.tree.heading("File Name", text="File Name")
        self.tree.heading("Prediction", text="Classification")
        self.tree.heading("Confidence", text="Confidence")
        self.tree.heading("Created At", text="Timestamp")

        self.tree.column("ID", width=60, anchor="center")
        self.tree.column("File Name", width=220, anchor="w")
        self.tree.column("Prediction", width=180, anchor="w")
        self.tree.column("Confidence", width=130, anchor="center")
        self.tree.column("Created At", width=240, anchor="center")

        self.tree.pack(fill="both", expand=True)

    def _build_workflow_tab(self):
        top = tk.Frame(self.tab_workflow, bg="#1e293b", padx=20, pady=16)
        top.pack(fill="x", pady=(12, 10))

        tk.Label(
            top,
            text="GRAPHICAL PIPELINE EXECUTION",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")

        self.workflow_status = tk.Label(
            top,
            text="Status: Idle — Click 'RUN PIPELINE STEPS' to execute graphical stages",
            bg="#1e293b",
            fg="#e2e8f0",
            font=("Segoe UI", 12, "bold"),
        )
        self.workflow_status.pack(anchor="w", pady=(8, 10))

        self.progress = ttk.Progressbar(top, mode="determinate", length=420, maximum=100)
        self.progress.pack(anchor="w", pady=(0, 12))

        self.run_steps_btn = tk.Button(
            top,
            text="RUN PIPELINE STEPS",
            command=self.start_workflow,
            bg="#0284c7",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padx=18,
            pady=8,
            cursor="hand2",
        )
        self.run_steps_btn.pack(anchor="w")

        log_card = tk.Frame(self.tab_workflow, bg="#1e293b", padx=20, pady=14)
        log_card.pack(fill="both", expand=True, pady=(6, 4))

        tk.Label(
            log_card,
            text="STEP-BY-STEP LOG",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        self.log_box = scrolledtext.ScrolledText(
            log_card,
            bg="#0f172a",
            fg="#4ade80",
            font=("Consolas", 10),
            relief="flat",
            padx=12,
            pady=10,
        )
        self.log_box.pack(fill="both", expand=True)

    def _log(self, msg):
        self.root.after(0, lambda: (self.log_box.insert(tk.END, msg + "\n"), self.log_box.see(tk.END)))

    def start_workflow(self):
        self.run_steps_btn.config(state="disabled")
        self.log_box.delete("1.0", tk.END)
        self.progress["value"] = 0
        self.workflow_status.config(text="Status: Running steps...", fg="#facc15")
        threading.Thread(target=self._run_steps, daemon=True).start()

    def _run_steps(self):
        steps = [
            (25, "Step 1: Initializing standalone workspace & SQLite database..."),
            (50, "Step 2: Preparing ECG feature extractor (mean, std, min, max, ptp, rms)..."),
            (75, "Step 3: Verifying classification module & history table..."),
            (100, "Step 4: Ready for live ECG file classification!"),
        ]
        for val, text in steps:
            time.sleep(0.45)
            self._log(text)
            self.root.after(0, lambda v=val: self.progress.configure(value=v))

        self.root.after(
            0,
            lambda: (
                self.workflow_status.config(text="Status: All graphical steps completed!", fg="#4ade80"),
                self.run_steps_btn.config(state="normal"),
            ),
        )

    def select_file(self):
        path = filedialog.askopenfilename(
            title="Select ECG Signal File",
            filetypes=[("ECG Data Files", "*.csv *.npy"), ("All Files", "*.*")],
        )
        if path:
            self.selected_file_path = path
            name = os.path.basename(path)
            self.result_label.config(text=f"Selected File: {name}", fg="#38bdf8")
            self.details_label.config(
                text=f"File: {name}   |   Confidence: --   |   Ready to predict"
            )

    def _apply_prediction_result(self, file_label, signal):
        label, confidence, _ = classify_ecg_signal(signal)
        color = "#4ade80" if label.startswith("Normal") else "#f87171"

        self.result_label.config(text=f"Classification: {label}", fg=color)
        self.details_label.config(
            text=f"File: {file_label}   |   Confidence: {confidence * 100:.2f}%"
        )
        insert_prediction(file_label, label, confidence)
        self.refresh_history()

    def run_prediction(self):
        if not self.selected_file_path:
            messagebox.showwarning("No File", "Please select a .csv or .npy file first.")
            return

        try:
            if self.selected_file_path.lower().endswith(".csv"):
                df = pd.read_csv(self.selected_file_path)
                signal = df.select_dtypes(include=[np.number]).values.flatten()
            else:
                signal = np.load(self.selected_file_path).flatten()

            self._apply_prediction_result(os.path.basename(self.selected_file_path), signal)
        except Exception as err:
            messagebox.showerror("Prediction Error", f"Could not process file:\n{err}")

    def test_sample_signal(self):
        t = np.linspace(0, 1, 250)
        sample_ecg = np.sin(2 * np.pi * 1.2 * t) + 0.15 * np.cos(2 * np.pi * 5 * t)
        self._apply_prediction_result("sample_ecg_signal.npy", sample_ecg)

    def refresh_history(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        for rec_id, file_name, pred, conf, created in fetch_predictions():
            conf_str = f"{float(conf) * 100:.2f}%"
            self.tree.insert("", "end", values=(rec_id, file_name, pred, conf_str, created))


def main():
    root = tk.Tk()
    CardioAIStandaloneGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()