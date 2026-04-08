import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
from featureState import state_manager
from qualityOps import QualityProcessor


class QualityUI:
    def __init__(self, window, df):
        self.window = window
        self.df = df
        self.processor = QualityProcessor(df)
        self.flagged_indices = []

        self.window.title("ML Quality Assessment")
        self.window.geometry("800x700")

        config_frame = tk.LabelFrame(self.window, text="1. Configure Feature Types", padx=10, pady=10)
        config_frame.pack(fill="x", padx=10, pady=5)

        self.type_combos = {}
        active_cols = state_manager.get_active_columns()
        for i, col_name in enumerate(active_cols):
            tk.Label(config_frame, text=col_name).grid(row=i, column=0, sticky="w")
            cb = ttk.Combobox(config_frame, values=["Numerical", "Categorical"], state="readonly")
            cb.set("Numerical" if pd.api.types.is_numeric_dtype(self.df[col_name]) else "Categorical")
            cb.grid(row=i, column=1, padx=20, pady=2)
            self.type_combos[col_name] = cb

        self.log_area = tk.Text(self.window, height=6, state='disabled', bg="#f8f9fa")
        self.log_area.pack(fill="x", padx=10, pady=5)

        table_label = tk.Label(self.window, text="Flagged Anomalies (Noise Preview):", font=("Arial", 10, "bold"))
        table_label.pack(pady=(10, 0))

        self.table_frame = tk.Frame(self.window)
        self.table_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.tree = ttk.Treeview(self.table_frame, show='headings')
        self.tree.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(self.table_frame, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)

        btn_frame = tk.Frame(self.window)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Run ML Analysis", command=self.start_analysis, bg="#007bff", fg="white").pack(
            side="left", padx=5)
        self.export_btn = tk.Button(btn_frame, text="Export Cleaned CSV", command=self.export_data, state="disabled",
                                    bg="#28a745", fg="white")
        self.export_btn.pack(side="left", padx=5)

    def log(self, msg):
        self.log_area.config(state='normal')
        self.log_area.insert('end', f">> {msg}\n")
        self.log_area.config(state='disabled')

    def start_analysis(self):
        for col, cb in self.type_combos.items():
            state_manager.set_column_type(col, cb.get())

        results = self.processor.calculate_quality_scores()
        self.flagged_indices = results.get('indices', [])

        self.log_area.config(state='normal')
        self.log_area.delete('1.0', tk.END)
        self.log_area.config(state='disabled')
        for item in self.tree.get_children():
            self.tree.delete(item)

        for line in results['report']:
            self.log(line)

        if self.flagged_indices:
            self.display_flagged_rows()
            self.export_btn.config(state="normal")

        messagebox.showinfo("Analysis Complete", f"Identified {results['total_outliers']} rows as potential noise.")

    def display_flagged_rows(self):
        flagged_df = self.processor.get_flagged_rows(self.flagged_indices)

        # Setup columns
        self.tree["columns"] = list(flagged_df.columns)
        for col in flagged_df.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100)

        # Insert rows
        for index, row in flagged_df.iterrows():
            self.tree.insert("", "end", values=list(row))

    def export_data(self):
        cleaned_df = self.processor.get_cleaned_data(self.flagged_indices)
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if file_path:
            cleaned_df.to_csv(file_path, index=False)
            messagebox.showinfo("Success", "Cleaned dataset exported successfully.")