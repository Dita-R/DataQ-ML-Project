import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
from featureState import state_manager
from qualityOps import QualityProcessor


class QualityUI:
    def __init__(self, window, df):
        self.flaggedI = []
        self.window = window
        self.df = df
        self.processor = QualityProcessor(df)

        self.window.title("ML Quality Assessment")
        self.window.geometry("800x700")

        configF = tk.LabelFrame(self.window, text="1. Configure Feature Types", padx=10, pady=10)
        configF.pack(fill="x", padx=10, pady=5)

        self.typeBox = {}
        active_cols = state_manager.get_active_columns()
        for i, colName in enumerate(active_cols):
            tk.Label(configF, text=colName).grid(row=i, column=0, sticky="w")
            cb = ttk.Combobox(configF, values=["Numerical", "Categorical"], state="readonly")
            cb.set("Numerical" if pd.api.types.is_numeric_dtype(self.df[colName]) else "Categorical")
            cb.grid(row=i, column=1, padx=20, pady=2)
            self.typeBox[colName] = cb

        self.logArea = tk.Text(self.window, height=6, state='disabled', bg="white")
        self.logArea.pack(fill="x", padx=10, pady=5)

        table_label = tk.Label(self.window, text="Flagged Noise:", font=("Arial", 10, "bold"))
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

        tk.Button(btn_frame, text="Run ML Analysis", command=self.startAnalysis, bg="blue", fg="white").pack(
            side="left", padx=5)
        self.export_btn = tk.Button(btn_frame, text="Export Cleaned CSV", command=self.exportTable, state="disabled",
                                    bg="green", fg="white")
        self.export_btn.pack(side="left", padx=5)

    def log(self, msg):
        self.logArea.config(state='normal')
        self.logArea.insert('end', f">> {msg}\n")
        self.logArea.config(state='disabled')

    def startAnalysis(self):
        for col, cb in self.typeBox.items():
            state_manager.set_column_type(col, cb.get())

        results = self.processor.calculateScores()
        self.flaggedI = results.get('indices', [])

        self.logArea.config(state='normal')
        self.logArea.delete('1.0', tk.END)
        self.logArea.config(state='disabled')
        for item in self.tree.get_children():
            self.tree.delete(item)

        for line in results['report']:
            self.log(line)

        if self.flaggedI:
            self.displayFlagged()
            self.export_btn.config(state="normal")

        messagebox.showinfo("Analysis Complete", f"Identified {results['totalOutliers']} rows as potential noise.")

    def displayFlagged(self):
        flaggedDF = self.processor.returnFRows(self.flaggedI)

        # Setup columns
        self.tree["columns"] = list(flaggedDF.columns)
        for col in flaggedDF.columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=100)


        for index, row in flaggedDF.iterrows():
            self.tree.insert("", "end", values=list(row))

    def exportTable(self):
        cleaned_df = self.processor.returnCleanCSV(self.flaggedI)
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if file_path:
            cleaned_df.to_csv(file_path, index=False)
            messagebox.showinfo("Success", "Cleaned dataset exported successfully.")