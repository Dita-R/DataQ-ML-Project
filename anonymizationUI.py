# File: anonymizationUI.py
# Commit: create standalone anonymization UI with method-first workflow and click-based column selection

import tkinter as tk
from tkinter import ttk
import pandas as pd
from pandastable import Table

# ============================================================
# CHANGED:
# ============================================================
import columnOps
import clusterOps


class AnonymizationUI:
    def __init__(self, parent, df: pd.DataFrame):
        self.parent = parent
        self.original_df = df.copy()
        self.current_df = df.copy()

        self.active_method = None
        self.selected_columns = set()

        self.window = tk.Toplevel(parent)
        self.window.title("Anonymization Panel")
        self.window.geometry("1000x600")

        self.build_layout()
        self.build_table()
        self.build_controls()

    # ============================================================
    # CHANGED:
    # ============================================================
    def build_layout(self):
        self.left_panel = tk.Frame(self.window)
        self.left_panel.pack(side="left", fill="y", padx=10, pady=10)

        self.right_panel = tk.Frame(self.window)
        self.right_panel.pack(side="right", fill="both", expand=True, padx=10, pady=10)

    # ============================================================
    # CHANGED:
    # ============================================================
    def build_table(self):
        self.table_frame = tk.Frame(self.right_panel)
        self.table_frame.pack(fill="both", expand=True)

        self.table = Table(self.table_frame, dataframe=self.current_df, showtoolbar=True, showstatusbar=True)
        self.table.show()

        # bind column header clicks
        self.table.bind("<ButtonRelease-1>", self.on_table_click)

    # ============================================================
    # CHANGED:
    # ============================================================
    def rebuild_table(self):
        for w in self.table_frame.winfo_children():
            w.destroy()

        self.table = Table(self.table_frame, dataframe=self.current_df, showtoolbar=True, showstatusbar=True)
        self.table.show()
        self.table.bind("<ButtonRelease-1>", self.on_table_click)

    # ============================================================
    # CHANGED:
    # ============================================================
    def build_controls(self):
        tk.Label(self.left_panel, text="Methods").pack(anchor="w")

        tk.Button(self.left_panel, text="Generalize", command=lambda: self.set_method("Generalize")).pack(fill="x")
        tk.Button(self.left_panel, text="Suppress", command=lambda: self.set_method("Suppress")).pack(fill="x")
        tk.Button(self.left_panel, text="Perturb", command=lambda: self.set_method("Perturb")).pack(fill="x")
        tk.Button(self.left_panel, text="Cluster", command=lambda: self.set_method("Cluster")).pack(fill="x")

        tk.Label(self.left_panel, text="Selected Columns").pack(anchor="w", pady=(10, 0))
        self.selection_label = tk.Label(self.left_panel, text="None")
        self.selection_label.pack(anchor="w")

        self.param_frame = tk.Frame(self.left_panel)
        self.param_frame.pack(fill="x", pady=10)

        tk.Button(self.left_panel, text="Apply", command=self.apply_method).pack(fill="x")
        tk.Button(self.left_panel, text="Reset", command=self.reset).pack(fill="x")

        self.build_param_vars()

    # ============================================================
    # CHANGED:
    # ============================================================
    def build_param_vars(self):
        self.generalize_bin = tk.StringVar(value="10")
        self.generalize_prefix = tk.StringVar(value="4")
        self.generalize_mask = tk.StringVar(value="*")

        self.suppress_value = tk.StringVar(value="****")

        self.perturb_mode = tk.StringVar(value="gaussian")
        self.perturb_noise = tk.StringVar(value="0.01")
        self.perturb_seed = tk.StringVar(value="42")

        self.cluster_method = tk.StringVar(value="KMeans")
        self.cluster_k = tk.StringVar(value="2")

    # ============================================================
    # CHANGED:
    # ============================================================
    def set_method(self, method):
        self.active_method = method
        self.selected_columns.clear()
        self.update_selection_label()
        self.build_param_controls()

    # ============================================================
    # CHANGED:
    # ============================================================
    def build_param_controls(self):
        for w in self.param_frame.winfo_children():
            w.destroy()

        if self.active_method == "Generalize":
            tk.Label(self.param_frame, text="Bin Size").pack(anchor="w")
            tk.Entry(self.param_frame, textvariable=self.generalize_bin).pack(anchor="w")

        elif self.active_method == "Suppress":
            tk.Label(self.param_frame, text="Suppress Value").pack(anchor="w")
            tk.Entry(self.param_frame, textvariable=self.suppress_value).pack(anchor="w")

        elif self.active_method == "Perturb":
            ttk.Combobox(self.param_frame, values=["additive", "multiplicative", "gaussian"], textvariable=self.perturb_mode).pack(anchor="w")
            tk.Entry(self.param_frame, textvariable=self.perturb_noise).pack(anchor="w")
            tk.Entry(self.param_frame, textvariable=self.perturb_seed).pack(anchor="w")

        elif self.active_method == "Cluster":
            ttk.Combobox(self.param_frame, values=clusterOps.get_allowed_cluster_methods(), textvariable=self.cluster_method).pack(anchor="w")
            tk.Entry(self.param_frame, textvariable=self.cluster_k).pack(anchor="w")

    # ============================================================
    # CHANGED:
    # ============================================================
    def on_table_click(self, event):
        if self.active_method is None:
            return

        col = self.table.get_col_clicked(event)

        if col is None:
            return

        column_name = self.current_df.columns[col]

        if column_name in self.selected_columns:
            self.selected_columns.remove(column_name)
        else:
            self.selected_columns.add(column_name)

        self.update_selection_label()

    # ============================================================
    # CHANGED:
    # ============================================================
    def update_selection_label(self):
        if not self.selected_columns:
            self.selection_label.config(text="None")
        else:
            self.selection_label.config(text=", ".join(self.selected_columns))

    # ============================================================
    # CHANGED:
    # ============================================================
    def apply_method(self):
        if not self.selected_columns or self.active_method is None:
            return

        if self.active_method in ["Generalize", "Suppress", "Perturb"]:
            selected_actions = {}
            configs = {}

            for col in self.original_df.columns:
                if col in self.selected_columns:
                    selected_actions[col] = self.active_method
                    configs[col] = {}

                    if self.active_method == "Generalize":
                        if pd.api.types.is_numeric_dtype(self.original_df[col]):
                            configs[col]["generalize_mode"] = "numeric"
                            configs[col]["numeric_bin_size"] = int(self.generalize_bin.get())
                        else:
                            configs[col]["generalize_mode"] = "string"
                            configs[col]["string_prefix_length"] = int(self.generalize_prefix.get())
                            configs[col]["string_mask_char"] = self.generalize_mask.get()

                    elif self.active_method == "Suppress":
                        configs[col]["suppress_value"] = self.suppress_value.get()

                    elif self.active_method == "Perturb":
                        configs[col]["perturb_mode"] = self.perturb_mode.get()
                        configs[col]["noise_scale"] = float(self.perturb_noise.get())
                        configs[col]["random_seed"] = int(self.perturb_seed.get())
                else:
                    selected_actions[col] = "Keep"

            self.current_df = columnOps.apply_column_actions(self.original_df, selected_actions, configs)

        elif self.active_method == "Cluster":
            self.current_df, _ = clusterOps.apply_cluster_anonymization(
                self.original_df,
                list(self.selected_columns),
                method=self.cluster_method.get(),
                cluster_count=int(self.cluster_k.get())
            )

        self.rebuild_table()

    # ============================================================
    # CHANGED:
    # ============================================================
    def reset(self):
        self.current_df = self.original_df.copy()
        self.rebuild_table()