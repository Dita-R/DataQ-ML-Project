
from tkinter import Entry, Label, END, ttk, messagebox
import tkinter as tk
from tkinterdnd2 import TkinterDnD, DND_FILES
import pandas as pd
from pandastable import Table
from qualityUI import QualityUI
from featureState import state_manager


# ============================================================
# CHANGED:
# ============================================================
from anonymizationUI import AnonymizationUI


def handle_drop(event, root, entry_widget):
    # ============================================================
    # CHANGED:
    # ============================================================
    file_path = root.tk.splitlist(event.data)[0]
    entry_widget.delete(0, END)
    entry_widget.insert(0, file_path)


# ============================================================
# CHANGED:
# ============================================================
def openAnonymizationUI(root):
    if hasattr(root, "loaded_df"):
        AnonymizationUI(root, root.loaded_df)

def openQualityUI(root):
    if hasattr(root, "loaded_df") and root.loaded_df is not None:
        # Create a new top-level window for your ML implementation
        quality_window = tk.Toplevel(root)
        QualityUI(quality_window, root.loaded_df)
    else:
        messagebox.showwarning("Warning", "Please load a CSV first!")


# Buttons!
def showData(root, entry_widget):
    file_path = entry_widget.get()
    global topPortion
    topPortion = tk.Frame(root)
    topPortion.pack(side='left', fill='x', pady=10)
    #clear_old_widgets()
    df = pd.read_csv(file_path, nrows=100, encoding='latin1')
    #listbox = tk.Listbox(root)
    #listbox.pack(pady=20, fill='y', padx=10)

    # ============================================================
    # CHANGED:
    # ============================================================
    root.loaded_df = df.copy()

    tk.Label(topPortion, text="Column Names").grid(row=0, column=0)
    tk.Label(topPortion, text="Keep/Drop").grid(row=0, column=1)

    frame = tk.Frame(root)
    frame.pack(side='right', fill='both', padx=10)
    pTable = Table(frame, dataframe=df, showtoolbar=True, showstatusbar=True)
    pTable.show()
    col = df.columns.tolist()
    KEEP = ["Keep", "Drop"]
    #names = []
    for i, name in enumerate(col):
        tk.Label(topPortion, text=name).grid(row=i + 1, column=0)
        #name = tk.StringVar(value = KEEP[0])
        #name.append(names)
        #opt = ttk.OptionMenu(topPortion, name, "Keep" *KEEP)
        opt = ttk.Combobox(topPortion, values=KEEP, state='readonly')
        opt.set("Keep")
        #opt.set(0)
        opt.grid(row=i + 1, column=1)
    col = df.columns.tolist()
    # Initialize state with all columns by default
    state_manager.set_active_columns(col)

    combos = []

    def update_features():
        kept = [col[i] for i, cb in enumerate(combos) if cb.get() == "Keep"]
        state_manager.set_active_columns(kept)
        pTable.updateModel(Table(frame, dataframe=df[kept]).model)
        pTable.redraw()

    for i, name in enumerate(col):
        tk.Label(topPortion, text=name).grid(row=i + 1, column=0)
        opt = ttk.Combobox(topPortion, values=["Keep", "Drop"], state='readonly')
        opt.set("Keep")
        opt.grid(row=i + 1, column=1)
        opt.bind("<<ComboboxSelected>>", lambda e: update_features())
        combos.append(opt)
    print(file_path)

    # ============================================================
    # CHANGED:
    # ============================================================
    anonymizeButton = tk.Button(topPortion, text="Open Anonymization", command=lambda: openAnonymizationUI(root))
    anonymizeButton.grid(row=len(col) + 1, column=0, columnspan=2, pady=10, sticky='w')
    # Add this button to your existing layout
    qualityButton = tk.Button(topPortion, text="Quality Control (ML)",
                              command=lambda: QualityUI(tk.Toplevel(root), root.loaded_df))
    qualityButton.grid(row=len(col) + 2, column=0, columnspan=2, pady=5, sticky='ew')




def create_app():
    root = TkinterDnD.Tk()
    root.title("File Drag and Drop")
    root.geometry("800x600")

    entry_widget = Entry(root)
    entry_widget.pack(pady=20, fill='x', padx=10)

    # ============================================================
    # CHANGED:
    # ============================================================
    root.loaded_df = None

    # ============================================================
    # CHANGED:
    # ============================================================
    root.drop_target_register(DND_FILES)
    root.dnd_bind('<<Drop>>', lambda event: handle_drop(event, root, entry_widget))

    buttonPath = tk.Button(root, text="showData", command=lambda: showData(root, entry_widget))
    buttonPath.pack()

    return root


# ============================================================
# CHANGED:
# ============================================================
def run_app():
    root = create_app()
    root.mainloop()