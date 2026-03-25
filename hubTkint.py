from tkinter import Entry, Label, END, ttk
import tkinter as tk
from tkinterdnd2 import TkinterDnD, DND_FILES
import pandas as pd
from pandastable import Table

def handle_drop(event):
    # event.data contains the path(s) to the dropped file(s)
    file_path = event.data.strip('{}') 
    entry_widget.delete(0, END)
    entry_widget.insert(0, file_path)


root = TkinterDnD.Tk()
root.title("File Drag and Drop")
root.geometry("800x600")

entry_widget = Entry(root)
entry_widget.pack(pady=20, fill='x', padx=10)

# Register the widget as a drop target
entry_widget.drop_target_register(DND_FILES)
entry_widget.dnd_bind('<<Drop>>', handle_drop)
# Buttons!
def showData():
    file_path = entry_widget.get()
    global topPortion
    topPortion = tk.Frame(root)
    topPortion.pack(side='left',fill='x', pady=10)
    #clear_old_widgets()
    df = pd.read_csv(file_path, nrows = 100, encoding = 'latin1')
    #listbox = tk.Listbox(root)
    #listbox.pack(pady=20, fill='y', padx=10)

    tk.Label(topPortion, text = "Column Names").grid(row = 0, column = 0)
    tk.Label(topPortion, text = "Keep/Drop").grid(row = 0, column = 1)

    frame = tk.Frame(root)
    frame.pack(side='right', fill='both', padx=10)
    pTable = Table(frame, dataframe=df, showtoolbar=True, showstatusbar=True)
    pTable.show()
    col = df.columns.tolist()
    KEEP = ["Keep", "Drop"]
    #names = []
    for i,name in enumerate(col):
        tk.Label(topPortion, text = name).grid(row = i+1, column = 0)
        #name = tk.StringVar(value = KEEP[0])
        #name.append(names)
        #opt = ttk.OptionMenu(topPortion, name, "Keep" *KEEP)
        opt = ttk.Combobox(topPortion, values=KEEP, state='readonly')
        opt.set("Keep")
        #opt.set(0)
        opt.grid(row = i+1, column = 1)
    #for c in col:
    #    listbox.insert(END, c)
    print(file_path)
buttonPath = tk.Button(root, text="showData", command=showData)
buttonPath.pack()

root.mainloop()
