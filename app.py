
import os
import math
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
def p(path):
    return os.path.join(BASE, path)

META = joblib.load(p("models/app_meta.pkl"))
FEATURES = META["features"]
MODEL_E = joblib.load(p(META["model_e"]))
MODEL_S = joblib.load(p(META["model_s"]))
RANGES = joblib.load(p(META["ranges"]))


def predict():
    try:
        values = [float(entries[f].get().replace(",", ".")) for f in FEATURES]
    except ValueError:
        messagebox.showerror("Ошибка", "Все поля должны быть числами.")
        return

    if not all(math.isfinite(v) for v in values):
        messagebox.showerror("Ошибка", "Все поля должны быть конечными числами.")
        return

    out = [f for f, v in zip(FEATURES, values)
           if not RANGES[f][0] <= v <= RANGES[f][1]]
    if out:
        messagebox.showwarning(
            "Внимание",
            "Значения вне диапазона обучающих данных (прогноз ненадёжен):\n"
            + "\n".join(out))

    X = pd.DataFrame([values], columns=FEATURES)
    e = MODEL_E.predict(X)[0]
    s = MODEL_S.predict(X)[0]

    result_var.set(
        f"Модуль упругости при растяжении: {e:.3f} ГПа\n"
        f"Прочность при растяжении: {s:.3f} МПа"
    )


root = tk.Tk()
root.title("Прогноз свойств композитов (ВКР)")
root.geometry("760x700")

canvas = tk.Canvas(root)
scroll = ttk.Scrollbar(root, orient="vertical", command=canvas.yview)
frame = ttk.Frame(canvas)
frame.bind("<Configure>", lambda ev: canvas.configure(scrollregion=canvas.bbox("all")))
canvas.create_window((0, 0), window=frame, anchor="nw")
canvas.configure(yscrollcommand=scroll.set)
canvas.pack(side="left", fill="both", expand=True)
scroll.pack(side="right", fill="y")

entries = {}
for i, f in enumerate(FEATURES):
    ttk.Label(frame, text=f, width=42).grid(row=i, column=0, padx=6, pady=3, sticky="w")
    en = ttk.Entry(frame, width=18)
    lo, hi = RANGES[f]
    en.insert(0, f"{(lo + hi) / 2:.4f}")
    en.grid(row=i, column=1, padx=6, pady=3)
    ttk.Label(frame, text=f"[{lo:.3f}; {hi:.3f}]", foreground="gray").grid(
        row=i, column=2, padx=6)
    entries[f] = en

ttk.Button(frame, text="Спрогнозировать", command=predict).grid(
    row=len(FEATURES), column=0, columnspan=3, pady=15)

result_var = tk.StringVar()
ttk.Label(frame, textvariable=result_var, font=("Arial", 11, "bold"),
          foreground="darkgreen", justify="left").grid(
    row=len(FEATURES) + 1, column=0, columnspan=3, padx=10, pady=10, sticky="w")

root.mainloop()
