"""Matrices de confusión del modelo elegido (E1 = MobileNetV2, solo la cabeza) en validación y test.

Usa la MISMA regla de decisión que la tabla de Resultados: "sana" solo si P(sana) > tau
(tau calibrado en validación); si no, la enfermedad más probable. Así el recall de enfermo y la
especificidad que se leen en la matriz coinciden con los de la tabla.

Lee desarrollo/modelos/E1_v2_res.json y escribe figuras/cm_E1_val.tex y figuras/cm_E1_test.tex.
Se corre desde presentacion/:  ../.venv/Scripts/python.exe scripts/matrices_elegido.py
"""
import json
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2] / "desarrollo"
SALIDA = Path(__file__).resolve().parents[1] / "figuras"
CLASES = ["CBB", "CBSD", "CGM", "CMD", "Sana"]
SANA = 4
MODELO, TAU = "E1", 0.38


def coma(v, dec=1):
    return f"{v:.{dec}f}".replace(".", ",")


def tikz(m, titulo):
    """Aciertos en azul, errores en rojo; intensidad = % de la fila (clase real)."""
    pct = m / np.maximum(m.sum(1, keepdims=True), 1)
    L = [r"\begin{tikzpicture}[x=0.74cm, y=0.62cm]"]
    for i in range(5):
        for j in range(5):
            y = 4 - i
            col = "azul" if i == j else "rojo"
            tono = int(round(min(100, pct[i, j] * 100 * (1.0 if i == j else 2.2))))
            txt = "white" if tono > 55 else "tinta"
            L.append(rf"\fill[{col}!{tono}!white] ({j},{y}) rectangle ++(1,1);")
            L.append(rf"\node[font=\scriptsize\bfseries, text={txt}] at ({j}+0.5,{y}+0.5) {{{m[i, j]}}};")
    L.append(r"\draw[borde, step=1] (0,0) grid (5,5);")
    for k, c in enumerate(CLASES):
        L.append(rf"\node[font=\tiny, anchor=east] at (0,{4 - k}+0.5) {{{c}}};")
        L.append(rf"\node[font=\tiny] at ({k}+0.5,-0.3) {{{c}}};")
    L.append(r"\node[font=\tiny, text=gris, rotate=90] at (-1.25,2.5) {real};")
    L.append(r"\node[font=\tiny, text=gris] at (2.5,-0.8) {predicha};")
    L.append(rf"\node[font=\small\bfseries, text=tinta] at (2.5,5.45) {{{titulo}}};")
    enf = m[:SANA].sum()
    rec = 1 - m[:SANA, SANA].sum() / enf
    esp = m[SANA, SANA] / m[SANA].sum()
    acc = np.trace(m) / m.sum()
    n = f"{m.sum():,}".replace(",", ".")
    L.append(rf"\node[font=\scriptsize, text=gris] at (2.5,-1.35) {{n = {n} · exactitud {coma(acc * 100)}\,\%}};")
    L.append(rf"\node[font=\scriptsize, text=tinta, align=center] at (2.5,-2.25) "
             rf"{{Recall enfermo {coma(rec * 100)}\,\%\\ Especificidad {coma(esp * 100)}\,\%}};")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L) + "\n", rec, esp, acc


res = json.loads((RAIZ / "modelos" / f"{MODELO}_v2_res.json").read_text(encoding="utf-8"))
for split, titulo in [("val", "Validación"), ("test", "Test")]:
    p = np.asarray(res[split]["probs"])
    y = np.asarray(res[split]["y_true"])
    pred = np.where(p[:, SANA] > TAU, SANA, p[:, :SANA].argmax(1))
    m = np.zeros((5, 5), int)
    np.add.at(m, (y, pred), 1)
    txt, rec, esp, acc = tikz(m, titulo)
    (SALIDA / f"cm_{MODELO}_{split}.tex").write_text(txt, encoding="utf-8")
    print(split, f"recall {rec:.4f} esp {esp:.4f} acc {acc:.4f}\n", m)
