"""Matrices de confusión en el test balanceado (300 imágenes) de E1 a E5 (v2).

Usa y_true / y_pred (argmax) guardados en desarrollo/modelos/E*_v2_res.json y el
macro-F1 y el recall de enfermo con tau de reportes/02_resultados_experimentos_v2.csv.
Genera figuras/cm_test_e1_e5.tex. Se corre desde presentacion/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2] / "desarrollo"
SALIDA = Path(__file__).resolve().parents[1] / "figuras" / "cm_test_e1_e5.tex"
CLASES = ["CBB", "CBSD", "CGM", "CMD", "Sana"]
MODELOS = [("E1", "E1", "MobileNetV2"), ("E2", "E2", "MobileNetV2 + aum."),
           ("E3", "E3", "B7"), ("E4", "E4", "B7 + aum."), ("E5", "E5b", "MobileNetV2 FT")]
C = 0.5  # lado de la celda en cm
coma = lambda x, d: f"{x:.{d}f}".replace(".", ",")


def matriz(y, p):
    m = np.zeros((5, 5), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def tikz(m, titulo, sub, f1, rec, etiquetas_y):
    pct = m / np.maximum(m.sum(1, keepdims=True), 1)
    L = [rf"\begin{{tikzpicture}}[x={C}cm, y={C}cm]"]
    for i in range(5):
        for j in range(5):
            y = 4 - i
            col = "azul" if i == j else "rojo"
            tono = int(round(min(100, pct[i, j] * 100 * (1.0 if i == j else 2.2))))
            txt = "white" if tono > 55 else "tinta"
            L.append(rf"\fill[{col}!{tono}!white] ({j},{y}) rectangle ++(1,1);")
            L.append(rf"\node[font=\fontsize{{5.5}}{{6}}\selectfont\bfseries, text={txt}] at ({j}+0.5,{y}+0.5) {{{m[i, j]}}};")
    for k in range(6):
        L.append(rf"\draw[borde] ({k},0) -- ({k},5); \draw[borde] (0,{k}) -- (5,{k});")
    for k, c in enumerate(CLASES):
        if etiquetas_y:
            L.append(rf"\node[font=\fontsize{{5}}{{6}}\selectfont, anchor=east] at (0,{4 - k}+0.5) {{{c}}};")
        L.append(rf"\node[font=\fontsize{{5}}{{6}}\selectfont, rotate=90, anchor=east] at ({k}+0.5,-0.1) {{{c}}};")
    L.append(rf"\node[font=\footnotesize\bfseries, text=tinta] at (2.5,6.35) {{{titulo}}};")
    L.append(rf"\node[font=\tiny, text=gris] at (2.5,5.55) {{{sub}}};")
    L.append(rf"\node[font=\scriptsize, text=tinta, align=center] at (2.5,-3.4) {{macro-F1 \textbf{{{coma(f1, 3)}}}\\ recall enf. \textbf{{{coma(rec * 100, 1)}\,\%}}}};")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L)


def main():
    df = pd.read_csv(RAIZ / "reportes/02_resultados_experimentos_v2.csv").set_index("ID")
    partes = []
    for k, (eid, csv_id, sub) in enumerate(MODELOS):
        r = json.loads((RAIZ / f"modelos/{eid}_v2_res.json").read_text(encoding="utf-8"))["test"]
        m = matriz(r["y_true"], r["y_pred"])
        partes.append(tikz(m, eid, sub, df.loc[csv_id, "F1_test"], df.loc[csv_id, "Rec_enf_tau"], k == 0))
        print(eid, "\n", m)
    SALIDA.write_text("\\hfill".join(partes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
