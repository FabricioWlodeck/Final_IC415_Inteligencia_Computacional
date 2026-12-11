"""Genera figuras/roc_e1_e5.tex: curva ROC enfermo vs. sano en el test balanceado (300) para E1-E5.

Lee las probabilidades guardadas en desarrollo/modelos/E*_v2_res.json (score de enfermo = 1 - P(sana))
y los puntos de operación con el tau calibrado en validación de
desarrollo/reportes/02_resultados_experimentos_v2.csv (columnas Rec_enf_tau y Esp_tau).
Uso: python scripts/roc_e1_e5.py  (con el Python del proyecto: necesita numpy, pandas y scikit-learn)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(__file__).resolve().parents[2]
DIR_MOD = RAIZ / "desarrollo" / "modelos"
CSV = RAIZ / "desarrollo" / "reportes" / "02_resultados_experimentos_v2.csv"
SALIDA = Path(__file__).resolve().parents[1] / "figuras" / "roc_e1_e5.tex"
SANA = 4

# id en el csv, archivo json, etiqueta, estilo TikZ
MODELOS = [
    ("E1", "E1_v2_res.json", "E1 · MV2", "mv2, line width=0.9pt"),
    ("E2", "E2_v2_res.json", "E2 · MV2 + aum.", "mv2, line width=0.9pt, densely dashed"),
    ("E3", "E3_v2_res.json", "E3 · B7", "b7, line width=0.9pt"),
    ("E4", "E4_v2_res.json", "E4 · B7 + aum.", "b7, line width=0.9pt, densely dashed"),
    ("E5b", "E5_v2_res.json", "E5 · MV2 FT", "naranja, line width=1.5pt"),
]
W, H = 8.0, 5.0   # tamaño del área del gráfico en cm


def p(x, y):
    return f"({x * W:.3f},{y * H:.3f})"


csv = pd.read_csv(CSV).set_index("ID")
L = [r"\begin{tikzpicture}[font=\scriptsize]"]
for v in np.arange(0, 1.01, 0.2):
    L.append(rf"\draw[borde] {p(v, 0)} -- {p(v, 1)};")
    L.append(rf"\draw[borde] {p(0, v)} -- {p(1, v)};")
    etq = f"{v:.1f}".replace(".", "{,}")
    L.append(rf"\node[anchor=north, text=gris] at {p(v, 0)} {{{etq}}};")
    L.append(rf"\node[anchor=east, text=gris] at {p(0, v)} {{{etq}}};")
L.append(rf"\draw[gris] {p(0, 0)} rectangle {p(1, 1)};")
L.append(rf"\draw[gris, dotted] {p(0, 0)} -- {p(1, 1)};")
L.append(rf"\draw[gris, dashed] {p(0, 0.95)} -- {p(1, 0.95)};")
L.append(rf"\node[anchor=south west, text=gris, font=\tiny, inner sep=1.5pt] at {p(0, 0.95)} {{objetivo: recall 95\,\%}};")
L.append(rf"\node[text=texto, font=\footnotesize] at ({W / 2:.3f},-0.75) {{1 $-$ especificidad (sanas marcadas como enfermas)}};")
L.append(rf"\node[text=texto, font=\footnotesize, rotate=90] at (-0.95,{H / 2:.3f}) {{Recall de enfermo}};")

leyenda = []
for id_, archivo, etiqueta, estilo in MODELOS:
    r = json.loads((DIR_MOD / archivo).read_text(encoding="utf-8"))["test"]
    y = (np.array(r["y_true"]) != SANA).astype(int)
    score = 1 - np.array(r["probs"])[:, SANA]
    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    L.append(rf"\draw[{estilo}] " + " -- ".join(p(a, b) for a, b in zip(fpr, tpr)) + ";")
    fila = csv.loc[id_]
    color = estilo.split(",")[0]
    L.append(rf"\fill[{color}] {p(1 - fila.Esp_tau, fila.Rec_enf_tau)} circle (2.2pt);")
    leyenda.append((etiqueta, estilo, auc))

# leyenda dentro del gráfico, abajo a la derecha
x0, y0 = 0.47, 0.06
for i, (etq, estilo, auc) in enumerate(reversed(leyenda)):
    yy = y0 + i * 0.075
    L.append(rf"\draw[{estilo}] {p(x0, yy)} -- {p(x0 + 0.07, yy)};")
    auc_txt = f"{auc:.3f}".replace(".", "{,}")
    L.append(rf"\node[anchor=west, text=texto, inner sep=2pt] at {p(x0 + 0.075, yy)} {{{etq} (AUC {auc_txt})}};")
L.append(rf"\fill[gris] {p(x0 + 0.035, y0 + 5 * 0.075)} circle (2.2pt);")
L.append(rf"\node[anchor=west, text=texto, inner sep=2pt] at {p(x0 + 0.075, y0 + 5 * 0.075)} {{punto de operación con $\tau$}};")
L.append(r"\end{tikzpicture}")

SALIDA.write_text("\n".join(L) + "\n", encoding="utf-8")
print("escrito", SALIDA)
