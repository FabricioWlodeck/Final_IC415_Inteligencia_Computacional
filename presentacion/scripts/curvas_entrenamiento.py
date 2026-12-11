"""Genera figuras/curvas_entrenamiento.tex: pérdida de entrenamiento y AUC de validación
por época para E1-E5, a partir del campo "history" de desarrollo/modelos/E*_v2_res.json.
El punto marca la época guardada (mayor AUC de validación).
Uso: python scripts/curvas_entrenamiento.py
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DIR_MOD = RAIZ / "desarrollo" / "modelos"
SALIDA = Path(__file__).resolve().parents[1] / "figuras" / "curvas_entrenamiento.tex"

MODELOS = [
    ("E1", "E1 · MV2", "mv2, line width=0.8pt"),
    ("E2", "E2 · MV2 + aum.", "mv2, line width=0.8pt, densely dashed"),
    ("E3", "E3 · B7", "b7, line width=0.8pt"),
    ("E4", "E4 · B7 + aum.", "b7, line width=0.8pt, densely dashed"),
    ("E5", "E5 · MV2 FT", "naranja, line width=1.3pt"),
]
# clave del historial, título, rango y, marcas del eje y
PANELES = [
    ("train_loss", "Pérdida en entrenamiento", (0.6, 1.4), [0.6, 0.8, 1.0, 1.2, 1.4],
     r"Que baje significa que el modelo \textbf{se equivoca cada vez menos} con las imágenes con las que aprende."),
    ("val_auc", "AUC en validación", (0.85, 0.95), [0.85, 0.875, 0.90, 0.925, 0.95],
     r"Que suba significa que \textbf{separa mejor enfermas de sanas} en imágenes que no usó para aprender."),
]
W, H, SEP, EMAX = 6.2, 3.4, 1.3, 17


def coma(v, dec):
    return f"{v:.{dec}f}".replace(".", "{,}")


hist = {e: json.loads((DIR_MOD / f"{e}_v2_res.json").read_text(encoding="utf-8"))["history"]
        for e, _, _ in MODELOS}

L = [r"\begin{tikzpicture}[font=\scriptsize]"]
for k, (clave, titulo, (y0, y1), marcas, lectura) in enumerate(PANELES):
    ox = k * (W + SEP)
    X = lambda ep: ox + (ep - 1) / (EMAX - 1) * W
    Y = lambda v: (v - y0) / (y1 - y0) * H
    for m in marcas:
        L.append(rf"\draw[borde] ({ox:.3f},{Y(m):.3f}) -- ({ox + W:.3f},{Y(m):.3f});")
        dec = 3 if clave == "val_auc" and m in (0.875, 0.925) else (2 if clave != "train_loss" else 1)
        L.append(rf"\node[anchor=east, text=gris, font=\tiny] at ({ox:.3f},{Y(m):.3f}) {{{coma(m, dec)}}};")
    for ep in (1, 5, 9, 13, 17):
        L.append(rf"\node[anchor=north, text=gris, font=\tiny] at ({X(ep):.3f},0) {{{ep}}};")
    L.append(rf"\draw[gris] ({ox:.3f},0) rectangle ({ox + W:.3f},{H:.3f});")
    L.append(rf"\node[anchor=south, text=tinta, font=\footnotesize\bfseries] at ({ox + W / 2:.3f},{H:.3f}) {{{titulo}}};")
    L.append(rf"\node[text=gris, font=\tiny] at ({ox + W / 2:.3f},-0.42) {{época}};")
    for e, _, estilo in MODELOS:
        h = hist[e]
        pts = " -- ".join(f"({X(r['epoch']):.3f},{Y(r[clave]):.3f})" for r in h)
        L.append(rf"\draw[{estilo}] {pts};")
        mejor = max(h, key=lambda r: r["val_auc"])
        color = estilo.split(",")[0]
        L.append(rf"\fill[{color}] ({X(mejor['epoch']):.3f},{Y(mejor[clave]):.3f}) circle (1.7pt);")

# leyenda en una fila, debajo
PASO = {"E1": 1.6, "E2": 2.45, "E3": 1.5, "E4": 2.35, "E5": 2.05}
xl = 0.7
for e, etiqueta, estilo in MODELOS:
    L.append(rf"\draw[{estilo}] ({xl:.3f},-0.9) -- ({xl + 0.35:.3f},-0.9);")
    L.append(rf"\node[anchor=west, text=texto, inner sep=2pt] at ({xl + 0.38:.3f},-0.9) {{{etiqueta}}};")
    xl += PASO[e]
L.append(rf"\fill[gris] ({xl + 0.1:.3f},-0.9) circle (1.7pt);")
L.append(rf"\node[anchor=west, text=texto, inner sep=2pt] at ({xl + 0.2:.3f},-0.9) {{época guardada}};")
L.append(r"\end{tikzpicture}")

SALIDA.write_text("\n".join(L) + "\n", encoding="utf-8")
print("escrito", SALIDA)
