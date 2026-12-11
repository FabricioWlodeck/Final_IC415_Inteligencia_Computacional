"""Genera figuras/imagenet_params.tex: exactitud top-1 en ImageNet vs. parámetros.

Valores de Tan y Le (2019), "EfficientNet: Rethinking Model Scaling for CNNs",
ICML, figura 1 / tabla 2 (versión original). MobileNetV2 agregado a partir de
Sandler et al. (2018), tabla 4. Uso: python scripts/grafico_imagenet.py
"""
from pathlib import Path

# (nombre, millones de parámetros, top-1 %, anclaje de la etiqueta)
EFFNET = [("B0", 5.3, 76.3), ("B1", 7.8, 78.8), ("B2", 9.2, 79.8), ("B3", 12, 81.1),
          ("B4", 19, 82.6), ("B5", 30, 83.3), ("B6", 43, 84.0), ("EfficientNet-B7", 66, 84.4)]
OTROS = [("ResNet-34", 21.8, 73.3, "north"), ("ResNet-50", 26, 76.0, "west"),
         ("ResNet-152", 60, 77.8, "west"), ("DenseNet-201", 20, 77.4, "west"),
         ("Inception-v2", 11.2, 74.8, "west"), ("Xception", 22.8, 79.0, "west"),
         ("Inception-ResNet-v2", 55.8, 80.1, "north west"), ("ResNeXt-101", 84, 80.9, "north"),
         ("NASNet-A", 5.3, 74.0, "west"), ("NASNet-A", 89, 82.7, "north west"),
         ("AmoebaNet-A", 87, 82.8, "south"), ("AmoebaNet-C", 155, 83.5, "south"),
         ("SENet", 146, 82.7, "north")]
MV2 = ("MobileNetV2", 3.4, 72.0)

SX, SY, Y0 = 0.058, 0.40, 71.0      # cm por M de parámetros, cm por punto %, piso del eje
X_MAX, Y_MAX = 180, 85


def p(x, y):
    return f"({x * SX:.3f},{(y - Y0) * SY:.3f})"


L = [r"\begin{tikzpicture}[font=\scriptsize]"]
# grilla y ejes
for y in range(72, Y_MAX + 1, 2):
    L.append(rf"\draw[borde] {p(0, y)} -- {p(X_MAX, y)};")
    L.append(rf"\node[anchor=east, text=gris] at {p(0, y)} {{{y}}};")
for x in range(0, X_MAX + 1, 20):
    L.append(rf"\node[anchor=north, text=gris] at {p(x, Y0)} {{{x}}};")
L.append(rf"\draw[gris] {p(0, Y0)} -- {p(X_MAX, Y0)};")
L.append(rf"\draw[gris] {p(0, Y0)} -- {p(0, Y_MAX)};")
L.append(rf"\node[text=texto, font=\footnotesize] at ({X_MAX * SX / 2:.3f},-0.65) {{Millones de parámetros}};")
L.append(rf"\node[text=texto, font=\footnotesize, rotate=90] at (-0.85,{(Y_MAX - Y0) * SY / 2:.3f}) {{Exactitud top-1 en ImageNet (\%)}};")
# otros modelos
for n, x, y, a in OTROS:
    L.append(rf"\fill[gris] {p(x, y)} circle (1.4pt);")
    L.append(rf"\node[anchor={a}, text=texto, inner sep=2pt] at {p(x, y)} {{{n}}};")
# MobileNetV2
n, x, y = MV2
L.append(rf"\fill[mv2] {p(x, y)} circle (2pt);")
L.append(rf"\node[anchor=west, text=mv2, font=\scriptsize\bfseries, inner sep=3pt] at {p(x, y)} {{{n}}};")
# curva EfficientNet
L.append(r"\draw[b7, line width=1.4pt] " + " -- ".join(p(x, y) for _, x, y in EFFNET) + ";")
for n, x, y in EFFNET:
    L.append(rf"\fill[b7] {p(x, y)} ++(-1.6pt,-1.6pt) rectangle ++(3.2pt,3.2pt);")
    if n.startswith("B") and n != "B0":
        L.append(rf"\node[anchor=north west, text=b7, inner sep=2pt] at {p(x, y)} {{{n}}};")
L.append(rf"\node[anchor=north west, text=b7, inner sep=2pt] at {p(5.3, 76.3)} {{B0}};")
L.append(rf"\node[anchor=west, text=b7, font=\scriptsize\bfseries, inner sep=4pt] at {p(66, 84.4)} {{EfficientNet-B7}};")
L.append(r"\end{tikzpicture}")

salida = Path(__file__).resolve().parent.parent / "figuras" / "imagenet_params.tex"
salida.write_text("\n".join(L) + "\n", encoding="utf-8")
print("escrito", salida)
