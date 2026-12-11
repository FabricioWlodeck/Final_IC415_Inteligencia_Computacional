"""Matrices de confusión del modelo elegido (E5 = MobileNetV2 con fine-tuning, v2).

- Validación: sale de modelos/E5_v2_res.json (y_true / y_pred guardados por el notebook 02 v2).
- Entrenamiento: el notebook no guarda las predicciones de train, así que se infiere acá
  con el checkpoint E5_v2.pth y las transformaciones de evaluación (sin augmentación).

Genera figuras/cm_E5_train.tex y figuras/cm_E5_val.tex (TikZ) y figuras/cm_E5.json.
Se corre desde presentacion/:  ../.venv/Scripts/python.exe scripts/matrices_confusion.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T

RAIZ = Path(__file__).resolve().parents[2] / "desarrollo"
SALIDA = Path(__file__).resolve().parents[1] / "figuras"
CLASES = ["CBB", "CBSD", "CGM", "CMD", "Sana"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Clf(nn.Module):
    def __init__(self, nombre):
        super().__init__()
        self.backbone = timm.create_model(nombre, pretrained=False, num_classes=0)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.backbone.num_features, 5))

    def forward(self, x):
        return self.head(self.backbone(x))


def matriz(y, p):
    m = np.zeros((5, 5), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def predecir_train():
    man = pd.read_csv(RAIZ / "datos/splits/manifest_20pct.csv")
    tr = man[man.split == "train"].reset_index(drop=True)
    carpeta = RAIZ / "datos/cambios 01 - no hojas/imagenes filtradas"
    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
    m = Clf("mobilenetv2_100").to(DEV)
    m.load_state_dict(torch.load(RAIZ / "modelos/E5_v2.pth", map_location=DEV))
    m.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(tr), 64):
            xb = torch.stack([tf(Image.open(carpeta / f).convert("RGB")) for f in tr.image_id[i:i + 64]])
            preds += m(xb.to(DEV)).argmax(1).cpu().tolist()
    return tr.label.to_numpy(), np.array(preds)


def tikz(m, titulo):
    """Matriz 5x5: aciertos en azul, errores en rojo; intensidad = % de la fila (clase real)."""
    filas = m.sum(1, keepdims=True)
    pct = m / np.maximum(filas, 1)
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
        L.append(rf"\node[font=\tiny, rotate=0] at ({k}+0.5,-0.3) {{{c}}};")
    L.append(r"\node[font=\tiny, text=gris, rotate=90] at (-1.25,2.5) {real};")
    L.append(r"\node[font=\tiny, text=gris] at (2.5,-0.8) {predicha};")
    acc = np.trace(m) / m.sum()
    L.append(rf"\node[font=\small\bfseries, text=tinta] at (2.5,5.45) {{{titulo}}};")
    n = f"{m.sum():,}".replace(",", ".")
    a = f"{acc * 100:.1f}".replace(".", ",")
    L.append(rf"\node[font=\scriptsize, text=gris] at (2.5,-1.35) {{n = {n} · exactitud {a}\,\%}};")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L) + "\n"


def main():
    SALIDA.mkdir(exist_ok=True)
    res = json.loads((RAIZ / "modelos/E5_v2_res.json").read_text(encoding="utf-8"))
    m_val = matriz(res["val"]["y_true"], res["val"]["y_pred"])
    previo = SALIDA / "cm_E5.json"
    if previo.exists():
        m_tr = np.array(json.loads(previo.read_text(encoding="utf-8"))["train"])
    else:
        m_tr = matriz(*predecir_train())
    (SALIDA / "cm_E5_val.tex").write_text(tikz(m_val, "Validación"), encoding="utf-8")
    (SALIDA / "cm_E5_train.tex").write_text(tikz(m_tr, "Entrenamiento"), encoding="utf-8")
    (SALIDA / "cm_E5.json").write_text(json.dumps({"train": m_tr.tolist(), "val": m_val.tolist()}), encoding="utf-8")
    print("train\n", m_tr, "\nval\n", m_val)


if __name__ == "__main__":
    main()
