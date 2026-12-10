"""Figuras de la sección de datos: montaje de outliers y demo del filtro hoja / no-hoja.

Reproduce las tres métricas del EDA (01_EDA_mandioca.ipynb, fase 5.6) sobre dos imágenes:
  pct_verde      máscara HSV "hoja": H 30-110°, S >= 50, V >= 60
  verde_suave    G - max(R, B) > 4 y G > 20, a 160x120
  celdas_verdes  celdas de 20x20 (48 en total) con > 20 % de verde suave
Se corre desde presentacion/:  ../.venv/Scripts/python.exe scripts/figuras_datos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

RAIZ = Path(__file__).resolve().parents[2] / "desarrollo" / "datos" / "cambios 01 - no hojas"
IMG = Path(__file__).resolve().parents[1] / "img"
NARANJA, NOCHE, CREMA = (210, 100, 42), (27, 36, 51), (244, 240, 232)

OUTLIERS = ["1004389140", "1726694302", "2482667092", "2719114674",
            "3058561440", "554488826", "2182500020", "3126296051"]


def montaje():
    W, H, g = 320, 240, 6
    bg = Image.new("RGB", (4 * W + 3 * g, 2 * H + g), CREMA)
    for k, n in enumerate(OUTLIERS):
        im = Image.open(RAIZ / "outliers" / f"{n}.jpg").convert("RGB").resize((W, H))
        bg.paste(im, ((k % 4) * (W + g), (k // 4) * (H + g)))
    bg.save(IMG / "outliers_montaje.jpg", quality=90)


def metricas(ruta):
    im = Image.open(ruta).convert("RGB").resize((160, 120))
    rgb = np.asarray(im).astype(int)
    hsv = np.asarray(im.convert("HSV")).astype(int)
    h = hsv[..., 0] * 360 / 255
    m_hsv = (h >= 30) & (h <= 110) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 60)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    m_suave = (g - np.maximum(r, b) > 4) & (g > 20)
    celdas = m_suave.reshape(6, 20, 8, 20).transpose(0, 2, 1, 3).reshape(6, 8, 400).mean(2)
    return im, m_hsv, m_suave, celdas


def guardar(nombre, ruta):
    im, m_hsv, m_suave, celdas = metricas(ruta)
    esc = 3
    im.resize((160 * esc, 120 * esc)).save(IMG / f"filtro_{nombre}_orig.png")
    # máscara HSV: blanco = píxel "hoja"
    mk = np.where(m_hsv[..., None], np.array([255, 255, 255]), np.array(NOCHE)).astype(np.uint8)
    Image.fromarray(mk).resize((160 * esc, 120 * esc), Image.NEAREST).save(IMG / f"filtro_{nombre}_hsv.png")
    # grilla de celdas sobre el verde suave
    base = np.where(m_suave[..., None], np.array([93, 179, 111]), np.array(NOCHE)).astype(np.uint8)
    g = Image.fromarray(base).resize((160 * esc, 120 * esc), Image.NEAREST)
    d = ImageDraw.Draw(g)
    s = 20 * esc
    n_verdes = 0
    for i in range(6):
        for j in range(8):
            box = [j * s, i * s, (j + 1) * s - 1, (i + 1) * s - 1]
            if celdas[i, j] > 0.20:
                n_verdes += 1
                d.rectangle(box, outline=NARANJA, width=4)
            else:
                d.rectangle(box, outline=(120, 126, 136), width=1)
    g.save(IMG / f"filtro_{nombre}_celdas.png")
    print(nombre, f"pct_verde={m_hsv.mean():.3f} verde_suave={m_suave.mean():.3f} celdas={n_verdes}")


def main():
    montaje()
    man = pd.read_csv(RAIZ.parents[0] / "splits" / "manifest_20pct.csv")
    hoja = man[(man.split == "train") & (man.label_name == "healthy")].image_id.iloc[7]
    guardar("hoja", RAIZ / "imagenes filtradas" / hoja)
    guardar("raiz", RAIZ / "outliers" / "1726694302.jpg")


if __name__ == "__main__":
    main()
