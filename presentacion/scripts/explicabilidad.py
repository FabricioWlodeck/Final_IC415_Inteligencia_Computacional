"""Copia a img/explicabilidad/ las imágenes de Grad-CAM y LIME que genera
desarrollo/04_explicabilidad_casos_E1_E5.ipynb (carpeta desarrollo/reportes/explicabilidad_casos/).

Las pasa a JPG de 320 px para que el PDF no crezca. Se corre desde presentacion/:
    ../.venv/Scripts/python.exe scripts/explicabilidad.py
"""
from pathlib import Path

from PIL import Image

ORIGEN = Path(__file__).resolve().parents[2] / "desarrollo" / "reportes" / "explicabilidad_casos"
DESTINO = Path(__file__).resolve().parents[1] / "img" / "explicabilidad"
DESTINO.mkdir(parents=True, exist_ok=True)

for png in sorted(ORIGEN.glob("*.png")):
    if png.name.startswith("lamina"):
        continue
    Image.open(png).convert("RGB").resize((320, 320), Image.LANCZOS).save(
        DESTINO / f"{png.stem}.jpg", quality=90)
    print("copiado", png.stem)
