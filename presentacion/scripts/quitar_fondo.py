"""Quita el fondo de las ilustraciones de mandioca y las guarda como PNG con transparencia.

Uso:  python quitar_fondo.py <entrada.png> <salida.png> <modo>
  modo = blanco  -> fondo blanco liso (se toma lo blanco conectado al borde)
  modo = cielo   -> ilustración con cielo celeste y suelo marrón liso
"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def conectado_al_borde(cand):
    """Se queda con las regiones candidatas a fondo que tocan algún borde."""
    lab, _ = ndi.label(cand)
    borde = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    borde = borde[borde > 0]
    return np.isin(lab, borde)


def limpiar(fondo, area_min=150):
    """Rellena huecos chicos del objeto y saca islas sueltas."""
    obj = ~fondo
    lab, n = ndi.label(obj)
    if n:
        areas = ndi.sum(obj, lab, range(1, n + 1))
        altos = [sl[0].stop - sl[0].start for sl in ndi.find_objects(lab)]
        validos = [i + 1 for i in range(n) if areas[i] >= area_min and altos[i] > 6]
        obj = np.isin(lab, validos)  # saca islas chicas y líneas finas (horizonte)
    obj = ndi.binary_closing(obj, iterations=1)
    return obj


def alfa_suave(obj):
    """Borde de 1 px suavizado para que no quede dentado."""
    a = ndi.gaussian_filter(obj.astype(float), 0.7)
    a[ndi.binary_erosion(obj, iterations=1)] = 1.0
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)


def con_huecos(cand, area_hueco):
    """Fondo = lo conectado al borde + huecos encerrados de más de area_hueco px."""
    fondo = conectado_al_borde(cand)
    lab, n = ndi.label(cand & ~fondo)
    if n:
        areas = ndi.sum(np.ones_like(cand), lab, range(1, n + 1))
        fondo |= np.isin(lab, 1 + np.flatnonzero(areas >= area_hueco))
    return fondo


def fondo_blanco(rgb):
    mx, mn = rgb.max(2), rgb.min(2)
    cand = (mn > 225) & (mx - mn < 22)
    fondo = con_huecos(cand, 6)
    # halo: píxeles claros pegados al fondo (antialias contra el blanco)
    halo = ndi.binary_dilation(fondo, iterations=2) & (mn > 185) & (mx - mn < 45)
    return fondo | halo


def fondo_cielo(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    cielo = (r > 140) & (b >= r) & (g > r)
    suelo = np.zeros_like(cielo)
    for c, tol in (((170, 137, 105), 22), ((152, 134, 104), 22), ((160, 136, 105), 20)):
        d = np.sqrt(((rgb.astype(int) - np.array(c)) ** 2).sum(2))
        suelo |= d < tol
    claro = rgb.min(2) > 195  # línea del horizonte y reflejos del cielo
    fondo = con_huecos(cielo | suelo | claro, 15)
    halo = ndi.binary_dilation(fondo, iterations=1) & (r > 130) & (b >= r - 5) & (g >= r)
    return fondo | halo


def main(entrada, salida, modo):
    im = Image.open(entrada).convert("RGB")
    rgb = np.asarray(im)
    fondo = fondo_blanco(rgb) if modo == "blanco" else fondo_cielo(rgb)
    obj = limpiar(fondo)
    out = np.dstack([rgb, alfa_suave(obj)])
    res = Image.fromarray(out, "RGBA")
    res = res.crop(res.getbbox())  # recorta al contenido
    res.save(salida)
    print(salida, res.size)


if __name__ == "__main__":
    main(*sys.argv[1:4])
