"""Mapas de distribución mundial de las 4 patologías de la mandioca del dataset
Cassava Leaf Disease (Kaggle / Makerere - NaCRRI, Uganda).

Genera, en presentacion/img/:
    mapa_cbb.png, mapa_cbsd.png, mapa_cgm.png, mapa_cmd.png   (un mapa por patología)
    mapa_patologias.png                                       (figura 2x2)
    mapa_patologias_overlay.png                               (n.º de patologías por país)

Todos marcan con una estrella la provincia de Misiones, Argentina (-27.0, -54.5).

Uso (requiere geopandas y matplotlib):
    python mapas_patologias.py --ne <ruta a ne_50m_admin_0_countries.geojson>

Geometría: Natural Earth 1:50m Admin 0 Countries (dominio público), descargada de
https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson

Las listas de países (ISO 3166-1 alfa-3) están abajo, cada una con su fuente.
Los territorios de ultramar de Francia (Guayana Francesa, Reunión, Mayotte,
Guadalupe, Martinica) se separan del polígono de Francia y se nombran con su ISO-3.
Paleta: la de 02_presentacion/config/estilo.tex (FDPI 2026).
"""

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from shapely.geometry import MultiPolygon, Point

# ---------------------------------------------------------------------------
# Datos de presencia (ISO-3). Ver presentacion/investigacion_patologias.md
# ---------------------------------------------------------------------------

# CBB: Xanthomonas phaseoli pv. manihotis. Fuente: EPPO Global Database,
# XANTMN, tabla de distribución (actualizada 2025-04-17), todos "Present".
# Argentina figura "Present, no details" (CABI Disease map 521, 1993; Verdier et al. 1998),
# sin detalle provincial.
CBB = [
    # África
    "BEN", "BFA", "CMR", "CAF", "COM", "COG", "COD", "CIV", "GHA", "KEN", "MDG", "MWI",
    "MLI", "MUS", "NER", "NGA", "REU", "RWA", "ZAF", "SDN", "TZA", "TGO", "UGA",
    # América
    "ARG", "BRB", "BRA", "COL", "CUB", "DOM", "GUF", "MEX", "NIC", "PAN", "TTO", "VEN",
    # Asia
    "CHN", "IND", "IDN", "JPN", "MYS", "PHL", "TWN", "THA",
    # Oceanía
    "GUM", "FSM", "PLW",
]

# CBSD: CBSV + UCBSV (Ipomovirus, Potyviridae). Fuente: EPPO Global Database,
# CBSAV0 (Present en 12 países; Zimbabue "Absent, unreliable record", excluido) y
# Tomlinson et al. 2018 (Mol. Plant Pathol. 19:1282, PMC5947582): "solo en África oriental y central".
CBSD = ["BDI", "COM", "COD", "KEN", "MWI", "MYT", "MOZ", "RWA", "SSD", "TZA", "UGA", "ZMB"]

# CGM: en el dataset es daño de ácaro verde, Mononychellus tanajoa (Mwebaze et al. 2019,
# iCassava: "Cassava Green Mite (CGM)"). Fuente: EPPO Global Database, MONNTA,
# todos "Present" (Argentina, Chile, Uruguay, Perú, Surinam: ausente / registro no confiable).
CGM_ACARO = [
    # África (introducido desde Sudamérica a Uganda en 1971)
    "AGO", "BEN", "BFA", "BDI", "CMR", "CAF", "TCD", "COG", "COD", "CIV", "GAB", "GIN",
    "KEN", "LBR", "MWI", "MLI", "MOZ", "NER", "NGA", "RWA", "SLE", "SDN", "TZA", "TGO",
    "UGA", "ZMB", "ZWE",
    # América (área nativa)
    "BOL", "BRA", "COL", "CRI", "DOM", "ECU", "SLV", "GLP", "GUY", "MEX", "NIC", "PAN",
    "PRY", "PRI", "TTO", "VEN",
]
# Cassava green mottle virus (Nepovirus manihotis): solo Islas Salomón (Choiseul).
# Fuente: Pacific Pests, Pathogens & Weeds, ficha 068.
CGM_VIRUS = ["SLB"]

# CMD: begomovirus CMGs (ACMV, EACMV, ..., ICMV, SLCMV). Fuentes:
# EPPO Global Database ACMV00 (África); MAPA Brasil 2018, cap. 24 (praga quarentenária
# ausente: lista de países africanos + India, Sri Lanka, Camboya);
# Uke et al. 2022 (Plant Mol. Biol. 109:301): Camboya 2015, Vietnam y China 2017, Tailandia 2019;
# Chittarath et al. 2021 (Plant Dis., doi:10.1094/PDIS-09-20-1868-PDN): Laos 2020.
# Indonesia (EPPO "Present" para ACMV) se excluye: registro antiguo sin confirmación molecular.
CMD = [
    # África
    "AGO", "BEN", "BFA", "BDI", "CPV", "CMR", "CAF", "TCD", "COG", "COD", "CIV", "GNQ",
    "ETH", "GAB", "GMB", "GHA", "GIN", "GNB", "KEN", "LSO", "LBR", "MDG", "MWI", "MRT",
    "MUS", "MOZ", "NGA", "RWA", "STP", "SEN", "SYC", "SLE", "SOM", "ZAF", "SDN", "SSD",
    "SWZ", "TZA", "TGO", "UGA", "ZMB", "ZWE",
    # Asia (ICMV y SLCMV)
    "IND", "LKA", "KHM", "VNM", "CHN", "THA", "LAO",
]

MISIONES = (-54.5, -27.0)  # lon, lat

# ---------------------------------------------------------------------------
# Estilo (02_presentacion/config/estilo.tex)
# ---------------------------------------------------------------------------
TINTA = "#1E2A3A"
TEXTO = "#3B4452"
GRIS = "#8A8F98"
SIN_DATO = "#DCD7CD"   # un tono más oscuro que 'borde' para que se lea sobre el crema
BORDE_PAIS = "#FFFFFF"

ENFERMEDADES = {
    "cbb": dict(nombre="Bacteriosis (CBB)", color="#D2642A", paises=CBB,
                leyenda=r"$\it{Xanthomonas\ phaseoli}$ pv. $\it{manihotis}$"),
    "cbsd": dict(nombre="Estría marrón (CBSD)", color="#B03A2E", paises=CBSD,
                 leyenda="CBSV / UCBSV (ipomovirus)"),
    "cgm": dict(nombre="Moteado verde (CGM)", color="#2F8F46", paises=CGM_ACARO,
                leyenda=r"Ácaro verde $\it{Mononychellus\ tanajoa}$"),
    "cmd": dict(nombre="Mosaico (CMD)", color="#2B6CB0", paises=CMD,
                leyenda="Begomovirus CMGs (mosca blanca)"),
}

ROBINSON = "ESRI:54030"
LAT_MIN, LAT_MAX = -57, 84   # sin la Antártida
AREA_ISLA_KM2 = 6000         # territorios más chicos se dibujan además con un punto
ANCHO = 12.8                 # pulgadas (a 200 dpi: 2560 px)
HALO = [pe.withStroke(linewidth=3, foreground="white")]


def configurar_fuente():
    candidatos = [
        Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/fira",
        Path("C:/texlive/2026/texmf-dist/fonts/opentype/public/fira"),
    ]
    for carpeta in candidatos:
        if (carpeta / "FiraSans-Regular.otf").exists():
            for nombre in ("Regular", "Italic", "SemiBold", "Bold"):
                f = carpeta / f"FiraSans-{nombre}.otf"
                if f.exists():
                    font_manager.fontManager.addfont(str(f))
            plt.rcParams["font.family"] = "Fira Sans"
            plt.rcParams["mathtext.fontset"] = "custom"
            plt.rcParams["mathtext.rm"] = "Fira Sans"
            plt.rcParams["mathtext.it"] = "Fira Sans:italic"
            return
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def cargar_paises(ruta_ne: Path) -> gpd.GeoDataFrame:
    g = gpd.read_file(ruta_ne)
    g["iso"] = g["ISO_A3"].where(g["ISO_A3"] != "-99", g["ADM0_A3"])
    g = g[g["iso"] != "ATA"][["iso", "geometry"]]

    # Separar los departamentos de ultramar de Francia por ubicación
    fra = g[g["iso"] == "FRA"].geometry.iloc[0]
    ultramar = {"GUF": (-53.0, 4.0), "REU": (55.5, -21.1), "MYT": (45.2, -12.8),
                "GLP": (-61.5, 16.2), "MTQ": (-61.0, 14.6)}
    filas, resto = [], []
    for parte in fra.geoms:
        p = parte.representative_point()
        codigo = next((k for k, (x, y) in ultramar.items()
                       if abs(p.x - x) < 1.5 and abs(p.y - y) < 1.5), None)
        if codigo:
            filas.append((codigo, parte))
        else:
            resto.append(parte)
    g.loc[g["iso"] == "FRA", "geometry"] = MultiPolygon(resto)
    extra = gpd.GeoDataFrame(
        {"iso": [c for c, _ in filas], "geometry": [p for _, p in filas]}, crs=g.crs)
    g = gpd.GeoDataFrame(pd.concat([g, extra], ignore_index=True), crs=g.crs)
    g = g.dissolve(by="iso", as_index=False)

    faltan = sorted({c for info in ENFERMEDADES.values() for c in info["paises"]}
                    - set(g["iso"]))
    if faltan:
        print("AVISO: códigos sin geometría:", faltan)
    return g.to_crs(ROBINSON)


def _proyectar(lon, lat):
    return gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(ROBINSON).iloc[0]


def extension():
    x0, x1 = _proyectar(-180, 0).x * 1.005, _proyectar(180, 0).x * 1.005
    y0, y1 = _proyectar(0, LAT_MIN).y, _proyectar(0, LAT_MAX).y
    return x0, x1, y0, y1


def limites(ax):
    x0, x1, y0, y1 = extension()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    ax.set_aspect("equal")


def aspecto():
    x0, x1, y0, y1 = extension()
    return (x1 - x0) / (y1 - y0)


def marcar_misiones(ax, escala=1.0, color=TINTA):
    p = _proyectar(*MISIONES)
    ax.scatter([p.x], [p.y], marker="*", s=280 * escala, color=color,
               edgecolor="white", linewidth=0.9 * escala, zorder=10)
    ax.annotate("Misiones", (p.x, p.y), xytext=(9 * escala, -5 * escala),
                textcoords="offset points", fontsize=11 * escala, color=color,
                fontweight="semibold", va="top", ha="left", zorder=10, path_effects=HALO)


def dibujar_islas(ax, paises, codigos, color, escala=1.0):
    """Punto sobre los territorios presentes demasiado chicos para verse."""
    sub = paises[paises["iso"].isin(codigos)]
    chicas = sub[sub.geometry.area / 1e6 < AREA_ISLA_KM2]
    if len(chicas):
        pts = chicas.geometry.representative_point()
        ax.scatter(pts.x, pts.y, s=26 * escala, color=color, edgecolor="white",
                   linewidth=0.6 * escala, zorder=6)


def handle_misiones(color=TINTA):
    return Line2D([], [], marker="*", linestyle="none", markersize=14, color=color,
                  markeredgecolor="white", label="Misiones, Argentina")


def handle_sin_dato():
    return Patch(facecolor=SIN_DATO, edgecolor="none", label="Sin registros")


def dibujar_mapa(ax, paises, clave, escala=1.0, completa=True):
    """completa=False: sin leyenda (figura 2x2, que lleva una leyenda común)."""
    info = ENFERMEDADES[clave]
    presentes = paises["iso"].isin(info["paises"])
    lw = 0.3 * escala
    paises[~presentes].plot(ax=ax, color=SIN_DATO, edgecolor=BORDE_PAIS, linewidth=lw)
    paises[presentes].plot(ax=ax, color=info["color"], edgecolor=BORDE_PAIS, linewidth=lw)
    dibujar_islas(ax, paises, info["paises"], info["color"], escala)

    handles = [Patch(facecolor=info["color"], edgecolor="none", label=info["leyenda"])]
    if clave == "cgm":  # virus de las Islas Salomón: anillo aparte
        slb = paises[paises["iso"].isin(CGM_VIRUS)].geometry.representative_point()
        ax.scatter(slb.x, slb.y, s=170 * escala, facecolor="none", edgecolor=info["color"],
                   linewidth=1.8 * escala, zorder=7)
        ax.annotate("CGMV\n(I. Salomón)", (slb.x.iloc[0], slb.y.iloc[0]),
                    xytext=(-11 * escala, 0), textcoords="offset points",
                    fontsize=9.5 * escala, color=info["color"], va="center", ha="right",
                    zorder=7, linespacing=1.0, path_effects=HALO)
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=10 * escala ** 0.5,
                              markerfacecolor="none", markeredgecolor=info["color"],
                              markeredgewidth=1.8 * escala, label="Cassava green mottle virus"))
    marcar_misiones(ax, escala)
    limites(ax)
    if completa:  # leyenda horizontal debajo del mapa
        handles += [handle_sin_dato(), handle_misiones()]
        ax.figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                         ncol=len(handles), frameon=False, fontsize=11, labelcolor=TEXTO,
                         handlelength=1.3, columnspacing=2.2)


def guardar(fig, ruta):
    fig.savefig(ruta, dpi=200, transparent=True)
    plt.close(fig)
    print("guardado:", ruta)


def figura_simple(pie=0.42, techo=0.08):
    """Mapa a todo el ancho con una franja de `pie` pulgadas abajo para la leyenda."""
    h = ANCHO / aspecto()
    alto = h + pie + techo
    fig = plt.figure(figsize=(ANCHO, alto))
    ax = fig.add_axes([0, pie / alto, 1, h / alto])
    return fig, ax


def figura_2x2(paises, ruta):
    gap, titulo, pie = 0.25, 0.42, 0.40   # pulgadas
    w = (ANCHO - gap) / 2
    h = w / aspecto()
    alto = 2 * (h + titulo) + gap + pie
    fig = plt.figure(figsize=(ANCHO, alto))
    for i, clave in enumerate(ENFERMEDADES):
        fila, col = divmod(i, 2)
        x = col * (w + gap)
        y = pie + (1 - fila) * (h + titulo + gap)
        ax = fig.add_axes([x / ANCHO, y / alto, w / ANCHO, h / alto])
        dibujar_mapa(ax, paises, clave, escala=0.7, completa=False)
        info = ENFERMEDADES[clave]
        fig.text((x + 0.05) / ANCHO, (y + h + 0.06) / alto, info["nombre"],
                 fontsize=13, fontweight="bold", color=TINTA, va="bottom", ha="left")
        fig.text((x + w - 0.05) / ANCHO, (y + h + 0.08) / alto, info["leyenda"],
                 fontsize=10.5, color=info["color"], va="bottom", ha="right")
    fig.legend(handles=[handle_sin_dato(), handle_misiones()], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=10.5,
               labelcolor=TEXTO, handlelength=1.3, columnspacing=2.5)
    guardar(fig, ruta)


def mapa_overlay(paises, ruta):
    """Número de patologías presentes en cada país (0-4), en tonos de tinta."""
    conteo = {}
    for info in ENFERMEDADES.values():
        for c in set(info["paises"]):
            conteo[c] = conteo.get(c, 0) + 1
    for c in CGM_VIRUS:
        conteo.setdefault(c, 1)
    paises = paises.copy()
    paises["n"] = paises["iso"].map(conteo).fillna(0).astype(int)

    base, blanco = to_rgb(TINTA), (1.0, 1.0, 1.0)
    tonos = {k: tuple(blanco[i] + (base[i] - blanco[i]) * a for i in range(3))
             for k, a in {1: 0.34, 2: 0.56, 3: 0.78, 4: 1.0}.items()}

    fig, ax = figura_simple()
    paises[paises["n"] == 0].plot(ax=ax, color=SIN_DATO, edgecolor=BORDE_PAIS, linewidth=0.3)
    for k, col in tonos.items():
        sub = paises[paises["n"] == k]
        if len(sub):
            sub.plot(ax=ax, color=col, edgecolor=BORDE_PAIS, linewidth=0.3)
            dibujar_islas(ax, paises, list(sub["iso"]), col)
    naranja = "#D2642A"   # Misiones en naranja para que contraste con la escala de tinta
    marcar_misiones(ax, color=naranja)
    limites(ax)
    handles = [Patch(facecolor=tonos[k], edgecolor="none",
                     label=f"{k} patología" + ("s" if k > 1 else "")) for k in (1, 2, 3, 4)]
    handles += [handle_sin_dato(), handle_misiones(naranja)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(handles), frameon=False, fontsize=11, labelcolor=TEXTO,
               handlelength=1.3, columnspacing=2.2)
    ax.text(0.005, 0.04, "N.º de patologías del dataset\nregistradas en el país",
            transform=ax.transAxes, fontsize=11, color=TEXTO, va="bottom", ha="left")
    guardar(fig, ruta)


def main():
    aqui = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ne", required=True, type=Path,
                        help="ne_50m_admin_0_countries.geojson de Natural Earth")
    parser.add_argument("--salida", type=Path, default=aqui.parent / "img")
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    configurar_fuente()
    paises = cargar_paises(args.ne)

    for clave in ENFERMEDADES:
        fig, ax = figura_simple()
        dibujar_mapa(ax, paises, clave)
        guardar(fig, args.salida / f"mapa_{clave}.png")

    figura_2x2(paises, args.salida / "mapa_patologias.png")
    mapa_overlay(paises, args.salida / "mapa_patologias_overlay.png")


if __name__ == "__main__":
    main()
