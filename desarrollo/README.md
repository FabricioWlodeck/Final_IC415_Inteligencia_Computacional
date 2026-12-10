# Final IC — Clasificación de enfermedades de mandioca

Todo el desarrollo (notebooks, `datos/`, `modelos/`, `reportes/`) vive en esta carpeta `desarrollo/` del repo;
las rutas de este README son relativas a ella.

Notebooks principales:

| Notebook | Qué hace | Necesita el dataset |
|---|---|---|
| `01_EDA_mandioca.ipynb` | EDA y filtrado de "no hojas": genera `imagenes filtradas/`, `outliers/` y `labels_filtrado.csv` | sí: `datos/dataset original/` |
| `02_transfer_learning_mandioca_v2_ROC_AUC.ipynb` | Pipeline completo v2 (splits, E1–E9, fine-tuning, LIME, τ, ensamble, TTA, reporte) | sí, para LIME (lo demás sale de la caché) |
| `03_inferencia_y_explicabilidad_v2.ipynb` | Inferencia y LIME con los modelos guardados. **Nunca entrena** | solo para predecir sobre el test y para LIME |

---

## 1. Qué hay en el repo y qué no

El repo trae lo liviano (~30 MB) para usar los modelos v2 **sin reentrenar**:

| Archivo | Para qué |
|---|---|
| `modelos/E1_v2.pth`, `E2_v2.pth` | MobileNetV2 con la cabeza entrenada (el mejor por AUC de val es el "modelo A") |
| `modelos/E5_v2.pth` | MobileNetV2 con fine-tuning ("modelo B") |
| `modelos/*_v2_res.json` | Métricas + **probabilidades** de val / test / test extendido de todos los modelos (E1–E9). Con esto se recalculan τ, tablas, ROC y ensamble sin inferir |
| `modelos/TTA_E5b_v2.json` | Resultado del TTA de E5 (así no hay que reinferir val/test ext.) |
| `datos/splits/manifest_20pct.csv` | Partición fija (columna `split`): con ella se entrenaron los checkpoints |
| `datos/cambios 01 - no hojas/labels_filtrado.csv` | Etiquetas del dataset filtrado (26.304 imágenes) |

**No está en el repo** (es pesado y se copia aparte, p. ej. por Drive o pendrive):

| Qué | Tamaño | Hace falta para |
|---|---|---|
| Dataset (imágenes) | ~3,3 GB | LIME, predecir sobre el test, EDA |
| `.pth` de EfficientNet-B7 (`E3_v2.pth`, `E4_v2.pth`) | ~257 MB c/u | solo para inferir con B7 (sus resultados ya están en los `_res.json`) |
| Embeddings `modelos/emb_*.npz` | ~57 MB | solo para reajustar los clásicos E6–E9 |

## 2. Dónde va el dataset

Las rutas se resuelven solas desde la raíz del proyecto, que es la carpeta que contiene `modelos/` y `datos/` (`desarrollo/`).
El dataset tiene que quedar así:

```
final_inteligencia/desarrollo/
└── datos/
    ├── dataset original/                 ← mandioca.zip descomprimido acá (lo usa 01_EDA)
    │   ├── labels.csv
    │   └── images/                       ← 26.337 .jpg
    ├── cambios 01 - no hojas/
    │   ├── imagenes filtradas/           ← 26.304 .jpg (lo usan 02 y 03)
    │   ├── outliers/                     ← 33 .jpg apartadas por el filtro (no se usan)
    │   ├── labels_filtrado.csv           (viene en el repo)
    │   └── labels_cambios.csv            (lo genera 01)
    ├── splits/
    │   └── manifest_20pct.csv            (viene en el repo)
    └── mis_imagenes/                     ← opcional: fotos propias para predecir en 03
```

Tres formas de armarlo en otra máquina, de más simple a más completa:

1. **Solo inferencia / explicabilidad:** copiar únicamente las 300 imágenes del test a `datos/imagenes_test_v2/`
   (~34 MB). El 02 y el 03 las buscan ahí si no existe `imagenes filtradas/`.
2. **Copiar la carpeta ya filtrada** `datos/cambios 01 - no hojas/imagenes filtradas/` desde esta máquina.
   Con eso funciona todo el 02 y el 03.
3. **Desde cero:** descomprimir `mandioca.zip` en `datos/dataset original/` y correr `01_EDA_mandioca.ipynb`, que
   regenera `imagenes filtradas/`, `outliers/` y los CSV. Tarda: hashea y analiza las 26.337 imágenes.

Script para la opción 1 (o para copiar solo el subset del 20 % que usa el 02, cambiando los splits). Se corre desde
`desarrollo/`, en la máquina que tiene el dataset:

```python
import pandas as pd, shutil
from pathlib import Path
src = Path("datos/cambios 01 - no hojas/imagenes filtradas")
dst = Path("datos/imagenes_test_v2"); dst.mkdir(parents=True, exist_ok=True)
m = pd.read_csv("datos/splits/manifest_20pct.csv")
for i in m[m.split.isin(["test"])].image_id:          # agregar "val", "test_pool_rest", "train" si hace falta
    shutil.copy2(src / i, dst / i)
```

En Colab u otra ubicación, apuntá a la raíz con la variable de entorno `MANDIOCA_BASE`.

## 3. Puesta en marcha

```bash
git clone https://github.com/FabricioWlodeck/Final_IC415_Inteligencia_Computacional.git
cd Final_IC415_Inteligencia_Computacional/desarrollo
pip install -r requirements.txt
```

Después copiá el dataset según la sección 2 y abrí los notebooks desde `desarrollo/`.

## 4. Qué se cambió para poder trabajar sin reentrenar

**`02_transfer_learning_mandioca_v2_ROC_AUC.ipynb`**

- **Rutas portables:** `BASE` ya no está fija en `D:/final_inteligencia`. Se busca la carpeta con `modelos/` y `datos/`
  (o se toma `MANDIOCA_BASE`). Las imágenes se leen de `imagenes filtradas/` y, si no existe, de `imagenes_test_v2/`.
- **`PERMITIR_ENTRENAR = False` por defecto.** Si existe el `_res.json` de un experimento, se usa la caché aunque no
  esté el `.pth` (caso E3/E4). Si falta y no se permitió entrenar, la celda falla con un aviso en vez de entrenar.
  Para entrenar lo que falte: `PERMITIR_ENTRENAR=1` en el entorno. Para reentrenar algo ya guardado: borrar su `.pth` y su `_res.json`.
- **Clásicos E6–E9:** antes se reajustaban en cada corrida. Ahora se leen de su `_res.json`, y los embeddings
  solo se cargan o extraen si falta alguno.
- **TTA:** se guarda en `modelos/TTA_E5b_v2.json` y se reutiliza.
- **Manifest:** si `manifest_20pct.csv` ya existe, no se pisa. Se compara con el recalculado y, si difiere, se usa el guardado.
- Al cargar un `.pth` propio, el modelo se crea con `pretrained=False`, así que no descarga los pesos de ImageNet.
- La demo de augmentación se saltea si no están las imágenes de train.

Verificado en una copia limpia del repo (solo los archivos versionados + imágenes de val/test): corre entero sin
entrenar nada y `reportes/02_resultados_experimentos_v2.csv` sale idéntico al original.

**`03_inferencia_y_explicabilidad_v2.ipynb`** (nuevo): tabla de resultados y τ por modelo, predicción con argmax / τ /
TTA sobre el test o fotos propias, y LIME del modelo A contra el B. Verificado con y sin dataset: sin imágenes, las
secciones que las necesitan se saltean con un aviso.

**Repo:** `.gitignore` deja pasar solo los artefactos de la tabla de la sección 1. Se agregaron `requirements.txt`
(versiones del entorno de entrenamiento) y este README.
