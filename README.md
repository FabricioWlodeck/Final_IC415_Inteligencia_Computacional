# Clasificación de enfermedades de la mandioca con transfer learning

**Identificación y clasificación de patógenos sobre fotografías de plantas de mandioca capturadas con dispositivos de bajo costo**

Trabajo final de la materia Inteligencia Computacional (IC522) de la Facultad de Ingeniería de la UNaM (Universidad Nacional de Misiones), Oberá, 2026.

Autor: Wlodeck, Fabricio Joaquín.

## Objetivo

El objetivo es clasificar fotos de hojas de mandioca en cinco clases: cuatro enfermedades y la hoja sana. Las enfermedades son CBB (Cassava Bacterial Blight o bacteriosis), CBSD (Cassava Brown Streak Disease o estría marrón), CGM (Cassava Green Mite o ácaro verde) y CMD (Cassava Mosaic Disease o mosaico). El clasificador tiene que funcionar con fotos de celulares de bajo costo y ser lo bastante liviano para correr en esos equipos.

El error más caro es dar como sana una planta enferma, porque deja sin tratar una enfermedad que se contagia. Por eso la métrica principal es el recall de enfermo, que es la fracción de plantas enfermas que el modelo no da como sanas.

## Solución planteada

Se partió de 26.337 fotos de hojas de Uganda, de los conjuntos públicos iCassava 2019 y Kaggle 2020. Antes de entrenar se sacaron 33 fotos que no mostraban hojas. Los modelos se entrenaron y validaron con el 20 % de las fotos y se evaluaron con un test balanceado de 300 fotos, 60 por clase.

Se aplicó transfer learning, que consiste en reutilizar una red ya entrenada en ImageNet y entrenar solo una cabeza nueva para las cinco clases. Se probaron dos redes convolucionales (CNN, Convolutional Neural Network o red neuronal convolucional): MobileNetV2, que es liviana, y EfficientNet-B7, que es pesada. Cada una se entrenó con y sin aumento de datos, y MobileNetV2 se probó también con fine-tuning, que reentrena además las últimas capas de la red. Como comparación, se entrenaron clasificadores clásicos (Random Forest, SVM y XGBoost) sobre las características extraídas por las dos redes.

La decisión entre sana y enferma usa un umbral τ calibrado en validación: el modelo dice "sana" solo si P(sana) supera τ, y si no, elige la enfermedad más probable. Para explicar las predicciones se usó LIME (Local Interpretable Model-agnostic Explanations o explicaciones locales independientes del modelo).

## Resultado

El modelo elegido es **E1, MobileNetV2 con solo la cabeza entrenada y τ = 0,38**. Da resultados cercanos a los de EfficientNet-B7, pero es hasta 4,1 veces más rápido (20 ms contra 83 ms por foto) y pesa 28 veces menos (9 MB contra 257 MB).

| Métrica en el test balanceado (300 fotos) | E1 · MobileNetV2 |
|---|---|
| Recall de enfermo ↑ | 92,1 % (19 de 240 enfermas dadas como sanas) |
| Especificidad ↑ | 53,3 % (32 de 60 sanas reconocidas) |
| Exactitud de 5 clases ↑ | 61,0 % |
| macro-F1 ↑ (adimensional, de 0 a 1) | 0,616 |
| AUC enfermo contra sana ↑ (adimensional, de 0 a 1) | 0,845 |
| Tiempo de inferencia ↓ | 20,2 ms por foto |

La especificidad es la fracción de plantas sanas reconocidas como sanas. La exactitud es la fracción de fotos con la clase correcta. El macro-F1 promedia el F1 de las cinco clases con el mismo peso para cada una. El AUC (Area Under the Curve o área bajo la curva ROC) mide qué tan bien separa el modelo las enfermas de las sanas, sin depender del umbral.

## Comparación con otros trabajos

| Trabajo | Modelo | Exactitud | macro-F1 | Enfermas como sanas | Especificidad |
|---|---|---|---|---|---|
| **Este trabajo (2026), E1** | **MobileNetV2** | **61,0 %** | **0,616** | **7,9 %** | **53,3 %** |
| Paiva-Peredo (2022) | DenseNet169 | 74,8 % | 0,59 | ≈ 8 % | 61 % |
| Paiva-Peredo (2022) | MobileNetV2 | 71,2 % | 0,55 | – | – |
| iCassava (2019) | ResNet (top 3) | ≈ 93 % | – | – | – |
| Kaggle (2020), ganador | ensamble de CNN | 91,3 % | – | – | – |

Las exactitudes no se pueden comparar en forma directa, porque cada trabajo usa un test distinto. En un test desbalanceado, un modelo que siempre dijera CMD ya acierta mucho. La última columna de la tabla siguiente muestra esa referencia.

| Trabajo | Cómo está formado el test | Exactitud si siempre dijera CMD |
|---|---|---|
| **Este trabajo** | 300 fotos, 60 por clase (balanceado) | 20 % |
| Paiva-Peredo (2022) | 2.140 fotos, 10 % al azar del dataset 2020 (desbalanceado) | ≈ 61 % |
| iCassava (2019) | 3.774 fotos: CMD 1.773 · CBSD 963 · CGM 516 · CBB 311 · sana 211 | 47 % |
| Kaggle (2020) | test oculto (no se publica) | ≈ 61 %, estimado con la proporción de CMD del dataset 2020 |

## Presentación

La presentación está hecha en LaTeX con la clase Beamer, en formato 16:9. El archivo principal es `presentacion/Presentacion.tex`, que incluye las partes de `presentacion/partes/`. Se compila desde la carpeta `presentacion/` con:

```
latexmk
```

`latexmk` usa la configuración de `presentacion/.latexmkrc`. Deja el PDF junto al `.tex` y los archivos auxiliares en `build/`.

## Estructura de carpetas

```
final_inteligencia/
├── consigna&notas/          Enunciado del trabajo, apuntes personales y papers de referencia
│   ├── apunte_personal/
│   └── papers/
├── desarrollo/              Código, datos, modelos y resultados (ver desarrollo/README.md)
│   ├── 01_EDA_mandioca.ipynb                         Análisis exploratorio y filtrado de fotos que no son hojas
│   ├── 02_transfer_learning_mandioca_v2_ROC_AUC.ipynb   Entrenamiento y evaluación de E1 a E9
│   ├── 03_inferencia_y_explicabilidad_v2.ipynb       Inferencia y LIME con los modelos guardados
│   ├── 04_explicabilidad_casos_E1_E5.ipynb           Casos de LIME usados en la presentación
│   ├── datos/               Dataset original, dataset filtrado y partición train/val/test
│   ├── modelos/             Pesos (.pth) y métricas con probabilidades (*_res.json)
│   ├── reportes/            Tablas de resultados, tiempos y figuras exportadas
│   └── requirements.txt
├── presentacion/            Presentación en LaTeX Beamer
│   ├── Presentacion.tex     Archivo principal
│   ├── config/              Estilo (colores, tipografía, entornos de diapositiva)
│   ├── partes/              Una sección de la presentación por archivo
│   ├── figuras/             Gráficos en TikZ (matrices de confusión, curvas, ROC)
│   ├── img/                 Fotos, logos y figuras raster
│   └── scripts/             Scripts de Python que generan las figuras desde los resultados
└── ejemplo_companieros/     Trabajo de referencia de otra cohorte
```

Las imágenes del dataset (unos 3,3 GB) y los pesos de EfficientNet-B7 no están en el repositorio. En `desarrollo/README.md` se explica dónde copiarlos y cómo usar los modelos sin reentrenar.
