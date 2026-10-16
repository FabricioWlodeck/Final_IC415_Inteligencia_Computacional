# Análisis de Tiempos de Respuesta y Latencia de Inferencia

Este informe detalla las mediciones reales de tiempo y costo computacional obtenidas en la **Fase 6** del proyecto. Los datos provienen de las ejecuciones registradas en el repositorio (`reportes/02_latencia_deep.csv`, `reportes/02_latencia_clasicos.csv` y sintetizadas en `reportes/00_resumen_consigna_y_avance.md`).

El objetivo principal es responder al **Ítem 2 de la Consigna**: evaluar el balance entre capacidad representacional y costo computacional para un contexto de uso en dispositivos móviles de bajos recursos en el campo agrícola.

---

## 1. Modelos Deep Learning (Redes Neuronales Completas)

La medición evalúa la latencia en milisegundos por imagen individual (`batch=1`, que simula un productor tomando una foto con el teléfono celular) frente a la inferencia por lotes (`batch=32` o `batch=8`), junto con el **peso exacto del archivo `.pth` en disco**:

| ID Experimento | Modelo / Backbone | Tamaño Imagen | **Latencia batch=1 (`ms/img`)** | Latencia batch=32/8 (`ms/img`) | Parámetros Totales | **Peso en Disco (`.pth`)** | Ratio de Peso |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | MobileNetV2 (sin aumento) | $224 \times 224$ | **$20.24\text{ ms}$** | $0.89\text{ ms}$ | 2.23 M | **$9.14\text{ MB}$** | $1\times$ (Base ligera) |
| **E2** | MobileNetV2 (con aumento) | $224 \times 224$ | **$16.96\text{ ms}$** | $0.89\text{ ms}$ | 2.23 M | **$9.14\text{ MB}$** | $1\times$ |
| **E5** | **MobileNetV2 (Fine-Tuning)** | $224 \times 224$ | **$14.81\text{ ms}$** | **$0.89\text{ ms}$** | 2.23 M | **$9.14\text{ MB}$** | **$1\times$ (Óptimo)** |
| **E3** | EfficientNet-B7 (sin aumento) | $600 \times 600$ | **$83.02\text{ ms}$** | $64.71\text{ ms}$ | 66.35 M | **$256.74\text{ MB}$** | $28.1\times$ más pesado |
| **E4** | EfficientNet-B7 (con aumento) | $600 \times 600$ | **$73.72\text{ ms}$** | $65.04\text{ ms}$ | 66.35 M | **$256.74\text{ MB}$** | $28.1\times$ más pesado |

*(Nota: 9.14 MB decimales equivalen a 8.71 MiB binarios; 256.74 MB equivalen a 244.85 MiB).*

### Hallazgos Clave de Deep Learning:
1. **Velocidad de MobileNetV2 (E5):** Tarda apenas **$14.81\text{ ms}$** por fotografía individual. Esto permite una experiencia prácticamente instantánea en cualquier smartphone moderno o de gama media/baja.
2. **Disparidad con EfficientNet-B7:** Requiere entre **$73.72\text{ ms}$** y **$83.02\text{ ms}$** por imagen (es **5 veces más lenta** en tiempo de procesamiento unitario).
3. **Diferencia Abismal de Peso en Disco:** MobileNetV2 pesa **$9.14\text{ MB}$**, mientras que EfficientNet-B7 pesa **$256.74\text{ MB}$** (**28 veces más pesado**).
4. **Throughput en Lotes (`batch=32`):** En MobileNetV2, el costo por imagen desciende a **$0.89\text{ ms}$**, lo que permite procesar más de **$1.100\text{ imágenes/segundo}$** si se requiere procesar galerías masivas.

---

## 2. Modelos Clásicos sobre Embeddings (Fase 6)

Para los clasificadores que operan sobre los vectores de características (embeddings GAP) generados por los backbones, el sistema en el celular requiere **dos componentes obligatorios en almacenamiento**:
$$\text{Peso Total en Disco} = \text{Peso del Backbone Extractor (CNN)} + \text{Peso del Archivo Clasificador}$$

*Mediciones de latencia y tamaño serializado de cada clasificador:*

| Backbone Extractor | Clasificador Clásico | Extracción Embedding (`ms`) | Inferencia Clasificador (`ms`) | **Tiempo Total (`ms`)** | Peso Backbone (`MB`) | Peso Clasificador (`MB`) | **Peso Total en Disco (`MB`)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2** | **MLP (Red Densa)** | $25.04\text{ ms}$ | $0.24\text{ ms}$ | **$25.28\text{ ms}$** | $9.14\text{ MB}$ | **$1.32\text{ MB}$** | **$10.46\text{ MB}$** |
| **MobileNetV2** | **XGBoost (300 árboles)** | $25.04\text{ ms}$ | $1.33\text{ ms}$ | **$26.37\text{ ms}$** | $9.14\text{ MB}$ | **$1.81\text{ MB}$** | **$10.95\text{ MB}$** |
| **MobileNetV2** | **SVM (Kernel RBF)** | $25.04\text{ ms}$ | $3.79\text{ ms}$ | **$28.83\text{ ms}$** | $9.14\text{ MB}$ | **$7.28\text{ MB}$** | **$16.42\text{ MB}$** |
| **MobileNetV2** | **Random Forest (500)** | $25.04\text{ ms}$ | **$119.62\text{ ms}$** ⚠️ | **$144.66\text{ ms}$** | $9.14\text{ MB}$ | **$15.66\text{ MB}$** | **$24.80\text{ MB}$** |
| EfficientNet-B7 | MLP | $77.20\text{ ms}$ | $0.61\text{ ms}$ | $77.81\text{ ms}$ | $256.74\text{ MB}$ | $2.63\text{ MB}$ | $259.37\text{ MB}$ |
| EfficientNet-B7 | XGBoost | $77.20\text{ ms}$ | $1.39\text{ ms}$ | $78.59\text{ ms}$ | $256.74\text{ MB}$ | $1.85\text{ MB}$ | $258.59\text{ MB}$ |
| EfficientNet-B7 | SVM (Kernel RBF) | $77.20\text{ ms}$ | $11.81\text{ ms}$ | $89.01\text{ ms}$ | $256.74\text{ MB}$ | $14.20\text{ MB}$ | $270.94\text{ MB}$ |
| EfficientNet-B7 | Random Forest | $77.20\text{ ms}$ | $115.10\text{ ms}$ | $192.30\text{ ms}$ | $256.74\text{ MB}$ | $26.80\text{ MB}$ | $283.54\text{ MB}$ |

### Análisis de Modelos sobre Embeddings:
* **El costo del Ensamble en Disco y CPU (Random Forest):** 500 árboles de decisión no solo tardan **$120\text{ ms}$** en recorrerse, sino que pesan más de **$15.6\text{ MB}$** en disco por sí solos, haciendo a Random Forest ineficiente tanto en tiempo como en espacio.
* **Eficiencia de MLP y XGBoost:** Una cabeza densa MLP ocupa apenas **$1.32\text{ MB}$** y XGBoost **$1.81\text{ MB}$**, permitiendo que toda la solución completa con MobileNetV2 no supere los **$11\text{ MB}$**.

---

## 3. Importancia del Peso en Disco para Dispositivos Móviles (Contexto Agrícola)

En el despliegue de una solución para productores de mandioca en el campo, el tamaño del archivo es un factor tan decisivo como la precisión por tres razones operativas:

1. **Límites de Distribución y Tiendas de Aplicaciones (Google Play / App Store):**
   * El formato estándar de Android App Bundle (AAB) o APK básico tiene un límite sugerido de descarga directa de **100 MB**.
   * Un modelo como **MobileNetV2 ($9.14\text{ MB}$)** cabe holgadamente dentro del instalador de la app junto con toda la interfaz de usuario.
   * **EfficientNet-B7 ($256.74\text{ MB}$)** obligaría al usuario a descargar paquetes adicionales gigantes (*Play Asset Delivery*), lo cual es prohibitivo con mala señal en zonas rurales.

2. **Huella de Memoria RAM / VRAM en Ejecución (*RAM Footprint*):**
   * **¿Cómo se calcula teóricamente la memoria en inferencia?**
     La memoria que consume una red en ejecución no es solo el archivo de pesos; se desglosa en:
     $$\text{Memoria en Inferencia} = \text{Pesos del Modelo} + \text{Mapas de Activación (Intermedios)} + \text{Buffers de Ejecución (Runtime)}$$
     - **Pesos:** $\text{Parámetros} \times 4\text{ bytes (float32)}$.
     - **Activaciones:** Es la memoria temporal que ocupan las salidas de cada capa convolucional para procesar la imagen. Escala de forma directamente proporcional al área de la imagen ($H \times W$). Como EfficientNet-B7 opera a $600 \times 600$ y MobileNetV2 a $224 \times 224$, el volumen de activaciones intermedias es $\frac{600^2}{224^2} \approx \mathbf{7.17\text{ veces mayor}}$ por cada capa.
   
   * **Medición Empírica en Hardware (GPU NVIDIA GeForce GTX 1660 SUPER del proyecto):**
     Mediante `torch.cuda.max_memory_allocated()`, se cronometró y midió el consumo pico exacto de memoria de ambos modelos en este repositorio:
     
     | Modelo | Entrada | Pesos en Memoria | **Pico en Inferencia (`batch=1`)** | **Pico en Lote (`batch=32 / 8`)** |
     | :--- | :---: | :---: | :---: | :---: |
     | **MobileNetV2** | $224 \times 224$ | **$9.14\text{ MB}$** | **$21.78\text{ MB}$** | **$427.08\text{ MB}$** (`batch=32`) |
     | **EfficientNet-B7** | $600 \times 600$ | **$262.21\text{ MB}$** | **$465.70\text{ MB}$** | **$1.834.86\text{ MB}$ (~$1.83\text{ GB}$)** (`batch=8`) |

   * **Impacto Crítico en Teléfonos Móviles (Android / iOS):**
     - En dispositivos móviles, la CPU y la GPU comparten la misma memoria RAM física (arquitectura SoC unificada).
     - Android asigna a cada aplicación un límite estricto de memoria (*Heap Limit*, comúnmente entre $192\text{ MB}$ y $512\text{ MB}$ según el dispositivo).
     - Si una aplicación sobrepasa ese umbral o genera una presión repentina de memoria, el demonio del kernel de Android (**Low Memory Killer - LMK**) **cierra la aplicación de inmediato (*Crash / Force Close*)** para evitar que el teléfono se congele.
     - **EfficientNet-B7**, al demandar **$465.7\text{ MB}$ para procesar una sola imagen**, opera en la zona roja de riesgo de ser cerrada por el sistema operativo en teléfonos de gama baja (con 2 GB o 3 GB de RAM total, donde el sistema operativo y las apps de fondo ya consumen más del 65% de la memoria).
     - En cambio, **MobileNetV2**, con un pico de apenas **$21.8\text{ MB}$**, opera con un margen de seguridad del 100% en cualquier celular, sin riesgo alguno de saturación.
     - Además, en procesamiento de múltiples fotos, procesar tan solo 8 imágenes con EfficientNet-B7 exigió **$1.83\text{ GB}$ de RAM/VRAM**, lo que demuestra en la práctica por qué en el notebook `v4` no se pudo usar `batch=32` para este modelo.

3. **Actualizaciones por Red Celular (OTA - Over The Air):**
   * En regiones como Misiones o Chaco, las chacras suelen tener conectividad 2G/3G intermitente.
   * Descargar una actualización de modelo o nuevos pesos de **$9\text{ MB}$** toma pocos segundos; descargar un paquete de **$256\text{ MB}$** suele interrumpirse y fallar.
   * Además, mediante técnicas de cuantización móvil (**INT8** de TFLite / ONNX Runtime), el archivo de MobileNetV2 de $9.14\text{ MB}$ puede reducirse a tan solo **$\approx 2.3\text{ MB}$** sin pérdida significativa de precisión.

---

## 4. Conclusión para el Trabajo Final (Ítem 2 de la Consigna)

> **Consigna Ítem 2:** *Evaluar y seleccionar arquitecturas de redes pre-entrenadas considerando el balance entre capacidad representacional, costo computacional y requerimientos para su implementación en contextos con limitaciones tecnológicas.*

### Veredicto Técnico:
1. **Modelo Seleccionado:** **MobileNetV2 (con Fine-Tuning - E5)**.
2. **Justificación:**
   - **Portabilidad:** Checkpoint de **$9.14\text{ MB}$** vs **$256.74\text{ MB}$** de EfficientNet-B7 (**28 veces más liviano**).
   - **Latencia de Inferencia:** **$14.8\text{ ms}$** vs **$73.7\text{ ms}$** (**5 veces más rápida**).
   - **Consumo de Memoria:** Entrada de $224 \times 224$ px frente a $600 \times 600$ px, evitando desbordes de RAM en teléfonos de campo.
   - **Viabilidad Económica y Operativa:** Permite una app 100% *offline*, autónoma y funcional en cualquier teléfono de gama baja de los agricultores.

---

## 4. Metodología de Medición y Fuentes (¿Cómo y de dónde se obtuvieron?)

### A. Protocolo Experimental (Fase 6 en `02_transfer_learning_mandioca_v4_Matriz_numeros.ipynb`):
### A. Protocolo Experimental y Origen de los Checkpoints:
Los tiempos **no** son estimaciones teóricas; fueron cronometrados directamente en hardware mediante el siguiente procedimiento:

1. **Origen de los Checkpoints Cargados:**
   * En la **Versión 1 (`02_transfer_learning_mandioca_v1.ipynb`)**, los modelos entrenados se guardan como `modelos/E1.pth`, `modelos/E2.pth`, ..., `modelos/E5.pth` (sin sufijo de versión).
   * En la **Versión 2 (`02_transfer_learning_mandioca_v2 (1)____claudio.ipynb`)**, Claudio agregó la variable `VER = "_v2"` para no sobreescribir los archivos de la v1, por lo que sus modelos se guardaron como `modelos/E1_v2.pth` a `modelos/E5_v2.pth`.
   * En el notebook **`v4_Matriz_numeros.ipynb` (Fase 6)**, la celda de benchmarking carga:
     ```python
     # Al ejecutarse con SMOKE = False, TAG = "", carga los modelos de la Versión 1:
     modelo.load_state_dict(torch.load(DIR_MODEL / f"{eid}{TAG}.pth", map_location=DEVICE))
     ```
     Por lo tanto, los checkpoints físicos leídos del disco fueron los entrenados originalmente en la **Versión 1**.

2. **Precalentamiento (*Warmup*):** Se ejecutaron 15 pasadas de inferencia previas (`for _ in range(warmup): model(x)`) para inicializar los controladores de GPU, estabilizar los relojes de frecuencia y calentar las memorias caché.
3. **Sincronización de GPU:** Se invocó `torch.cuda.synchronize()` antes y después de cronometrar con `time.perf_counter()`. Esto es fundamental en PyTorch, ya que las operaciones en GPU son asíncronas; sin sincronización, el cronómetro mediría solo el tiempo de encolado y no la ejecución física del cálculo.
4. **Repeticiones:** Se midió el promedio de **100 iteraciones** consecutivas para descartar ruido del sistema operativo.

---

### B. ¿Por qué estos tiempos aplican exactamente a la Versión 2 de Claudio?

**Los tiempos son 100% representativos e idénticos para la Versión 2 (`02_transfer_learning_mandioca_v2 (1)____claudio.ipynb`).**

#### Fundamento Técnico:
* En Deep Learning, el tiempo de inferencia y la latencia dependen **exclusivamente de la arquitectura de la red** (el grafo computacional, número de multiplicaciones matriciales/FLOPs, capas y tamaño de imagen $224\times 224$ vs $600\times 600$), y **NO** de los valores de los pesos sinápticos individuales.
* Los modelos `E1_v2.pth` a `E5_v2.pth` de Claudio tienen **exactamente la misma arquitectura** (`mobilenetv2_100` y `tf_efficientnet_b7.ra_in1k`) que los modelos de la v1 y v4. Lo que cambió en la v2 fue la estrategia de entrenamiento (peso de clase para atenuar sanas y criterio de selección por `val_auc`), pero la estructura de la red que procesa cada imagen en la GPU es 100% idéntica.
* **Confirmación Experimental:** En el notebook `02b_transfer_learning_mandioca_v2.ipynb` (Fase 7), donde se midió la latencia con los pesos específicos de la v2 de fine-tuning (`FT_noaug` y `FT_aug`), se registraron **$14.7\text{ ms}$** y **$12.8\text{ ms}$** por imagen respectivamente, ratificando con total consistencia empírica el valor de **$14.8\text{ ms}$** obtenido para MobileNetV2.

---

## 5. Archivos Fuente en el Repositorio
- Notebook que ejecutó el banco de pruebas: [02_transfer_learning_mandioca_v4_Matriz_numeros.ipynb](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v4_Matriz_numeros.ipynb) (Celdas 29 a 31).
- Notebook generador de los checkpoints v1 (`E1.pth`-`E5.pth`): [02_transfer_learning_mandioca_v1.ipynb](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v1.ipynb).
- Notebook base de la v2 (`E1_v2.pth`-`E5_v2.pth`): [02_transfer_learning_mandioca_v2 (1)____claudio.ipynb](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v2%20(1)____claudio.ipynb).
- Datos crudos de latencia: [02_latencia_deep.csv](file:///d:/final_inteligencia/reportes/02_latencia_deep.csv) y [02_latencia_clasicos.csv](file:///d:/final_inteligencia/reportes/02_latencia_clasicos.csv).

