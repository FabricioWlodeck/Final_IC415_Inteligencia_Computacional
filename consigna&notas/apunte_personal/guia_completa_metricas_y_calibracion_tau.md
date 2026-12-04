# Guía Completa: Métricas, Early Stopping y Calibración del Umbral Tau ($\tau$)

Esta guía documenta en detalle el ciclo de vida de métricas, optimización matemática y toma de decisiones operativas en modelos de Deep Learning para la detección de patologías en hojas de mandioca (*Manihot esculenta*).

---

## 1. Mapa Conceptual del Flujo de Trabajo

```mermaid
flowchart TD
    subgraph S1["1. Durante el Entrenamiento (Cada Batch)"]
        A["Imágenes / Embeddings (Train)"] --> B["Red Neuronal (Logits)"]
        B --> C["Función Softmax"]
        C --> D["Loss: Weighted Cross-Entropy"]
        D --> E["Backpropagation (Gradientes & Optimizador)"]
    end

    subgraph S2["2. Al Finalizar cada Época (Validación)"]
        F["Inferencia sobre Split de Validación"]
        F --> G["Cálculo de Métrica Guía (Val Macro-F1 / Restricción)"]
        G --> H{"¿Superó el récord histórico de Val?"}
        H -->|Sí| I["Guardar Pesos: best_state_dict<br/>Reiniciar wait = 0"]
        H -->|No| J["wait += 1<br/>¿wait ≥ patience?"]
        J -->|Sí| K["Early Stopping: Frenar entrenamiento"]
        J -->|No| L["Continuar a la siguiente época"]
    end

    subgraph S3["3. Post-Entrenamiento (Recalibración con Tau)"]
        M["Cargar Pesos Óptimos (best_state)"]
        M --> N["Generar probabilidades continuas en VALIDACIÓN"]
        N --> O["Barrido de Umbral Tau sobre P(sano)<br/>Objetivo: Sensibilidad(enfermo) ≥ 0.97"]
        O --> P["Tau Óptimo Fijado (Congelado)"]
    end

    subgraph S4["4. Evaluación Final Imparcial (Test)"]
        P --> Q["Inferencia sobre datos no vistos de TEST"]
        Q --> R["Aplicar Regla Asimétrica con Tau Congelado"]
        R --> S["Métricas Definitivas:<br/>Macro-F1, Recall de Enfermo, Matriz de Confusión"]
    end

    E -.->|Siguiente época| F
    K --> M
```

---

## 2. La Función de Pérdida (*Loss Function*) 📉

### ¿Qué es y qué calcula en cada iteración?
La función de pérdida es el **motor de optimización matemática**. Se calcula en cada *batch* (lote) de imágenes durante el entrenamiento. 
No mide si "acertaste o erraste" como un booleano (0 o 1), sino **qué tan lejos estuviste de la certeza absoluta y con cuánta convicción te equivocaste**.

### ¿Por qué no entrenamos directamente con Accuracy o F1-Score?
Para actualizar los pesos de una red neuronal se utiliza el algoritmo de **Backpropagation** (descenso de gradiente). Esto exige que la función de costo sea **continua y diferenciable** (que admita derivadas suaves en cada punto). 
- El *Accuracy* o el *F1-score* son funciones escalonadas y discretas: si mueves un peso un $0.0001$, la predicción de la clase no cambia, su derivada es **cero**, y el optimizador no sabría hacia dónde ajustar los parámetros.
- La función de pérdida, en cambio, cambia suavemente con cualquier variación decimal en los logits de salida.

---

### La fórmula matemática: *Cross-Entropy Loss*
En clasificación multiclase (tus 5 clases: CBB, CBSD, CGM, CMD y Healthy), la red produce un vector de valores reales llamados **logits** ($z_0, z_1, \dots, z_{C-1}$). La función **Softmax** transforma esos logits en probabilidades normalizadas que suman 1:

$$p_c = \frac{e^{z_c}}{\sum_{j=0}^{C-1} e^{z_j}}$$

La pérdida de entropía cruzada para una muestra cuya clase verdadera es $k$ ($y_k = 1$ y $y_c = 0$ para $c \neq k$) se reduce a:

$$\mathcal{L} = -\log(p_k)$$

#### El castigo logarítmico continuo:
- **Acierto seguro ($p_k = 0.99$):** $\mathcal{L} = -\log(0.99) \approx 0.01$ $\to$ El castigo es prácticamente nulo.
- **Acierto dudoso ($p_k = 0.51$):** $\mathcal{L} = -\log(0.51) \approx 0.67$ $\to$ Penalización moderada.
- **Error grave ($p_k = 0.05$):** $\mathcal{L} = -\log(0.05) \approx 2.99$ $\to$ Castigo severo.
- **Error con arrogancia ($p_k \to 0$):** $\mathcal{L} \to \infty$ $\to$ Si la planta tenía Bacteriosis y el modelo asignó $99.9\%$ a Sana ($p_{\text{CBB}} = 0.001$), el castigo es masivo, empujando con fuerza los gradientes para corregir ese sesgo.

---

### Pesos de Clase (*Class Weights*): La solución al desbalance
En el dataset de mandioca, la clase **CMD** abarca cerca del $60\%$ de las muestras, mientras que **CBB** o **Healthy** representan entre el $5\%$ y el $12\%$. 
Si la pérdida tratara a todas las muestras por igual, la red aprendería a predecir casi siempre CMD para minimizar la pérdida promedio, ignorando las enfermedades raras.

Para evitarlo, se utiliza la **Weighted Cross-Entropy** ([CrossEntropyLoss en PyTorch](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L955)):

$$\mathcal{L}_{\text{weighted}} = -w_k \cdot \log(p_k)$$

Donde el peso $w_c$ de cada clase es inversamente proporcional a su frecuencia (calculado mediante `compute_class_weight("balanced", ...)`):

$$w_c = \frac{N_{\text{total}}}{C \cdot N_c}$$

Así, equivocarse en una hoja de **CBB** (clase minoritaria) genera un castigo proporcionalmente mucho mayor que equivocarse en una de **CMD**.

---

## 3. Selección del Mejor Modelo al Entrenar (Early Stopping y Checkpoints) 💾

### El fenómeno del *Overfitting* (Sobreajuste)
Durante el entrenamiento por épocas:
1. La pérdida de entrenamiento (**Train Loss**) casi siempre sigue bajando porque la red se vuelve cada vez más capaz de memorizar las imágenes de entrenamiento.
2. Sin embargo, en el conjunto de **Validación**, el rendimiento mejora hasta cierto punto y luego comienza a empeorar: la red empieza a memorizar ruido o particularidades irrelevantes del fondo de las fotos en vez de patrones biológicos reales de la hoja.

```
Métrica / Pérdida
   ▲
   │         Punto Óptimo (Aquí guardamos los pesos)
   │               ▼
   │  Val Loss:    \      /  (Comienza el sobreajuste)
   │                \____/
   │  Train Loss:    \________ (Sigue bajando ciegamente)
   └────────────────────────────────────────► Épocas
```

---

### El mecanismo paso a paso: `patience`, `wait` y guardado de pesos
En tu pipeline de entrenamiento ([entrenar_cabeza](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L812-L900)), el algoritmo opera de la siguiente manera:

1. **Variables de control:**
   - `best_score`: Inicializado en $-\infty$. Guarda la mejor marca histórica en validación.
   - `best_state`: Diccionario de tensores (`state_dict`) con los pesos del modelo en esa mejor época.
   - `wait = 0`: Contador de épocas consecutivas sin registrar mejoría.
   - `patience`: Cantidad máxima de épocas toleradas sin progreso (por ejemplo, `patience = 4`).

2. **Al finalizar cada época:**
   - Se congela temporalmente la red (`model.eval()`, `torch.no_grad()`).
   - Se evalúa sobre el split de **Validación** y se calcula la métrica guía.
   - **Enfoque V3 de tu proyecto:** Se utiliza una tupla jerárquica de decisión:
     $$\text{score} = (\text{cumple\_restriccion}, \text{val\_macro\_F1})$$
     donde `cumple_restriccion` vale $1$ si la $\text{Sensibilidad(enfermo)} \ge 0.97$, y $0$ si no.

3. **Condición de actualización:**
   - **Si `score_actual > best_score`:**
     - Se actualiza el récord: `best_score = score_actual`.
     - Se clona el estado de los pesos en la memoria RAM: `best_state = copy(model.state_dict())`.
     - Se reinicia el contador de paciencia: `wait = 0`.
   - **Si el modelo no superó el récord:**
     - Se incrementa el contador: `wait += 1`.
     - Si `wait >= patience`: se interrumpe de inmediato el bucle (`break`). Esto es el **Early Stopping**.

4. **Restauración final de pesos:**
   Al terminar el bucle, la red **NO** conserva los pesos de la última época (que pueden estar sobreajustados). Se ejecuta:
   ```python
   model.load_state_dict(best_state) # Restaura la mejor versión histórica
   torch.save(best_state, "mejor_modelo.pt") # Se persiste a disco
   ```

---

## 4. Métricas de Evaluación Post-Entrenamiento 📊

Una vez que el modelo fue restaurado a su mejor versión, se calculan las métricas de desempeño sobre las predicciones finales.

### La Matriz de Confusión: El origen de todos los números
Para cada clase se definen 4 cuadrantes:
- **TP (Verdadero Positivo):** Tenía la patología y el modelo la detectó correctamente.
- **FP (Falso Positivo):** No tenía la patología, pero el modelo emitió una falsa alarma.
- **TN (Verdadero Negativo):** No tenía la patología y el modelo no la marcó.
- **FN (Falso Negativo):** Tenía la patología y el modelo la pasó por alto (el error más grave).

---

### Comparativa de Métricas:

| Métrica | Fórmula Matemática | ¿Qué evalúa en el dominio de la mandioca? | Riesgo o Limitación |
| :--- | :---: | :--- | :--- |
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Porcentaje global de hojas clasificadas correctamente. | **Engañosa con desbalance:** Si el 60% es CMD, predecir siempre CMD otorga un 60% de accuracy con 0 utilidad. |
| **Balanced Accuracy** | $\frac{1}{C}\sum_{c=1}^C \text{Recall}_c$ | Promedio de la tasa de acierto de cada clase por separado. | Trata con el mismo peso a una clase de 100 fotos que a una de 10.000. |
| **Precisión (VPP)** | $\frac{TP}{TP + FP}$ | De todas las hojas que el modelo catalogó como enfermas, ¿cuántas lo estaban en realidad? | Castiga las falsas alarmas. Ignora las hojas enfermas que no detectó. |
| **Recall (Sensibilidad)** | $\frac{TP}{TP + FN}$ | De todas las hojas enfermas en el campo, ¿qué porcentaje logró capturar el sistema? | **Métrica de Bioseguridad:** Castiga los Falsos Negativos (enfermedades no detectadas). |
| **F1-Score** | $2 \cdot \frac{\text{Precisión} \cdot \text{Recall}}{\text{Precisión} + \text{Recall}}$ | Media armónica entre la calidad de la alarma y la cobertura de detección. | Asume que un Falso Positivo y un Falso Negativo tienen el mismo costo económico. |
| **Macro-F1** | $\frac{1}{C}\sum_{c=1}^C F1_c$ | Promedio simple del F1 entre las 5 clases. | **Métrica de selección multiclase:** Si el modelo ignora una clase minoritaria (ej. CBB), el Macro-F1 se desploma. |
| **Weighted-F1** | $\sum_{c=1}^C \frac{N_c}{N_{\text{total}}} F1_c$ | Promedio del F1 ponderado por el tamaño de cada clase. | Enmascara fallos en clases minoritarias porque la clase mayoritaria absorbe el peso. |
| **ROC-AUC** | $\int_0^1 \text{TPR}(\tau) \, d(\text{FPR}(\tau))$ | Capacidad intrínseca del modelo de asignar mayor probabilidad a un caso positivo que a uno negativo. | No depende del umbral; mide la calidad de separación de la red en abstracto. |

---

### ¿Por qué AUC y F1 binario no bastan por sí solos en este contexto?
A nivel teórico, agrupar todas las enfermedades en una sola clase binaria ("Enfermo" vs "Sano") tiene dos problemas graves:
1. **F1 binario engañoso por desbalance:** Dado que el ~85-89% del dataset está enfermo, un clasificador trivial que diga "siempre enfermo" ya obtiene un F1 binario de ~0.95 sin haber aprendido a reconocer hojas sanas ni a diferenciar qué patología afecta a la planta.
2. **El AUC no toma decisiones de campo:** El AUC evalúa el ordenamiento probabilístico puro independiente de un umbral, pero un productor en el campo necesita una decisión discreta (¿aplico tratamiento o no?).
3. **La solución adoptada (V3):** 
   - Se utiliza **Sensibilidad de la clase agregada enferma $\ge 0.97$** ajustada con un **umbral $\tau$** sobre $P(\text{sano})$ en validación (prioridad de bioseguridad para no dejar escapar plantas enfermas).
   - Entre los modelos que cumplen esa restricción dura, se desempata y selecciona por **Macro-F1 de las 5 clases**, asegurando que el modelo distinga con precisión entre CBB, CBSD, CGM, CMD y Healthy.

---

## 5. Recalibración Posterior: El Umbral Tau ($\tau$) 🎯

### 1. ¿Qué es el umbral $\tau$?
Es una **regla de decisión asimétrica** que actúa sobre la probabilidad predicha para la clase sana, $P(\text{sano}) = \text{Softmax}(\text{Logits})[\text{Healthy}]$:

$$\text{Predicción} = \begin{cases} \text{Sano (Healthy)}, & \text{si } P(\text{sano}) \ge \tau \\ \operatorname{argmax}\limits_{c \in \{\text{CBB, CBSD, CGM, CMD}\}}(P_c), & \text{si } P(\text{sano}) < \tau \end{cases}$$

- Si la probabilidad de estar sana supera la barrera $\tau$, se declara **Sana**.
- Si no alcanza $\tau$, se declara **Enferma**, y la patología específica se determina con la neurona de mayor activación entre las 4 enfermedades (`argmax`).

---

### 2. ¿Para qué se calcula? (Asimetría Económica de Costos)
La clasificación estándar (`argmax` ciego, equivalente a un umbral simétrico de $0.20$ o $0.50$) asume que todos los errores cuestan lo mismo. En fitopatología esto es falso:

- **Falso Negativo (FN) — Error Catastrófico:**  
  Una hoja enferma (por ejemplo, con *Xanthomonas* o *CsCMV*) es diagnosticada como "Sana". El productor no la aísla, no desinfecta machetes, ni retira la planta. La enfermedad se propaga a todo el lote y arruina la cosecha.
- **Falso Positivo (FP) — Error Leve:**  
  Una hoja sana es diagnosticada preventivamente como "Enferma". El productor o técnico la revisa en detalle con una segunda inspección visual o una prueba rápida. El costo es simplemente unos minutos de trabajo humano.

**Objetivo del umbral:** Exigirle al modelo una certeza muy alta para declarar una planta como "Sana", asegurando contractualmente que **al menos el $97\%$ de las plantas enfermas sean detectadas** ($\text{Sensibilidad(enfermo)} \ge 0.97$).

---

### 3. ¿Cuándo se calcula y por qué en ese momento?
Se calcula **después de entrenar la red**.
- **¿Por qué no durante el entrenamiento?**  
  Porque $\tau$ es una función escalón (compuerta lógica $P \ge \tau$). No tiene derivadas continuas utilizables por el optimizador (Adam / SGD). La red se enfoca en aprender a calibrar probabilidades relativas mediante la Cross-Entropy, y la regla de decisión operativa se ajusta a posteriori.

---

### 4. ¿En qué partición de datos se calcula y por qué JAMÁS en Test?
Se calcula **exclusivamente en el conjunto de VALIDACIÓN**.
- **¿Por qué no en Train?**  
  En el conjunto de entrenamiento las probabilidades están sobreajustadas: la red ya conoce esas imágenes y asigna probabilidades excesivamente altas o confiadas que no reflejan la realidad de campo.
- **¿Por qué JAMÁS en Test?**  
  El umbral $\tau$ es un **hiperparámetro**. Si buscas el valor óptimo de $\tau$ evaluando sobre el conjunto de Test, cometes **data leakage** (fuga de información): estarías adaptando la regla de decisión al examen final. Las métricas resultantes serían artificialmente optimistas y el modelo fallaría al llevarlo a producción real.

---

### 5. ¿Cómo se calcula el algoritmo paso a paso?
El algoritmo exacto implementado en tu función [buscar_umbral_tau](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L598-L613) realiza los siguientes pasos:

1. **Obtención de probabilidades en Validación:**  
   Se toman todas las predicciones de validación y se extrae el vector de probabilidad de sanidad:  
   $s_i = P(\text{sano})_i$ para cada muestra $i = 1, \dots, N_{\text{val}}$.
2. **Definición de candidatos:**  
   En lugar de probar números arbitrarios, se extraen los valores únicos de $s_i$ presentes en validación (más $0.0$ y $1.0$) y se ordenan de **mayor a menor** ($1.0 \to 0.0$):
   $$\text{candidatos} = [1.0, 0.98, 0.94, 0.87, \dots, 0.0]$$
3. **Barrido de corte:**  
   Para cada valor candidato $\tau$:
   - Se aplica la regla: si $s_i \ge \tau \implies$ Predicción = Sano; de lo contrario $\implies$ Predicción = Enfermo.
   - Se cuentan los Falsos Negativos ($\text{FN}$): plantas que estaban enfermas en la realidad pero fueron predichas como sanas.
   - Se calcula la sensibilidad agregada de la clase enferma:
     $$\text{Sensibilidad(enfermo)} = 1 - \frac{\text{FN}}{N_{\text{enfermos\_totales}}}$$
   - En el instante en que $\text{Sensibilidad(enfermo)} \ge 0.97$, **el bucle se detiene inmediatamente y devuelve ese $\tau$**.
4. **¿Por qué nos quedamos con el MAYOR $\tau$ que cumpla la meta?**  
   Si fijáramos $\tau = 0.0$, el modelo predeciría que **todas** las plantas están enfermas. La Sensibilidad sería del $100\%$ (cero FN), pero la Especificidad sería del $0\%$ (miles de falsas alarmas; el sistema sería inservible).  
   Al barrer de mayor a menor, el primer valor que alcanza el $97\%$ de sensibilidad es el **umbral más exigente posible** que respeta la bioseguridad pero minimiza las falsas alarmas (preservando la mayor cantidad de hojas sanas intactas).

---

### 6. Aplicación final en Test: La prueba de fuego
Una vez obtenido el escalar de $\tau$ en validación (por ejemplo, $\tau = 0.82$):
1. Ese número **se congela**.
2. Se toma el conjunto de **Test** (que el modelo nunca vio ni para ajustar pesos ni para buscar $\tau$).
3. Se aplica la función [aplicar_tau](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L616-L623) usando ese $\tau$ congelado.
4. Se calcula el reporte definitivo con [metricas_completas](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L645-L668): Macro-F1 real, Sensibilidad real de enfermos en test, y matriz de confusión final.

---

## 6. Consideraciones de Preprocesamiento y Entrada a la Red
- **¿Qué significa la conclusión sobre Resize(256) + CenterCrop(224)?:**
  - La inmensa mayoría de las fotos originales tienen resolución **800×600 píxeles (proporción rectangular 4:3)**.
  - Las redes convolucionales modernas (MobileNetV2, ResNet, etc.) esperan tensores cuadrados de **224×224 píxeles (proporción 1:1)**.
  - **El error de un Resize directo:** Si se hace `Resize((224, 224))`, la imagen se deforma aplastándose horizontalmente un 25%. Esto altera la geometría de las nervaduras foliares y la morfología de las manchas necróticas y cloróticas.
  - **La solución estándar (Resize proporcional + CenterCrop):**
    1. Se escala el lado menor a 256 manteniendo la relación de aspecto: `Resize(256)` (la imagen pasa de 800×600 a ~341×256 sin ninguna deformación).
    2. Se recorta un cuadrado central: `CenterCrop(224)`. Dado que las fotos están centradas en la hoja, esto conserva el 100% de la proporción real de las lesiones y la textura biológica.

---

## 7. Enlaces y Referencias en el Repositorio

- **Notebook Principal V3:** [02_transfer_learning_mandioca_v3_recall_enfermo.ipynb](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb)
  - Función de búsqueda de umbral: [buscar_umbral_tau](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L598-L613)
  - Función de aplicación asimétrica: [aplicar_tau](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L616-L623)
  - Función de cálculo de métricas: [metricas_completas](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L645-L668)
  - Entrenamiento y Early Stopping: [entrenar_cabeza](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L812-L900)
- **Simulador Interactivo:** [simulador_de_umbral_tau.html](file:///d:/final_inteligencia/consigna&notas/apunte_personal/simulador_de_umbral_tau.html)
- **Apuntes Generales:** [notas_propias.md](file:///d:/final_inteligencia/consigna&notas/apunte_personal/notas_propias.md)
