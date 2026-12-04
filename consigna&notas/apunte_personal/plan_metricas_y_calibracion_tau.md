# Plan de Explicación Integral: Métricas, Early Stopping y Recalibración del Umbral Tau ($\tau$)

Este documento establece la estructura pedagógica y técnica detallada para responder a la explicación integral del ciclo de vida de métricas, optimización y toma de decisiones en modelos de Deep Learning, contextualizado en el proyecto de detección de patologías en mandioca (*Manihot esculenta*).

---

## 1. Goal Description (Objetivo de la Explicación)

Desglosar matemáticamente, conceptualmente y a nivel de código el ciclo de vida completo de un modelo de clasificación:
1. **Durante el entrenamiento (Forward & Backward pass):** Cómo opera la **Función de Pérdida** (*Cross-Entropy Loss* con pesos de clase) y por qué se diferencia de una métrica de negocio.
2. **Al finalizar cada época (Validación & Checkpointing):** Cómo se elige la "mejor versión" de un modelo en memoria, cómo funciona el mecanismo de **Early Stopping** con *patience* y tolerancia, y qué se guarda en disco.
3. **Evaluación de modelos ya entrenados:** Cuándo y cómo se calculan las métricas de desempeño globales y por clase (*Accuracy*, *Balanced Accuracy*, *Precision*, *Recall*, *Macro-F1*, *Weighted-F1*, *ROC-AUC*), sus fortalezas y sus trampas frente al desbalance de clases.
4. **Recalibración post-entrenamiento (Umbral $\tau$):** Cuándo se calcula, por qué se hace en ese momento exacto, por qué **debe** calcularse en Validación y jamás en Test, para qué sirve (costo asimétrico y bioseguridad) y el algoritmo paso a paso con el que se optimiza y aplica.

```mermaid
flowchart TD
    subgraph S1["1. Entrenamiento (Batch a Batch)"]
        A["Imágenes / Embeddings (Train)"] --> B["Red Neuronal (Logits)"]
        B --> C["Softmax"]
        C --> D["Loss: Weighted Cross-Entropy"]
        D --> E["Backpropagation (Gradientes & Adam)"]
    end

    subgraph S2["2. Fin de Época (Validación)"]
        F["Inferencia en Split Validación (sin gradientes)"]
        F --> G["Cálculo de Métrica Guía (Val Macro-F1 / Sensibilidad)"]
        G --> H{"¿Superó el récord histórico?"}
        H -- Sí --> I["Guardar Pesos: best_state_dict\nwait = 0"]
        H -- No --> J["wait += 1\n¿wait >= patience?"]
        J -- Sí --> K["Early Stopping: Terminar entrenamiento"]
        J -- No --> L["Continuar a la siguiente época"]
    end

    subgraph S3["3. Post-Entrenamiento (Recalibración Tau)"]
        M["Restaurar mejor modelo guardado (best_state)"]
        M --> N["Predecir probabilidades continuas en VALIDACIÓN"]
        N --> O["Barrido de Umbral Tau sobre P(sano)\nObjetivo: Sensibilidad(enfermo) >= 0.97"]
        O --> P["Tau Óptimo Fijado (Congelado)"]
    end

    subgraph S4["4. Evaluación Final Imparcial (Test)"]
        P --> Q["Inferencia en TEST"]
        Q --> R["Aplicar Regla Asimétrica con Tau Congelado:\nSi P(sano) >= Tau -> Sano, sino argmax(enfermedades)"]
        R --> S["Métricas Finales no sesgadas:\nMacro-F1, Recall Enfermo, Matriz Confusión"]
    end

    E -. Siguiente época .-> F
    K --> M
```

---

## 2. Contenido Técnico y Pedagógico Propuesto

### Módulo 1: La Función de Pérdida (*Loss Function*)
- **¿Qué problema resuelve?** Los algoritmos de gradiente descendente necesitan funciones continuas y suaves (derivables). Métricas discretas como el *Accuracy* o el *F1-score* tienen gradiente cero en casi todo el espacio (saltan bruscamente de 0 a 1), por lo que un optimizador no sabría hacia dónde mover los pesos.
- **Fórmula de Cross-Entropy Ponderada (*Weighted Cross-Entropy*):**
  $$\mathcal{L} = -\sum_{c=1}^{C} w_c \cdot y_c \log(p_c)$$
  donde $y_c \in \{0, 1\}$ es la etiqueta real one-hot, $p_c = \frac{e^{z_c}}{\sum_{j} e^{z_j}}$ es la probabilidad estimada por softmax, y $w_c$ es el peso asignado a la clase $c$.
- **El rol de los pesos de clase (*class weights*):** En el dataset de mandioca, la clase CMD (mosaico) abarca cerca del 60% de los datos, mientras que CBB (bacteriosis) o Healthy rondan el 5% al 12%. Sin pesos $w_c = \frac{N}{C \cdot N_c}$, el modelo minimizaría la pérdida concentrándose únicamente en acertar la clase mayoritaria.
- **Castigo logarítmico continuo:** Análisis del comportamiento asintótico:
  - Error con alta confianza ($p_c \to 0$ cuando $y_c = 1$): $\mathcal{L} \to \infty$ (castigo catastrófico).
  - Acierto seguro ($p_c \to 1$ cuando $y_c = 1$): $\mathcal{L} \to 0$ (castigo nulo).
  - Duda ($p_c \approx 0.5$): penalización moderada.

---

### Módulo 2: Elección de la Mejor Versión y Early Stopping
- **El dilema de la época óptima:** Durante el entrenamiento, la función de pérdida sobre el conjunto de entrenamiento (*train loss*) casi siempre desciende de forma monótona. Sin embargo, después de cierto punto, el modelo comienza a memorizar el ruido del conjunto de entrenamiento (*overfitting*), y el rendimiento en datos no vistos se degrada.
- **La tríada: Train vs Validation vs Test:**
  - *Train:* Ajusta los pesos de las matrices neuronales.
  - *Validation:* Decide qué época fue la mejor y ajusta hiperparámetros.
  - *Test:* Bóveda cerrada, solo se abre al final para medir generalización real.
- **El algoritmo de Early Stopping con Checkpointing paso a paso:**
  ```python
  best_score = -float('inf')
  best_weights = None
  wait = 0
  patience = 4

  for epoch in range(max_epochs):
      train_one_epoch(...)
      val_metrics = evaluate(model, val_loader)
      current_score = val_metrics["f1_macro"] # o tupla (cumple_restriccion, f1)

      if current_score > best_score + 1e-4:
          best_score = current_score
          best_weights = copy.deepcopy(model.state_dict())
          wait = 0  # reinicia el contador de paciencia
      else:
          wait += 1
          if wait >= patience:
              print(f"Early stopping activado en época {epoch}!")
              break

  # Restauración crucial
  model.load_state_dict(best_weights)
  torch.save(best_weights, "best_model.pt")
  ```
- **¿Por qué restaurar los pesos?** Si entrenamos hasta la época 15 pero el mejor desempeño en validación ocurrió en la época 8, el modelo en la época 15 está sobreajustado. Quedarse con el modelo de la última época es un error frecuente; el checkpoint garantiza conservar la versión de la época 8.

---

### Módulo 3: Métricas de Evaluación Post-Entrenamiento
Explicación matemática, conceptual y analítica de cada métrica:

| Métrica | Definición Matemática | ¿Qué pregunta responde? | Trampa / Vulnerabilidad |
| :--- | :---: | :--- | :--- |
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | ¿Qué porcentaje de fotos acertó en total? | Inútil con desbalance: predecir siempre la clase mayoritaria da alta accuracy sin aprender nada. |
| **Balanced Accuracy** | $\frac{1}{C}\sum_{c=1}^C \text{Recall}_c$ | ¿Qué promedio de acierto tiene cada patología por separado? | Trata a todas las clases por igual, sin importar si tienen 100 o 10.000 fotos. |
| **Precisión** | $\frac{TP}{TP + FP}$ | De las que predijo como cierta patología, ¿cuántas eran reales? | Mide la pureza de la alarma; ignora los casos no detectados. |
| **Recall (Sensibilidad)** | $\frac{TP}{TP + FN}$ | De todas las plantas realmente enfermas, ¿cuántas atrapó? | Mide la cobertura; un modelo que predice todo como enfermo tiene 100% recall pero es inoperable. |
| **F1-Score** | $2 \cdot \frac{P \cdot R}{P + R}$ | ¿Cuál es el balance armónico entre precisión y recall? | No prioriza bioseguridad sobre falsas alarmas (asume pesos simétricos). |
| **Macro-F1** | $\frac{1}{C} \sum_{c=1}^C F1_c$ | ¿Cómo rinde el modelo promediando el F1 de las 5 clases? | **Métrica clave multiclase**: castiga severamente si el modelo ignora una clase minoritaria. |
| **Weighted-F1** | $\sum_{c=1}^C \frac{N_c}{N} F1_c$ | ¿Cómo rinde el F1 ponderado por la cantidad de muestras? | Se deja dominar por la clase mayoritaria, perdiendo sensibilidad sobre clases raras. |
| **ROC AUC** | $P(s_i > s_j \mid y_i=1, y_j=0)$ | ¿Qué capacidad pura tiene la red de rankear a un enfermo por encima de un sano? | No depende del umbral; evalúa la calidad intrínseca de los embeddings/probabilidades. |

---

### Módulo 4: Recalibración Posterior y el Umbral $\tau$ (Tau)

Este módulo aborda el núcleo de la pregunta del usuario:
1. **¿Qué es $\tau$?:**
   Es un umbral de corte asimétrico sobre la probabilidad continua de salud $P(\text{sano}) \in [0, 1]$.
   $$\text{Predicción} = \begin{cases} \text{Sano (Healthy)}, & \text{si } P(\text{sano}) \ge \tau \\ \text{argmax}_{c \in \{\text{CBB, CBSD, CGM, CMD}\}}(P_c), & \text{si } P(\text{sano}) < \tau \end{cases}$$
2. **¿Para qué se calcula? (Asimetría Agronómica de Costos):**
   - **Falso Negativo (FN):** Hoja enferma clasificada como "Sana". El productor no la trata ni la aísla; la plaga se disemina por el lote y arruina la cosecha económica. **Costo altísimo**.
   - **Falso Positivo (FP):** Hoja sana clasificada como "Enferma". Genera una alarma para que el técnico o productor la revise con una lupa o test biológico. **Costo muy bajo**.
   - Por ende, no podemos usar el corte ciego de `argmax` (donde $P(\text{sano}) > 0.20$ o $> 0.50$ ya te diría sano). Necesitamos **exigirle una certeza extrema** para dejar libre a una planta.
3. **¿Cuándo se calcula y por qué en ese momento?**
   - Se calcula **después** del entrenamiento.
   - *¿Por qué no durante el entrenamiento?* Porque la optimización por gradiente (backpropagation) requiere derivadas suaves. El umbral $\tau$ es una regla de decisión dura (escalón) que no tiene gradiente útil.
4. **¿Por qué en Validación y NUNCA en Test?**
   - $\tau$ es un **parámetro de decisión (hiperparámetro)**.
   - Si buscamos el mejor $\tau$ mirando el conjunto de Test, estaríamos optimizando sobre los datos de examen final (*data leakage* o fuga de información). Las métricas reportadas serían falsamente optimistas y no reflejarían el comportamiento en producción en el campo.
5. **¿Cómo se calcula el algoritmo paso a paso?**
   - Recolectar las probabilidades continuas de Validación: $\mathbf{p}_{\text{val}} = \text{Softmax}(\text{Logits}_{\text{val}})$.
   - Extraer la columna de sanidad: $s = \mathbf{p}_{\text{val}}[:, \text{HEALTHY\_IDX}]$.
   - Identificar los candidatos a umbral: ordenar los valores únicos de $s$ de mayor a menor ($1.0 \to 0.0$).
   - Para cada candidato $\tau$:
     - Muestras donde $s \ge \tau$ son predichas como "Sanas".
     - Muestras donde $s < \tau$ son predichas como "Enfermas".
     - Contar los Falsos Negativos de enfermedad ($\text{FN}$ = realmente enferma y predicha como sana).
     - Calcular la Sensibilidad de la clase agregada enferma:
       $$\text{Sensibilidad(enfermo)} = 1 - \frac{\text{FN}}{N_{\text{enfermo}}} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
     - Como venimos barriendo de mayor a menor ($\tau=1.0 \to 0.0$), el **primer $\tau$** que logre $\text{Sensibilidad(enfermo)} \ge 0.97$ es exactamente el **mayor $\tau$ posible**.
     - *¿Por qué queremos el mayor $\tau$?* Porque si elegimos un $\tau$ innecesariamente bajo (como 0.0), diríamos que todas las plantas están enfermas; tendríamos 100% de sensibilidad pero 0% de especificidad (miles de falsas alarmas inútiles). El mayor $\tau$ garantiza cumplir la bioseguridad del 97% perdiendo el menor número posible de hojas sanas.
6. **Aplicación final en Test:**
   - Se toma el valor escalar de $\tau$ hallado en Validación.
   - Se aplica exactamente esa misma regla fija sobre las probabilidades de Test.
   - Se calculan las métricas finales (Macro-F1, Recall de enfermo, Matriz de confusión).

---

## 3. User Review Required (Puntos a Validar con el Usuario)

> [!IMPORTANT]
> - ¿Prefieres que la explicación mantenga las fórmulas matemáticas rigurosas y además incluya los snippets de código exactos en PyTorch que ya están en tu repositorio (`02_transfer_learning_mandioca_v3_recall_enfermo.ipynb`)?
> - ¿Deseas que incorporemos la relación directa con tu archivo interactivo [simulador_de_umbral_tau.html](file:///d:/final_inteligencia/consigna&notas/apunte_personal/simulador_de_umbral_tau.html) para que puedas visualizar la curva ROC y el movimiento de la guillotina de corte?

---

## 4. Verification Plan (Plan de Verificación)

### Verificación Conceptual y Numérica:
1. Validar las fórmulas y casos límite:
   - $\tau = 1.0$: Ninguna planta califica como sana $\implies$ Sensibilidad(enfermo) = 1.0, Especificidad(sano) = 0.0.
   - $\tau = 0.0$: Todas las plantas califican como sanas $\implies$ Sensibilidad(enfermo) = 0.0, Especificidad(sano) = 1.0.
2. Comprobar concordancia con las funciones del código fuente:
   - [buscar_umbral_tau](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L598-L613)
   - [aplicar_tau](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L616-L623)
   - [metricas_completas](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L645-L668)
   - Bucle de entrenamiento y checkpointing en [entrenar_cabeza](file:///d:/final_inteligencia/02_transfer_learning_mandioca_v3_recall_enfermo.ipynb#L812-L900)
