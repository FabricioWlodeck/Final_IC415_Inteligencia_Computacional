# Qué buscamos hacer?
Se busca desarrolllar un sistema de clasificaciones de patógenos que afectan a la madioca como cultivo. El dataset consiste en imagenes las cuales se clasifican en 5 segun el patogeno entre los cuales estan estos patógenos:
- Cassava Bacterial Blight (CBB)
- Cassava Brown Streak Disease (CBSD) 
- Cassava Green Mottle (CGM) 
- Cassava Mosaic Disease (CMD) 
- Saludable 

## Consideraciones importantes del dominio:
- Algunas enfermedades presentan síntomas visuales similares en etapas tempranas 
- La calidad de las imágenes puede variar significativamente debido al uso de dispositivos 
no profesionales 
-  Las condiciones de iluminación natural en campo pueden introducir variabilidad en el 
aspecto de los síntomas 
- La confusión entre ciertas clases puede tener implicaciones económicas diferentes (ej: 
identificar erróneamente una planta saludable como enferma vs. no detectar una planta 
enferma)

## Como se ven estos diferentes patogenos?
Algo importante a tener en cuenta al realizar todo este analisis es saber o almenos conocer a grandes rasgos como se caracterizan esta patologías. Se describen a continuación algunas de dichas caracteristicas:

### Cassava Bacterial Blight (CBB)
- Se ven manchas marrones con bordes rectos o angulares, como si estuvieran encerradas por las venitas de la hoja. Suelen tener un borde amarillo alrededor.
- Si avanza, las manchas se juntan y secan gran parte de la hoja.
- A veces se puede ver una gotita pegajosa brillante (como resina) sobre las venas.

![Ejemplo de hoja de mandioca con presencia de CBB](ejemplo%20CBB.png)


### Cassava Brown Streak Disease (CBSD)
- Se notan manchas amarillas que siguen el recorrido de las venas de la hoja.
- El detalle clave para diferenciarla es que la hoja no se deforma. Mantiene su forma plana y tamaño normal, **solo cambia de color**.

![Ejemplo de hoja de mandioca con presencia de CBSD](ejemplo%20CBSD.png)

### Cassava Green Mottle (CGM)
- La hoja parece "salpicada" o moteada con puntitos amarillos mezclados con el verde normal.\
- Afecta más a las hojas nuevas, que pueden verse un poco fruncidas, arrugadas o con los bordes levemente doblados, pero sin perder totalmente su forma.

![Ejemplo de hoja de mandioca con presencia de CGM](ejemplo%20CGM.png)

### Cassava Mosaic Disease (CMD)
- La hoja toma un patrón de "camuflaje" o mosaico con manchas irregulares verde oscuro, verde claro y blanco/amarillo pálido.
- Su característica principal es la deformación severa: las hojas se achican, se retuercen, crecen chuecas y quedan muy arrugadas (como atrofiadas).

![Ejemplo de hoja de mandioca con presencia de CMD](ejemplo%20CMD.png)


## Como se contagian estas patologias?:
**1. Cassava Bacterial Blight (CBB - Bacteriosis de la mandioca)**

* **Agente causal:** Bacteria (*Xanthomonas axonopodis pv. manihotis*).
* **Mecanismo de Infección:** La bacteria ingresa a la hoja a través de los estomas (los poros naturales por donde la planta respira) o por heridas físicas en los tallos y hojas. Se multiplica inicialmente en la superficie y luego penetra el sistema vascular (el "torrente sanguíneo" de la planta). Como no puede degradar paredes celulares endurecidas, prefiere atacar y colonizar los tejidos jóvenes. Allí bloquea el flujo de savia, provocando la muerte celular (necrosis) y la expulsión del clásico exudado pegajoso o goma sobre las venas.
* **Reproducción y Transmisión:** A corta distancia en el mismo lote, se dispersa por el viento y las salpicaduras de lluvia, que arrastran la bacteria desde la goma pegajosa hacia otras plantas. Los insectos masticadores (como los saltamontes) y las herramientas agrícolas sin desinfectar facilitan la entrada al causar heridas. Sin embargo, su propagación masiva a larga distancia ocurre por el error humano al sembrar **estacas (esquejes) infectadas** extraídas de lotes enfermos.

**2. Cassava Brown Streak Disease (CBSD - Enfermedad de rayas marrones)**

* **Agente causal:** Virus de ARN (del género *Ipomovirus*).
* **Mecanismo de Infección:** Es una infección viral sistémica. El virus secuestra la maquinaria celular de la planta para replicar su genoma, alterando la producción de clorofila (lo que genera la clorosis o amarillamiento que sigue las nervaduras) y provocando pudrición y necrosis severa en los tubérculos bajo tierra, destruyendo la cosecha sin deformar la hoja.
* **Reproducción y Transmisión:** Su vector biológico natural es la **mosca blanca** (*Bemisia tabaci*). Al succionar la savia de una planta enferma, el insecto adquiere el virus y lo inyecta directamente en el tejido de una planta sana mediante su saliva tóxica. Agronómicamente, la enfermedad se perpetúa de temporada en temporada al replantar esquejes que ya portan el virus.

**3. Cassava Green Mottle (CGM - Moteado verde)**

* **Agente causal:** Virus (del género *Nepovirus*, familia *Secoviridae*).
* **Mecanismo de Infección:** El virus altera severamente el desarrollo estructural foliar, afectando principalmente a las hojas y brotes nuevos. Genera un crecimiento atrofiado y un fruncido en los bordes de la hoja, reduciendo su capacidad de fotosíntesis debido al patrón de clorosis punteada.
* **Reproducción y Transmisión:** A diferencia del CBSD, en el campo no hay evidencia concluyente de un insecto aéreo altamente infeccioso que transmita este virus (los virus de su familia suelen transmitirse por nematodos en el suelo o por semillas). En la práctica agrícola, su propagación es casi exclusivamente **vegetativa**: avanza lentamente en el campo y se propaga cuando el productor utiliza material de siembra (tallos) contaminado.

**4. Cassava Mosaic Disease (CMD - Enfermedad del mosaico)**

* **Agente causal:** Tu documento detalla que, en tu contexto, este mosaico común es causado específicamente por el ***Cassava Common Mosaic Virus* (CsCMV)**. Este es un dato agronómico vital, ya que pertenece al género *Potexvirus* (típico de Sudamérica), cuya biología es diferente a la de los mosaicos africanos.


* **Mecanismo de Infección:** El virus interrumpe el desarrollo celular normal en las zonas de crecimiento activo. Esto atrofia el crecimiento de la hoja, haciéndola crecer de forma asimétrica, retorcida y severamente encogida, junto con las decoloraciones blancas y verde pálido.
* **Reproducción y Transmisión:** A diferencia del virus en África (que usa la mosca blanca), **el CsCMV sudamericano no tiene un insecto vector conocido**. Su transmisión es estrictamente **mecánica**. La planta sana se infecta cuando entra en contacto con la savia contaminada presente en herramientas de corte (machetes, tijeras) durante las labores de poda o cosecha, y por el uso crónico de estacas enfermas para nuevos cultivos.

**5. Healthy (Planta sana - *Manihot esculenta*)**

* Al no existir un agente biológico invasor (ni bacteriano ni viral), la planta mantiene su sistema inmunológico y vascular intacto. La savia fluye sin obstrucciones celulares y la transcripción de su ADN ocurre sin el secuestro de genomas virales.
* El mantenimiento de este estado basal en el campo depende de dos prácticas exclusivas de bioseguridad del productor: el uso de material de propagación certificado y la limpieza sistemática de herramientas para evitar la transmisión mecánica cruzada.

### Resumen de Patologías en la Mandioca (*Manihot esculenta*)

| Patología | Agente Causal | Tipo | Mecanismo de Infección Visual | Modo de Transmisión / Reproducción Principal |
| :--- | :--- | :---: | :--- | :--- |
| **CBB**<br>*(Cassava Bacterial Blight)* | Bacteria<br>*(Xanthomonas axonopodis)* | Bacteriano | Coloniza el sistema vascular y bloquea el flujo de savia. Causa manchas necróticas angulares y exudado pegajoso en las nervaduras. | • Propagación mecánica (herramientas/lluvia)<br>• Uso de estacas infectadas. |
| **CBSD**<br>*(Cassava Brown Streak Disease)* | Virus de ARN<br>*(Ipomovirus)* | Viral | Infección sistémica que altera la clorofila. Causa amarillamiento (clorosis) alrededor de las venas foliares sin deformar la estructura de la hoja. | • Vector biológico (Mosca blanca - *Bemisia tabaci*)<br>• Uso de estacas infectadas. |
| **CGM**<br>*(Cassava Green Mottle)* | Virus<br>*(Nepovirus)* | Viral | Altera el desarrollo de hojas jóvenes, generando fruncimiento, atrofia estructural leve y un patrón de clorosis punteada. | • Exclusivamente propagación vegetativa (uso de material de siembra/tallos contaminados). |
| **CMD**<br>*(Cassava Mosaic Disease)* | Virus<br>*(CsCMV - Potexvirus en Sudamérica)* | Viral | Interrumpe el crecimiento celular activo, causando enanismo, distorsión severa, asimetría y el patrón clásico de mosaico irregular. | • Transmisión mecánica (contacto de savia en machetes/tijeras)<br>• Uso de estacas infectadas. *No tiene insecto vector conocido.* |
| **Healthy**<br>*(Planta sana)* | Ninguno | N/A | Follaje libre de agentes biológicos intrusos. Tasa normal de fotosíntesis y transcripción de ADN vegetal sin secuestro viral. | • Depende del uso de material genético certificado y sanitización estricta de herramientas de trabajo. |

# Conclusiones en cuanto al Dataset:
Las imagenes presentes en el dataser son, en su inmensa mayoría, imagenes centradas en las hojas de la mandioca, dejando en evidencia que estas mismas serán el principal foco de analisis para determinar la presencia de determinada patología. 

# Cómo entrenamos? - Analisis de Metricas
En primera instancia definimos algunos variables, valores y metricas relevantes a la hora de entrar un modelo y como lo definimos para este contexto particular.
En
## Metricas:
### Función de Pérdida (Loss Function) 📉:
Es el motor de aprendizaje durante el entranmiento, durante las epocas. Se usa única y exclusivamente durante el entrenamiento.
La Loss te da un castigo continuo y decimal, no mide si acertaste o no, mide qué tan equivocado o inseguro estabas. Por ejemplo :
- Si la planta tenía Bacteriosis y el modelo dijo: "Mosaico 51%, Bacteriosis 49%", el modelo falló, pero por muy poco. El castigo (Loss) es pequeño.
- Si la planta tenía Bacteriosis y el modelo dijo: "Planta Sana 99%, Bacteriosis 1%", el modelo falló garrafalmente. El castigo (Loss) es masivo.

### La Métrica de Desempeño⭐(AUC, Recall, F1):
Se calculan al final de cada época (en Validación) y al final del proyecto (en Test)
Esta metrica se usa para:
- Early Stopping: esta variable le dice al modelo: "Si en X epochs no mejoras el rendimiento, detente y me quedo con los pesos del modelo con la mejor version obtenida hasta ahora". Esta mejor version se mide en funcion de AUC en la V2 y en F1 en la V1.
- Analizar el desempeño de diversos modelos al compararlos.

Cada metrica de desempeño mide una cosa distinta:
- **Precisión**: evalúa la exactitud de las alarmas del sistema. Responde a la pregunta: De todas las plantas que el modelo catalogó como enfermas, ¿qué porcentaje realmente lo estaba? Se enfoca en penalizar los Falsos Positivos (falsas alarmas).
$$\text{Precisión} = \frac{\text{Verdaderos Positivos (TP)}}{\text{Verdaderos Positivos (TP)} + \text{Falsos Positivos (FP)}}$$

- **Recall (Sensibilidad)**: evalúa la capacidad de rastreo y detección. Responde a la pregunta: De todas las plantas que realmente estaban enfermas en el campo, ¿qué porcentaje logró encontrar el modelo? Se enfoca estrictamente en penalizar los Falsos Negativos (enfermedades graves que se escapan hacia la cosecha).$$\text{Recall} = \frac{\text{Verdaderos Positivos (TP)}}{\text{Verdaderos Positivos (TP)} + \text{Falsos Negativos (FN)}}$$

- **F1-Score**: mide el equilibrio exacto entre la Precisión (de las alarmas que emitió el modelo, ¿cuántas eran reales?) y el Recall / Sensibilidad (de todas las enfermedades reales, ¿cuántas logró atrapar el modelo?). Esta metrica solo premia a los modelos que son fuertes tanto en precisión como en recall al mismo tiempo. Esto evita que un modelo inútil (que predice todo como "enfermo" para tener Recall perfecto pero miles de falsas alarmas) parezca exitoso.
$$F1 = 2 \times \frac{\text{Precisión} \times \text{Recall}}{\text{Precisión} + \text{Recall}}$$

- **AUC**: es el área bajo la curva ROC. Representa la probabilidad de que el modelo clasifique correctamente una muestra positiva seleccionada al azar frente a una negativa. Un AUC de 1.0 es un clasificador perfecto, mientras que 0.5 es equivalente a lanzar una moneda (azar). Es la métrica por excelencia para evaluar el rendimiento global de modelos de clasificación binaria, especialmente cuando hay desbalance de clases. Mide el poder de discriminación puro. Su cálculo matemático se puede representar de dos formas equivalentes:
    - Geométricamente: integrando el área debajo de la curva ROC trazada en todos los puntos de umbral $\tau \in [0, 1]$.
    - Probabilísticamente: Es la probabilidad exacta de que, si extraes de tu lote de validación una planta realmente enferma y una planta realmente sana al azar, el modelo le haya asignado un puntaje de riesgo matemáticamente más alto a la enferma que a la sana. Evaluando los puntajes de riesgo ($s$) mediante la concordancia de Wilcoxon-Mann-Whitney:
    $$\text{AUC} = P(s_i > s_j \mid y_i = 1, y_j = 0)$$

### Comparativa entre metricas:

| Métrica | ¿Qué pregunta responde? | Foco de Evaluación | Fórmula / Cálculo |
| :--- | :--- | :--- | :--- |
| **Precisión** | De lo que el modelo marcó como enfermo, ¿cuánto lo era en realidad? | Calidad de la alarma (minimizar Falsos Positivos). | $\frac{TP}{TP + FP}$ |
| **Recall (Sensibilidad)** | Del total de plantas enfermas en el campo, ¿cuántas encontró el modelo? | Bioseguridad (minimizar Falsos Negativos). | $\frac{TP}{TP + FN}$ |
| **F1-Score** | ¿El modelo es bueno prediciendo ambas cosas sin descuidar ninguna? | Equilibrio armónico de una decisión final bajo un umbral fijo. | $2 \times \frac{\text{Precisión} \times \text{Recall}}{\text{Precisión} + \text{Recall}}$ |
| **ROC AUC** | ¿Qué tan bien diferencia el modelo la clase enferma de la sana? | Capacidad intrínseca de separación de la red, independiente del umbral. | $P(s_i > s_j \mid y_i=1, y_j=0)$ |

### Por que AUC es la mejor metrica que F1-Score en este contexto?: 
A nivel teorico, no seria parecido el AUC a hacer el f1-score considerando decision binaria al considera todas las enfermedades como una unica clase? 


### Como se calcula el umbral para AUC o como se traza la curva ROC en imagenes?
Se hace un barrido ordenado. 
1. El algoritmo paso a paso con un ejemplo real
Supongamos que en nuestro conjunto de validación tenemos 6 hojas de mandioca: 3 están enfermas ($y=1$) y 3 están sanas ($y=0$).

La red neuronal les asigna a cada una su probabilidad de estar enferma:

| Planta | Realidad | Probabilidad predicha ($P_{\text{enf}}$) |
| :--- | :--- | :--- |
| A | Enferma (1) | $0.95$ |
| B | Enferma (1) | $0.80$ |
| C | Sana (0) | $0.60$ |
| D | Enferma (1) | $0.40$ |
| E | Sana (0) | $0.25$ |
| F | Sana (0) | $0.10$ |

(Notá que la tabla ya está ordenada de mayor a menor probabilidad).

2. ¿Cómo "prueba" los umbrales? (Moviendo una regla de corte)
El algoritmo prueba todos los umbrales posibles simplemente deslizando una regla de corte de arriba hacia abajo, muestra por muestra:
    - Partiendo de que la clasificación final de "Healthy" si, y solo si, su probabilidad individual de ser sana ($P(\text{healthy})$) es estrictamente mayor al umbral $\tau$ el cual exige un cierto nivel de seguridad en la prediccion de salud de la hoja. 
    - Si esta condicion no se cumple, se clasifica como enferma

    **Umbral inicial (τ = 1.0)** ➔ *No predice ninguna planta enferma.*
    ---
    🌱 **Planta A:** Enferma `(0.95)`

    **Umbral τ = 0.90** ➔ *Predice: [A]*
    ---
    🌱 **Planta B:** Enferma `(0.80)`

    **Umbral τ = 0.70** ➔ *Predice: [A, B]*
    ---
    🌱 **Planta C:** Sana `(0.60)`

    **Umbral τ = 0.50** ➔ *Predice: [A, B, C]* ⚠️ *(¡Falsa alarma!)*
    ---
    🌱 **Planta D:** Enferma `(0.40)`

    **Umbral τ = 0.30** ➔ *Predice: [A, B, C, D]*
    ---
    🌱 **Planta E:** Sana `(0.25)`  
    🌱 **Planta F:** Sana `(0.10)`

    **Umbral final (τ = 0.0)** ➔ *Predice todas las plantas como enfermas.*

3. ¿Qué es el AUC entonces?
El AUC (Área Bajo la Curva) es la superficie total pintada debajo de esa escalera de puntos:
- Si el modelo es perfecto, todas las enfermas tienen puntajes mayores que las sanas. La curva sube directo hasta $(0, 1.0)$ y luego dobla a la derecha. El área pintada es un cuadrado perfecto: $\text{AUC} = 1.0$.
- Si el modelo tira fruta (al azar), las enfermas y sanas están todas mezcladas. La curva es una diagonal y el área es $\text{AUC} = 0.5$.

4. **La forma aún más simple: La regla del "Duelo" (Wilcoxon-Mann-Whitney)**
Hay una propiedad matemática demostrada que dice que no hace falta ni dibujar la curva para calcular el AUC.
El AUC es exactamente equivalente a armar duelos 1 contra 1:

- Tomá cada planta enferma y enfrentala contra cada planta sana (en nuestro ejemplo de 3 enfermas y 3 sanas, hay $3 \times 3 = 9$ duelos posibles).
- Cada vez que la planta enferma tiene una probabilidad más alta que la sana, suma 1 punto.
- Si empatan, suma 0.5. Si gana la sana, 0 puntos.
$$\text{AUC} = \frac{\text{Puntos ganados por las enfermas}}{\text{Total de duelos}}$$

### Si con AUC dedusco que esta enferma la hoja, como decido cual de las 4 patologias es la "correcta"?
Si la planta no supera ese $\tau$ de sanidad, el sistema la marca como enferma y usa argmax (la capa de neuronas de salida) entre las 4 enfermedades para decirle al productor cuál es la patología más sospechosa para tratarla. Basicamente la enfermedad que tiene mas probabilidad de ser.

## Conclusiones
Se realizaron varias pruebas para obtener el mejor modelo posible bajo este contexto. En primera instancia se relizó la comparación de 2 modelos, Movilenetv2 y EfficentNet B7 tanto con como sin aumento de datos. 
Para la primera version se tomo como 

# Consideraciones y cambios
-  que significa lo siguiente? :
Conclusión práctica (Fase 5.1–5.2): la mayoría son 800×600 → para la red conviene redimensionar a 224×224. Como solo 3.4 % son casi cuadradas, un resize directo deforma la hoja; mejor Resize(256) con proporción + CenterCrop(224) (o letterbox con pad).

# Refencias y Comparaciones:
1) En el video de yt (https://www.youtube.com/watch?v=dpA1ypY-zVg) mencionan que realizaron un modelo para una competencia, la cual tuvo vigencia en 2019, se obtuvieron los siguientes resultados en su desarrollo:
* **Modelos desde cero:** Obtenían precisiones entre el **58% y 72%** en el entrenamiento, pero con dificultades para generalizar.
* **MobileNet V2:** Alcanzó entre un **64% y 66%** de precisión tras corregir los errores de preprocesamiento.
* **EfficientNet (B4 / B7):** Ofreció los mejores resultados, logrando entre un **80% y 83%** de precisión en el conjunto de validación y en evaluaciones tipo competencia

2) El ganador de dicha competencia tuvo un **score de 0.93860 o 93.860%** unos capos (todos chinos, impresionante). El ganador menciona algunas cosas sobre su modelo:
- model: 5 fold se_resnext101
- data augumentaion: RandomCrop, VFlip, HFilp, RandomRotate
- 3 * TTA

3) El segundo puesto menciona:
- I used 6fold seresnext 101
- lr: 2e-4
- batch size: 16
- input size: 448x448x3
- epochs: 5
- augmentations: standard
- tta: 8x

4) el tercer puesto menciona:
- First I trained 5-folds se_resnext50_32x4d using train images. All the models were trained on kaggle kernels for a few hours.
- lr: 1e-4
- batch size: 20
- input size: 500x500x3
- augmentations: random crop, random erasing, hflip, vflip, random affine,
- tta: 10 times


=======================================================================

# Seguimiento de Consignas:
- [ ] punto 1 