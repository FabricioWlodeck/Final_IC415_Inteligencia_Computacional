# Patologías de la mandioca del dataset Cassava Leaf Disease

Investigación de apoyo para la presentación del trabajo final de Inteligencia Computacional (UNaM, Oberá). El dataset (Kaggle, Makerere University AI Lab y NaCRRI, Uganda) tiene 5 clases: sano y 4 patologías (CBB, CBSD, CGM y CMD). Este documento resume, para cada patología, la causa, el vector, la distribución mundial, la gravedad y si está presente en Misiones. Las fuentes están al final, con sus URL.

## Antes de empezar: qué es "CGM" en el dataset

La clase 2 del dataset de Kaggle se llama *Cassava Green Mottle (CGM)*, pero el artículo que presenta los datos (Mwebaze et al., 2019, iCassava) la define como *Cassava Green Mite (CGM)*. Según ese artículo, produce manchas blanquecinas que crecen hasta cubrir la hoja, un moteado que se confunde con el mosaico y, en ataques fuertes, el aspecto de "vela" (*candle-stick*) por la caída de las hojas apicales. Ese cuadro es el daño del ácaro verde de la mandioca, *Mononychellus tanajoa*, una plaga muy extendida en Uganda.

Existe además un virus llamado *Cassava green mottle virus* (CGMV, *Nepovirus manihotis*, familia *Secoviridae*), pero solo se conoce en las Islas Salomón (isla Choiseul y, sin confirmar, Malaita). No tiene relación con las fotos de Uganda. Por eso, en este documento y en los mapas, **CGM se trata como daño de ácaro verde**, y el virus aparece aparte, como una aclaración. La ficha de Wikipedia sobre el CGMV mezcla este virus con el mosaico y le atribuye la mosca blanca como vector; esa ficha no es confiable.

## Tabla resumen

| Patología | Agente | Tipo | Vector / dispersión | Regiones | Gravedad | ¿En Misiones? |
|---|---|---|---|---|---|---|
| **CBB**, bacteriosis | *Xanthomonas phaseoli* pv. *manihotis* (ex *X. axonopodis* pv. *manihotis*) | Bacteria | Estacas infectadas, salpicadura de lluvia y viento, herramientas, tránsito en el lote | Pantropical: América (origen, en Brasil), África, Asia y Micronesia | Alta y variable: 30 % de pérdida en el 1.er ciclo, hasta 80 % al 3.er ciclo sin control; epidemias de 50 a 75 % | **Probable.** Argentina figura como "presente" en EPPO, sin detalle provincial. Está en Brasil (incluido Santa Catarina) y en Paraguay (Itapúa) |
| **CBSD**, estría marrón | CBSV y UCBSV (*Ipomovirus*, *Potyviridae*) | Virus ARN | Mosca blanca *Bemisia tabaci* (semipersistente) y estacas infectadas | Solo África oriental y central | Muy alta: necrosis de la raíz, hasta 70 % menos de peso de raíz; 750 M USD/año | **No.** El virus nunca salió de África |
| **CGM**, moteado verde (ácaro verde) | *Mononychellus tanajoa* (Acari: Tetranychidae). Aparte, el virus CGMV (nepovirus) | Ácaro (plaga) | Ácaros que caminan o vuelan con el viento; a distancia, estacas y hojas trasladadas por personas | Neotrópico (nativo) y cinturón mandioquero de África (introducido en 1971). El virus, solo en I. Salomón | Moderada a alta: hasta 50 % de la hoja y 13 a 80 % de la raíz, según la variedad y la estación seca | **No confirmado.** Está en Paraguay y Brasil, pero EPPO da el registro argentino como no confiable |
| **CMD**, mosaico | Begomovirus CMGs (*Geminiviridae*): ACMV, EACMV y afines, ICMV y SLCMV | Virus ADN | Mosca blanca *B. tabaci* (persistente circulativa) y estacas infectadas | África subsahariana, India, Sri Lanka y el sudeste asiático (desde 2015) | Muy alta: 20 a 28 % de la producción africana, hasta 95 % en lotes muy afectados; 1.900 a 2.700 M USD/año | **No.** No hay begomovirus de mandioca en América. El "mosaico" de Misiones es otro virus (CsCMV) |

## Versión para la filmina (4 columnas)

| | **CBB** · bacteriosis | **CBSD** · estría marrón | **CGM** · moteado verde | **CMD** · mosaico |
|---|---|---|---|---|
| **Causa** | Bacteria *Xanthomonas* pv. *manihotis* | Virus CBSV / UCBSV (ipomovirus) | Ácaro verde *Mononychellus tanajoa* | Begomovirus (geminivirus CMGs) |
| **Vector** | Estacas, lluvia, herramientas | Mosca blanca y estacas | Viento y estacas | Mosca blanca y estacas |
| **Región** | Pantropical: América, África, Asia | África oriental y central | Sudamérica y África tropical | África, India y SE asiático |
| **Gravedad** | Alta, variable (hasta 80 %) | Muy alta: pudre la raíz | Moderada: defolia la planta | Muy alta: la más extendida |
| **¿En Misiones?** | Probable: registrada en Argentina | No: solo en África | No confirmado: sí en Paraguay | No: sin vector adaptado |

## 1. Bacteriosis (CBB, *cassava bacterial blight*)

- **Agente:** la bacteria gramnegativa *Xanthomonas phaseoli* pv. *manihotis* (Xpm), nombre que usa hoy la EPPO. En la bibliografía también aparece como *X. axonopodis* pv. *manihotis* (Xam), *X. campestris* pv. *manihotis* y *X. manihotis*. El primer registro es de Brasil, en 1912.
- **Síntomas:** manchas foliares angulares acuosas, que luego se vuelven necróticas con halo clorótico; tizón y marchitez de las hojas; exudado gomoso en tallos y pecíolos; necrosis vascular, muerte descendente de los brotes (aspecto de "vela") y, en casos severos, pudrición de la raíz. Ataca sobre todo **hojas y tallos**. La raíz pierde rendimiento porque la planta pierde follaje, y además se arruina el material de propagación del ciclo siguiente.
- **Contagio:**
  - A larga distancia, por estacas infectadas, que pueden no mostrar síntomas (es la vía principal).
  - Dentro del lote, por salpicadura de lluvia y viento, herramientas y maquinaria contaminadas, y el tránsito de personas.
  - La bacteria entra por estomas, hidátodos y heridas.
  - Se ve favorecida por la humedad y las lluvias frecuentes.
- **Distribución (EPPO, actualizado en 2025):**
  - *África:* Benín, Burkina Faso, Camerún, R. Centroafricana, Comoras, Congo, R. D. del Congo, Costa de Marfil, Ghana, Kenia, Madagascar, Malaui, Malí, Mauricio, Níger, Nigeria, Reunión, Ruanda, Sudáfrica, Sudán, Tanzania, Togo y Uganda.
  - *América:* **Argentina**, Barbados, **Brasil** (amplia distribución, con registro en Santa Catarina), Colombia, Cuba, R. Dominicana, Guayana Francesa, México, Nicaragua, Panamá, Trinidad y Tobago y Venezuela.
  - *Asia:* China (Guangdong, Guangxi, Hainan y Yunnan), India (Kerala), Indonesia, Japón, Malasia, Filipinas, Taiwán y Tailandia.
  - *Oceanía:* Guam, Micronesia y Palaos.
- **Gravedad:** Lozano (1986) la consideraba la enfermedad de la mandioca con mayores pérdidas. Plantar una estaca infectada puede costar alrededor del 30 % del rendimiento en el primer ciclo y hasta el 80 % en el tercero, si no se controla. Hubo epidemias con alrededor del 75 % de pérdida de raíces en Zaire (comienzos de los años setenta) y del 50 % en zonas de Brasil (1974). Las cifras de Zaire y Brasil se toman de Lozano (1986) a través de una fuente secundaria. El daño depende mucho de la lluvia, de la variedad y de la cepa.
- **Misiones:** ver la sección 5.

## 2. Estría marrón (CBSD, *cassava brown streak disease*)

- **Agente:** dos virus ARN de la familia *Potyviridae*, género *Ipomovirus*: *Cassava brown streak virus* (CBSV, el más agresivo) y *Ugandan cassava brown streak virus* (UCBSV). Las infecciones mixtas son comunes. La EPPO lo cataloga como *Ipomovirus brunusmanihotis*.
- **Síntomas:**
  - En la hoja, clorosis "plumosa" a lo largo de las nervaduras secundarias o manchas cloróticas, sin deformar la lámina (a diferencia del CMD).
  - En el tallo, estrías marrones.
  - En la **raíz**, necrosis marrón y seca, y constricciones radiales. Es el daño principal, porque la raíz queda incomestible o invendible aunque la parte aérea se vea casi sana.
- **Contagio:** la mosca blanca *Bemisia tabaci* (linajes africanos que colonizan mandioca, como SSA1) transmite el virus de forma semipersistente. A larga distancia, la vía es el intercambio de estacas infectadas.
- **Distribución:** **solo África oriental y central** ("CBSD viruses are only found in East and Central Africa", Tomlinson et al., 2018). Se describió en 1936 en el noreste de Tanzania y fue endémica en la costa de Kenia, Tanzania y el norte de Mozambique. Resurgió en la región del lago Victoria hacia el año 2000. La EPPO la da presente en Burundi, Comoras, R. D. del Congo, Kenia, Malaui, Mayotte, Mozambique, Ruanda, Sudán del Sur, Tanzania, Uganda y Zambia. Para Zimbabue, el registro no es confiable. Amenaza a África occidental, por ahora libre.
- **Gravedad:** reduce el peso de la raíz hasta un 70 % en cultivares sensibles. Las pérdidas se estiman en unos 750 millones de USD por año en Kenia, Tanzania, Uganda y Malaui, y en cerca de 1.000 millones de USD por año junto con el CMD. El propio artículo del dataset la llama "presently the most severe of the cassava diseases".
- **Misiones:** ausente (ver la sección 5).

## 3. Moteado verde (CGM): ácaro verde de la mandioca

- **Agente (en el dataset):** el ácaro *Mononychellus tanajoa* (Bondar), de la familia Tetranychidae. Algunos taxónomos separan a *M. caribbeanae*, por lo que hay registros antiguos dudosos.
- **Agente homónimo (no es la clase del dataset):** el *Cassava green mottle virus* (CGMV), un posible nepovirus (*Secoviridae*) que no está confirmado como tal. No tiene vector conocido; los nepovirus suelen transmitirse por nematodos. En el campo se propaga por estacas. Produce hojas jóvenes arrugadas con manchas amarillas y, a veces, enanismo con raíces pequeñas y leñosas. Solo se conoce en las Islas Salomón.
- **Síntomas del ácaro:** el ácaro se alimenta en el envés de las hojas jóvenes. Produce punteado clorótico blanco-amarillento, moteado, hojas pequeñas y deformes, y defoliación apical (aspecto de "vela"). Se confunde con el CMD, pero no deforma las hojas en mosaico.
- **Contagio:** sin vector, porque es la propia plaga. A corta distancia, los ácaros caminan entre plantas o los lleva el viento o el agua. A larga distancia, los mueven las personas con estacas, plantines y hojas que se comercializan como verdura, y también los vehículos agrícolas. Las poblaciones son máximas en la **estación seca**, porque la lluvia los lava de las hojas.
- **Distribución (EPPO):**
  - *América (área nativa):* Bolivia, **Brasil** (incluido Mato Grosso do Sul), Colombia, Costa Rica, R. Dominicana, Ecuador, El Salvador, Guadalupe, Guyana, México, Nicaragua, Panamá, **Paraguay**, Puerto Rico, Trinidad y Tobago y Venezuela.
  - *África (introducido en Uganda en 1971, se extendió por todo el cinturón mandioquero hacia 1985):* Angola, Benín, Burkina Faso, Burundi, Camerún, R. Centroafricana, Chad, Congo, R. D. del Congo, Costa de Marfil, Gabón, Guinea, Kenia, Liberia, Malaui, Malí, Mozambique, Níger, Nigeria, Ruanda, Sierra Leona, Sudán, Tanzania, Togo, Uganda, Zambia y Zimbabue.
  - *Registros no confiables o inválidos:* **Argentina**, Chile, Uruguay, Perú, Surinam, Guayana Francesa, China y Australia.
- **Gravedad:** según la variedad y la duración de la estación seca, hasta un 50 % menos de masa foliar y entre 13 y 80 % menos de rendimiento de raíz. Los tallos quedan finos y dan estacas de peor calidad. En África se controla bien con el ácaro depredador *Typhlodromalus aripo*, introducido desde Sudamérica en 1993.
- **Misiones:** ver la sección 5.

## 4. Mosaico (CMD, *cassava mosaic disease*)

- **Agente:** un complejo de begomovirus (ADN circular de cadena simple, familia *Geminiviridae*), los *cassava mosaic geminiviruses* (CMGs):
  - en África: ACMV, EACMV (y sus variantes de Camerún, Kenia, Malaui y Zanzíbar), EACMV-UG, SACMV, ACMBFV y CMMGV;
  - en Asia: ICMV (India) y SLCMV (Sri Lanka, India y sudeste asiático).
- **Síntomas:** mosaico amarillo y verde, folíolos deformados y retorcidos, hojas pequeñas y enanismo. Afecta a la **hoja**: reduce la fotosíntesis y, con ello, el tamaño y el número de raíces.
- **Contagio:** la mosca blanca *Bemisia tabaci* lo transmite de forma persistente circulativa (adquiere el virus en unas 3 h y lo transmite en 10 a 30 min). También se transmite por **estacas infectadas**, que son la vía principal a larga distancia y la de entrada a zonas libres. No pasa por semilla ni por inoculación mecánica.
- **Distribución:**
  - *África (EPPO y MAPA, 2018):* Angola, Benín, Burkina Faso, Burundi, Cabo Verde, Camerún, R. Centroafricana, Chad, Congo, R. D. del Congo, Costa de Marfil, Esuatini, Etiopía, Gabón, Gambia, Ghana, Guinea, Guinea-Bisáu, Guinea Ecuatorial, Kenia, Lesoto, Liberia, Madagascar, Malaui, Mauricio, Mauritania, Mozambique, Nigeria, Ruanda, Santo Tomé y Príncipe, Senegal, Seychelles, Sierra Leona, Somalia, Sudáfrica, Sudán, Sudán del Sur, Tanzania, Togo, Uganda, Zambia y Zimbabue.
  - *Asia:* India y Sri Lanka (ICMV y SLCMV), Camboya (2015), Vietnam y sur de China (2017), Tailandia (2019) y Laos (2020).
  - *América:* **ausente.**
- **Gravedad:**
  - Es la virosis de mandioca más extendida en África y la principal causa de su pérdida de producción.
  - En 2002 las pérdidas fueron del 19,6 al 27,8 % de la producción africana, entre 1.900 y 2.700 millones de USD, y pueden llegar al 95 % en zonas de alta incidencia.
  - En Vietnam, usar estacas infectadas con SLCMV redujo un 16 a 33 % la raíz y un 22 a 38 % el almidón.
- **Misiones:** ausente (ver la sección 5).

## Ranking comparativo de gravedad

1. **CBSD (estría marrón):** el daño por planta más grave, porque necrosa la raíz, que es el producto. Hasta 70 % de pérdida y raíces invendibles aunque la parte aérea se vea sana.
2. **CMD (mosaico):** pérdida por planta algo menor, pero el mayor impacto global por su extensión (toda el África subsahariana y, desde 2015, el sudeste asiático). Si el criterio es la pérdida total, ocupa el primer puesto.
3. **CBB (bacteriosis):** puede ser devastadora en años lluviosos (epidemias de 50 a 75 %), pero es muy dependiente del clima y se maneja bien con estacas sanas y rotación.
4. **CGM (ácaro verde):** es foliar y estacional, y depende de la estación seca. Puede causar grandes pérdidas (hasta 80 %), pero el control biológico la redujo mucho en África.

## 5. ¿Están en Argentina y en Misiones?

Misiones concentra la mayor parte de la superficie de mandioca del país: 84,7 % de unas 30.000 ha según un trabajo, y alrededor del 70 % de la producción según la guía de BPA del MAGyP. No encontré relevamientos de INTA o SENASA que mencionen por nombre a la bacteriosis ni al ácaro verde en Misiones. Las conclusiones que siguen combinan registros a nivel país (EPPO), los países vecinos y la biología del vector.

| Patología | Conclusión | Razones |
|---|---|---|
| **CBB** | **Probablemente presente** (Argentina registrada; sin publicación provincial) | EPPO lista a Argentina como "Present, no details", con base en el CABI Disease map 521 (1993) y en Verdier et al. (1998), que incluyó material argentino en la detección por PCR. No hay detalle de provincia ni un relevamiento reciente. Está muy difundida en Brasil, con registro en Santa Catarina y ensayos de resistencia en Paraná. En 2015 la prensa paraguaya informó un brote de "bacteriosis" en el 50 % de los mandiocales de Cambyretã (Itapúa, frente a Posadas), sin identificación de laboratorio. El clima de Misiones (subtropical húmedo, lluvias todo el año) y el intercambio informal de ramas favorecen a la bacteria. |
| **CBSD** | **Ausente** | Los virus solo se encontraron en África oriental y central. No hay registro en América ni en Asia. Para llegar necesitaría estacas infectadas importadas y, una vez acá, una mosca blanca que colonice mandioca (ver CMD). |
| **CGM** | **Ácaro no confirmado; virus CGMV ausente** | EPPO da a *M. tanajoa* como "Absent, unreliable record" en Argentina: un registro de 1992 sin fuente, que EPPO no pudo respaldar en 2016. Sí está presente en Paraguay y en Brasil (Mato Grosso do Sul). Una lista argentina de tetraníquidos de 1961 (Rossi Simons) aparece citada en la base Spider Mites Web, pero no pude verificar su contenido. Hipótesis de por qué no prospera en Misiones: es el límite sur de una especie tropical, tiene inviernos con heladas en los que el cultivo se cosecha o se detiene, y le falta una estación seca marcada (la lluvia lava los ácaros). Es una inferencia a partir de su biología, no está publicada. El CGMV solo existe en las Islas Salomón. |
| **CMD** | **Ausente** (lo mismo en toda América) | (1) Nunca se encontraron begomovirus de mandioca en Sudamérica; los CMGs tienen origen africano. (2) Las *B. tabaci* americanas (MEAM1, el ex "biotipo B", MED y especies del Nuevo Mundo) colonizan mal la mandioca. Costa y Russell (1975) mostraron que *B. tabaci* no se reproduce en mandioca en Brasil; MEAM1 se halló en mandioca brasileña, pero no es prevalente; y las moscas blancas dominantes en la mandioca de Brasil son *Aleurothrixus aepim*, *B. tuberculata* y *Trialeurodes variabilis*. Las *B. tabaci* que sí colonizan mandioca (SSA1 a SSA5) están restringidas a África. (3) La vía de entrada serían estacas o plantas importadas. Brasil la declara plaga cuarentenaria ausente y ya interceptó ACMV en el equipaje de un pasajero en el aeropuerto de Río de Janeiro. El riesgo existe: Carabalí et al. (2005) lograron adaptar *B. tabaci* biotipo B a mandioca haciéndola pasar por *Euphorbia pulcherrima* y *Jatropha gossypiifolia*. En Corrientes hay *B. tabaci* en cultivos hortícolas. **Lo que sí hay en Misiones** es el *mosaico común* de la mandioca, causado por el *Cassava common mosaic virus* (CsCMV, *Potexvirus*), que se transmite por estacas y de forma mecánica, sin insecto vector. Estuvo en el 100 % de los lotes comerciales muestreados en Misiones, Formosa y Chaco, redujo un 39,8 % la producción de raíz en ensayos y aparece junto con el virus asociado al "cuero de sapo" (CsFLaV). |

**Implicancia para el modelo:** un clasificador entrenado con fotos de Uganda que se use en Misiones va a ver sobre todo mosaico común (CsCMV), bacteriosis y otros problemas que no están en el dataset. El mosaico común se parece visualmente al CMD, así que es esperable que el modelo lo etiquete como CMD. Es un caso de cambio de dominio que conviene mencionar en la presentación.

## Notas sobre los mapas

- Script: `presentacion/scripts/mapas_patologias.py`, con las listas ISO-3 y la fuente de cada una.
- Geometría: Natural Earth 1:50m Admin 0 (dominio público). Los departamentos de ultramar franceses (Guayana Francesa, Reunión, Mayotte y Guadalupe) se separan de Francia. Los territorios de menos de 6.000 km² se marcan con un punto.
- Proyección: Robinson, recortada entre 57° S y 84° N, sin la Antártida. La estrella marca Misiones (27,0° S, 54,5° O).
- El nivel de detalle es el **país**. Un país coloreado no significa que la patología esté en todo su territorio. Argentina aparece entera en el mapa de CBB, aunque la mandioca solo se cultiva en el NEA y el registro no tiene detalle provincial.
- Decisiones:
  - En CMD se excluye Indonesia, que EPPO lista para ACMV con un registro antiguo, sin confirmación molecular en la bibliografía revisada.
  - En CBB y CGM, "Sudán" corresponde a registros anteriores a la división de 2011.
  - En CGM, el relleno verde es el ácaro y el anillo, el virus CGMV.
- `mapa_patologias_overlay.png` muestra cuántas de las 4 patologías están registradas en cada país (de 0 a 4). El máximo, 4, se da en R. D. del Congo, Kenia, Ruanda, Tanzania, Uganda y Malaui.

## Referencias

1. Mwebaze, E., Gebru, T., Frome, A., Nsumba, S., Tusubira, J. (2019). *iCassava 2019 Fine-Grained Visual Categorization Challenge*. arXiv:1908.02900. https://arxiv.org/abs/1908.02900
2. EPPO Global Database: *Xanthomonas phaseoli* pv. *manihotis* (XANTMN), distribución. https://gd.eppo.int/taxon/XANTMN/distribution; registro de Argentina: https://gd.eppo.int/taxon/XANTMN/distribution/AR
3. EPPO Global Database: *Ipomovirus brunusmanihotis* / CBSV (CBSAV0), distribución. https://gd.eppo.int/taxon/CBSAV0/distribution
4. EPPO Global Database: *African cassava mosaic virus* (ACMV00), distribución. https://gd.eppo.int/taxon/ACMV00/distribution
5. EPPO Global Database: *Mononychellus tanajoa* (MONNTA), distribución. https://gd.eppo.int/taxon/MONNTA/distribution; Argentina: https://gd.eppo.int/taxon/MONNTA/distribution/AR; Paraguay: https://gd.eppo.int/taxon/MONNTA/distribution/PY
6. EPPO Global Database: *Nepovirus manihotis* (CGMV, CSGMV0). https://gd.eppo.int/taxon/CSGMV0
7. Tomlinson, K. R., Bailey, A. M., Alicai, T., Seal, S., Foster, G. D. (2018). Cassava brown streak disease: historical timeline, current knowledge and future prospects. *Molecular Plant Pathology* 19(5): 1282-1294. https://pmc.ncbi.nlm.nih.gov/articles/PMC5947582
8. Chikoti, P. C., Tembo, M. (2022). Revisión sobre CBSD y CMD en África. *Frontiers in Sustainable Food Systems*, doi:10.3389/fsufs.2022.1076364. https://www.frontiersin.org/articles/10.3389/fsufs.2022.1076364/full
9. Andrade, E. C. de (2018). Doença do Mosaico Africano da Mandioca (ACMD) (*Geminiviridae*: *Begomovirus*). Cap. 24 en *Priorização de pragas quarentenárias ausentes no Brasil*. MAPA / Embrapa. https://www.gov.br/agricultura/pt-br/assuntos/sanidade-animal-e-vegetal/sanidade-vegetal/planos-de-contingencia-pragas-ausentes/DoenadoMosaicoAfricanodaMandiocaLivroPragasPriorizadas_1ed2018413429.pdf
10. Uke, A., Tokunaga, H., Utsumi, Y., et al. (2022). Cassava mosaic disease and its management in Southeast Asia. *Plant Molecular Biology* 109: 301-311. https://pmc.ncbi.nlm.nih.gov/articles/PMC9162994/
11. First report of Sri Lankan cassava mosaic virus and cassava mosaic disease in Laos. *Plant Disease* 105. doi:10.1094/PDIS-09-20-1868-PDN. https://cgspace.cgiar.org/items/895b53a8-4448-4549-b2c9-f28facf42857
12. Surveillance for Sri Lankan cassava mosaic virus (SLCMV) in Cambodia and Vietnam one year after its initial detection in a single plantation in 2015 (2019). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6386488/
13. Zárate-Chaves, C. A., et al. (2021). Cassava diseases caused by *Xanthomonas phaseoli* pv. *manihotis* and *Xanthomonas cassavae*. *Molecular Plant Pathology* 22: 1520-1537. https://pmc.ncbi.nlm.nih.gov/articles/PMC8578842
14. Lozano, J. C. (1986). Cassava bacterial blight: a manageable disease. *Plant Disease* 70(12): 1089-1093 (cifras de pérdidas citadas a través de https://en.wikipedia.org/wiki/Bacterial_blight_of_cassava).
15. Verdier, V., Mosquera, G., Assigbétsé, K. (1998). Detection of the cassava bacterial blight pathogen, *Xanthomonas axonopodis* pv. *manihotis*, by polymerase chain reaction. *Plant Disease* 82(1): 79-83. doi:10.1094/PDIS.1998.82.1.79
16. Pacific Pests, Pathogens & Weeds. Ficha 173: Cassava bacterial blight. https://apps.lucidcentral.org/pppw_v11/text/web_mini/entities/cassava_bacterial_blight_173.htm
17. Pacific Pests, Pathogens & Weeds. Ficha 438: Cassava green mite (información de CABI, 2019). https://apps.lucidcentral.org/ppp_v9/pdf/web_full/cassava_green_mite_438.pdf
18. Pacific Pests, Pathogens & Weeds. Ficha 068: Cassava green mottle. https://apps.lucidcentral.org/pppw_v10/text/web_full/entities/cassava_green_mottle_068.htm
19. Vásquez-Ordóñez, A. A., Parsa, S. (2014). A geographic distribution database of *Mononychellus* mites (Acari, Tetranychidae) on cassava. *ZooKeys* 407: 1-8. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4042700/
20. Spider Mites Web: *Mononychellus tanajoa* (Bondar, 1938). https://www1.montpellier.inrae.fr/CBGP/spmweb/public/species.php?id=392
21. Milenovic, M., et al. (2019). Comportamiento alimentario de *Bemisia tabaci* SSA1-SG3 en mandioca y otros hospederos. *Frontiers in Plant Science*, doi:10.3389/fpls.2019.00001. https://pmc.ncbi.nlm.nih.gov/articles/PMC6349738
22. Assessing the diversity of whiteflies infesting cassava in Brazil (2021). *PeerJ* 9: e11741. https://pmc.ncbi.nlm.nih.gov/articles/PMC8286705
23. Di Feo, L., Zanini, A., et al. (2015). First report of cassava common mosaic virus and cassava frogskin-associated virus infecting cassava in Argentina. *Plant Disease*. https://ri.conicet.gov.ar/handle/11336/63635
24. Zanini, A., et al. (2018). Distinct strains of the re-emergent *Cassava common mosaic virus* (genus *Potexvirus*) infecting cassava in Argentina. https://repositoriosdigitales.mincyt.gob.ar/vufind/Record/INTADig_52555c8e751e7405a0cff82fac758d66
25. Bichos de Campo (2018). Ya se puede detectar con facilidad un virus que afecta las plantaciones de mandioca (INTA-CONICET; CsCMV en el 100 % de los lotes de Misiones, Formosa y Chaco). https://bichosdecampo.com/ya-se-puede-detectar-con-facilidad-un-virus-que-afecta-las-plantaciones-de-mandioca
26. INTA, repositorio: primer reporte de fitoplasma en mandioca en Misiones. https://repositorio.inta.gob.ar/xmlui/handle/20.500.12123/24614
27. ABC Color (2015). Bacteriosis afecta a mandiocales (Cambyretã, Itapúa, Paraguay). https://www.abc.com.py/edicion-impresa/interior/bacteriosis-afecta-a-mandiocales-1376466.html
28. MAGyP. Guía de Buenas Prácticas Agrícolas para la producción de mandioca. https://alimentosargentinos.magyp.gob.ar/HomeAlimentos/difusion-y-publicaciones/material/Guia_BPA_Mandioca.pdf
29. Embrapa. Reação de híbridos e cultivares de mandioca à bacteriose (MS, PR, SP). https://www.alice.cnptia.embrapa.br/alice/bitstream/doc/977212/1/REACAODEHIBRIDOS041fitopato21480RANGEL.pdf
30. Natural Earth, 1:50m Admin 0 Countries (geometría de los mapas). https://github.com/nvkelso/natural-earth-vector
