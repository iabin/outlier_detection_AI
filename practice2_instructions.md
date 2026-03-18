# Práctica 2 - Detección de anomalías en datos de sensores

## ¿De qué trata esta práctica?

Esta práctica trata sobre **detección de anomalías (outliers)** en el funcionamiento de una **bomba de agua industrial** instrumentada con **52 sensores**. Cada sensor genera una medición **cada minuto**, y el conjunto de datos contiene **más de 220,000 registros por sensor**.

La idea central es analizar estos datos para encontrar comportamientos anómalos que puedan indicar fallos, degradación del sistema o situaciones fuera de lo normal.

Además, la práctica se enfoca en dos escenarios:

- **Offline / batch**: analizar todos los datos históricos disponibles.
- **Online / streaming**: tratar las mediciones como un **flujo de datos** que llega de manera continua en el tiempo.

---

## ¿Por qué importa este problema?

Detectar anomalías con anticipación tiene valor práctico porque ayuda a:

- prevenir tiempos de inactividad no planificados,
- evitar mantenimiento innecesario,
- gestionar mejor componentes críticos,
- reaccionar antes a posibles fallos del sistema.

---

## Objetivo de la práctica

Desarrollar e implementar técnicas de detección de anomalías para una bomba de agua sensorizada, comparando el comportamiento de los métodos en modo:

- **no incremental / offline**, y
- **incremental / online (streaming)**.

No se trata solo de correr algoritmos porque sí, esa tradición académica tan entrañable. También hay que **entenderlos, justificar las decisiones técnicas e interpretar los resultados**.

---

## Tipos de anomalías relevantes en esta práctica

La presentación distingue varios tipos de anomalías que debes tener en mente:

### 1. Point anomaly
Un valor individual claramente raro respecto al resto.

Ejemplo: una temperatura normalmente entre 60 y 70 °C que de pronto marca 150 °C.

### 2. Contextual anomaly
Un valor puede ser normal o anómalo según el contexto temporal.

Ejemplo: una lectura puede ser aceptable en cierta estación, hora o régimen de funcionamiento, pero anómala en otro contexto.

### 3. Collective anomaly
Un conjunto de observaciones parece normal por separado, pero juntas forman un patrón sospechoso.

Ejemplo: vibración ligeramente alta durante horas, caída suave de presión y aumento progresivo de temperatura.

---

## Qué se necesita hacer

## Parte 1. Entender el problema y los datos

Debes partir de que tienes un sistema industrial con muchas variables medidas en el tiempo. Por eso conviene:

- revisar la estructura del dataset (`sensor.csv`),
- identificar variables numéricas,
- entender que los datos son **series temporales multivariantes**,
- considerar que hay posibles cambios de distribución con el tiempo (**drift**).

---

## Parte 2. Aplicar técnicas de detección de anomalías

La práctica pide **aplicar y comparar distintas técnicas**.

### Métodos no incrementales / offline
La presentación menciona como candidatos:

- **IQR (Rango Intercuartil)**
- **K-Means Clustering**
- **Isolation Forest**

Estos métodos trabajan bien cuando ya tienes el dataset completo cargado.

### Métodos incrementales / streaming
La presentación menciona como candidatos:

- **K-Means incremental**
- **Half-Space Trees (HST)**
- variante incremental de Isolation Forest

Para esta parte debe usarse la librería **River**, orientada a machine learning online sobre flujos de datos.

---

## Parte 3. Comparar modo batch vs streaming

No basta con aplicar modelos por separado. Debes **comparar los resultados** entre:

- análisis **offline** usando todos los datos históricos,
- análisis **online** procesando observaciones una a una como flujo.

La comparación debería discutir cosas como:

- qué anomalías detecta cada enfoque,
- si unos métodos son más sensibles que otros,
- estabilidad de los resultados,
- capacidad de adaptación a cambios en los datos,
- ventajas y limitaciones de usar algoritmos incrementales.

---

## Parte 4. Justificar decisiones técnicas

La práctica pide explícitamente **justificar las decisiones técnicas**. Eso implica explicar, por ejemplo:

- por qué elegiste ciertos algoritmos,
- por qué usaste ciertos hiperparámetros,
- por qué normalizaste o escalaste variables,
- cómo definiste el umbral para marcar anomalías,
- qué limitaciones tiene cada método.

Ejemplos importantes que aparecen en las diapositivas:

- En **IQR**, debes explicar que detecta bien anomalías puntuales, pero no multivariantes ni temporales.
- En **K-Means incremental**, debes justificar parámetros como `n_clusters`, `halflife` y el criterio de umbral.
- En **HST**, debes explicar que es una variante incremental inspirada en Isolation Forest y que en River suele requerir datos escalados o acotados.

---

## Parte 5. Interpretar resultados

No basta con imprimir un conteo de anomalías y marcharte como si eso fuera ciencia. Debes interpretar:

- qué significan las anomalías detectadas,
- si parecen errores puntuales, cambios de contexto o patrones colectivos,
- qué diferencias hay entre técnicas,
- cuál método parece más útil para un entorno industrial real.

---

## Evaluación y métricas

La presentación menciona que, en detección de anomalías, el problema suele estar **muy desbalanceado**: hay muchas observaciones normales y pocas anomalías.

También sugiere que, en modo online, pueden considerarse enfoques como:

- **prequential evaluation**,
- **métricas acumulativas**, 
- **ventanas deslizantes de evaluación**,
- análisis de **drift** y degradación de métricas como F1.

Si el dataset tiene etiquetas de normal/anómalo, conviene usar métricas supervisadas. Si no, la interpretación y comparación cualitativa ganan peso.

---

## Resumen operativo: checklist de trabajo

### Mínimo que deberías entregar o cubrir

- cargar y explorar el dataset de sensores,
- implementar al menos varios métodos de detección de anomalías,
- incluir métodos **offline** y **online**,
- usar **River** en la parte incremental,
- comparar resultados entre batch y streaming,
- justificar hiperparámetros y decisiones de diseño,
- interpretar qué detecta cada método,
- explicar ventajas, límites y utilidad práctica.

---

## Propuesta clara de estructura para resolver la práctica

### 1. Introducción
- problema industrial,
- importancia de detectar anomalías,
- diferencia entre offline y streaming.

### 2. Dataset
- número de sensores,
- frecuencia temporal,
- volumen de datos,
- tipo de variables.

### 3. Métodos offline
- IQR,
- K-Means,
- Isolation Forest.

### 4. Métodos online
- IQR incremental si lo adaptas,
- K-Means incremental,
- HST con River.

### 5. Resultados
- anomalías detectadas,
- comparación entre métodos,
- visualizaciones si las haces.

### 6. Discusión
- fortalezas y limitaciones,
- sensibilidad a drift,
- utilidad en entorno real.

### 7. Conclusión
- qué método funcionó mejor,
- cuándo conviene batch y cuándo streaming.

---

## Importante

Hay dos mensajes muy claros en la presentación:

1. La **parte no incremental** puede basarse en una referencia externa, **pero debes explicarla bien y entender cómo funciona**.
2. Para la parte **incremental**, debe usarse **River** y hay que explicar cuál es la **ventaja de tratar los datos como flujos de datos**.

---

## Conclusión corta

En una línea: esta práctica consiste en **detectar anomalías en series temporales multivariantes de sensores industriales**, implementando métodos **offline y online**, comparándolos, y explicando con criterio técnico qué hiciste, por qué lo hiciste y qué significan los resultados.

