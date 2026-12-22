# 📰 Clasificación de noticias con LSTM y embeddings GloVe

Esta práctica de **Procesamiento de Lenguaje Natural** estudia la clasificación de noticias en cuatro categorías mediante una red **LSTM**, utilizando el conjunto de datos **AG_NEWS**.

Cada noticia se tokeniza y se convierte en una secuencia de vectores que la LSTM lee palabra a palabra. Se compara un modelo con **embeddings aleatorios** frente a modelos con **embeddings preentrenados GloVe** de distintos tamaños, implementados con **PyTorch**.

```text
noticias
        ↓
tokenización
        ↓
vocabulario global
        ↓
embeddings (aleatorios / GloVe)
        ↓
LSTM
        ↓
capa Lineal
        ↓
análisis de resultados
```

## 🎯 Objetivos

- Preprocesar y tokenizar noticias escritas en inglés.
- Construir un vocabulario a partir de las noticias de entrenamiento.
- Clasificar las noticias con un modelo LSTM.
- Adaptar el modelo para usar embeddings preentrenados GloVe.
- Comprobar si GloVe mejora la precisión frente al modelo base.
- Comparar los tamaños de GloVe de 50, 100, 200 y 300 dimensiones.

## 🧠 Conceptos principales

### Embeddings

Un embedding representa cada palabra mediante un vector. La capa Embedding es una tabla en la que cada fila corresponde a una palabra del vocabulario.

Sus valores pueden empezar de forma **aleatoria** y aprenderse desde cero, o partir de vectores **preentrenados**.

### GloVe

GloVe obtiene los vectores a partir de las estadísticas globales de coocurrencia de un corpus, minimizando:

```math
J = \sum_{i,j=1}^{V} f(X_{ij}) \left(\mathbf{w}_i^{\top}\tilde{\mathbf{w}}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2
```

donde:

- $X_{ij}$ es el número de veces que la palabra $j$ aparece en el contexto de la palabra $i$.
- $\mathbf{w}_i$ y $\tilde{\mathbf{w}}_j$ son los vectores de la palabra y de la palabra de contexto.
- $b_i$ y $\tilde{b}_j$ son los sesgos.
- $f$ es una función que reduce el peso de las coocurrencias raras y limita el de las muy frecuentes.

Las palabras que aparecen en contextos parecidos acaban con vectores parecidos.

### LSTM

Una LSTM lee el texto palabra a palabra y mantiene una memoria, el estado de la celda, controlada por tres puertas:

```math
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \qquad h_t = o_t \odot \tanh(C_t)
```

- $f_t$ (olvido) decide cuánta memoria se conserva.
- $i_t$ (entrada) decide cuánta información nueva se escribe.
- $o_t$ (salida) decide cuánto se muestra de la memoria.

## 🏗️ Proceso realizado

### 1. Tokenización

Se utiliza un tokenizador a nivel de palabra (`WordLevel`) que realiza las siguientes operaciones:

- Conversión de todo el texto a minúsculas.
- Separación de palabras y signos de puntuación.
- Construcción del vocabulario con las noticias de entrenamiento.
- Sustitución de las palabras desconocidas por `<unk>`.

En esta ejecución se obtienen:

- **120 000 noticias** de entrenamiento y **7 600** de test.
- **65 355 tokens** en el vocabulario.

### 2. Modelo LSTM

| Capa | Entrada → salida |
|---|---|
| Embedding | índice → vector de *d* componentes |
| LSTM | *d* → 64 |
| Lineal | 64 → 4 |

Las noticias de cada lote se rellenan con `<pad>` hasta la longitud de la más larga.

### 3. Matriz de embeddings GloVe

Se descarga `glove.6B` desde el Hub de Hugging Face y se construye una matriz en la que cada palabra del vocabulario recibe su vector GloVe:

- **57 084 de 65 355 palabras** (87.3 %) tienen vector GloVe.
- El resto empiezan con vectores aleatorios.

Los vectores de GloVe se siguen ajustando durante el entrenamiento (`freeze=False`).

### 4. Experimentos

Se entrenan seis modelos con los mismos hiperparámetros y la misma semilla:

| Modelo | Dimensiones | Valores iniciales |
|---|---:|---|
| Base | 32 | aleatorios |
| Control | 100 | aleatorios |
| GloVe | 50, 100, 200 y 300 | GloVe |

El **control** permite separar el efecto de GloVe del efecto de usar vectores más grandes.

| Épocas | Tamaño de lote | Optimizador | Tasa de aprendizaje | *Gradient clipping* |
|---:|---:|---|---:|---:|
| 10 | 64 | SGD | 5 | 0.1 |

## 📁 Estructura del proyecto

```text
GloVo/
├── glove.ipynb        # Notebook principal con explicaciones y análisis
├── glove_DEFENSA.ipynb  # Versión compacta para la defensa
├── pyproject.toml     # Dependencias y configuración del proyecto
├── uv.lock            # Versiones bloqueadas de las dependencias
├── .python-version    # Versión de Python utilizada
├── .gitignore
├── LICENSE
└── README.md
```

## 📊 Dataset y categorías

| Etiqueta | Categoría | Tema |
|---:|---|---|
| 0 | **World** | Política internacional |
| 1 | **Sports** | Competiciones deportivas |
| 2 | **Business** | Economía y empresas |
| 3 | **Sci/Tech** | Ciencia y tecnología |

## 📈 Resultados

### Precisión final en test

| Posición | Modelo | Precisión | Mejora sobre el base | Tiempo (s) |
|---:|---|---:|---:|---:|
| 1 | GloVe 200 | **0.9239** | +0.0442 | 371 |
| 2 | GloVe 50 | 0.9196 | +0.0399 | 349 |
| 3 | GloVe 300 | 0.9196 | +0.0399 | 381 |
| 4 | GloVe 100 | 0.9158 | +0.0361 | 346 |
| 5 | Control (aleatorio 100) | 0.8932 | +0.0134 | 325 |
| 6 | Base (aleatorio 32) | 0.8797 | — | 351 |

> El tiempo corresponde al entrenamiento y no incluye la construcción de la matriz de GloVe.

### Precisión en las primeras épocas y en la última

| Época | Base | Control | GloVe 50 | GloVe 100 | GloVe 200 | GloVe 300 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.572 | 0.597 | 0.882 | 0.880 | 0.861 | 0.896 |
| 2 | 0.808 | 0.799 | 0.902 | 0.907 | 0.913 | 0.914 |
| 10 | 0.880 | 0.893 | 0.920 | 0.916 | 0.924 | 0.920 |

## 🔎 Conclusiones

1. **GloVe mejora la precisión.** El modelo base acierta un 0.880 en test y los modelos con GloVe entre 0.916 y 0.924. Con GloVe 200 los errores pasan del 12.0 % al 7.6 %.
2. **La mejora no se debe solo a tener más dimensiones.** El control con embeddings aleatorios de 100 dimensiones llega a 0.893, por debajo de GloVe 100 (0.916).
3. **GloVe aprende mucho más rápido.** En la segunda época todos los modelos con GloVe superan lo que el modelo base consigue en diez.
4. **El tamaño de GloVe apenas influye.** Las diferencias entre 50 y 300 dimensiones son menores de 1 punto y no crecen de forma ordenada.
5. **Más dimensiones no generalizan mejor.** La precisión de entrenamiento sube de 0.95 (GloVe 50) a 0.965 (GloVe 300), pero la de test no. Para esta tarea, 50 dimensiones son suficientes.

## ⚠️ Limitaciones

- No todas las palabras del vocabulario están en GloVe.
- Las noticias cortas se rellenan con `<pad>` al final, así que el modelo las clasifica después de leer ese relleno.
- Cada modelo se entrena una sola vez, por lo que las diferencias pequeñas pueden deberse al azar.
- No hay un conjunto de validación separado: la precisión de cada época se mide sobre el test.

Como posible mejora, se podría ignorar el relleno con `pack_padded_sequence` y comparar embeddings congelados y ajustables.

## ⚙️ Requisitos

- Python 3.12 o superior.
- PyTorch.
- datasets.
- tokenizers.
- huggingface-hub.
- pandas.
- ipykernel.
- uv, recomendado para instalar las dependencias del proyecto.
- GPU con CUDA, recomendada pero no obligatoria.

## 🚀 Instalación y ejecución

### 1. Clonar el repositorio

```bash
git clone https://github.com/LargeLanguageMonos/GloVo
cd GloVo
```

### 2. Instalar las dependencias

```bash
uv sync
```

### 3. Ejecutar el notebook

Abrir [glove.ipynb](glove.ipynb) en VS Code o JupyterLab, seleccionar el entorno virtual como kernel y ejecutar las celdas en orden.

También se puede iniciar JupyterLab mediante:

```bash
uv run --with jupyter jupyter lab
```

La primera ejecución descarga AG_NEWS y `glove.6B.zip` (unos 800 MB, que ocupan unos 2 GB al descomprimirse), por lo que se necesita conexión a internet. Con una RTX 3050, los seis entrenamientos tardan unos 35 minutos.

## 📦 Entregables

- **Código fuente:** [glove.ipynb](glove.ipynb).
- **Versión compacta para la defensa:** [glove_DEFENSA.ipynb](glove_DEFENSA.ipynb).
- **Informe de hallazgos:** README.

## 🛠️ Tecnologías utilizadas

- **Python 3.12**.
- **PyTorch** para el modelo LSTM y el entrenamiento.
- **datasets** para cargar AG_NEWS.
- **tokenizers** para la tokenización y el vocabulario.
- **huggingface-hub** para descargar GloVe.
- **pandas** para las tablas de resultados.
- **Jupyter / ipykernel** para ejecutar el notebook.

## 👤 Autor

- **👨‍💻 Pablo Cabeza Lantigua**: [pabcablan](https://github.com/pabcablan)
- **👨‍💻 Juan Diego González Noguera**: [juand4569](https://github.com/juand4569)

## 📄 Licencia

Este proyecto se distribuye bajo la licencia indicada en [LICENSE](LICENSE).
