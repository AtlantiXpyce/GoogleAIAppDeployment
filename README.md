# 📚 Estudio Local con IA

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Local%20DB-003B57?logo=sqlite&logoColor=white)
![Certificate](https://img.shields.io/badge/Program-Google%20AI%20Professional%20Certificate-4285F4?logo=google&logoColor=white)

> **Proyecto académico:** Esta aplicación forma parte del **Google AI Professional Certificate**.

Aplicación web **100 % local y privada** para estudiar a partir de tus propios apuntes. Permite generar cuestionarios de opción múltiple basados **estrictamente** en el texto que pegas, corregirlos con puntuación de práctica o examen, detectar tus **temas flojos (< 70 %)**, generar una guía de repaso enfocada y lanzar tests de refuerzo sin repetir preguntas anteriores, guardando todo el historial en SQLite.

---

## ✨ Características principales

- **Fidelidad estricta a tus apuntes:** Prohibido usar conocimiento externo. Cada pregunta incluye una **cita literal** (`cita_apuntes`) extraída del texto original.
- **Soporte multilingüe automático (ES / EN):** Detecta el idioma de los apuntes y genera temas, preguntas, opciones, explicaciones, avisos y guías de repaso en ese mismo idioma.
- **Código y matemáticas:** Admite bloques de código Python (` ```python `) y fórmulas LaTeX (`$...$`, `$$...$$`) en apuntes, preguntas, explicaciones y resúmenes de repaso. En las 4 opciones de respuesta se prohíben bloques multilínea para mantener intacta la interfaz de `st.radio`.
- **Salida estructurada robusta:** Usa Pydantic v2 (`model_json_schema()`) junto con `ollama.chat()` y hasta **2 reintentos automáticos** devolviendo el error exacto al modelo si alguna validación falla.
- **Explicaciones de repaso en Markdown directo:** Evita JSON para la mini-guía de temas flojos, eliminando errores de escape en fórmulas LaTeX y bloques de código largos.
- **Chunking automático para apuntes largos:** Si el texto supera las 2.000 palabras, lo trocea respetando saltos de párrafo (`\n\n`) y bloques de código, reparte las preguntas proporcionalmente, muestra progreso en tiempo real y propaga los nombres de `tema` entre bloques para mantener consistencia.
- **Control de textos cortos:** Si no hay materia suficiente para generar el número de preguntas pedido sin inventar ni repetir, genera solo las válidas y muestra un aviso. Si salen 0 preguntas, no guarda intentos vacíos en SQLite.
- **Dos modos de evaluación (con barajado aleatorio de opciones):**
  - **Práctica:** 4 opciones obligatorias. Acierto `+1`, fallo `0`.
  - **Examen:** Añade *"Dejar en blanco"* preseleccionado solo en la interfaz. Acierto `+1`, fallo `-1/3`, en blanco `0` (nota mínima truncada a `0`).
- **Bucle de repaso dirigido (< 70 %):**
  1. Si todos los temas alcanzan `>= 70 %`, te felicita y sugiere subir la dificultad o pasar al Modo Examen.
  2. Si hay temas flojos, genera primero una explicación enfocada (usando los apuntes completos o extrayendo los párrafos alrededor de cada cita literal en textos largos) y luego permite lanzar un **test de refuerzo** evitando repetir enunciados guardados en `questions_log`.
- **Persistencia local con SQLite:** Historial de sesiones, intentos y preguntas con un botón para retomar el repaso en cualquier momento.

---

## 🏗️ Arquitectura del proyecto

```text
estudio-local-ia/
├── requirements.txt   # Dependencias: streamlit, ollama, pydantic
├── config.py          # Constantes de configuración (modelo, contexto, chunking, umbral)
├── schemas.py         # Modelos Pydantic v2 (Pregunta, TestGenerado) con validadores
├── grading.py         # Lógica pura: barajado, corrección Práctica/Examen y temas flojos
├── database.py        # Capa SQLite: tablas sessions, attempts y questions_log
├── llm_service.py     # Cliente Ollama, chunking, extracción de contexto y reintentos
├── app.py             # Interfaz Streamlit con navegación controlada por st.session_state
├── .streamlit/
│   └── config.toml    # Desactiva las estadísticas de uso de Streamlit
├── .gitignore         # Excluye entornos virtuales, cachés y base de datos local
└── README.md          # Documentación del proyecto
```

### Stack tecnológico

| Tecnología | Uso en el proyecto |
| :--- | :--- |
| **Python 3.10+** | Lenguaje principal con tipado estático |
| **Streamlit** | Interfaz web local con navegación por `st.session_state` |
| **Ollama** | Ejecución local de LLMs (`num_ctx = 8192`, `temperature = 0.2`) |
| **Pydantic v2** | Esquemas JSON y validación estricta con reintentos |
| **SQLite** | Almacenamiento persistente local (`estudio_local.db`) |

---

## 🚀 Instalación y ejecución local

### 1. Clonar el repositorio
```bash
git clone https://github.com/AtlantiXpyce/GoogleAIAppDeployment.git
cd GoogleAIAppDeployment
```

### 2. Crear y activar el entorno virtual
- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Iniciar Ollama y descargar un modelo
Si Ollama no está corriendo como servicio, ábrelo en otra terminal:
```bash
ollama serve
```

Descarga el modelo por defecto:
```bash
ollama pull qwen2.5:7b
```

#### Modelos locales recomendados según tu equipo

| Perfil | Comando | Notas |
| :--- | :--- | :--- |
| **Ligero (poca RAM)** | `ollama pull llama3.2:3b` o `qwen2.5:3b` | Rápido en CPU o equipos modestos |
| **Equilibrado (por defecto)** | `ollama pull qwen2.5:7b` | Gran equilibrio en ES/EN, JSON, código y LaTeX |
| **Alta precisión (más VRAM)** | `ollama pull qwen2.5:14b` | Mejor calidad en distractores de nivel *Difícil* |

### 5. Ejecutar la aplicación
```bash
streamlit run app.py
```

La app se abrirá en tu navegador (habitualmente en `http://localhost:8501`) y creará automáticamente la base de datos `estudio_local.db` al iniciar.

---

## 🧭 Flujo de uso

1. **Configurar modelo:** En la barra lateral, elige cualquier modelo local disponible en Ollama. Si no está encendido, la app mostrará un aviso para ejecutar `ollama serve`.
2. **Nuevo test:** Pega tus apuntes, elige número de preguntas, dificultad (`Fácil`, `Media` o `Difícil`) y modo (`Práctica` o `Examen`). Pulsa **Generar test**.
3. **Test activo:** Responde el cuestionario (con opciones barajadas aleatoriamente) y pulsa **Corregir test**.
4. **Resultados y repaso:** Consulta tu nota, el desglose por tema, las explicaciones y las citas literales. Si algún tema quedó `< 70 %`, genera la **explicación enfocada** y lanza un **test de refuerzo** sin preguntas repetidas.
5. **Historial:** Consulta sesiones anteriores, revisa notas por intento y retoma el repaso de tus temas flojos otro día.

---

## 🗄️ Esquema de base de datos (SQLite)

| Tabla | Columnas |
| :--- | :--- |
| `sessions` | `id`, `titulo`, `apuntes_texto`, `idioma`, `fecha_creacion` |
| `attempts` | `id`, `session_id`, `es_refuerzo`, `dificultad`, `modo`, `puntuacion`, `puntuacion_maxima`, `fecha` |
| `questions_log` | `id`, `attempt_id`, `tema`, `pregunta_json`, `respuesta_usuario`, `es_correcta` |

---

## 📝 Configuración principal (`config.py`)

- `DEFAULT_MODEL = "qwen2.5:7b"`
- `NUM_CTX = 8192`
- `TEMPERATURE = 0.2`
- `MAX_LLM_RETRIES = 2`
- `MAX_WORDS_PER_CHUNK = 2000`
- `WEAK_TOPIC_THRESHOLD = 0.70`
- `DB_PATH = BASE_DIR / "estudio_local.db"`

---

## 🎓 Créditos y contexto académico

Este proyecto ha sido desarrollado como parte del **Google AI Professional Certificate**, aplicando buenas prácticas de ingeniería de software, validación de salidas estructuradas con modelos locales, evaluación automatizada y diseño modular en Python.

---

## 📄 Licencia

Distribuido bajo licencia **MIT**. Puedes usarlo, adaptarlo y ampliarlo libremente con fines educativos y personales.
