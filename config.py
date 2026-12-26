"""Constantes de configuración global para la aplicación de estudio local."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal

# Ruta base del proyecto y base de datos SQLite local
BASE_DIR: Final[Path] = Path(__file__).resolve().parent
DB_PATH: Final[Path] = BASE_DIR / "estudio_local.db"

# Configuración de Ollama
DEFAULT_MODEL: Final[str] = "qwen2.5:7b"
NUM_CTX: Final[int] = 8192
TEMPERATURE: Final[float] = 0.2
MAX_LLM_RETRIES: Final[int] = 2

OLLAMA_OPTIONS: Final[dict[str, int | float]] = {
    "num_ctx": NUM_CTX,
    "temperature": TEMPERATURE,
}

# Reglas de procesamiento de apuntes y evaluación
MAX_WORDS_PER_CHUNK: Final[int] = 2000
WEAK_TOPIC_THRESHOLD: Final[float] = 0.70

# Tipos y valores válidos de dominio
Dificultad = Literal["Fácil", "Media", "Difícil"]
ModoTest = Literal["Práctica", "Examen"]
VistaApp = Literal["nuevo_test", "test_activo", "resultados_repaso", "historial"]

DIFFICULTY_LEVELS: Final[tuple[Dificultad, ...]] = ("Fácil", "Media", "Difícil")
TEST_MODES: Final[tuple[ModoTest, ...]] = ("Práctica", "Examen")

# Reglas de puntuación y UI
BLANK_OPTION_LABEL: Final[str] = "Dejar en blanco"
EXAM_WRONG_PENALTY: Final[float] = 1.0 / 3.0

MIN_QUESTIONS: Final[int] = 1
MAX_QUESTIONS: Final[int] = 30
DEFAULT_NUM_QUESTIONS: Final[int] = 5
DEFAULT_REINFORCEMENT_QUESTIONS: Final[int] = 5
