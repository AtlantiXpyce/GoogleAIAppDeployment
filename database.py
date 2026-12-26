"""Persistencia local en SQLite para sesiones, intentos y registro de preguntas."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator

from config import DB_PATH, Dificultad, ModoTest
from grading import ResultadoTest, evaluate_quiz
from schemas import Pregunta


@dataclass(frozen=True)
class SessionRecord:
    """Registro de una sesión de estudio almacenada en SQLite."""

    id: int
    titulo: str
    apuntes_texto: str
    idioma: str
    fecha_creacion: str


@dataclass(frozen=True)
class SessionSummary:
    """Resumen de sesión con métricas agregadas para la vista de historial."""

    id: int
    titulo: str
    idioma: str
    fecha_creacion: str
    total_intentos: int
    ultima_fecha_intento: str | None
    ultima_puntuacion: float | None
    ultima_puntuacion_maxima: float | None
    mejor_porcentaje: float | None


@dataclass(frozen=True)
class AttemptRecord:
    """Registro de un intento de test (normal o de refuerzo)."""

    id: int
    session_id: int
    es_refuerzo: bool
    dificultad: Dificultad
    modo: ModoTest
    puntuacion: float
    puntuacion_maxima: float
    fecha: str


@dataclass(frozen=True)
class QuestionLogRecord:
    """Registro individual de una pregunta respondida en un intento."""

    id: int
    attempt_id: int
    tema: str
    pregunta: Pregunta
    respuesta_usuario: int | None
    es_correcta: bool


@contextmanager
def _get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Abre una conexión SQLite con claves foráneas activadas y transacción segura."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Crea las tablas necesarias si aún no existen."""
    with _get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                titulo TEXT NOT NULL,
                apuntes_texto TEXT NOT NULL,
                idioma TEXT NOT NULL,
                fecha_creacion TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                es_refuerzo INTEGER NOT NULL DEFAULT 0 CHECK (es_refuerzo IN (0, 1)),
                dificultad TEXT NOT NULL,
                modo TEXT NOT NULL,
                puntuacion REAL NOT NULL,
                puntuacion_maxima REAL NOT NULL,
                fecha TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS questions_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                attempt_id INTEGER NOT NULL,
                tema TEXT NOT NULL,
                pregunta_json TEXT NOT NULL,
                respuesta_usuario INTEGER,
                es_correcta INTEGER NOT NULL CHECK (es_correcta IN (0, 1)),
                FOREIGN KEY (attempt_id) REFERENCES attempts (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_attempts_session_id
                ON attempts (session_id);

            CREATE INDEX IF NOT EXISTS idx_questions_log_attempt_id
                ON questions_log (attempt_id);
            """
        )


def create_session(
    titulo: str,
    apuntes_texto: str,
    idioma: str,
    db_path: Path | str = DB_PATH,
) -> int:
    """Inserta una nueva sesión de apuntes y devuelve su ID."""
    clean_title = titulo.strip() or "Sesión sin título"
    clean_notes = apuntes_texto.strip()
    clean_lang = idioma.strip() or "es"
    if not clean_notes:
        raise ValueError("No se puede crear una sesión con apuntes vacíos.")

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO sessions (titulo, apuntes_texto, idioma, fecha_creacion)
            VALUES (?, ?, ?, ?)
            """,
            (clean_title, clean_notes, clean_lang, _now_iso()),
        )
        return int(cursor.lastrowid)


def save_attempt(
    session_id: int,
    es_refuerzo: bool,
    dificultad: Dificultad,
    modo: ModoTest,
    resultado: ResultadoTest,
    db_path: Path | str = DB_PATH,
) -> int:
    """Guarda un intento y todas sus preguntas en una única transacción."""
    if not resultado.detalles or resultado.puntuacion_maxima <= 0:
        raise ValueError("No se puede guardar un intento vacío en la base de datos.")

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO attempts (
                session_id,
                es_refuerzo,
                dificultad,
                modo,
                puntuacion,
                puntuacion_maxima,
                fecha
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                1 if es_refuerzo else 0,
                dificultad,
                modo,
                float(resultado.puntuacion),
                float(resultado.puntuacion_maxima),
                _now_iso(),
            ),
        )
        attempt_id = int(cursor.lastrowid)

        rows = [
            (
                attempt_id,
                detalle.pregunta.tema,
                detalle.pregunta.model_dump_json(),
                detalle.respuesta_usuario,
                1 if detalle.es_correcta else 0,
            )
            for detalle in resultado.detalles
        ]
        conn.executemany(
            """
            INSERT INTO questions_log (
                attempt_id,
                tema,
                pregunta_json,
                respuesta_usuario,
                es_correcta
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        return attempt_id


def get_session(
    session_id: int,
    db_path: Path | str = DB_PATH,
) -> SessionRecord | None:
    """Obtiene una sesión completa por su ID."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, titulo, apuntes_texto, idioma, fecha_creacion
            FROM sessions
            WHERE id = ?
            """,
            (session_id,),
        ).fetchone()

    if row is None:
        return None
    return SessionRecord(
        id=int(row["id"]),
        titulo=str(row["titulo"]),
        apuntes_texto=str(row["apuntes_texto"]),
        idioma=str(row["idioma"]),
        fecha_creacion=str(row["fecha_creacion"]),
    )


def list_sessions(db_path: Path | str = DB_PATH) -> list[SessionSummary]:
    """Lista las sesiones ordenadas de la más reciente a la más antigua."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                s.id,
                s.titulo,
                s.idioma,
                s.fecha_creacion,
                COUNT(a.id) AS total_intentos,
                MAX(a.fecha) AS ultima_fecha_intento,
                (
                    SELECT a2.puntuacion
                    FROM attempts a2
                    WHERE a2.session_id = s.id
                    ORDER BY a2.id DESC
                    LIMIT 1
                ) AS ultima_puntuacion,
                (
                    SELECT a2.puntuacion_maxima
                    FROM attempts a2
                    WHERE a2.session_id = s.id
                    ORDER BY a2.id DESC
                    LIMIT 1
                ) AS ultima_puntuacion_maxima,
                MAX(
                    CASE
                        WHEN a.puntuacion_maxima > 0
                        THEN (a.puntuacion / a.puntuacion_maxima) * 100.0
                        ELSE NULL
                    END
                ) AS mejor_porcentaje
            FROM sessions s
            LEFT JOIN attempts a ON a.session_id = s.id
            GROUP BY s.id
            ORDER BY COALESCE(MAX(a.fecha), s.fecha_creacion) DESC, s.id DESC
            """
        ).fetchall()

    return [
        SessionSummary(
            id=int(row["id"]),
            titulo=str(row["titulo"]),
            idioma=str(row["idioma"]),
            fecha_creacion=str(row["fecha_creacion"]),
            total_intentos=int(row["total_intentos"]),
            ultima_fecha_intento=(
                str(row["ultima_fecha_intento"])
                if row["ultima_fecha_intento"] is not None
                else None
            ),
            ultima_puntuacion=(
                float(row["ultima_puntuacion"])
                if row["ultima_puntuacion"] is not None
                else None
            ),
            ultima_puntuacion_maxima=(
                float(row["ultima_puntuacion_maxima"])
                if row["ultima_puntuacion_maxima"] is not None
                else None
            ),
            mejor_porcentaje=(
                round(float(row["mejor_porcentaje"]), 1)
                if row["mejor_porcentaje"] is not None
                else None
            ),
        )
        for row in rows
    ]


def _row_to_attempt(row: sqlite3.Row) -> AttemptRecord:
    return AttemptRecord(
        id=int(row["id"]),
        session_id=int(row["session_id"]),
        es_refuerzo=bool(row["es_refuerzo"]),
        dificultad=row["dificultad"],
        modo=row["modo"],
        puntuacion=float(row["puntuacion"]),
        puntuacion_maxima=float(row["puntuacion_maxima"]),
        fecha=str(row["fecha"]),
    )


def get_attempt(
    attempt_id: int,
    db_path: Path | str = DB_PATH,
) -> AttemptRecord | None:
    """Obtiene un intento por su ID."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                id,
                session_id,
                es_refuerzo,
                dificultad,
                modo,
                puntuacion,
                puntuacion_maxima,
                fecha
            FROM attempts
            WHERE id = ?
            """,
            (attempt_id,),
        ).fetchone()
    return _row_to_attempt(row) if row is not None else None


def list_attempts_for_session(
    session_id: int,
    db_path: Path | str = DB_PATH,
) -> list[AttemptRecord]:
    """Lista los intentos de una sesión (del más reciente al más antiguo)."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                session_id,
                es_refuerzo,
                dificultad,
                modo,
                puntuacion,
                puntuacion_maxima,
                fecha
            FROM attempts
            WHERE session_id = ?
            ORDER BY id DESC
            """,
            (session_id,),
        ).fetchall()
    return [_row_to_attempt(row) for row in rows]


def get_latest_attempt_for_session(
    session_id: int,
    db_path: Path | str = DB_PATH,
) -> AttemptRecord | None:
    """Devuelve el último intento registrado en una sesión."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                id,
                session_id,
                es_refuerzo,
                dificultad,
                modo,
                puntuacion,
                puntuacion_maxima,
                fecha
            FROM attempts
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
    return _row_to_attempt(row) if row is not None else None


def get_questions_for_attempt(
    attempt_id: int,
    db_path: Path | str = DB_PATH,
) -> list[QuestionLogRecord]:
    """Devuelve todas las preguntas registradas en un intento."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, attempt_id, tema, pregunta_json, respuesta_usuario, es_correcta
            FROM questions_log
            WHERE attempt_id = ?
            ORDER BY id ASC
            """,
            (attempt_id,),
        ).fetchall()

    return [
        QuestionLogRecord(
            id=int(row["id"]),
            attempt_id=int(row["attempt_id"]),
            tema=str(row["tema"]),
            pregunta=Pregunta.model_validate_json(str(row["pregunta_json"])),
            respuesta_usuario=(
                int(row["respuesta_usuario"])
                if row["respuesta_usuario"] is not None
                else None
            ),
            es_correcta=bool(row["es_correcta"]),
        )
        for row in rows
    ]


def get_previous_question_prompts(
    session_id: int,
    db_path: Path | str = DB_PATH,
) -> list[str]:
    """Obtiene los enunciados únicos de preguntas ya hechas en una sesión."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT q.pregunta_json
            FROM questions_log q
            INNER JOIN attempts a ON a.id = q.attempt_id
            WHERE a.session_id = ?
            ORDER BY q.id ASC
            """,
            (session_id,),
        ).fetchall()

    prompts: list[str] = []
    seen: set[str] = set()
    for row in rows:
        pregunta = Pregunta.model_validate_json(str(row["pregunta_json"]))
        normalized = " ".join(pregunta.pregunta.lower().split())
        if normalized not in seen:
            seen.add(normalized)
            prompts.append(pregunta.pregunta)
    return prompts


def reconstruct_result_from_attempt(
    attempt_id: int,
    db_path: Path | str = DB_PATH,
) -> tuple[AttemptRecord, ResultadoTest] | None:
    """Reconstruye el intento y su ResultadoTest desde SQLite para retomar repasos."""
    attempt = get_attempt(attempt_id, db_path=db_path)
    if attempt is None:
        return None

    question_logs = get_questions_for_attempt(attempt_id, db_path=db_path)
    if not question_logs:
        return None

    preguntas = [entry.pregunta for entry in question_logs]
    respuestas = [entry.respuesta_usuario for entry in question_logs]
    resultado = evaluate_quiz(
        preguntas=preguntas,
        respuestas_usuario=respuestas,
        modo=attempt.modo,
    )
    return attempt, resultado


def delete_session(
    session_id: int,
    db_path: Path | str = DB_PATH,
) -> None:
    """Elimina una sesión y en cascada todos sus intentos y preguntas."""
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
