"""Lógica pura de barajado, corrección y detección de temas flojos."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal, Sequence

from config import (
    BLANK_OPTION_LABEL,
    EXAM_WRONG_PENALTY,
    WEAK_TOPIC_THRESHOLD,
    ModoTest,
)
from schemas import Pregunta

EstadoPregunta = Literal["correcta", "fallada", "en_blanco"]


@dataclass(frozen=True)
class ResultadoPregunta:
    """Detalle de corrección de una pregunta individual."""

    index: int
    pregunta: Pregunta
    respuesta_usuario: int | None
    estado: EstadoPregunta
    es_correcta: bool
    puntos: float


@dataclass(frozen=True)
class ResumenTema:
    """Estadísticas agregadas por tema."""

    tema: str
    aciertos: int
    fallos: int
    en_blanco: int
    total: int
    porcentaje: float
    es_flojo: bool

    @property
    def porcentaje_display(self) -> float:
        """Porcentaje en escala 0-100 redondeado a 1 decimal."""
        return round(self.porcentaje * 100.0, 1)


@dataclass(frozen=True)
class ResultadoTest:
    """Resultado consolidado de un intento de test."""

    modo: ModoTest
    puntuacion: float
    puntuacion_bruta: float
    puntuacion_maxima: float
    aciertos: int
    fallos: int
    en_blanco: int
    porcentaje_nota: float
    detalles: list[ResultadoPregunta]
    resumen_temas: list[ResumenTema]
    temas_flojos: list[ResumenTema]


def shuffle_question_options(
    pregunta: Pregunta,
    rng: random.Random | None = None,
) -> Pregunta:
    """Baraja las 4 opciones de una pregunta y actualiza 'indice_correcta'."""
    generator = rng if rng is not None else random.Random()
    correct_text = pregunta.opciones[pregunta.indice_correcta]

    indices = list(range(len(pregunta.opciones)))
    generator.shuffle(indices)

    shuffled_options = [pregunta.opciones[i] for i in indices]
    new_correct_index = shuffled_options.index(correct_text)

    return pregunta.model_copy(
        update={
            "opciones": shuffled_options,
            "indice_correcta": new_correct_index,
        }
    )


def shuffle_quiz_options(
    preguntas: Sequence[Pregunta],
    rng: random.Random | None = None,
) -> list[Pregunta]:
    """Devuelve nuevas instancias de las preguntas con sus opciones barajadas."""
    generator = rng if rng is not None else random.Random()
    return [shuffle_question_options(p, rng=generator) for p in preguntas]


def resolve_selected_index(
    selected_label: str | None,
    opciones: Sequence[str],
    modo: ModoTest,
) -> int | None:
    """Convierte la selección de st.radio al índice 0-3 o None (en blanco)."""
    if selected_label is None:
        return None
    if modo == "Examen" and selected_label == BLANK_OPTION_LABEL:
        return None
    try:
        return list(opciones).index(selected_label)
    except ValueError:
        return None


def calculate_topic_summaries(
    entries: Sequence[tuple[str, bool, bool]],
    threshold: float = WEAK_TOPIC_THRESHOLD,
) -> list[ResumenTema]:
    """Calcula el rendimiento por tema y ordena de menor a mayor porcentaje.

    Cada tupla en 'entries' tiene el formato: (tema, es_correcta, es_en_blanco).
    Tanto fallos como preguntas en blanco cuentan como no acertadas.
    """
    buckets: dict[str, dict[str, object]] = {}

    for tema, es_correcta, es_en_blanco in entries:
        display_name = tema.strip() or "General"
        key = " ".join(display_name.lower().split())
        if key not in buckets:
            buckets[key] = {
                "tema": display_name,
                "aciertos": 0,
                "fallos": 0,
                "en_blanco": 0,
                "total": 0,
            }
        bucket = buckets[key]
        bucket["total"] = int(bucket["total"]) + 1
        if es_correcta:
            bucket["aciertos"] = int(bucket["aciertos"]) + 1
        elif es_en_blanco:
            bucket["en_blanco"] = int(bucket["en_blanco"]) + 1
        else:
            bucket["fallos"] = int(bucket["fallos"]) + 1

    summaries: list[ResumenTema] = []
    for bucket in buckets.values():
        total = int(bucket["total"])
        aciertos = int(bucket["aciertos"])
        fallos = int(bucket["fallos"])
        en_blanco = int(bucket["en_blanco"])
        ratio = aciertos / total if total > 0 else 0.0
        # Margen 1e-9 para evitar falsos positivos por precisión en coma flotante.
        is_weak = (ratio + 1e-9) < threshold

        summaries.append(
            ResumenTema(
                tema=str(bucket["tema"]),
                aciertos=aciertos,
                fallos=fallos,
                en_blanco=en_blanco,
                total=total,
                porcentaje=ratio,
                es_flojo=is_weak,
            )
        )

    summaries.sort(key=lambda item: (item.porcentaje, item.tema.lower()))
    return summaries


def evaluate_quiz(
    preguntas: Sequence[Pregunta],
    respuestas_usuario: Sequence[int | None],
    modo: ModoTest,
    threshold: float = WEAK_TOPIC_THRESHOLD,
) -> ResultadoTest:
    """Corrige un test completo según el modo ('Práctica' o 'Examen')."""
    if not preguntas:
        raise ValueError("No hay preguntas para corregir.")
    if len(preguntas) != len(respuestas_usuario):
        raise ValueError(
            "La cantidad de respuestas no coincide con la cantidad de preguntas."
        )

    if modo == "Práctica":
        unanswered = [
            idx + 1 for idx, ans in enumerate(respuestas_usuario) if ans is None
        ]
        if unanswered:
            list_str = ", ".join(str(n) for n in unanswered)
            raise ValueError(
                f"En modo Práctica todas las preguntas son obligatorias. "
                f"Faltan por responder: {list_str}."
            )

    detalles: list[ResultadoPregunta] = []
    topic_entries: list[tuple[str, bool, bool]] = []
    aciertos = 0
    fallos = 0
    en_blanco = 0
    raw_score = 0.0

    for idx, (pregunta, respuesta) in enumerate(zip(preguntas, respuestas_usuario)):
        if respuesta is not None and not (0 <= respuesta < len(pregunta.opciones)):
            raise ValueError(
                f"Respuesta inválida ({respuesta}) en la pregunta {idx + 1}."
            )

        if respuesta is None:
            estado: EstadoPregunta = "en_blanco"
            es_correcta = False
            puntos = 0.0
            en_blanco += 1
        elif respuesta == pregunta.indice_correcta:
            estado = "correcta"
            es_correcta = True
            puntos = 1.0
            aciertos += 1
        else:
            estado = "fallada"
            es_correcta = False
            puntos = -EXAM_WRONG_PENALTY if modo == "Examen" else 0.0
            fallos += 1

        raw_score += puntos
        detalles.append(
            ResultadoPregunta(
                index=idx,
                pregunta=pregunta,
                respuesta_usuario=respuesta,
                estado=estado,
                es_correcta=es_correcta,
                puntos=round(puntos, 4),
            )
        )
        topic_entries.append((pregunta.tema, es_correcta, estado == "en_blanco"))

    puntuacion_maxima = float(len(preguntas))
    puntuacion_final = round(max(0.0, raw_score), 2)
    porcentaje_nota = (
        round((puntuacion_final / puntuacion_maxima) * 100.0, 1)
        if puntuacion_maxima > 0
        else 0.0
    )

    resumen_temas = calculate_topic_summaries(topic_entries, threshold=threshold)
    temas_flojos = [tema for tema in resumen_temas if tema.es_flojo]

    return ResultadoTest(
        modo=modo,
        puntuacion=puntuacion_final,
        puntuacion_bruta=round(raw_score, 4),
        puntuacion_maxima=puntuacion_maxima,
        aciertos=aciertos,
        fallos=fallos,
        en_blanco=en_blanco,
        porcentaje_nota=porcentaje_nota,
        detalles=detalles,
        resumen_temas=resumen_temas,
        temas_flojos=temas_flojos,
    )
