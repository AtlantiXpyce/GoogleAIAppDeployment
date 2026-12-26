"""Servicio de integración con Ollama: chunking, prompts, reintentos y validación Pydantic."""

from __future__ import annotations

import math
import re
from typing import Callable, Sequence

import ollama
from pydantic import ValidationError

from config import (
    MAX_LLM_RETRIES,
    MAX_WORDS_PER_CHUNK,
    OLLAMA_OPTIONS,
    Dificultad,
)
from schemas import Pregunta, TestGenerado

ProgressCallback = Callable[[float, str], None]

_CONNECTION_ERROR_HINTS: tuple[str, ...] = (
    "connection refused",
    "failed to connect",
    "cannot connect",
    "connect error",
    "winerror 10061",
    "nodename nor servname",
    "network is unreachable",
    "actively refused",
)


class OllamaConnectionError(RuntimeError):
    """Error cuando no es posible comunicarse con el servidor local de Ollama."""


class LLMGenerationError(RuntimeError):
    """Error cuando la generación o validación Pydantic falla tras los reintentos."""


def _is_connection_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    cls_name = type(exc).__name__.lower()
    if "connect" in cls_name or "timeout" in cls_name:
        return True
    message = str(exc).lower()
    return any(hint in message for hint in _CONNECTION_ERROR_HINTS)


def _handle_ollama_exception(exc: Exception, model: str | None = None) -> None:
    if _is_connection_error(exc):
        raise OllamaConnectionError(
            "No se pudo conectar con Ollama en local. "
            "Asegúrate de que el servidor esté iniciado ejecutando: ollama serve"
        ) from exc

    if isinstance(exc, ollama.ResponseError):
        status = getattr(exc, "status_code", None)
        error_text = str(getattr(exc, "error", exc))
        if status == 404 or "not found" in error_text.lower():
            model_hint = f" ({model})" if model else ""
            raise LLMGenerationError(
                f"El modelo seleccionado{model_hint} no está descargado en Ollama. "
                f"Ejecuta: ollama pull {model or '<modelo>'}"
            ) from exc
        raise LLMGenerationError(f"Error de respuesta de Ollama: {error_text}") from exc

    raise LLMGenerationError(f"Error inesperado al consultar Ollama: {exc}") from exc


def _extract_attr_or_key(obj: object, *keys: str) -> object | None:
    for key in keys:
        if isinstance(obj, dict) and key in obj and obj[key] is not None:
            return obj[key]
        if hasattr(obj, key):
            value = getattr(obj, key)
            if value is not None:
                return value
    return None


def _extract_message_content(response: object) -> str:
    message = _extract_attr_or_key(response, "message")
    if message is None:
        return ""
    content = _extract_attr_or_key(message, "content")
    return str(content).strip() if content is not None else ""


def list_local_models() -> list[str]:
    """Lista los modelos locales instalados en Ollama (compatible con dicts y objetos)."""
    try:
        response = ollama.list()
    except Exception as exc:
        _handle_ollama_exception(exc)

    raw_models = _extract_attr_or_key(response, "models")
    if not isinstance(raw_models, list):
        return []

    models: list[str] = []
    seen: set[str] = set()
    for item in raw_models:
        model_name = _extract_attr_or_key(item, "model", "name")
        if model_name is None:
            continue
        cleaned = str(model_name).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            models.append(cleaned)

    models.sort(key=str.lower)
    return models


def count_words(text: str) -> int:
    """Cuenta palabras aproximadas en un texto."""
    return len(text.split())


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _split_paragraphs_preserving_code(text: str) -> list[str]:
    """Divide el texto por saltos de párrafo (\\n\\n) sin partir bloques ```...```."""
    lines = text.strip().splitlines()
    paragraphs: list[str] = []
    buffer: list[str] = []
    in_code_fence = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence and stripped == "":
            if buffer:
                paragraph = "\n".join(buffer).strip()
                if paragraph:
                    paragraphs.append(paragraph)
                buffer = []
            continue

        buffer.append(line)

    if buffer:
        paragraph = "\n".join(buffer).strip()
        if paragraph:
            paragraphs.append(paragraph)

    return paragraphs


def _split_oversized_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Fallback para dividir un único párrafo que supere max_words."""
    words = paragraph.split()
    if len(words) <= max_words:
        return [paragraph]

    parts: list[str] = []
    for start in range(0, len(words), max_words):
        part = " ".join(words[start : start + max_words]).strip()
        if part:
            parts.append(part)
    return parts


def split_into_chunks(
    text: str,
    max_words: int = MAX_WORDS_PER_CHUNK,
) -> list[str]:
    """Trocea apuntes largos respetando saltos de párrafo (\\n\\n)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if count_words(cleaned) <= max_words:
        return [cleaned]

    paragraphs = _split_paragraphs_preserving_code(cleaned)
    normalized_paragraphs: list[str] = []
    for paragraph in paragraphs:
        if count_words(paragraph) > max_words:
            normalized_paragraphs.extend(_split_oversized_paragraph(paragraph, max_words))
        else:
            normalized_paragraphs.append(paragraph)

    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for paragraph in normalized_paragraphs:
        para_words = count_words(paragraph)
        if current_parts and current_words + para_words > max_words:
            chunks.append("\n\n".join(current_parts))
            current_parts = [paragraph]
            current_words = para_words
        else:
            current_parts.append(paragraph)
            current_words += para_words

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def _allocate_questions_proportionally(
    chunks: Sequence[str],
    total_questions: int,
) -> list[int]:
    """Reparte preguntas proporcionalmente entre bloques (método del resto mayor)."""
    num_chunks = len(chunks)
    if num_chunks == 0 or total_questions <= 0:
        return []
    if num_chunks == 1:
        return [total_questions]

    word_counts = [max(1, count_words(chunk)) for chunk in chunks]
    total_words = sum(word_counts)

    exact_quotas = [(wc / total_words) * total_questions for wc in word_counts]
    allocations = [int(math.floor(q)) for q in exact_quotas]
    remainder = total_questions - sum(allocations)

    ranked_indices = sorted(
        range(num_chunks),
        key=lambda i: (exact_quotas[i] - allocations[i], word_counts[i]),
        reverse=True,
    )
    for idx in ranked_indices[:remainder]:
        allocations[idx] += 1

    return allocations


def _paragraph_matches_quote(paragraph: str, quote: str) -> bool:
    """Comprueba si un párrafo contiene la cita literal o una coincidencia muy cercana."""
    norm_para = _normalize_text(paragraph)
    norm_quote = _normalize_text(quote)
    if not norm_para or not norm_quote:
        return False

    if norm_quote in norm_para or norm_para in norm_quote:
        return True

    # Coincidencia aproximada por solapamiento de tokens significativos
    quote_tokens = {tok for tok in re.findall(r"\w+", norm_quote) if len(tok) >= 4}
    if len(quote_tokens) < 3:
        return False
    para_tokens = {tok for tok in re.findall(r"\w+", norm_para) if len(tok) >= 4}
    overlap = len(quote_tokens & para_tokens) / len(quote_tokens)
    return overlap >= 0.70


def extract_relevant_context(
    notes_text: str,
    quotes: Sequence[str],
    max_words: int = MAX_WORDS_PER_CHUNK,
    neighbor_window: int = 1,
) -> str:
    """Extrae párrafos alrededor de cada cita si los apuntes superan max_words."""
    cleaned_notes = notes_text.strip()
    if count_words(cleaned_notes) <= max_words:
        return cleaned_notes

    paragraphs = _split_paragraphs_preserving_code(cleaned_notes)
    clean_quotes = [q.strip() for q in quotes if q and q.strip()]

    matched_indices: set[int] = set()
    for quote in clean_quotes:
        for idx, paragraph in enumerate(paragraphs):
            if _paragraph_matches_quote(paragraph, quote):
                start = max(0, idx - neighbor_window)
                end = min(len(paragraphs) - 1, idx + neighbor_window)
                for neighbor_idx in range(start, end + 1):
                    matched_indices.add(neighbor_idx)

    selected_paragraphs: list[str] = []
    used_words = 0

    quotes_section = ""
    if clean_quotes:
        unique_quotes = list(dict.fromkeys(clean_quotes))
        bullets = "\n".join(f'- "{q}"' for q in unique_quotes)
        quotes_section = f"### Citas literales de referencia\n{bullets}"
        used_words += count_words(quotes_section)

    for idx in sorted(matched_indices):
        paragraph = paragraphs[idx]
        para_words = count_words(paragraph)
        if selected_paragraphs and used_words + para_words > max_words:
            break
        selected_paragraphs.append(paragraph)
        used_words += para_words

    parts: list[str] = []
    if selected_paragraphs:
        parts.append("### Fragmentos relevantes de los apuntes\n" + "\n\n".join(selected_paragraphs))
    if quotes_section:
        parts.append(quotes_section)

    if not parts:
        # Si no coincidió ninguna cita exacta, devolver el primer bloque útil.
        fallback_chunks = split_into_chunks(cleaned_notes, max_words=max_words)
        return fallback_chunks[0] if fallback_chunks else cleaned_notes

    return "\n\n".join(parts)


def _difficulty_guidelines(dificultad: Dificultad) -> str:
    if dificultad == "Fácil":
        return (
            "Dificultad FÁCIL: pregunta definiciones explícitas, términos clave o datos "
            "literales que aparezcan directamente en los apuntes."
        )
    if dificultad == "Media":
        return (
            "Dificultad MEDIA: evalúa comprensión, comparación entre conceptos o "
            "relaciones causa-efecto explicadas en los apuntes."
        )
    return (
        "Dificultad DIFÍCIL: plantea aplicación práctica, casos límite o distractores "
        "muy plausibles que puedan deducirse exclusivamente a partir de los apuntes."
    )


def _build_quiz_system_prompt() -> str:
    return (
        "Eres un profesor experto en evaluación académica rigurosa.\n"
        "Debes generar un cuestionario de opción múltiple en formato JSON estricto "
        "que cumpla exactamente el esquema solicitado.\n\n"
        "REGLAS OBLIGATORIAS:\n"
        "1. IDIOMA: Detecta automáticamente el idioma de los apuntes (por ejemplo, español o inglés) "
        "y escribe TODOS los campos ('tema', 'pregunta', 'opciones', 'explicacion', "
        "'aviso_contenido') en ese MISMO idioma.\n"
        "2. FIDELIDAD ESTRICTA: Usa ÚNICAMENTE información contenida en los apuntes proporcionados. "
        "Está TERMINANTEMENTE PROHIBIDO usar conocimiento externo, suponer datos no escritos o inventar.\n"
        "3. CITA LITERAL: Cada pregunta debe incluir 'cita_apuntes' con una frase literal exacta "
        "copiada de los apuntes que respalde la respuesta correcta.\n"
        "4. FORMATO DE PREGUNTA Y EXPLICACIÓN: Puedes usar Markdown, bloques de código ```python "
        "y fórmulas LaTeX ($...$ o $$...$$) cuando el apunte lo requiera.\n"
        "5. FORMATO DE OPCIONES: 'opciones' debe tener SIEMPRE exactamente 4 strings distintos, "
        "en una sola línea cada uno. PROHIBIDO usar bloques de código multilínea (```) o saltos de línea "
        "dentro de las opciones (usa solo texto breve o código inline `...`). "
        "NUNCA incluyas 'Dejar en blanco' ni equivalentes como opción.\n"
        "6. INDICE CORRECTA: 'indice_correcta' debe ser un entero entre 0 y 3 que apunte exactamente "
        "a la respuesta correcta en 'opciones'.\n"
        "7. TEXTOS CORTOS O INSUFICIENTES: Si los apuntes no contienen suficiente materia para generar "
        "el número solicitado de preguntas sin inventar ni repetir, genera SOLO las preguntas válidas "
        "posibles y explica brevemente el motivo en 'aviso_contenido' (en el idioma de los apuntes). "
        "Si no es posible generar ninguna pregunta válida sin inventar, devuelve 'preguntas': [] y un "
        "'aviso_contenido' amigable."
    )


def _build_quiz_user_prompt(
    notes_chunk: str,
    num_questions: int,
    dificultad: Dificultad,
    existing_topics: Sequence[str],
    weak_topics: Sequence[str] | None,
    previous_questions: Sequence[str] | None,
    chunk_index: int | None = None,
    total_chunks: int | None = None,
) -> str:
    sections: list[str] = [
        f"Genera hasta {num_questions} preguntas de opción múltiple (4 opciones cada una).",
        _difficulty_guidelines(dificultad),
    ]

    if chunk_index is not None and total_chunks is not None and total_chunks > 1:
        sections.append(
            f"Este texto corresponde al bloque {chunk_index} de {total_chunks} de unos apuntes largos. "
            "Céntrate en el contenido de este bloque."
        )

    if weak_topics:
        topics_list = "\n".join(f"- {topic}" for topic in weak_topics)
        sections.append(
            "TEST DE REFUERZO: Genera preguntas ÚNICAMENTE sobre los siguientes temas flojos "
            "y usa EXACTAMENTE estos nombres en el campo 'tema':\n" + topics_list
        )
    elif existing_topics:
        topics_list = ", ".join(existing_topics)
        sections.append(
            "CONSISTENCIA DE TEMAS: Si una pregunta encaja en alguno de los temas ya detectados "
            f"en bloques anteriores, reutiliza exactamente su nombre: {topics_list}. "
            "Solo crea un nombre nuevo si trata un tema claramente distinto."
        )

    if previous_questions:
        previous_list = "\n".join(f"- {prompt}" for prompt in previous_questions)
        sections.append(
            "NO REPETIR PREGUNTAS: Está prohibido repetir o reformular superficialmente "
            "cualquiera de estos enunciados ya realizados en la sesión:\n" + previous_list
        )

    sections.append(f"### APUNTES\n\"\"\"\n{notes_chunk}\n\"\"\"")
    return "\n\n".join(sections)


def _call_ollama_structured_quiz(
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = MAX_LLM_RETRIES,
) -> TestGenerado:
    """Llama a Ollama con esquema JSON Pydantic y reintenta hasta max_retries veces."""
    schema = TestGenerado.model_json_schema()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    last_error: str = ""
    total_attempts = 1 + max(0, max_retries)

    for attempt in range(1, total_attempts + 1):
        try:
            response = ollama.chat(
                model=model,
                messages=messages,
                format=schema,
                options=dict(OLLAMA_OPTIONS),
            )
        except Exception as exc:
            _handle_ollama_exception(exc, model=model)

        raw_content = _extract_message_content(response)
        if not raw_content:
            last_error = "El modelo devolvió una respuesta vacía."
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tu respuesta anterior estaba vacía. "
                        "Devuelve únicamente un JSON válido que cumpla el esquema."
                    ),
                }
            )
            continue

        try:
            return TestGenerado.model_validate_json(raw_content)
        except ValidationError as exc:
            last_error = str(exc)
            if attempt < total_attempts:
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "La salida anterior no pasó la validación Pydantic.\n"
                            f"Errores detectados:\n{last_error}\n\n"
                            "Corrige todos los errores y devuelve únicamente el JSON válido. "
                            "Recuerda: exactamente 4 opciones distintas de una sola línea "
                            "(sin bloques ``` ni saltos de línea), 'indice_correcta' entre 0 y 3, "
                            "y todos los campos requeridos completos."
                        ),
                    }
                )

    raise LLMGenerationError(
        f"No se pudo obtener un test válido tras {total_attempts} intentos. "
        f"Último error de validación: {last_error}"
    )


def _merge_warnings(warnings: Sequence[str]) -> str | None:
    unique: list[str] = []
    seen: set[str] = set()
    for warning in warnings:
        cleaned = warning.strip()
        if not cleaned:
            continue
        key = _normalize_text(cleaned)
        if key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return "\n\n".join(unique) if unique else None


def _build_short_content_fallback_warning(
    idioma: str,
    generated_count: int,
    requested_count: int,
) -> str:
    is_english = idioma.lower().startswith("en")
    if generated_count == 0:
        if is_english:
            return (
                "Your notes do not contain enough distinct information to generate "
                "valid questions without inventing content. Try adding more detailed notes."
            )
        return (
            "Tus apuntes no contienen suficiente información para generar preguntas válidas "
            "sin inventar contenido. Prueba a añadir más detalle o más contexto."
        )
    if is_english:
        return (
            f"Only {generated_count} of the {requested_count} requested questions could be "
            "generated strictly from your notes without inventing or repeating."
        )
    return (
        f"Solo se pudieron generar {generated_count} de las {requested_count} preguntas "
        "solicitadas basándose estrictamente en tus apuntes sin inventar ni repetir."
    )


def generate_quiz(
    model: str,
    notes_text: str,
    num_questions: int,
    dificultad: Dificultad,
    weak_topics: Sequence[str] | None = None,
    previous_questions: Sequence[str] | None = None,
    relevant_quotes: Sequence[str] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> TestGenerado:
    """Genera un test (normal o de refuerzo) con chunking automático y validación Pydantic."""
    cleaned_notes = notes_text.strip()
    if not cleaned_notes:
        return TestGenerado(
            idioma="es",
            aviso_contenido="No se proporcionaron apuntes para generar preguntas.",
            preguntas=[],
        )

    effective_notes = cleaned_notes
    if (
        weak_topics
        and relevant_quotes
        and count_words(cleaned_notes) > MAX_WORDS_PER_CHUNK
    ):
        effective_notes = extract_relevant_context(
            notes_text=cleaned_notes,
            quotes=relevant_quotes,
            max_words=MAX_WORDS_PER_CHUNK,
        )

    chunks = split_into_chunks(effective_notes, max_words=MAX_WORDS_PER_CHUNK)
    allocations = _allocate_questions_proportionally(chunks, num_questions)
    active_chunks = [
        (chunk, count) for chunk, count in zip(chunks, allocations) if count > 0
    ]

    if not active_chunks:
        return TestGenerado(
            idioma="es",
            aviso_contenido="No hay bloques de contenido suficientes para generar preguntas.",
            preguntas=[],
        )

    system_prompt = _build_quiz_system_prompt()
    total_active = len(active_chunks)

    detected_language = ""
    all_questions: list[Pregunta] = []
    warnings: list[str] = []
    seen_topics: list[str] = []
    seen_topics_norm: set[str] = set()

    forbidden_prompts: list[str] = list(previous_questions) if previous_questions else []
    seen_prompts_norm: set[str] = {_normalize_text(p) for p in forbidden_prompts if p.strip()}

    for idx, (chunk_text, chunk_q_count) in enumerate(active_chunks, start=1):
        if progress_callback is not None:
            progress_callback(
                (idx - 1) / total_active,
                f"Generando bloque {idx} de {total_active} ({chunk_q_count} preguntas)...",
            )

        user_prompt = _build_quiz_user_prompt(
            notes_chunk=chunk_text,
            num_questions=chunk_q_count,
            dificultad=dificultad,
            existing_topics=seen_topics,
            weak_topics=weak_topics,
            previous_questions=forbidden_prompts if forbidden_prompts else None,
            chunk_index=idx if total_active > 1 else None,
            total_chunks=total_active if total_active > 1 else None,
        )

        chunk_result = _call_ollama_structured_quiz(
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        if not detected_language and chunk_result.idioma:
            detected_language = chunk_result.idioma
        if chunk_result.aviso_contenido:
            warnings.append(chunk_result.aviso_contenido)

        accepted_in_chunk = 0
        for pregunta in chunk_result.preguntas:
            # El modelo puede devolver más preguntas de las solicitadas.
            if accepted_in_chunk >= chunk_q_count:
                break
            norm_prompt = _normalize_text(pregunta.pregunta)
            if norm_prompt in seen_prompts_norm:
                continue
            seen_prompts_norm.add(norm_prompt)
            forbidden_prompts.append(pregunta.pregunta)
            all_questions.append(pregunta)
            accepted_in_chunk += 1

            norm_topic = _normalize_text(pregunta.tema)
            if norm_topic not in seen_topics_norm:
                seen_topics_norm.add(norm_topic)
                seen_topics.append(pregunta.tema)

    if progress_callback is not None:
        progress_callback(1.0, "Preguntas generadas y validadas.")

    final_language = detected_language or "es"
    if len(all_questions) < num_questions and not warnings:
        warnings.append(
            _build_short_content_fallback_warning(
                idioma=final_language,
                generated_count=len(all_questions),
                requested_count=num_questions,
            )
        )

    return TestGenerado(
        idioma=final_language,
        aviso_contenido=_merge_warnings(warnings),
        preguntas=all_questions,
    )


def generate_weak_topics_explanation(
    model: str,
    notes_text: str,
    weak_topics: Sequence[str],
    relevant_quotes: Sequence[str],
    idioma: str = "es",
) -> str:
    """Genera una mini-guía enfocada en los temas flojos en Markdown directo (sin JSON)."""
    if not weak_topics:
        return ""

    context_text = extract_relevant_context(
        notes_text=notes_text,
        quotes=relevant_quotes,
        max_words=MAX_WORDS_PER_CHUNK,
    )

    topics_bullets = "\n".join(f"- {topic}" for topic in weak_topics)

    system_prompt = (
        "Eres un tutor académico claro, preciso y pedagógico.\n"
        "Responde SIEMPRE en Markdown directo (NUNCA envuelvas toda la respuesta en JSON).\n"
        f"Escribe toda la explicación en el mismo idioma de los apuntes (código detectado: '{idioma}').\n"
        "Usa ÚNICAMENTE la información de los apuntes o fragmentos proporcionados; "
        "no inventes conceptos externos.\n"
        "Cuando corresponda, conserva el código usando bloques ```python y las fórmulas "
        "matemáticas usando LaTeX ($...$ o $$...$$)."
    )

    user_prompt = (
        "El estudiante necesita reforzar los siguientes temas flojos (< 70 % de aciertos):\n"
        f"{topics_bullets}\n\n"
        "Con base ESTRICTA en el siguiente material de estudio, redacta una guía breve y "
        "enfocada que incluya para cada tema flojo:\n"
        "1. Explicación clara de los conceptos clave.\n"
        "2. Distinciones importantes, relaciones o ejemplos/fórmulas presentes en el apunte.\n"
        "3. Una breve cita o referencia directa al apunte.\n"
        "4. Un consejo rápido para no confundirse en el próximo test.\n\n"
        f"### MATERIAL DE ESTUDIO\n\"\"\"\n{context_text}\n\"\"\""
    )

    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options=dict(OLLAMA_OPTIONS),
        )
    except Exception as exc:
        _handle_ollama_exception(exc, model=model)

    content = _extract_message_content(response)
    if not content:
        raise LLMGenerationError(
            "Ollama devolvió una explicación vacía. Inténtalo de nuevo."
        )
    return content
