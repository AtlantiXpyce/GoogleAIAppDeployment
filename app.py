"""Interfaz web local en Streamlit para estudio, evaluación y repaso dirigido."""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

import streamlit as st

from config import (
    BLANK_OPTION_LABEL,
    DEFAULT_MODEL,
    DEFAULT_NUM_QUESTIONS,
    DEFAULT_REINFORCEMENT_QUESTIONS,
    DIFFICULTY_LEVELS,
    MAX_QUESTIONS,
    MAX_WORDS_PER_CHUNK,
    MIN_QUESTIONS,
    TEST_MODES,
    WEAK_TOPIC_THRESHOLD,
    Dificultad,
    ModoTest,
    VistaApp,
)
from database import (
    create_session,
    delete_session,
    get_previous_question_prompts,
    get_session,
    init_db,
    list_attempts_for_session,
    list_sessions,
    reconstruct_result_from_attempt,
    save_attempt,
)
from grading import (
    ResultadoTest,
    evaluate_quiz,
    resolve_selected_index,
    shuffle_quiz_options,
)
from llm_service import (
    LLMGenerationError,
    OllamaConnectionError,
    count_words,
    generate_quiz,
    generate_weak_topics_explanation,
    list_local_models,
)
from schemas import Pregunta

st.set_page_config(
    page_title="Estudio Local con IA",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    """Inicializa las claves requeridas en st.session_state."""
    defaults: dict[str, object] = {
        "vista": "nuevo_test",
        "selected_model": None,
        "session_id": None,
        "session_title": "",
        "apuntes_texto": "",
        "idioma": "es",
        "test_preguntas": [],
        "test_dificultad": "Media",
        "test_modo": "Práctica",
        "test_es_refuerzo": False,
        "test_aviso_contenido": None,
        "test_nonce": 0,
        "resultado_actual": None,
        "attempt_id_actual": None,
        "guia_repaso_md": None,
        "guia_repaso_attempt_id": None,
        "confirm_delete_session_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _go_to(vista: VistaApp) -> None:
    """Cambia la vista activa controlada por estado."""
    st.session_state["vista"] = vista
    st.rerun()


def _fmt_score(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.2f}"


def _fmt_date(iso_str: str | None) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str)
        return dt.strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return iso_str


def _build_default_title(notes: str) -> str:
    first_line = next(
        (line.strip().lstrip("#").strip() for line in notes.splitlines() if line.strip()),
        "",
    )
    if first_line:
        clean = " ".join(first_line.split())
        if len(clean) > 55:
            clean = clean[:52].rstrip() + "..."
        return clean
    return f"Sesión {datetime.now().strftime('%d/%m/%Y %H:%M')}"


def _collect_weak_topic_quotes(resultado: ResultadoTest) -> list[str]:
    weak_keys = {
        " ".join(topic.tema.lower().split()) for topic in resultado.temas_flojos
    }
    quotes: list[str] = []
    seen: set[str] = set()
    for detalle in resultado.detalles:
        topic_key = " ".join(detalle.pregunta.tema.lower().split())
        if topic_key not in weak_keys:
            continue
        quote = detalle.pregunta.cita_apuntes.strip()
        quote_key = " ".join(quote.lower().split())
        if quote and quote_key not in seen:
            seen.add(quote_key)
            quotes.append(quote)
    return quotes


def _render_sidebar() -> tuple[str | None, bool]:
    """Dibuja la barra lateral con selector de modelo Ollama y navegación por estado."""
    with st.sidebar:
        st.title("📚 Estudio Local")
        st.caption("Cuestionarios, corrección y repaso dirigido con Ollama.")

        st.divider()
        st.subheader("Navegación")

        current_view: VistaApp = st.session_state["vista"]
        has_active_test = bool(st.session_state["test_preguntas"])
        has_results = st.session_state["resultado_actual"] is not None

        nav_items: list[tuple[VistaApp, str, bool]] = [
            ("nuevo_test", "📝 Nuevo test", False),
            ("test_activo", "✍️ Test activo", not has_active_test),
            ("resultados_repaso", "📊 Resultados y repaso", not has_results),
            ("historial", "🗂️ Historial", False),
        ]

        for view_id, label, disabled in nav_items:
            btn_type = "primary" if current_view == view_id else "secondary"
            if st.button(
                label,
                key=f"nav_{view_id}",
                type=btn_type,
                disabled=disabled,
                use_container_width=True,
            ):
                _go_to(view_id)

        st.divider()
        st.subheader("Modelo local (Ollama)")

        if st.button("🔄 Actualizar modelos", use_container_width=True):
            st.rerun()

        available_models: list[str] = []
        ollama_ok = False
        try:
            available_models = list_local_models()
            ollama_ok = True
        except OllamaConnectionError as exc:
            st.error(str(exc))
            st.info("Ejecuta `ollama serve` en una terminal y pulsa **Actualizar modelos**.")
        except LLMGenerationError as exc:
            st.error(str(exc))

        selected_model: str | None = None
        if ollama_ok:
            if not available_models:
                st.warning(
                    "Ollama está activo, pero no tienes modelos descargados.\n\n"
                    f"Ejecuta: `ollama pull {DEFAULT_MODEL}`"
                )
            else:
                previous_choice = st.session_state.get("selected_model")
                if previous_choice in available_models:
                    default_index = available_models.index(previous_choice)
                elif DEFAULT_MODEL in available_models:
                    default_index = available_models.index(DEFAULT_MODEL)
                else:
                    default_index = 0

                selected_model = st.selectbox(
                    "Selecciona modelo",
                    options=available_models,
                    index=default_index,
                    key="sidebar_model_selectbox",
                )
                st.session_state["selected_model"] = selected_model

        return selected_model, ollama_ok


def _render_nuevo_test(selected_model: str | None) -> None:
    st.header("Crear nuevo test desde tus apuntes")
    st.write(
        "Pega tus apuntes en **español o inglés** (incluyendo código Python y fórmulas LaTeX). "
        "Todas las preguntas se generan estrictamente a partir del texto proporcionado."
    )

    titulo_input = st.text_input(
        "Título de la sesión (opcional)",
        placeholder="Ej.: Tema 3 — Árboles binarios y complejidad",
        key="input_session_title",
    )

    apuntes_input = st.text_area(
        "Apuntes",
        height=300,
        placeholder="Pega aquí tus apuntes en texto plano, Markdown, código ```python o LaTeX ($...$ / $$...$$)...",
        key="input_notes_text",
    )

    word_count = count_words(apuntes_input) if apuntes_input.strip() else 0
    if word_count > 0:
        if word_count > MAX_WORDS_PER_CHUNK:
            st.info(
                f"📊 {word_count} palabras detectadas. Como supera {MAX_WORDS_PER_CHUNK}, "
                "los apuntes se dividirán automáticamente por párrafos manteniendo la consistencia de temas."
            )
        else:
            st.caption(f"Palabras detectadas: {word_count}")

    col1, col2, col3 = st.columns(3)
    with col1:
        num_questions = int(
            st.number_input(
                "Número de preguntas",
                min_value=MIN_QUESTIONS,
                max_value=MAX_QUESTIONS,
                value=DEFAULT_NUM_QUESTIONS,
                step=1,
                key="input_num_questions",
            )
        )
    with col2:
        dificultad: Dificultad = st.selectbox(
            "Dificultad",
            options=DIFFICULTY_LEVELS,
            index=1,
            key="input_dificultad",
        )
    with col3:
        modo: ModoTest = st.radio(
            "Modo de test",
            options=TEST_MODES,
            index=0,
            horizontal=True,
            key="input_modo",
        )

    if modo == "Práctica":
        st.caption("**Modo Práctica:** todas las preguntas obligatorias · Acierto +1 · Fallo 0.")
    else:
        st.caption(
            "**Modo Examen:** permite dejar en blanco · Acierto +1 · Fallo -1/3 · En blanco 0 (mínimo total 0)."
        )

    generate_clicked = st.button(
        "🚀 Generar test",
        type="primary",
        use_container_width=True,
    )

    if not generate_clicked:
        return

    if not selected_model:
        st.error("Selecciona un modelo local de Ollama en la barra lateral antes de generar.")
        return

    cleaned_notes = apuntes_input.strip()
    if not cleaned_notes:
        st.warning("Pega primero tus apuntes para poder generar el test.")
        return

    progress_bar = st.progress(0.0, text="Preparando generación con Ollama...")

    def _on_progress(fraction: float, message: str) -> None:
        progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

    try:
        generated = generate_quiz(
            model=selected_model,
            notes_text=cleaned_notes,
            num_questions=num_questions,
            dificultad=dificultad,
            progress_callback=_on_progress,
        )
    except (OllamaConnectionError, LLMGenerationError) as exc:
        progress_bar.empty()
        st.error(str(exc))
        return

    progress_bar.empty()

    if not generated.preguntas:
        warning_text = generated.aviso_contenido or (
            "No se pudieron generar preguntas válidas con estos apuntes sin inventar contenido."
        )
        st.warning(warning_text)
        return

    shuffled_questions = shuffle_quiz_options(generated.preguntas)
    session_title = titulo_input.strip() or _build_default_title(cleaned_notes)

    session_id = create_session(
        titulo=session_title,
        apuntes_texto=cleaned_notes,
        idioma=generated.idioma,
    )

    st.session_state["session_id"] = session_id
    st.session_state["session_title"] = session_title
    st.session_state["apuntes_texto"] = cleaned_notes
    st.session_state["idioma"] = generated.idioma
    st.session_state["test_preguntas"] = shuffled_questions
    st.session_state["test_dificultad"] = dificultad
    st.session_state["test_modo"] = modo
    st.session_state["test_es_refuerzo"] = False
    st.session_state["test_aviso_contenido"] = generated.aviso_contenido
    st.session_state["test_nonce"] = int(st.session_state["test_nonce"]) + 1
    st.session_state["resultado_actual"] = None
    st.session_state["attempt_id_actual"] = None
    st.session_state["guia_repaso_md"] = None
    st.session_state["guia_repaso_attempt_id"] = None

    _go_to("test_activo")


def _render_test_activo() -> None:
    preguntas: list[Pregunta] = st.session_state["test_preguntas"]
    if not preguntas:
        st.info("No hay ningún test activo ahora mismo.")
        if st.button("Ir a Nuevo test", type="primary"):
            _go_to("nuevo_test")
        return

    titulo = st.session_state["session_title"] or "Sesión activa"
    dificultad: Dificultad = st.session_state["test_dificultad"]
    modo: ModoTest = st.session_state["test_modo"]
    es_refuerzo: bool = bool(st.session_state["test_es_refuerzo"])
    aviso: str | None = st.session_state["test_aviso_contenido"]
    nonce: int = int(st.session_state["test_nonce"])

    badge = "Test de refuerzo" if es_refuerzo else "Test inicial"
    st.header(f"{titulo}")
    st.caption(
        f"**{badge}** · Dificultad: **{dificultad}** · Modo: **{modo}** · "
        f"Preguntas: **{len(preguntas)}**"
    )

    if aviso:
        st.warning(aviso)

    if modo == "Práctica":
        st.info(
            "Modo **Práctica**: todas las preguntas son obligatorias. "
            "Acierto: **+1** · Fallo: **0**."
        )
    else:
        st.info(
            f"Modo **Examen**: puedes dejar preguntas con **{BLANK_OPTION_LABEL}**. "
            "Acierto: **+1** · Fallo: **-1/3** · En blanco: **0** (mínimo total **0**)."
        )

    validation_placeholder = st.empty()

    with st.form(key=f"quiz_form_{nonce}"):
        raw_selections: list[str | None] = []
        for idx, pregunta in enumerate(preguntas):
            st.markdown(f"#### {idx + 1}. `{pregunta.tema}`")
            st.markdown(pregunta.pregunta)

            if modo == "Examen":
                radio_options = [BLANK_OPTION_LABEL] + list(pregunta.opciones)
                default_index: int | None = 0
            else:
                radio_options = list(pregunta.opciones)
                default_index = None

            selected = st.radio(
                label=f"Opciones pregunta {idx + 1}",
                options=radio_options,
                index=default_index,
                key=f"q_{nonce}_{idx}",
                label_visibility="collapsed",
            )
            raw_selections.append(selected)
            if idx < len(preguntas) - 1:
                st.divider()

        submitted = st.form_submit_button(
            "✅ Corregir test",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    respuestas_indices = [
        resolve_selected_index(raw_val, pregunta.opciones, modo)
        for raw_val, pregunta in zip(raw_selections, preguntas)
    ]

    if modo == "Práctica":
        unanswered = [
            idx + 1 for idx, ans in enumerate(respuestas_indices) if ans is None
        ]
        if unanswered:
            list_str = ", ".join(str(n) for n in unanswered)
            validation_placeholder.error(
                f"En modo Práctica debes responder todas las preguntas antes de corregir. "
                f"Faltan por responder: **{list_str}**."
            )
            return

    try:
        resultado = evaluate_quiz(
            preguntas=preguntas,
            respuestas_usuario=respuestas_indices,
            modo=modo,
        )
    except ValueError as exc:
        validation_placeholder.error(str(exc))
        return

    session_id: int | None = st.session_state["session_id"]
    attempt_id: int | None = None
    if session_id is not None:
        attempt_id = save_attempt(
            session_id=session_id,
            es_refuerzo=es_refuerzo,
            dificultad=dificultad,
            modo=modo,
            resultado=resultado,
        )

    st.session_state["resultado_actual"] = resultado
    st.session_state["attempt_id_actual"] = attempt_id
    st.session_state["guia_repaso_md"] = None
    st.session_state["guia_repaso_attempt_id"] = None

    _go_to("resultados_repaso")


def _render_weak_topics_loop(
    resultado: ResultadoTest,
    selected_model: str | None,
) -> None:
    st.divider()
    st.subheader("🎯 Plan de repaso dirigido")

    if not resultado.temas_flojos:
        st.success(
            "🎉 ¡Enhorabuena! Has superado el 70 % en todos los temas evaluados. "
            "Para seguir subiendo nivel, prueba una **dificultad mayor** o atrévete con el **Modo Examen**."
        )
        return

    weak_names = [tema.tema for tema in resultado.temas_flojos]
    weak_list_md = ", ".join(f"**{name}** ({t.porcentaje_display:.1f}%)" for name, t in zip(weak_names, resultado.temas_flojos))
    st.warning(f"Temas flojos (< {int(WEAK_TOPIC_THRESHOLD * 100)} %): {weak_list_md}")

    session_id: int | None = st.session_state["session_id"]
    apuntes_texto: str = st.session_state["apuntes_texto"]
    idioma: str = st.session_state["idioma"] or "es"
    attempt_key = str(st.session_state["attempt_id_actual"] or "current")
    relevant_quotes = _collect_weak_topic_quotes(resultado)

    # Paso 1: Explicación enfocada en Markdown directo
    st.markdown("##### Paso 1: Explicación enfocada")
    explain_clicked = st.button(
        "📖 Generar explicación de temas flojos",
        key=f"btn_explain_{attempt_key}",
        use_container_width=True,
    )

    if explain_clicked:
        if not selected_model:
            st.error("Selecciona un modelo local de Ollama en la barra lateral.")
        elif not apuntes_texto.strip():
            st.error("No se encontraron los apuntes originales de esta sesión.")
        else:
            with st.spinner("Redactando mini-guía de repaso en Markdown/LaTeX..."):
                try:
                    guide_md = generate_weak_topics_explanation(
                        model=selected_model,
                        notes_text=apuntes_texto,
                        weak_topics=weak_names,
                        relevant_quotes=relevant_quotes,
                        idioma=idioma,
                    )
                    st.session_state["guia_repaso_md"] = guide_md
                    st.session_state["guia_repaso_attempt_id"] = st.session_state["attempt_id_actual"]
                except (OllamaConnectionError, LLMGenerationError) as exc:
                    st.error(str(exc))

    guia_md: str | None = st.session_state.get("guia_repaso_md")
    if guia_md and st.session_state.get("guia_repaso_attempt_id") == st.session_state["attempt_id_actual"]:
        with st.container(border=True):
            st.markdown(guia_md)

    # Paso 2: Test de refuerzo sin repetir preguntas
    st.markdown("##### Paso 2: Test de refuerzo (sin repetir preguntas anteriores)")
    prev_dificultad: Dificultad = st.session_state["test_dificultad"]
    prev_modo: ModoTest = st.session_state["test_modo"]

    col1, col2, col3 = st.columns(3)
    with col1:
        reinf_num = int(
            st.number_input(
                "Preguntas de refuerzo",
                min_value=MIN_QUESTIONS,
                max_value=MAX_QUESTIONS,
                value=DEFAULT_REINFORCEMENT_QUESTIONS,
                step=1,
                key=f"reinf_num_{attempt_key}",
            )
        )
    with col2:
        diff_idx = (
            DIFFICULTY_LEVELS.index(prev_dificultad)
            if prev_dificultad in DIFFICULTY_LEVELS
            else 1
        )
        reinf_dificultad: Dificultad = st.selectbox(
            "Dificultad del refuerzo",
            options=DIFFICULTY_LEVELS,
            index=diff_idx,
            key=f"reinf_diff_{attempt_key}",
        )
    with col3:
        mode_idx = TEST_MODES.index(prev_modo) if prev_modo in TEST_MODES else 0
        reinf_modo: ModoTest = st.radio(
            "Modo del refuerzo",
            options=TEST_MODES,
            index=mode_idx,
            horizontal=True,
            key=f"reinf_mode_{attempt_key}",
        )

    launch_clicked = st.button(
        "🔁 Lanzar test de refuerzo",
        type="primary",
        key=f"btn_launch_reinf_{attempt_key}",
        use_container_width=True,
    )

    if not launch_clicked:
        return

    if not selected_model:
        st.error("Selecciona un modelo local de Ollama en la barra lateral.")
        return

    if not apuntes_texto.strip():
        st.error("No se encontraron los apuntes originales de esta sesión.")
        return

    previous_prompts: list[str] = (
        get_previous_question_prompts(session_id) if session_id is not None else []
    )

    progress_bar = st.progress(0.0, text="Generando test de refuerzo sin repetir preguntas...")

    def _on_progress(fraction: float, message: str) -> None:
        progress_bar.progress(min(max(fraction, 0.0), 1.0), text=message)

    try:
        generated = generate_quiz(
            model=selected_model,
            notes_text=apuntes_texto,
            num_questions=reinf_num,
            dificultad=reinf_dificultad,
            weak_topics=weak_names,
            previous_questions=previous_prompts,
            relevant_quotes=relevant_quotes,
            progress_callback=_on_progress,
        )
    except (OllamaConnectionError, LLMGenerationError) as exc:
        progress_bar.empty()
        st.error(str(exc))
        return

    progress_bar.empty()

    if not generated.preguntas:
        warning_text = generated.aviso_contenido or (
            "No quedaron preguntas nuevas válidas sobre esos temas flojos sin repetir "
            "las anteriores ni inventar contenido."
        )
        st.warning(warning_text)
        return

    shuffled_questions = shuffle_quiz_options(generated.preguntas)
    st.session_state["test_preguntas"] = shuffled_questions
    st.session_state["test_dificultad"] = reinf_dificultad
    st.session_state["test_modo"] = reinf_modo
    st.session_state["test_es_refuerzo"] = True
    st.session_state["test_aviso_contenido"] = generated.aviso_contenido
    st.session_state["test_nonce"] = int(st.session_state["test_nonce"]) + 1
    st.session_state["resultado_actual"] = None
    st.session_state["attempt_id_actual"] = None
    st.session_state["guia_repaso_md"] = None
    st.session_state["guia_repaso_attempt_id"] = None

    _go_to("test_activo")


def _render_resultados_repaso(selected_model: str | None) -> None:
    resultado: ResultadoTest | None = st.session_state["resultado_actual"]
    if resultado is None:
        st.info("Completa un test o retoma uno desde el Historial para ver los resultados.")
        if st.button("Ir a Nuevo test", type="primary"):
            _go_to("nuevo_test")
        return

    titulo = st.session_state["session_title"] or "Resultados"
    dificultad: Dificultad = st.session_state["test_dificultad"]
    es_refuerzo: bool = bool(st.session_state["test_es_refuerzo"])
    badge = "Test de refuerzo" if es_refuerzo else "Test inicial"

    st.header(f"Resultados — {titulo}")
    st.caption(
        f"**{badge}** · Dificultad: **{dificultad}** · Modo: **{resultado.modo}**"
    )

    if resultado.modo == "Examen":
        m1, m2, m3, m4, m5 = st.columns(5)
        m5.metric("En blanco", resultado.en_blanco)
    else:
        m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Puntuación",
        f"{_fmt_score(resultado.puntuacion)} / {_fmt_score(resultado.puntuacion_maxima)}",
    )
    m2.metric("Porcentaje", f"{resultado.porcentaje_nota:.1f}%")
    m3.metric("Aciertos", resultado.aciertos)
    m4.metric("Fallos", resultado.fallos)

    if resultado.modo == "Examen" and resultado.puntuacion_bruta < 0:
        st.caption(
            f"La puntuación bruta fue `{resultado.puntuacion_bruta:.2f}` y se ha truncado a `0` "
            "según las reglas del Modo Examen."
        )

    st.divider()
    st.subheader("Rendimiento por tema")
    for resumen in resultado.resumen_temas:
        estado_txt = "⚠️ Tema flojo" if resumen.es_flojo else "✅ Dominado"
        col_a, col_b = st.columns([2, 3])
        with col_a:
            st.markdown(
                f"**{resumen.tema}** — {resumen.aciertos}/{resumen.total} "
                f"({resumen.porcentaje_display:.1f}%) · {estado_txt}"
            )
        with col_b:
            st.progress(min(max(resumen.porcentaje, 0.0), 1.0))

    _render_weak_topics_loop(resultado, selected_model)

    st.divider()
    st.subheader("Revisión detallada de preguntas")
    for detalle in resultado.detalles:
        if detalle.estado == "correcta":
            icon = "✅"
            estado_label = "Correcta"
        elif detalle.estado == "en_blanco":
            icon = "⚪"
            estado_label = "En blanco"
        else:
            icon = "❌"
            estado_label = "Fallada"

        header = (
            f"{icon} Pregunta {detalle.index + 1} · {detalle.pregunta.tema} "
            f"({estado_label} · {detalle.puntos:+.2f} pts)"
        )
        with st.expander(header, expanded=(detalle.estado != "correcta")):
            st.markdown(detalle.pregunta.pregunta)

            if detalle.respuesta_usuario is None:
                st.markdown(f"**Tu respuesta:** *{BLANK_OPTION_LABEL}*")
            else:
                user_text = detalle.pregunta.opciones[detalle.respuesta_usuario]
                st.markdown(f"**Tu respuesta:** {user_text}")

            correct_text = detalle.pregunta.opciones[detalle.pregunta.indice_correcta]
            st.markdown(f"**Respuesta correcta:** {correct_text}")

            st.markdown("**Explicación:**")
            st.markdown(detalle.pregunta.explicacion)

            st.info(f"**Cita literal del apunte:**\n\n> {detalle.pregunta.cita_apuntes}")


def _load_attempt_for_review(attempt_id: int) -> None:
    reconstructed = reconstruct_result_from_attempt(attempt_id)
    if reconstructed is None:
        st.error("No se pudo cargar este intento desde SQLite.")
        return

    attempt, resultado = reconstructed
    session = get_session(attempt.session_id)
    if session is None:
        st.error("No se encontró la sesión asociada a este intento.")
        return

    st.session_state["session_id"] = session.id
    st.session_state["session_title"] = session.titulo
    st.session_state["apuntes_texto"] = session.apuntes_texto
    st.session_state["idioma"] = session.idioma
    st.session_state["test_preguntas"] = [d.pregunta for d in resultado.detalles]
    st.session_state["test_dificultad"] = attempt.dificultad
    st.session_state["test_modo"] = attempt.modo
    st.session_state["test_es_refuerzo"] = attempt.es_refuerzo
    st.session_state["test_aviso_contenido"] = None
    st.session_state["resultado_actual"] = resultado
    st.session_state["attempt_id_actual"] = attempt.id
    st.session_state["guia_repaso_md"] = None
    st.session_state["guia_repaso_attempt_id"] = None

    _go_to("resultados_repaso")


def _render_historial() -> None:
    st.header("Historial de sesiones y repasos")
    sessions = list_sessions()

    if not sessions:
        st.info("Todavía no tienes sesiones guardadas en local.")
        if st.button("Crear mi primer test", type="primary"):
            _go_to("nuevo_test")
        return

    confirm_delete_id: int | None = st.session_state.get("confirm_delete_session_id")

    for summary in sessions:
        ultima_nota = (
            f"{_fmt_score(summary.ultima_puntuacion)} / {_fmt_score(summary.ultima_puntuacion_maxima)}"
            if summary.ultima_puntuacion is not None and summary.ultima_puntuacion_maxima is not None
            else "Sin intentos"
        )
        header = (
            f"📘 {summary.titulo} · Idioma: {summary.idioma} · "
            f"Intentos: {summary.total_intentos} · Última nota: {ultima_nota}"
        )

        with st.expander(header, expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.write(f"**Creada:** {_fmt_date(summary.fecha_creacion)}")
            c2.write(f"**Último intento:** {_fmt_date(summary.ultima_fecha_intento)}")
            mejor_txt = f"{summary.mejor_porcentaje:.1f}%" if summary.mejor_porcentaje is not None else "—"
            c3.write(f"**Mejor nota:** {mejor_txt}")

            attempts = list_attempts_for_session(summary.id)
            if attempts:
                latest_attempt = attempts[0]
                if st.button(
                    "🎯 Retomar repaso del último intento",
                    key=f"resume_latest_{summary.id}",
                    type="primary",
                ):
                    _load_attempt_for_review(latest_attempt.id)

                st.markdown("**Intentos registrados:**")
                for att in attempts:
                    tipo = "Refuerzo" if att.es_refuerzo else "Inicial"
                    pct = (
                        (att.puntuacion / att.puntuacion_maxima) * 100.0
                        if att.puntuacion_maxima > 0
                        else 0.0
                    )
                    row_l, row_r = st.columns([4, 1])
                    with row_l:
                        st.write(
                            f"- `{_fmt_date(att.fecha)}` · **{tipo}** · {att.dificultad} · "
                            f"{att.modo} · **{_fmt_score(att.puntuacion)} / {_fmt_score(att.puntuacion_maxima)}** ({pct:.1f}%)"
                        )
                    with row_r:
                        if st.button("Abrir", key=f"open_att_{att.id}", use_container_width=True):
                            _load_attempt_for_review(att.id)
            else:
                st.caption("Esta sesión aún no tiene intentos corregidos.")

            st.divider()
            if confirm_delete_id == summary.id:
                st.warning("¿Seguro que quieres eliminar esta sesión y todos sus intentos?")
                d1, d2 = st.columns(2)
                with d1:
                    if st.button(
                        "Sí, eliminar definitivamente",
                        key=f"confirm_del_{summary.id}",
                        type="primary",
                    ):
                        delete_session(summary.id)
                        st.session_state["confirm_delete_session_id"] = None
                        if st.session_state.get("session_id") == summary.id:
                            st.session_state["session_id"] = None
                            st.session_state["resultado_actual"] = None
                            st.session_state["attempt_id_actual"] = None
                            st.session_state["test_preguntas"] = []
                        st.rerun()
                with d2:
                    if st.button("Cancelar", key=f"cancel_del_{summary.id}"):
                        st.session_state["confirm_delete_session_id"] = None
                        st.rerun()
            else:
                if st.button("🗑️ Eliminar sesión", key=f"del_{summary.id}"):
                    st.session_state["confirm_delete_session_id"] = summary.id
                    st.rerun()


def main() -> None:
    init_db()
    _init_state()

    selected_model, _ollama_ok = _render_sidebar()
    vista: VistaApp = st.session_state["vista"]

    if vista == "nuevo_test":
        _render_nuevo_test(selected_model)
    elif vista == "test_activo":
        _render_test_activo()
    elif vista == "resultados_repaso":
        _render_resultados_repaso(selected_model)
    elif vista == "historial":
        _render_historial()
    else:
        st.session_state["vista"] = "nuevo_test"
        _render_nuevo_test(selected_model)


if __name__ == "__main__":
    main()
