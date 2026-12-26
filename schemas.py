"""Modelos Pydantic para la salida estructurada de tests generados por Ollama."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Pregunta(BaseModel):
    """Pregunta de opción múltiple (4 opciones) basada estrictamente en los apuntes."""

    model_config = ConfigDict(str_strip_whitespace=True)

    tema: str = Field(
        ...,
        min_length=1,
        description=(
            "Nombre corto y consistente del tema o subtema al que pertenece la pregunta, "
            "en el mismo idioma que los apuntes."
        ),
    )
    pregunta: str = Field(
        ...,
        min_length=1,
        description=(
            "Enunciado de la pregunta en Markdown. Puede incluir código con ```python "
            "y fórmulas LaTeX ($...$ o $$...$$)."
        ),
    )
    opciones: list[str] = Field(
        ...,
        min_length=4,
        max_length=4,
        description=(
            "Exactamente 4 opciones de respuesta en una sola línea cada una. "
            "Prohibido usar bloques de código multilínea (```) o saltos de línea; "
            "solo texto breve o código inline (`...`). "
            "No incluyas la opción 'Dejar en blanco'."
        ),
    )
    indice_correcta: int = Field(
        ...,
        ge=0,
        le=3,
        description="Índice entero (0, 1, 2 o 3) de la opción correcta dentro de 'opciones'.",
    )
    explicacion: str = Field(
        ...,
        min_length=1,
        description=(
            "Explicación clara de por qué la respuesta correcta lo es (y por qué fallan "
            "los distractores si aplica), usando únicamente los apuntes. Admite Markdown y LaTeX."
        ),
    )
    cita_apuntes: str = Field(
        ...,
        min_length=1,
        description=(
            "Frase o fragmento literal exacto copiado de los apuntes que respalda la respuesta."
        ),
    )

    @field_validator("tema", "pregunta", "explicacion", "cita_apuntes")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El campo no puede estar vacío.")
        return cleaned

    @field_validator("opciones")
    @classmethod
    def validate_opciones(cls, value: list[str]) -> list[str]:
        if len(value) != 4:
            raise ValueError("Cada pregunta debe tener exactamente 4 opciones.")

        cleaned_options: list[str] = []
        seen_normalized: set[str] = set()

        for idx, opt in enumerate(value):
            text = opt.strip()
            if not text:
                raise ValueError(f"La opción {idx} está vacía.")
            if "```" in text:
                raise ValueError(
                    f"La opción {idx} no puede contener bloques de código multilínea (```); "
                    "usa código inline (`...`)."
                )
            if "\n" in text or "\r" in text:
                raise ValueError(
                    f"La opción {idx} debe ser una sola línea sin saltos de línea."
                )

            normalized = " ".join(text.lower().split())
            if normalized in seen_normalized:
                raise ValueError(
                    "Las 4 opciones deben ser distintas entre sí (sin duplicados)."
                )
            seen_normalized.add(normalized)
            cleaned_options.append(text)

        return cleaned_options


class TestGenerado(BaseModel):
    """Contenedor raíz devuelto por Ollama al generar un test o un bloque de test."""

    model_config = ConfigDict(str_strip_whitespace=True)

    idioma: str = Field(
        ...,
        min_length=1,
        description=(
            "Idioma detectado en los apuntes (por ejemplo: 'es' o 'en'). "
            "Todo el contenido generado debe estar en ese mismo idioma."
        ),
    )
    aviso_contenido: Optional[str] = Field(
        default=None,
        description=(
            "Aviso opcional en el idioma de los apuntes si el texto no tiene suficiente "
            "información para generar todas las preguntas solicitadas sin inventar ni repetir. "
            "Usar null si se pudieron generar todas las preguntas válidas."
        ),
    )
    preguntas: list[Pregunta] = Field(
        default_factory=list,
        description=(
            "Lista de preguntas válidas basadas estrictamente en los apuntes. "
            "Puede estar vacía si los apuntes no permiten generar ninguna pregunta sin inventar."
        ),
    )

    @field_validator("idioma")
    @classmethod
    def validate_idioma(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("El idioma detectado no puede estar vacío.")
        return cleaned

    @model_validator(mode="after")
    def normalize_aviso(self) -> "TestGenerado":
        if self.aviso_contenido is not None:
            cleaned = self.aviso_contenido.strip()
            self.aviso_contenido = cleaned if cleaned else None
        return self
