"""
AgenteOrquestador — unico punto de entrada del sistema DDMRP MonitorML.

Implementado con LangGraph + MemorySaver.
Clasificacion de intencion en dos niveles:
  1. Palabras clave (gratis, ~0ms) — si score >= 0.6 enruta directamente.
  2. LLM fallback — si score < 0.6 usa Claude para clasificar la intencion.

Rutas posibles:
  - PIPELINE_ML  → AgenteML (analisis de planeacion, buffers, proyecciones)
  - META         → AgenteMeta (configuracion de agentes, skills, aprobaciones)
  - DESCONOCIDO  → respuesta generica con aclaracion

Estado de sesion persistido en MemorySaver (en memoria; para persistencia
cross-session se debe conectar a Supabase via checkpointer externo).
"""

import logging
import re
from typing import Annotated, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from typing_extensions import TypedDict

from agents.framework import run_agent, DEFAULT_MODEL

logger = logging.getLogger(__name__)

# ─── Palabras clave por intencion ─────────────────────────────────────────────

_KEYWORDS_ML: list[str] = [
    "analisis", "análisis", "buffer", "buffers", "sku", "demanda",
    "proyeccion", "proyección", "forecast", "abc", "xyz", "abcxyz",
    "mape", "riesgo", "capacidad", "canibalismo", "zona roja",
    "zona amarilla", "zona verde", "flujo neto", "on-hand", "pipeline",
    "planeacion", "planeación", "material", "produccion", "producción",
    "excel", "carga", "datos", "reentrenar", "modelo", "xgboost", "lstm",
]

_KEYWORDS_META: list[str] = [
    "agente", "meta", "skill", "habilidad", "aprobar", "rechazar",
    "propuesta", "configuracion", "configuración", "system prompt",
    "herramienta", "tool", "audit", "log", "version", "versión",
    "sub-agente", "subagente", "cambio", "mejora",
]

_SCORE_THRESHOLD = 0.6


# ─── Estado del grafo ─────────────────────────────────────────────────────────

class OrquestadorState(TypedDict):
    messages: Annotated[list, add_messages]
    intencion: str | None          # 'PIPELINE_ML' | 'META' | 'DESCONOCIDO'
    score_kw: float                # Score obtenido por palabras clave
    clasificacion_via: str         # 'KEYWORDS' | 'LLM_FALLBACK'
    resultado_agente: str | None   # Respuesta final del agente subordinado


# ─── Clasificacion por palabras clave ────────────────────────────────────────

def _score_keywords(text: str, keywords: list[str]) -> float:
    """Retorna fraccion de palabras clave encontradas en el texto (0.0 - 1.0)."""
    text_lower = text.lower()
    hits = sum(1 for kw in keywords if re.search(r"\b" + re.escape(kw) + r"\b", text_lower))
    return hits / len(keywords) if keywords else 0.0


def _classify_by_keywords(user_input: str) -> tuple[str | None, float]:
    """
    Clasifica la intencion usando palabras clave.
    Retorna (intencion, score) donde intencion puede ser None si score < threshold.
    """
    score_ml = _score_keywords(user_input, _KEYWORDS_ML)
    score_meta = _score_keywords(user_input, _KEYWORDS_META)
    best_score = max(score_ml, score_meta)

    if best_score < _SCORE_THRESHOLD:
        return None, best_score

    intencion = "PIPELINE_ML" if score_ml >= score_meta else "META"
    return intencion, best_score


# ─── Clasificacion LLM fallback ───────────────────────────────────────────────

_SYSTEM_CLASIFICADOR = """
Eres el clasificador de intenciones del sistema DDMRP MonitorML.
Tu unica tarea es determinar a cual agente debe enrutarse el mensaje del usuario.

Responde EXACTAMENTE con una de estas tres palabras, sin explicacion adicional:
- PIPELINE_ML   → si el usuario pide analisis, buffers, proyecciones, ABC-XYZ,
                   carga de datos, riesgo de capacidad, canibalismo de SKUs, o
                   cualquier tema de planeacion de demanda DDMRP.
- META          → si el usuario pide ver/cambiar configuracion de agentes, aprobar
                   propuestas, revisar skills, audit log, o temas de gobernanza.
- DESCONOCIDO   → si el mensaje no encaja claramente en ninguna categoria.
"""


def _classify_by_llm(user_input: str) -> str:
    """Usa Claude para clasificar la intencion cuando keywords no son suficientes."""
    result = run_agent(
        system_prompt=_SYSTEM_CLASIFICADOR,
        user_message=user_input,
        tools=[],
        model=DEFAULT_MODEL,
        max_tokens=16,       # Solo necesitamos una palabra
        max_iterations=1,
    )
    raw = result["text"].strip().upper()
    # Extraer la primera palabra valida
    for candidate in ("PIPELINE_ML", "META", "DESCONOCIDO"):
        if candidate in raw:
            return candidate
    return "DESCONOCIDO"


# ─── Nodos del grafo LangGraph ────────────────────────────────────────────────

def nodo_clasificar(state: OrquestadorState) -> OrquestadorState:
    """Nodo 1: clasifica la intencion del ultimo mensaje del usuario."""
    ultimo_mensaje = state["messages"][-1]
    texto = (
        ultimo_mensaje.content
        if hasattr(ultimo_mensaje, "content")
        else str(ultimo_mensaje)
    )

    intencion, score = _classify_by_keywords(texto)

    if intencion is not None:
        logger.info("Clasificado por keywords: %s (score=%.2f)", intencion, score)
        return {
            **state,
            "intencion": intencion,
            "score_kw": score,
            "clasificacion_via": "KEYWORDS",
        }

    # Fallback LLM
    logger.info("Score keywords bajo (%.2f), usando LLM fallback.", score)
    intencion_llm = _classify_by_llm(texto)
    logger.info("Clasificado por LLM: %s", intencion_llm)
    return {
        **state,
        "intencion": intencion_llm,
        "score_kw": score,
        "clasificacion_via": "LLM_FALLBACK",
    }


def nodo_enrutar(state: OrquestadorState) -> Literal["agente_ml", "agente_meta", "respuesta_generica"]:
    """Nodo condicional: decide el siguiente nodo segun la intencion."""
    intencion = state.get("intencion", "DESCONOCIDO")
    if intencion == "PIPELINE_ML":
        return "agente_ml"
    if intencion == "META":
        return "agente_meta"
    return "respuesta_generica"


def nodo_agente_ml(state: OrquestadorState) -> OrquestadorState:
    """Nodo 2a: delega al AgenteML."""
    from agents.agente_ml import ejecutar_agente_ml

    ultimo = state["messages"][-1]
    texto = ultimo.content if hasattr(ultimo, "content") else str(ultimo)

    resultado = ejecutar_agente_ml(mensaje=texto)
    return {
        **state,
        "resultado_agente": resultado,
        "messages": state["messages"] + [AIMessage(content=resultado)],
    }


def nodo_agente_meta(state: OrquestadorState) -> OrquestadorState:
    """Nodo 2b: delega al AgenteMeta."""
    from agents.agente_meta import ejecutar_agente_meta

    ultimo = state["messages"][-1]
    texto = ultimo.content if hasattr(ultimo, "content") else str(ultimo)

    resultado = ejecutar_agente_meta(mensaje=texto)
    return {
        **state,
        "resultado_agente": resultado,
        "messages": state["messages"] + [AIMessage(content=resultado)],
    }


def nodo_respuesta_generica(state: OrquestadorState) -> OrquestadorState:
    """Nodo 2c: responde cuando la intencion es desconocida."""
    respuesta = (
        "No pude determinar que tipo de analisis necesitas. Puedes pedirme:\n"
        "- Analisis DDMRP: buffers, proyecciones, ABC-XYZ, riesgo de capacidad.\n"
        "- Configuracion: revisar agentes, aprobar propuestas, ver audit log."
    )
    return {
        **state,
        "resultado_agente": respuesta,
        "messages": state["messages"] + [AIMessage(content=respuesta)],
    }


# ─── Construccion del grafo ───────────────────────────────────────────────────

def _build_graph() -> StateGraph:
    g = StateGraph(OrquestadorState)

    g.add_node("clasificar", nodo_clasificar)
    g.add_node("agente_ml", nodo_agente_ml)
    g.add_node("agente_meta", nodo_agente_meta)
    g.add_node("respuesta_generica", nodo_respuesta_generica)

    g.add_edge(START, "clasificar")
    g.add_conditional_edges(
        "clasificar",
        nodo_enrutar,
        {
            "agente_ml": "agente_ml",
            "agente_meta": "agente_meta",
            "respuesta_generica": "respuesta_generica",
        },
    )
    g.add_edge("agente_ml", END)
    g.add_edge("agente_meta", END)
    g.add_edge("respuesta_generica", END)

    return g


# Instancia compilada con MemorySaver para persistencia de sesion
_memory = MemorySaver()
_graph = _build_graph().compile(checkpointer=_memory)


# ─── API publica ──────────────────────────────────────────────────────────────

def procesar_mensaje(
    mensaje: str,
    thread_id: str = "default",
) -> str:
    """
    Punto de entrada principal del AgenteOrquestador.

    Args:
        mensaje:   Texto del usuario.
        thread_id: ID de sesion para MemorySaver (permite multiples sesiones).

    Returns:
        Respuesta textual del agente subordinado que atendio la solicitud.
    """
    config = {"configurable": {"thread_id": thread_id}}
    estado_inicial: OrquestadorState = {
        "messages": [HumanMessage(content=mensaje)],
        "intencion": None,
        "score_kw": 0.0,
        "clasificacion_via": "",
        "resultado_agente": None,
    }

    resultado = _graph.invoke(estado_inicial, config=config)
    return resultado.get("resultado_agente", "Sin respuesta del agente.")
