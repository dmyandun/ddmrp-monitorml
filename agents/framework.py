"""
Agent Framework base para DDMRP MonitorML.

Implementa runAgent(): bucle de tool-calling contra la API de Anthropic.
Todos los agentes del sistema usan esta funcion como motor de ejecucion.

Patron:
    1. Envia mensajes al LLM con la lista de herramientas disponibles.
    2. Si la respuesta contiene tool_use, ejecuta la herramienta localmente.
    3. Agrega el resultado como tool_result y vuelve al paso 1.
    4. Termina cuando el LLM responde solo con text (stop_reason = 'end_turn')
       o cuando se alcanza el limite de iteraciones.
"""

import json
import logging
from typing import Any, Callable

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

# Modelo por defecto — sobreescribible por agente
DEFAULT_MODEL = "claude-sonnet-4-6"
MAX_ITERATIONS = 20           # Limite de seguridad contra bucles infinitos
MAX_TOKENS = 4096


# ─── Tipos ───────────────────────────────────────────────────────────────────

ToolRegistry = dict[str, Callable[..., Any]]
"""Mapa nombre_herramienta -> funcion Python que la implementa."""

ToolSchema = dict[str, Any]
"""Definicion de herramienta en formato Anthropic (name, description, input_schema)."""

AgentResult = dict[str, Any]
"""Resultado final del agente: {text, tool_calls, iterations, stop_reason}."""


# ─── Cliente Anthropic ───────────────────────────────────────────────────────

def _get_anthropic_client() -> anthropic.Anthropic:
    """Retorna cliente Anthropic. La API key se lee de ANTHROPIC_API_KEY."""
    return anthropic.Anthropic()


# ─── Ejecucion de herramientas ───────────────────────────────────────────────

def _execute_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    registry: ToolRegistry,
) -> str:
    """
    Ejecuta una herramienta del registro y retorna su resultado como string.
    Captura excepciones para que el LLM pueda razonar sobre errores.
    """
    fn = registry.get(tool_name)
    if fn is None:
        return json.dumps({"error": f"Herramienta '{tool_name}' no encontrada."})
    try:
        result = fn(**tool_input)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)
    except Exception as exc:
        logger.exception("Error ejecutando herramienta '%s'", tool_name)
        return json.dumps({"error": str(exc)})


# ─── Bucle principal ─────────────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=16),
    reraise=True,
)
def _call_llm(
    client: anthropic.Anthropic,
    model: str,
    system: str,
    messages: list[dict],
    tools: list[ToolSchema],
    max_tokens: int,
) -> anthropic.types.Message:
    """Llama al LLM con reintentos exponenciales en caso de error de red."""
    kwargs: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    if tools:
        kwargs["tools"] = tools
    return client.messages.create(**kwargs)


def run_agent(
    *,
    system_prompt: str,
    user_message: str,
    tools: list[ToolSchema] | None = None,
    tool_registry: ToolRegistry | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = MAX_TOKENS,
    max_iterations: int = MAX_ITERATIONS,
    context: dict[str, Any] | None = None,
) -> AgentResult:
    """
    Ejecuta un agente basado en LLM con bucle de tool-calling.

    Args:
        system_prompt:   Prompt del sistema que define el rol del agente.
        user_message:    Mensaje inicial del usuario (o del orquestador).
        tools:           Lista de definiciones de herramientas en formato Anthropic.
        tool_registry:   Mapa nombre -> funcion para ejecutar cada herramienta.
        model:           ID del modelo Anthropic a usar.
        max_tokens:      Tokens maximos por respuesta LLM.
        max_iterations:  Limite de iteraciones del bucle.
        context:         Datos extra inyectados en el mensaje del sistema.

    Returns:
        AgentResult con campos:
            - text:        Respuesta textual final del LLM.
            - tool_calls:  Lista de {name, input, result} de cada herramienta llamada.
            - iterations:  Numero de iteraciones del bucle.
            - stop_reason: Razon de parada ('end_turn', 'max_iterations', 'error').
    """
    client = _get_anthropic_client()
    tools = tools or []
    tool_registry = tool_registry or {}

    # Inyectar contexto extra en system prompt si se provee
    full_system = system_prompt
    if context:
        ctx_str = json.dumps(context, ensure_ascii=False, default=str, indent=2)
        full_system = f"{system_prompt}\n\n<contexto>\n{ctx_str}\n</contexto>"

    messages: list[dict] = [{"role": "user", "content": user_message}]
    tool_calls_log: list[dict] = []
    final_text = ""
    stop_reason = "end_turn"

    for iteration in range(1, max_iterations + 1):
        logger.debug("Iteracion %d del bucle de agente", iteration)

        try:
            response = _call_llm(
                client=client,
                model=model,
                system=full_system,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            logger.error("Error llamando al LLM: %s", exc)
            stop_reason = "error"
            final_text = f"Error en llamada al LLM: {exc}"
            break

        # Agregar respuesta del asistente al historial
        messages.append({"role": "assistant", "content": response.content})

        # Extraer texto y tool_use del contenido de la respuesta
        text_blocks = [b for b in response.content if b.type == "text"]
        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        if text_blocks:
            final_text = text_blocks[-1].text

        # Si no hay tool_use, el agente termino
        if not tool_use_blocks or response.stop_reason == "end_turn":
            stop_reason = "end_turn"
            break

        # Ejecutar cada herramienta solicitada y acumular resultados
        tool_results = []
        for tu in tool_use_blocks:
            logger.info("Ejecutando herramienta: %s | input: %s", tu.name, tu.input)
            result_str = _execute_tool(tu.name, tu.input, tool_registry)
            tool_calls_log.append(
                {"name": tu.name, "input": tu.input, "result": result_str}
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": result_str,
                }
            )

        # Agregar resultados de herramientas como mensaje del usuario
        messages.append({"role": "user", "content": tool_results})

    else:
        # Se agoto el limite de iteraciones
        stop_reason = "max_iterations"
        logger.warning(
            "Se alcanzo el limite de %d iteraciones en el bucle de agente.",
            max_iterations,
        )

    return {
        "text": final_text,
        "tool_calls": tool_calls_log,
        "iterations": iteration,
        "stop_reason": stop_reason,
    }
