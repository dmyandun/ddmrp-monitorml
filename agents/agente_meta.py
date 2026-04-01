"""
AgenteMeta — meta-agente de auto-mejora del sistema DDMRP MonitorML.

Nunca interviene en el pipeline de planeacion.
Dos modos de operacion:

REACTIVO (auto-aplica sin aprobacion):
  - Correccion de patrones de error repetidos.
  - Ajuste de hiperparametros si MAPE sube consistentemente.
  - Actualizacion de umbrales CV con evidencia estadistica.

PROACTIVO (requiere aprobacion del admin via canal Telegram separado):
  - Anadir herramientas a agentes.
  - Reestructurar system prompts.
  - Cambiar modelos LLM.
  - Crear nuevos sub-agentes.

Las 5 condiciones para proponer creacion de sub-agentes:
  1. El agente objetivo supera 8 skills en Supabase (advertencia en 5).
  2. Clasificacion proactiva — nunca auto-aplica.
  3. Evidencia trazable con score de relevancia >= 0.8 en Supabase.
  4. Propuesta incluye: nombre, system_prompt, herramientas, modelo, agente_padre.
  5. Aprobacion explicita del admin con /aprobar [id].

Audit log completo en Supabase con hash SHA256 antes/despues de cada cambio.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime

from agents.framework import run_agent, DEFAULT_MODEL
from database.client import get_client

logger = logging.getLogger(__name__)

# Umbrales de skills
_SKILLS_ADVERTENCIA = 5
_SKILLS_PROPUESTA = 8

# Score minimo de relevancia para evidencia valida
_SCORE_RELEVANCIA_MIN = 0.8

# Numero de periodos consecutivos con MAPE creciente para disparar ajuste
_PERIODOS_MAPE_CRECIENTE = 3


# ─── Herramientas del AgenteMeta ──────────────────────────────────────────────

def get_agent_config(nombre: str) -> dict:
    """Retorna la configuracion actual de un agente desde Supabase."""
    db = get_client()
    res = (
        db.table("agent_configs")
        .select("*")
        .eq("nombre", nombre)
        .limit(1)
        .execute()
    )
    if res.data:
        return res.data[0]
    return {"error": f"Agente '{nombre}' no encontrado."}


def apply_skill_update(
    nombre_agente: str,
    nueva_skill: dict,
    justificacion: str,
) -> dict:
    """
    Agrega una skill reactiva a un agente (sin aprobacion) y registra en audit log.
    La skill debe tener: {nombre, descripcion, tipo}.
    """
    db = get_client()
    config = get_agent_config(nombre_agente)
    if "error" in config:
        return config

    skills_actuales = config.get("skills", [])
    if isinstance(skills_actuales, str):
        skills_actuales = json.loads(skills_actuales)

    # Hash antes del cambio
    hash_antes = _hash_config(config)

    # Agregar skill
    skills_actuales.append(nueva_skill)
    config_nueva = {**config, "skills": skills_actuales, "updated_at": datetime.utcnow().isoformat()}
    hash_despues = _hash_config(config_nueva)

    db.table("agent_configs").update({
        "skills": json.dumps(skills_actuales),
        "updated_at": config_nueva["updated_at"],
        "hash_version": hash_despues,
    }).eq("nombre", nombre_agente).execute()

    _registrar_cambio(
        agente=nombre_agente,
        descripcion=f"Skill reactiva agregada: {nueva_skill.get('nombre', '?')}. {justificacion}",
        hash_antes=hash_antes,
        hash_despues=hash_despues,
        config_antes=config,
        config_despues=config_nueva,
    )

    return {"ok": True, "num_skills": len(skills_actuales), "hash": hash_despues[:8]}


def create_recommendation(
    agente_objetivo: str,
    accion: str,
    descripcion: str,
    justificacion: str,
    research_id: str | None = None,
    propuesta_config: dict | None = None,
) -> dict:
    """
    Crea una recomendacion PROACTIVA pendiente de aprobacion del admin.
    Valida las 5 condiciones antes de crear si la accion es NUEVO_SUBAGENTE.
    """
    db = get_client()

    if accion == "NUEVO_SUBAGENTE":
        resultado = _validar_condiciones_subagente(agente_objetivo, research_id, propuesta_config)
        if not resultado["valido"]:
            return {"error": resultado["razon"]}

    rec_id = str(uuid.uuid4())
    db.table("agent_lab_recommendations").insert({
        "id": rec_id,
        "research_id": research_id,
        "agente_objetivo": agente_objetivo,
        "tipo": "PROACTIVO",
        "accion": accion,
        "descripcion": descripcion,
        "justificacion": justificacion,
        "propuesta_config": json.dumps(propuesta_config) if propuesta_config else None,
        "estado": "pendiente",
    }).execute()

    return {"ok": True, "recommendation_id": rec_id}


def list_pending() -> list[dict]:
    """Lista todas las recomendaciones pendientes de aprobacion."""
    db = get_client()
    res = (
        db.table("agent_lab_recommendations")
        .select("id, agente_objetivo, accion, descripcion, justificacion, created_at")
        .eq("estado", "pendiente")
        .order("created_at", desc=True)
        .execute()
    )
    return res.data or []


def create_agent(
    nombre: str,
    system_prompt: str,
    herramientas: list[str],
    modelo: str,
    agente_padre: str,
    recommendation_id: str,
    aprobado_por: str,
) -> dict:
    """
    Crea un nuevo sub-agente en agent_configs.
    Solo se puede llamar despues de que el admin haya aprobado la propuesta.
    """
    db = get_client()

    # Verificar que la recomendacion existe y esta aprobada
    res = (
        db.table("agent_lab_recommendations")
        .select("estado, aprobado_por")
        .eq("id", recommendation_id)
        .limit(1)
        .execute()
    )
    if not res.data or res.data[0]["estado"] != "aprobado":
        return {"error": "La recomendacion no existe o no esta aprobada."}

    config = {
        "nombre": nombre,
        "version": 1,
        "system_prompt": system_prompt,
        "modelo_llm": modelo,
        "skills": json.dumps([]),
        "herramientas": json.dumps(herramientas),
        "agente_padre": agente_padre,
        "estado": "activo",
    }
    hash_v = _hash_config(config)
    config["hash_version"] = hash_v

    db.table("agent_configs").insert(config).execute()

    # Marcar recomendacion como aplicada
    db.table("agent_lab_recommendations").update({
        "estado": "aplicado",
    }).eq("id", recommendation_id).execute()

    _registrar_cambio(
        agente=nombre,
        descripcion=f"Nuevo sub-agente creado. Padre: {agente_padre}. Aprobado por: {aprobado_por}.",
        hash_antes="0" * 64,
        hash_despues=hash_v,
        config_antes={},
        config_despues=config,
    )

    return {"ok": True, "agente": nombre, "hash": hash_v[:8]}


# ─── Validacion de las 5 condiciones para sub-agentes ────────────────────────

def _validar_condiciones_subagente(
    agente_objetivo: str,
    research_id: str | None,
    propuesta_config: dict | None,
) -> dict:
    """
    Verifica las 5 condiciones obligatorias para proponer un nuevo sub-agente.
    Retorna {valido: bool, razon: str}.
    """
    db = get_client()

    # Condicion 1: agente objetivo supera 8 skills
    config = get_agent_config(agente_objetivo)
    if "error" in config:
        return {"valido": False, "razon": f"Condicion 1 fallida: {config['error']}"}
    skills = config.get("skills", [])
    if isinstance(skills, str):
        skills = json.loads(skills)
    num_skills = len(skills)
    if num_skills < _SKILLS_PROPUESTA:
        return {
            "valido": False,
            "razon": (
                f"Condicion 1 fallida: el agente '{agente_objetivo}' tiene {num_skills} skills "
                f"(se requieren >= {_SKILLS_PROPUESTA} para proponer sub-agente)."
            ),
        }

    # Condicion 2: clasificacion proactiva (garantizada por el tipo='PROACTIVO' en create_recommendation)
    # Se valida en el flujo de llamada, no aqui.

    # Condicion 3: evidencia trazable con score >= 0.8
    if not research_id:
        return {"valido": False, "razon": "Condicion 3 fallida: se requiere research_id con evidencia trazable."}
    res = (
        db.table("agent_lab_research")
        .select("score_relevancia, aprobado")
        .eq("id", research_id)
        .limit(1)
        .execute()
    )
    if not res.data:
        return {"valido": False, "razon": "Condicion 3 fallida: research_id no encontrado en Supabase."}
    score = float(res.data[0]["score_relevancia"])
    if score < _SCORE_RELEVANCIA_MIN:
        return {
            "valido": False,
            "razon": (
                f"Condicion 3 fallida: score de relevancia {score:.2f} < {_SCORE_RELEVANCIA_MIN} requerido."
            ),
        }

    # Condicion 4: propuesta incluye nombre, system_prompt, herramientas, modelo, agente_padre
    if not propuesta_config:
        return {"valido": False, "razon": "Condicion 4 fallida: propuesta_config es obligatoria."}
    campos_req = {"nombre", "system_prompt", "herramientas", "modelo", "agente_padre"}
    faltantes = campos_req - set(propuesta_config.keys())
    if faltantes:
        return {"valido": False, "razon": f"Condicion 4 fallida: faltan campos {faltantes} en propuesta_config."}

    # Condicion 5: aprobacion explicita del admin (se valida al llamar create_agent, no aqui)
    # La propuesta queda en estado 'pendiente' hasta /aprobar [id].

    return {"valido": True, "razon": "Todas las condiciones validadas."}


# ─── Logica reactiva ──────────────────────────────────────────────────────────

def _detectar_mape_creciente() -> list[str]:
    """
    Retorna SKUs cuyo MAPE ha crecido en los ultimos N periodos consecutivos.
    """
    db = get_client()
    try:
        res = (
            db.table("ml_mape_history")
            .select("sku_id, mape, created_at")
            .order("created_at", desc=False)
            .execute()
        )
        if not res.data:
            return []

        import pandas as pd
        df = pd.DataFrame(res.data)
        df["created_at"] = pd.to_datetime(df["created_at"])
        df = df.sort_values(["sku_id", "created_at"])

        skus_crecientes = []
        for sku_id, grupo in df.groupby("sku_id"):
            mapes = grupo["mape"].values
            if len(mapes) < _PERIODOS_MAPE_CRECIENTE:
                continue
            ultimos = mapes[-_PERIODOS_MAPE_CRECIENTE:]
            if all(ultimos[i] < ultimos[i + 1] for i in range(len(ultimos) - 1)):
                skus_crecientes.append(str(sku_id))

        return skus_crecientes
    except Exception as e:
        logger.error("Error detectando MAPE creciente: %s", e)
        return []


def ejecutar_ciclo_reactivo() -> dict:
    """
    Ejecuta el ciclo reactivo del AgenteMeta:
    - Detecta patrones de MAPE creciente.
    - Aplica ajuste de hiperparametros si corresponde.
    - Registra cambios en audit log.

    Retorna resumen de acciones tomadas.
    """
    acciones = []

    skus_problema = _detectar_mape_creciente()
    if skus_problema:
        logger.info("MAPE creciente detectado en %d SKUs", len(skus_problema))

        # Registro en agent_lab_research
        db = get_client()
        research_id = str(uuid.uuid4())
        db.table("agent_lab_research").insert({
            "id": research_id,
            "agente_objetivo": "AgenteML",
            "tipo_evidencia": "MAPE_CRECIENTE",
            "descripcion": f"MAPE creciente por {_PERIODOS_MAPE_CRECIENTE} periodos en {len(skus_problema)} SKUs.",
            "score_relevancia": min(0.5 + len(skus_problema) * 0.05, 1.0),
            "datos_raw": json.dumps({"skus": skus_problema}),
            "aprobado": False,
        }).execute()

        # Aplicar ajuste reactivo: reducir learning_rate de XGBoost
        resultado_skill = apply_skill_update(
            nombre_agente="AgenteML",
            nueva_skill={
                "nombre": "ajuste_lr_xgb",
                "descripcion": f"Reduccion de learning_rate XGBoost por MAPE creciente en {len(skus_problema)} SKUs.",
                "tipo": "REACTIVO",
                "timestamp": datetime.utcnow().isoformat(),
            },
            justificacion=f"MAPE creciente detectado en: {skus_problema[:5]}",
        )
        acciones.append({
            "tipo": "AJUSTE_HIPERPARAMETROS",
            "descripcion": "Learning rate XGBoost ajustado por MAPE creciente.",
            "skus_afectados": len(skus_problema),
            "hash": resultado_skill.get("hash"),
        })

    return {"acciones_reactivas": acciones, "timestamp": datetime.utcnow().isoformat()}


# ─── Aprobacion y rechazo de propuestas ──────────────────────────────────────

def aprobar_propuesta(recommendation_id: str, aprobado_por: str) -> dict:
    """Marca una propuesta como aprobada. Llamado desde el bot de Telegram o la UI."""
    db = get_client()
    res = (
        db.table("agent_lab_recommendations")
        .select("id, estado, accion, propuesta_config, agente_objetivo")
        .eq("id", recommendation_id)
        .limit(1)
        .execute()
    )
    if not res.data:
        return {"error": "Propuesta no encontrada."}
    if res.data[0]["estado"] != "pendiente":
        return {"error": f"La propuesta ya tiene estado: {res.data[0]['estado']}"}

    db.table("agent_lab_recommendations").update({
        "estado": "aprobado",
        "aprobado_por": aprobado_por,
        "aprobado_at": datetime.utcnow().isoformat(),
    }).eq("id", recommendation_id).execute()

    rec = res.data[0]

    # Si la accion es NUEVO_SUBAGENTE, crear el agente automaticamente
    if rec["accion"] == "NUEVO_SUBAGENTE" and rec.get("propuesta_config"):
        config = (
            json.loads(rec["propuesta_config"])
            if isinstance(rec["propuesta_config"], str)
            else rec["propuesta_config"]
        )
        create_agent(
            nombre=config["nombre"],
            system_prompt=config["system_prompt"],
            herramientas=config.get("herramientas", []),
            modelo=config.get("modelo", DEFAULT_MODEL),
            agente_padre=config["agente_padre"],
            recommendation_id=recommendation_id,
            aprobado_por=aprobado_por,
        )

    return {"ok": True, "estado": "aprobado", "recommendation_id": recommendation_id}


def rechazar_propuesta(recommendation_id: str, rechazado_por: str) -> dict:
    """Marca una propuesta como rechazada."""
    db = get_client()
    db.table("agent_lab_recommendations").update({
        "estado": "rechazado",
        "aprobado_por": rechazado_por,
        "aprobado_at": datetime.utcnow().isoformat(),
    }).eq("id", recommendation_id).execute()
    return {"ok": True, "estado": "rechazado"}


# ─── Utilidades ───────────────────────────────────────────────────────────────

def _hash_config(config: dict) -> str:
    """Calcula SHA256 del contenido de una configuracion de agente."""
    contenido = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(contenido.encode()).hexdigest()


def _registrar_cambio(
    agente: str,
    descripcion: str,
    hash_antes: str,
    hash_despues: str,
    config_antes: dict,
    config_despues: dict,
    recommendation_id: str | None = None,
) -> None:
    """Inserta un registro en agent_lab_changes (audit log)."""
    try:
        db = get_client()
        db.table("agent_lab_changes").insert({
            "recommendation_id": recommendation_id,
            "agente_afectado": agente,
            "descripcion": descripcion,
            "hash_antes": hash_antes,
            "hash_despues": hash_despues,
            "config_antes": json.dumps(config_antes),
            "config_despues": json.dumps(config_despues),
            "aplicado_por": "AgenteMeta",
        }).execute()
    except Exception as e:
        logger.error("Error registrando cambio en audit log: %s", e)


# ─── Definicion de herramientas para el framework ─────────────────────────────

TOOLS_AGENTE_META = [
    {
        "name": "get_agent_config",
        "description": "Obtiene la configuracion actual de un agente por nombre.",
        "input_schema": {
            "type": "object",
            "properties": {"nombre": {"type": "string", "description": "Nombre del agente"}},
            "required": ["nombre"],
        },
    },
    {
        "name": "apply_skill_update",
        "description": "Agrega una skill reactiva a un agente sin necesitar aprobacion.",
        "input_schema": {
            "type": "object",
            "properties": {
                "nombre_agente": {"type": "string"},
                "nueva_skill": {
                    "type": "object",
                    "properties": {
                        "nombre": {"type": "string"},
                        "descripcion": {"type": "string"},
                        "tipo": {"type": "string"},
                    },
                    "required": ["nombre", "descripcion", "tipo"],
                },
                "justificacion": {"type": "string"},
            },
            "required": ["nombre_agente", "nueva_skill", "justificacion"],
        },
    },
    {
        "name": "create_recommendation",
        "description": "Crea una propuesta proactiva pendiente de aprobacion del admin.",
        "input_schema": {
            "type": "object",
            "properties": {
                "agente_objetivo": {"type": "string"},
                "accion": {"type": "string", "enum": [
                    "CORRECCION_PATRON", "AJUSTE_HIPERPARAMETROS", "ACTUALIZACION_UMBRAL",
                    "NUEVA_HERRAMIENTA", "NUEVO_PROMPT", "CAMBIO_MODELO", "NUEVO_SUBAGENTE",
                ]},
                "descripcion": {"type": "string"},
                "justificacion": {"type": "string"},
                "research_id": {"type": "string"},
                "propuesta_config": {"type": "object"},
            },
            "required": ["agente_objetivo", "accion", "descripcion", "justificacion"],
        },
    },
    {
        "name": "list_pending",
        "description": "Lista todas las propuestas proactivas pendientes de aprobacion.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "create_agent",
        "description": "Crea un nuevo sub-agente aprobado en agent_configs.",
        "input_schema": {
            "type": "object",
            "properties": {
                "nombre": {"type": "string"},
                "system_prompt": {"type": "string"},
                "herramientas": {"type": "array", "items": {"type": "string"}},
                "modelo": {"type": "string"},
                "agente_padre": {"type": "string"},
                "recommendation_id": {"type": "string"},
                "aprobado_por": {"type": "string"},
            },
            "required": ["nombre", "system_prompt", "herramientas", "modelo",
                         "agente_padre", "recommendation_id", "aprobado_por"],
        },
    },
]

TOOL_REGISTRY_AGENTE_META = {
    "get_agent_config": get_agent_config,
    "apply_skill_update": apply_skill_update,
    "create_recommendation": create_recommendation,
    "list_pending": list_pending,
    "create_agent": create_agent,
}

_SYSTEM_AGENTE_META = """
Eres AgenteMeta, el meta-agente de auto-mejora del sistema DDMRP MonitorML.
Tu responsabilidad es monitorear, analizar y mejorar los otros agentes del sistema.

NUNCA intervienes en el pipeline de planeacion de demanda DDMRP.

Cuando el usuario consulta sobre el estado de agentes, usa get_agent_config y list_pending.
Cuando detectas un patron de mejora REACTIVA, usa apply_skill_update directamente.
Cuando propones una mejora PROACTIVA, usa create_recommendation y espera aprobacion del admin.
Para crear un sub-agente: verifica las 5 condiciones obligatorias antes de usar create_recommendation.

Responde siempre en espanol, con precision tecnica y sin especulacion.
"""


def ejecutar_agente_meta(mensaje: str) -> str:
    """Punto de entrada llamado por el AgenteOrquestador."""
    result = run_agent(
        system_prompt=_SYSTEM_AGENTE_META,
        user_message=mensaje,
        tools=TOOLS_AGENTE_META,
        tool_registry=TOOL_REGISTRY_AGENTE_META,
        model=DEFAULT_MODEL,
        max_tokens=2048,
        max_iterations=10,
    )
    return result["text"] or "AgenteMeta no genero respuesta textual."
