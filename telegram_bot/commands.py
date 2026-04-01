"""
Handlers de comandos del AgenteNotificador.

Lee y escribe Supabase directamente — sin LLM, sin depender del Space de HF.

Canal del equipo de planeacion:
  /status [SKU]    — zona, on-hand, flujo neto, CV, riesgo capacidad.
  /riesgo          — ranking completo de riesgo critico.
  /top_rojo        — todos los SKUs en zona roja.
  /reporte         — resumen ejecutivo del ultimo analisis.
  /simular [SKU] [cantidad] — what-if sin modificar datos.

Canal del administrador:
  /aprobar [id]    — aprueba una propuesta proactiva de AgenteMeta.
  /rechazar [id]   — rechaza una propuesta.
  /pendientes      — lista propuestas pendientes.
"""

from __future__ import annotations

import logging
import os
from typing import Callable

from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

# IDs de chat autorizados (configurados via variables de entorno)
CHAT_ID_EQUIPO: str = os.environ.get("TELEGRAM_CHAT_ID_EQUIPO", "")
CHAT_ID_ADMIN: str = os.environ.get("TELEGRAM_CHAT_ID_ADMIN", "")


def _get_db() -> Client:
    return create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])


def _ultimo_run_id(db: Client) -> str | None:
    res = (
        db.table("analysis_runs")
        .select("id")
        .eq("status", "completado")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    return res.data[0]["id"] if res.data else None


# ─── Comandos del equipo de planeacion ───────────────────────────────────────

async def cmd_status(sku_code: str) -> str:
    """Retorna el estado actual del buffer de un SKU especifico."""
    db = _get_db()
    run_id = _ultimo_run_id(db)
    if not run_id:
        return "No hay analisis completados."

    # Buscar SKU en skus_master
    sku_res = db.table("skus_master").select("id, nombre, tipo").eq("sku_code", sku_code.upper()).limit(1).execute()
    if not sku_res.data:
        return f"SKU '{sku_code}' no encontrado en el catalogo."
    sku = sku_res.data[0]

    # Buffer state
    buf_res = (
        db.table("buffer_states")
        .select("zona_actual, flujo_neto, on_hand, en_transito, nivel_riesgo, capacidad_dispo_pct, hay_canibalismo")
        .eq("analysis_run_id", run_id)
        .eq("sku_id", sku["id"])
        .limit(1)
        .execute()
    )
    if not buf_res.data:
        return f"No hay datos de buffer para '{sku_code}' en el ultimo analisis."
    b = buf_res.data[0]

    # Clasificacion
    clf_res = (
        db.table("abcxyz_classifications")
        .select("clasificacion, coeficiente_var")
        .eq("analysis_run_id", run_id)
        .eq("sku_id", sku["id"])
        .limit(1)
        .execute()
    )
    clf = clf_res.data[0] if clf_res.data else {}

    cap_txt = f"{b['capacidad_dispo_pct']*100:.1f}%" if b.get("capacidad_dispo_pct") is not None else "N/D"
    canibalismo = " | CANIBALISMO DETECTADO" if b.get("hay_canibalismo") else ""

    return (
        f"SKU: {sku_code} ({sku.get('nombre', '')} | {sku['tipo']})\n"
        f"Zona: {b['zona_actual']} | Flujo Neto: {b['flujo_neto']:.0f}\n"
        f"On-Hand: {b['on_hand']:.0f} | En Transito: {b['en_transito']:.0f}\n"
        f"CV: {clf.get('coeficiente_var', 'N/D')} | Clasificacion: {clf.get('clasificacion', 'N/D')}\n"
        f"Cap. Disponible: {cap_txt} | Riesgo: {b['nivel_riesgo']}{canibalismo}"
    )


async def cmd_riesgo() -> str:
    """Retorna ranking completo de SKUs con riesgo critico."""
    db = _get_db()
    run_id = _ultimo_run_id(db)
    if not run_id:
        return "No hay analisis completados."

    res = (
        db.table("buffer_states")
        .select("sku_id, zona_actual, flujo_neto, nivel_riesgo, hay_canibalismo")
        .eq("analysis_run_id", run_id)
        .eq("nivel_riesgo", "CRITICO")
        .order("flujo_neto", desc=False)
        .limit(20)
        .execute()
    )
    if not res.data:
        return "No hay SKUs en riesgo critico en el ultimo analisis."

    lineas = ["RANKING DE RIESGO CRITICO (top 20):"]
    for i, r in enumerate(res.data, 1):
        can = " [CANIBALISMO]" if r.get("hay_canibalismo") else ""
        lineas.append(
            f"{i}. Zona:{r['zona_actual']} FN:{r['flujo_neto']:.0f}{can}"
        )
    return "\n".join(lineas)


async def cmd_top_rojo() -> str:
    """Retorna todos los SKUs en zona roja."""
    db = _get_db()
    run_id = _ultimo_run_id(db)
    if not run_id:
        return "No hay analisis completados."

    res = (
        db.table("buffer_states")
        .select("sku_id, flujo_neto, on_hand")
        .eq("analysis_run_id", run_id)
        .eq("zona_actual", "ROJA")
        .order("flujo_neto", desc=False)
        .execute()
    )
    if not res.data:
        return "No hay SKUs en zona roja."

    lineas = [f"SKUs EN ZONA ROJA: {len(res.data)}"]
    for r in res.data[:30]:
        lineas.append(f"  FN:{r['flujo_neto']:.0f} OH:{r['on_hand']:.0f}")
    return "\n".join(lineas)


async def cmd_reporte() -> str:
    """Resumen ejecutivo del ultimo analisis."""
    db = _get_db()
    run = (
        db.table("analysis_runs")
        .select("id, created_at, total_skus, skus_pt, skus_mat")
        .eq("status", "completado")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not run.data:
        return "No hay analisis completados."
    r = run.data[0]
    run_id = r["id"]

    zona_roja = db.table("buffer_states").select("id").eq("analysis_run_id", run_id).eq("zona_actual", "ROJA").execute()
    criticos = db.table("buffer_states").select("id").eq("analysis_run_id", run_id).eq("nivel_riesgo", "CRITICO").execute()
    canibalismo = db.table("buffer_states").select("id").eq("analysis_run_id", run_id).eq("hay_canibalismo", True).execute()

    mape_res = db.table("ml_mape_history").select("mape").eq("analysis_run_id", run_id).execute()
    mapes = [float(m["mape"]) for m in (mape_res.data or [])]
    mape_prom = f"{sum(mapes)/len(mapes):.2f}%" if mapes else "N/D"

    return (
        f"REPORTE — {r['created_at'][:10]}\n"
        f"SKUs totales: {r['total_skus']} (PT: {r.get('skus_pt','?')} | MAT: {r.get('skus_mat','?')})\n"
        f"Zona roja: {len(zona_roja.data)}\n"
        f"Riesgo critico: {len(criticos.data)}\n"
        f"Canibalismo: {len(canibalismo.data)}\n"
        f"MAPE promedio: {mape_prom}"
    )


async def cmd_simular(sku_code: str, cantidad: float) -> str:
    """
    What-if: recalcula flujo neto con la cantidad simulada (sin modificar datos reales).
    """
    db = _get_db()
    run_id = _ultimo_run_id(db)
    if not run_id:
        return "No hay analisis completados."

    sku_res = db.table("skus_master").select("id").eq("sku_code", sku_code.upper()).limit(1).execute()
    if not sku_res.data:
        return f"SKU '{sku_code}' no encontrado."

    buf_res = (
        db.table("buffer_states")
        .select("on_hand, en_transito, demanda_calif, zona_roja, zona_amarilla, zona_verde, zona_actual, flujo_neto")
        .eq("analysis_run_id", run_id)
        .eq("sku_id", sku_res.data[0]["id"])
        .limit(1)
        .execute()
    )
    if not buf_res.data:
        return f"No hay buffer para '{sku_code}'."
    b = buf_res.data[0]

    flujo_sim = b["on_hand"] + b["en_transito"] - b["demanda_calif"] + cantidad
    zona_sim = (
        "ROJA" if flujo_sim <= b["zona_roja"]
        else "AMARILLA" if flujo_sim <= b["zona_amarilla"]
        else "VERDE"
    )

    return (
        f"SIMULACION — {sku_code} + {cantidad:.0f} unidades (sin modificar datos)\n"
        f"Flujo Neto actual: {b['flujo_neto']:.0f} ({b['zona_actual']})\n"
        f"Flujo Neto simulado: {flujo_sim:.0f} ({zona_sim})"
    )


# ─── Comandos del administrador ───────────────────────────────────────────────

async def cmd_aprobar(recommendation_id: str, aprobado_por: str) -> str:
    """Aprueba una propuesta del AgenteMeta."""
    from agents.agente_meta import aprobar_propuesta
    resultado = aprobar_propuesta(recommendation_id, aprobado_por)
    if "error" in resultado:
        return f"Error: {resultado['error']}"
    return f"Propuesta {recommendation_id[:8]}... aprobada correctamente."


async def cmd_rechazar(recommendation_id: str, rechazado_por: str) -> str:
    """Rechaza una propuesta del AgenteMeta."""
    from agents.agente_meta import rechazar_propuesta
    resultado = rechazar_propuesta(recommendation_id, rechazado_por)
    return f"Propuesta {recommendation_id[:8]}... rechazada."


async def cmd_pendientes() -> str:
    """Lista propuestas pendientes de aprobacion."""
    from agents.agente_meta import list_pending
    pendientes = list_pending()
    if not pendientes:
        return "No hay propuestas pendientes de aprobacion."
    lineas = [f"PROPUESTAS PENDIENTES: {len(pendientes)}"]
    for p in pendientes:
        lineas.append(
            f"ID: {p['id'][:8]}... | Agente: {p['agente_objetivo']} | Accion: {p['accion']}\n"
            f"  {p['descripcion'][:80]}"
        )
    return "\n".join(lineas)
