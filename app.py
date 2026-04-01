"""
app.py — Punto de entrada principal de DDMRP MonitorML.

Sirve el HTML estatico generado por Google Stitch (index.html) y expone
los endpoints de API que la UI necesita para funcionar:

  GET  /                         → index.html (UI de Stitch)
  POST /api/upload               → Carga de archivos Excel (PT, MAT, CAP)
  POST /api/analisis/ejecutar    → Ejecuta el pipeline AgenteOrquestador → AgenteML
  GET  /api/analisis/ultimo      → Resultado del ultimo analisis (buffers, KPIs)
  GET  /api/skus                 → Lista de SKUs con estado de buffer
  GET  /api/sku/{sku_code}       → Detalle de un SKU (buffer, MAPE, recomendacion)
  GET  /api/agente_meta/estado   → Estado de los 4 agentes (para Pantalla 3)
  GET  /api/agente_meta/pendientes → Propuestas pendientes de aprobacion
  POST /api/agente_meta/aprobar  → Aprueba una propuesta
  POST /api/agente_meta/rechazar → Rechaza una propuesta
  GET  /api/agente_meta/log      → Audit log completo
  POST /api/bot/configurar       → Guarda configuracion del bot de Telegram
  GET  /api/bot/estado           → Verifica conexion del bot de Telegram
  POST /api/chat                 → Envia un mensaje al AgenteOrquestador

Despliegue: uvicorn app:app --host 0.0.0.0 --port 7860
(HuggingFace Spaces usa el puerto 7860 por convencion)
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DDMRP MonitorML", docs_url=None, redoc_url=None)

# ─── Servir UI de Stitch ──────────────────────────────────────────────────────
# El HTML de Stitch debe estar en la raiz del proyecto como index.html.
# Si tiene assets (CSS/JS inline o externos), se sirven desde /static/.
_STATIC_DIR = Path(__file__).parent / "static"
_INDEX_HTML = Path(__file__).parent / "index.html"

if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_ui():
    if not _INDEX_HTML.exists():
        return JSONResponse(
            {"error": "index.html no encontrado. Coloca el HTML de Stitch en la raiz del proyecto."},
            status_code=404,
        )
    return FileResponse(str(_INDEX_HTML), media_type="text/html")


# ─── Modelos Pydantic ──────────────────────────────────────────────────────────

class MensajeChat(BaseModel):
    mensaje: str
    thread_id: str = "default"


class ConfigBot(BaseModel):
    bot_token: str
    chat_id_equipo: str
    chat_id_admin: str
    alertas_activas: bool = True
    umbral_x: float = 0.15
    umbral_y: float = 0.25
    umbral_z: float = 0.40


class AprobacionRequest(BaseModel):
    recommendation_id: str
    usuario: str = "admin_ui"


# ─── Helper: leer Excel desde bytes ──────────────────────────────────────────

async def _excel_a_dataframe(file: UploadFile) -> pd.DataFrame:
    contenido = await file.read()
    return pd.read_excel(io.BytesIO(contenido), engine="openpyxl")


# ─── Endpoints de carga y analisis ───────────────────────────────────────────

@app.post("/api/upload")
async def upload_excels(
    pt: UploadFile = File(..., description="Excel de Productos Terminados"),
    mat: UploadFile = File(..., description="Excel de Materiales"),
    cap: UploadFile = File(..., description="Excel de Capacidad"),
):
    """
    Recibe los tres archivos Excel, los limpia y retorna vista previa de 5 filas
    mas el reporte de calidad. NO ejecuta el analisis completo.
    """
    try:
        df_pt = await _excel_a_dataframe(pt)
        df_mat = await _excel_a_dataframe(mat)
        df_cap = await _excel_a_dataframe(cap)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error leyendo archivos: {e}")

    from ml.cleaning import clean_all
    cleaning = clean_all(df_pt, df_mat, df_cap)

    def df_preview(df: pd.DataFrame) -> list[dict]:
        return df.head(5).fillna("").to_dict(orient="records")

    return {
        "preview_pt": df_preview(cleaning.df_pt),
        "preview_mat": df_preview(cleaning.df_mat),
        "preview_cap": df_preview(cleaning.df_cap),
        "reporte": {
            "pt": {
                "total": cleaning.report.total_pt,
                "validos": cleaning.report.validos_pt,
                "advertencias": cleaning.report.advertencias_pt,
                "errores": cleaning.report.errores_pt,
            },
            "mat": {
                "total": cleaning.report.total_mat,
                "validos": cleaning.report.validos_mat,
                "advertencias": cleaning.report.advertencias_mat,
                "errores": cleaning.report.errores_mat,
            },
            "cap": {
                "total": cleaning.report.total_cap,
                "validos": cleaning.report.validos_cap,
                "advertencias": cleaning.report.advertencias_cap,
                "errores": cleaning.report.errores_cap,
            },
        },
    }


@app.post("/api/analisis/ejecutar")
async def ejecutar_analisis(
    pt: UploadFile = File(...),
    mat: UploadFile = File(...),
    cap: UploadFile = File(...),
):
    """
    Ejecuta el pipeline completo: limpieza → ABC-XYZ → XGBoost+LSTM → buffers → recomendaciones.
    Persiste resultados en Supabase y retorna KPIs del analisis.
    """
    try:
        df_pt = await _excel_a_dataframe(pt)
        df_mat = await _excel_a_dataframe(mat)
        df_cap = await _excel_a_dataframe(cap)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error leyendo archivos: {e}")

    # Crear registro del run en Supabase
    from database.client import get_client
    db = get_client()
    analysis_run_id = str(uuid.uuid4())
    db.table("analysis_runs").insert({
        "id": analysis_run_id,
        "status": "en_progreso",
        "tipo_items": "AMBOS",
        "created_at": datetime.utcnow().isoformat(),
    }).execute()

    # Ejecutar pipeline
    from agents.agente_ml import ejecutar_pipeline
    try:
        resultado = ejecutar_pipeline(
            df_pt_raw=df_pt,
            df_mat_raw=df_mat,
            df_cap_raw=df_cap,
            analysis_run_id=analysis_run_id,
        )
    except Exception as e:
        db.table("analysis_runs").update({"status": "error"}).eq("id", analysis_run_id).execute()
        logger.exception("Error en pipeline")
        raise HTTPException(status_code=500, detail=f"Error en el pipeline: {e}")

    # Tambien ejecutar ciclo reactivo del AgenteMeta
    from agents.agente_meta import ejecutar_ciclo_reactivo
    try:
        ejecutar_ciclo_reactivo()
    except Exception as e:
        logger.warning("Error en ciclo reactivo AgenteMeta: %s", e)

    buf = resultado["buffer_result"]
    return {
        "analysis_run_id": analysis_run_id,
        "total_skus": len(resultado["abcxyz"].df),
        "skus_zona_roja": len(buf.skus_zona_roja),
        "skus_riesgo_critico": len(buf.skus_riesgo_critico),
        "skus_canibalismo": len(buf.skus_canibalismo),
        "mape_promedio": resultado["mape_promedio"],
        "recomendaciones_generadas": len(resultado["recomendaciones"]),
    }


# ─── Endpoints de consulta de resultados ─────────────────────────────────────

@app.get("/api/analisis/ultimo")
async def ultimo_analisis():
    """Retorna KPIs del ultimo analisis completado."""
    from database.client import get_client
    db = get_client()
    run = (
        db.table("analysis_runs")
        .select("*")
        .eq("status", "completado")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not run.data:
        return {"sin_datos": True}
    r = run.data[0]
    run_id = r["id"]

    zona_roja = db.table("buffer_states").select("id", count="exact").eq("analysis_run_id", run_id).eq("zona_actual", "ROJA").execute()
    criticos = db.table("buffer_states").select("id", count="exact").eq("analysis_run_id", run_id).eq("nivel_riesgo", "CRITICO").execute()
    mapes = db.table("ml_mape_history").select("mape").eq("analysis_run_id", run_id).execute()
    mape_vals = [float(m["mape"]) for m in (mapes.data or [])]

    return {
        "analysis_run_id": run_id,
        "fecha": r["created_at"],
        "total_skus": r.get("total_skus"),
        "skus_zona_roja": zona_roja.count or 0,
        "skus_riesgo_critico": criticos.count or 0,
        "mape_promedio": sum(mape_vals) / len(mape_vals) if mape_vals else None,
    }


@app.get("/api/skus")
async def listar_skus(tipo: str | None = None, zona: str | None = None):
    """
    Lista de SKUs con su estado de buffer del ultimo analisis.
    Filtros opcionales: tipo (PT/MAT), zona (ROJA/AMARILLA/VERDE).
    """
    from database.client import get_client
    db = get_client()
    run = (
        db.table("analysis_runs")
        .select("id")
        .eq("status", "completado")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not run.data:
        return []
    run_id = run.data[0]["id"]

    query = (
        db.table("buffer_states")
        .select("sku_id, zona_actual, flujo_neto, nivel_riesgo, hay_canibalismo, capacidad_dispo_pct, on_hand, en_transito")
        .eq("analysis_run_id", run_id)
    )
    if zona:
        query = query.eq("zona_actual", zona.upper())

    res = query.execute()
    return res.data or []


@app.get("/api/sku/{sku_code}")
async def detalle_sku(sku_code: str):
    """
    Detalle completo de un SKU: buffer, historial MAPE, recomendacion estrategica,
    clasificacion ABC-XYZ.
    """
    from database.client import get_client
    db = get_client()

    sku_res = db.table("skus_master").select("*").eq("sku_code", sku_code.upper()).limit(1).execute()
    if not sku_res.data:
        raise HTTPException(status_code=404, detail=f"SKU '{sku_code}' no encontrado.")
    sku = sku_res.data[0]
    sku_id = sku["id"]

    run = (
        db.table("analysis_runs")
        .select("id")
        .eq("status", "completado")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    run_id = run.data[0]["id"] if run.data else None

    buffer = {}
    clasificacion = {}
    recomendacion = {}
    mape_historia = []

    if run_id:
        buf_res = db.table("buffer_states").select("*").eq("analysis_run_id", run_id).eq("sku_id", sku_id).limit(1).execute()
        buffer = buf_res.data[0] if buf_res.data else {}

        clf_res = db.table("abcxyz_classifications").select("*").eq("analysis_run_id", run_id).eq("sku_id", sku_id).limit(1).execute()
        clasificacion = clf_res.data[0] if clf_res.data else {}

        rec_res = (
            db.table("strategic_recommendations")
            .select("texto, tipo, prioridad")
            .eq("analysis_run_id", run_id)
            .eq("sku_id", sku_id)
            .order("prioridad", desc=False)
            .limit(1)
            .execute()
        )
        recomendacion = rec_res.data[0] if rec_res.data else {}

    mape_res = (
        db.table("ml_mape_history")
        .select("mape, r2, periodo_inicio, periodo_fin")
        .eq("sku_id", sku_id)
        .order("periodo_inicio", desc=False)
        .execute()
    )
    mape_historia = mape_res.data or []

    return {
        "sku": sku,
        "buffer": buffer,
        "clasificacion": clasificacion,
        "recomendacion": recomendacion,
        "mape_historia": mape_historia,
    }


# ─── Endpoints de AgenteMeta (Pantalla 3) ────────────────────────────────────

@app.get("/api/agente_meta/estado")
async def estado_agentes():
    """Retorna el estado de los 4 agentes para las tarjetas de Pantalla 3."""
    from database.client import get_client
    db = get_client()
    res = (
        db.table("agent_configs")
        .select("nombre, version, estado, updated_at, num_skills, modelo_llm, hash_version")
        .execute()
    )
    return res.data or []


@app.get("/api/agente_meta/pendientes")
async def pendientes_agente_meta():
    """Lista propuestas proactivas pendientes de aprobacion."""
    from agents.agente_meta import list_pending
    return list_pending()


@app.post("/api/agente_meta/aprobar")
async def aprobar_propuesta_endpoint(body: AprobacionRequest):
    """Aprueba una propuesta del AgenteMeta desde la UI."""
    from agents.agente_meta import aprobar_propuesta
    resultado = aprobar_propuesta(body.recommendation_id, body.usuario)
    if "error" in resultado:
        raise HTTPException(status_code=400, detail=resultado["error"])
    return resultado


@app.post("/api/agente_meta/rechazar")
async def rechazar_propuesta_endpoint(body: AprobacionRequest):
    """Rechaza una propuesta del AgenteMeta desde la UI."""
    from agents.agente_meta import rechazar_propuesta
    return rechazar_propuesta(body.recommendation_id, body.usuario)


@app.get("/api/agente_meta/log")
async def audit_log(limit: int = 50):
    """Retorna el audit log de cambios aplicados por AgenteMeta."""
    from database.client import get_client
    db = get_client()
    res = (
        db.table("agent_lab_changes")
        .select("agente_afectado, descripcion, hash_antes, hash_despues, aplicado_por, created_at")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return res.data or []


# ─── Endpoints de configuracion del bot ───────────────────────────────────────

@app.post("/api/bot/configurar")
async def configurar_bot(config: ConfigBot):
    """
    Guarda la configuracion del bot de Telegram en Supabase.
    Los tokens se guardan encriptados en produccion (aqui se guardan en texto
    plano como placeholder — usar Supabase Vault en produccion).
    """
    from database.client import get_client
    db = get_client()
    # Verificar que el agente notificador existe en agent_configs
    res = db.table("agent_configs").select("id").eq("nombre", "AgenteNotificador").limit(1).execute()
    if not res.data:
        db.table("agent_configs").insert({
            "nombre": "AgenteNotificador",
            "version": 1,
            "modelo_llm": "none",
            "estado": "activo",
        }).execute()

    # Guardar config como skill del agente notificador (solo metadatos, no el token)
    db.table("agent_configs").update({
        "herramientas": str({
            "chat_id_equipo": config.chat_id_equipo,
            "chat_id_admin": config.chat_id_admin,
            "alertas_activas": config.alertas_activas,
            "umbral_x": config.umbral_x,
            "umbral_y": config.umbral_y,
            "umbral_z": config.umbral_z,
        }),
        "updated_at": datetime.utcnow().isoformat(),
    }).eq("nombre", "AgenteNotificador").execute()

    return {"ok": True, "mensaje": "Configuracion del bot guardada correctamente."}


@app.get("/api/bot/estado")
async def estado_bot():
    """Verifica si el bot de Telegram esta configurado y responde."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not token:
        return {"conectado": False, "razon": "TELEGRAM_BOT_TOKEN no configurado."}

    try:
        import httpx
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"https://api.telegram.org/bot{token}/getMe")
            if r.status_code == 200:
                data = r.json()
                return {"conectado": True, "bot": data.get("result", {}).get("username")}
            return {"conectado": False, "razon": f"HTTP {r.status_code}"}
    except Exception as e:
        return {"conectado": False, "razon": str(e)}


# ─── Endpoint de chat con el AgenteOrquestador ───────────────────────────────

@app.post("/api/chat")
async def chat(body: MensajeChat):
    """Envia un mensaje al AgenteOrquestador y retorna la respuesta."""
    from agents.orquestador import procesar_mensaje
    try:
        respuesta = procesar_mensaje(mensaje=body.mensaje, thread_id=body.thread_id)
        return {"respuesta": respuesta}
    except Exception as e:
        logger.exception("Error procesando mensaje en orquestador")
        raise HTTPException(status_code=500, detail=str(e))


# ─── Arranque directo ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
