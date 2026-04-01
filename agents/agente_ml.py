"""
AgenteML — pipeline completo de planeacion DDMRP.

Flujo:
  1. Limpieza de los tres DataFrames de entrada.
  2. Clasificacion ABC-XYZ con delta CV.
  3. XGBoost + LSTM: ciclo de aprendizaje incremental + proyecciones 30 dias.
  4. Calculos de buffers DDMRP + analisis de capacidad + canibalismo.
  5. Llamada LLM batch (una sola) para generar recomendaciones en texto natural.
  6. Persistencia de todos los resultados en Supabase.

NO es un agente LLM puro: los pasos 1-4 son funciones Python puras.
Solo el paso 5 usa el LLM (una vez, con el resultado completo como contexto).
"""

from __future__ import annotations

import json
import logging
import pickle
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

from agents.framework import run_agent, DEFAULT_MODEL
from database.client import get_client
from ml.cleaning import clean_all, CleaningResult
from ml.abcxyz import clasificar_abcxyz, ABCXYZResult
from ml.forecasting import entrenar_y_proyectar, ForecastResult, SKUForecast
from ml.buffers import calcular_buffers, BufferResult, BufferSKU

logger = logging.getLogger(__name__)


# ─── System prompt para recomendaciones ──────────────────────────────────────

_SYSTEM_RECOMENDACIONES = """
Eres el analista estrategico del sistema DDMRP MonitorML.
Recibes el resultado completo de un analisis de planeacion y debes generar
recomendaciones en texto natural, en espanol, para el equipo de supply chain.

Para cada SKU critico genera UNA recomendacion concisa (2-4 oraciones) que incluya:
- Ajuste de zona en dias segun estacionalidad y CV actual.
- Cambio de estrategia si la clasificacion cambio respecto al periodo anterior.
- Alerta de canibalismo si el SKU comparte linea con otro en zona critica.
- Sugerencia de pre-buffer ante picos estacionales si aplica.

Formato de respuesta: JSON array donde cada elemento es:
{
  "sku_code": "...",
  "tipo": "AJUSTE_ZONA|CAMBIO_ESTRATEGIA|ALERTA_CANIBALISMO|PRE_BUFFER|GENERAL",
  "prioridad": 1-5,
  "texto": "..."
}
"""


# ─── Carga de modelos previos desde Supabase ─────────────────────────────────

def _cargar_modelos_anteriores() -> tuple[bytes | None, bytes | None, bytes | None]:
    """Carga modelo XGBoost, LSTM y scaler desde Supabase (ultima version)."""
    try:
        db = get_client()
        res = (
            db.table("ml_model_versions")
            .select("ruta_artefacto, modelo_tipo")
            .order("created_at", desc=True)
            .limit(3)
            .execute()
        )
        # En produccion se descargaria de Supabase Storage
        # Por ahora retorna None (primer entrenamiento)
        return None, None, None
    except Exception as e:
        logger.warning("No se pudieron cargar modelos anteriores: %s", e)
        return None, None, None


def _cargar_abcxyz_anterior() -> pd.DataFrame | None:
    """Carga la clasificacion ABC-XYZ del analisis anterior."""
    try:
        db = get_client()
        # Obtener el ultimo analysis_run completado
        runs = (
            db.table("analysis_runs")
            .select("id")
            .eq("status", "completado")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if not runs.data:
            return None
        last_run_id = runs.data[0]["id"]
        clasif = (
            db.table("abcxyz_classifications")
            .select("*")
            .eq("analysis_run_id", last_run_id)
            .execute()
        )
        return pd.DataFrame(clasif.data) if clasif.data else None
    except Exception as e:
        logger.warning("No se pudo cargar ABC-XYZ anterior: %s", e)
        return None


# ─── Persistencia en Supabase ─────────────────────────────────────────────────

def _guardar_analysis_run(analysis_run_id: str, total_skus: int, tipo_items: str) -> None:
    db = get_client()
    db.table("analysis_runs").update({
        "status": "completado",
        "total_skus": total_skus,
        "tipo_items": tipo_items,
        "periodo_fin": datetime.utcnow().date().isoformat(),
    }).eq("id", analysis_run_id).execute()


def _guardar_abcxyz(analysis_run_id: str, df_abcxyz: pd.DataFrame) -> None:
    db = get_client()
    records = []
    for _, row in df_abcxyz.iterrows():
        records.append({
            "analysis_run_id": analysis_run_id,
            "sku_id": row.get("sku_id", str(uuid.uuid4())),   # Se resuelve en produccion
            "clasificacion_abc": row["clasificacion_abc"],
            "clasificacion_xyz": row["clasificacion_xyz"],
            "coeficiente_var": float(row["cv"]),
            "cv_anterior": float(row["cv_anterior"]) if pd.notna(row.get("cv_anterior")) else None,
            "pct_acumulado": float(row["pct_acumulado"]) if pd.notna(row.get("pct_acumulado")) else None,
        })
    if records:
        db.table("abcxyz_classifications").insert(records).execute()


def _guardar_buffers(analysis_run_id: str, buffer_result: BufferResult) -> None:
    db = get_client()
    records = []
    for sku, buf in buffer_result.buffers.items():
        records.append({
            "analysis_run_id": analysis_run_id,
            "sku_id": str(uuid.uuid4()),  # Se resuelve con skus_master en produccion
            "zona_roja": buf.zona_roja,
            "zona_amarilla": buf.zona_amarilla,
            "zona_verde": buf.zona_verde,
            "on_hand": buf.on_hand,
            "en_transito": buf.en_transito,
            "demanda_calif": buf.demanda_calif,
            "qualified_spike": buf.qualified_spike,
            "zona_actual": buf.zona_actual,
            "hay_canibalismo": buf.hay_canibalismo,
            "nivel_riesgo": buf.nivel_riesgo,
            "capacidad_dispo_pct": buf.capacidad_dispo_pct,
        })
    if records:
        db.table("buffer_states").insert(records).execute()


def _guardar_mape(analysis_run_id: str, forecasts: dict[str, SKUForecast]) -> None:
    db = get_client()
    records = []
    for sku, fc in forecasts.items():
        if fc.mape is None:
            continue
        records.append({
            "analysis_run_id": analysis_run_id,
            "sku_id": str(uuid.uuid4()),
            "periodo_inicio": datetime.utcnow().date().isoformat(),
            "periodo_fin": datetime.utcnow().date().isoformat(),
            "mape": fc.mape,
            "r2": fc.r2,
            "proyeccion_ant": fc.proyeccion_anterior,
        })
    if records:
        db.table("ml_mape_history").insert(records).execute()


def _guardar_recomendaciones(analysis_run_id: str, recomendaciones: list[dict]) -> None:
    db = get_client()
    records = []
    for rec in recomendaciones:
        records.append({
            "analysis_run_id": analysis_run_id,
            "sku_id": str(uuid.uuid4()),
            "texto": rec.get("texto", ""),
            "tipo": rec.get("tipo", "GENERAL"),
            "prioridad": int(rec.get("prioridad", 3)),
        })
    if records:
        db.table("strategic_recommendations").insert(records).execute()


# ─── Llamada LLM batch ────────────────────────────────────────────────────────

def _generar_recomendaciones_llm(
    buffer_result: BufferResult,
    abcxyz_result: ABCXYZResult,
    forecast_result: ForecastResult,
) -> list[dict]:
    """
    Genera recomendaciones estrategicas para todos los SKUs criticos
    en una sola llamada al LLM.
    """
    # Construir resumen compacto del estado actual para el LLM
    skus_criticos = buffer_result.skus_riesgo_critico[:30]   # Limite para no exceder tokens
    resumen = []
    for sku in skus_criticos:
        buf = buffer_result.buffers.get(sku)
        fc = forecast_result.forecasts.get(sku)
        abcxyz_row = abcxyz_result.df[abcxyz_result.df["sku_code"] == sku]

        sku_info = {
            "sku_code": sku,
            "zona_actual": buf.zona_actual if buf else "?",
            "flujo_neto": round(buf.flujo_neto, 2) if buf else None,
            "nivel_riesgo": buf.nivel_riesgo if buf else "?",
            "hay_canibalismo": buf.hay_canibalismo if buf else False,
            "clasificacion": buf.clasificacion if buf else "?",
            "mape": round(fc.mape, 2) if (fc and fc.mape) else None,
            "cv": round(float(abcxyz_row["cv"].iloc[0]), 3) if not abcxyz_row.empty else None,
            "delta_cv": round(float(abcxyz_row["delta_cv"].iloc[0]), 3)
                        if not abcxyz_row.empty and pd.notna(abcxyz_row["delta_cv"].iloc[0])
                        else None,
        }
        resumen.append(sku_info)

    mensaje = (
        f"Analiza los siguientes {len(resumen)} SKUs criticos y genera recomendaciones:\n"
        + json.dumps(resumen, ensure_ascii=False, indent=2)
    )

    result = run_agent(
        system_prompt=_SYSTEM_RECOMENDACIONES,
        user_message=mensaje,
        tools=[],
        model=DEFAULT_MODEL,
        max_tokens=4096,
        max_iterations=1,
    )

    try:
        # Extraer JSON de la respuesta
        text = result["text"]
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            recomendaciones = json.loads(text[start:end])
        else:
            recomendaciones = []
    except (json.JSONDecodeError, ValueError) as e:
        logger.error("Error parseando recomendaciones LLM: %s", e)
        recomendaciones = []

    return recomendaciones


# ─── Pipeline completo ────────────────────────────────────────────────────────

def ejecutar_pipeline(
    df_pt_raw: pd.DataFrame,
    df_mat_raw: pd.DataFrame,
    df_cap_raw: pd.DataFrame,
    analysis_run_id: str | None = None,
    on_hand: dict[str, float] | None = None,
    en_transito: dict[str, float] | None = None,
    demanda_calif: dict[str, float] | None = None,
) -> dict:
    """
    Ejecuta el pipeline completo de AgenteML.

    Args:
        df_pt_raw:       DataFrame crudo del Excel PT.
        df_mat_raw:      DataFrame crudo del Excel MAT.
        df_cap_raw:      DataFrame crudo del Excel CAPACIDAD.
        analysis_run_id: ID del run en Supabase (creado antes de llamar aqui).
        on_hand, en_transito, demanda_calif: Estado actual del inventario por SKU.

    Returns:
        Dict con: cleaning_report, abcxyz, buffer_result, recomendaciones, mape_promedio.
    """
    if not analysis_run_id:
        analysis_run_id = str(uuid.uuid4())

    logger.info("Iniciando pipeline AgenteML — run_id=%s", analysis_run_id)

    # ── Paso 1: Limpieza ───────────────────────────────────────────────────
    cleaning = clean_all(df_pt_raw, df_mat_raw, df_cap_raw)

    # ── Paso 2: ABC-XYZ ────────────────────────────────────────────────────
    df_abcxyz_anterior = _cargar_abcxyz_anterior()
    abcxyz = clasificar_abcxyz(cleaning.df_pt, cleaning.df_mat, df_abcxyz_anterior)

    # ── Paso 3: XGBoost + LSTM ─────────────────────────────────────────────
    xgb_bytes, lstm_bytes, scaler_bytes = _cargar_modelos_anteriores()
    forecast = entrenar_y_proyectar(
        df_pt=cleaning.df_pt,
        df_mat=cleaning.df_mat,
        df_abcxyz=abcxyz.df,
        modelo_xgb_bytes=xgb_bytes,
        modelo_lstm_bytes=lstm_bytes,
        scaler_bytes=scaler_bytes,
    )

    # ── Paso 4: Buffers + Capacidad ────────────────────────────────────────
    buffer_result = calcular_buffers(
        df_abcxyz=abcxyz.df,
        forecast_result=forecast,
        df_cap=cleaning.df_cap,
        on_hand=on_hand,
        en_transito=en_transito,
        demanda_calif=demanda_calif,
    )

    # ── Paso 5: LLM batch — recomendaciones ───────────────────────────────
    recomendaciones = _generar_recomendaciones_llm(buffer_result, abcxyz, forecast)

    # ── Persistir en Supabase ─────────────────────────────────────────────
    try:
        total_skus = len(abcxyz.df)
        _guardar_analysis_run(analysis_run_id, total_skus, "AMBOS")
        _guardar_abcxyz(analysis_run_id, abcxyz.df)
        _guardar_buffers(analysis_run_id, buffer_result)
        _guardar_mape(analysis_run_id, forecast.forecasts)
        _guardar_recomendaciones(analysis_run_id, recomendaciones)
    except Exception as e:
        logger.error("Error al persistir resultados en Supabase: %s", e)

    # Metricas resumen
    mapes = [fc.mape for fc in forecast.forecasts.values() if fc.mape is not None]
    mape_promedio = float(np.mean(mapes)) if mapes else None

    logger.info(
        "Pipeline completado — %d SKUs | %d criticos | MAPE promedio: %s%%",
        len(abcxyz.df),
        len(buffer_result.skus_riesgo_critico),
        f"{mape_promedio:.2f}" if mape_promedio else "N/A",
    )

    return {
        "analysis_run_id": analysis_run_id,
        "cleaning_report": cleaning.report,
        "abcxyz": abcxyz,
        "forecast": forecast,
        "buffer_result": buffer_result,
        "recomendaciones": recomendaciones,
        "mape_promedio": mape_promedio,
    }


# ─── Funcion de entrada desde AgenteOrquestador ───────────────────────────────

def ejecutar_agente_ml(mensaje: str) -> str:
    """
    Punto de entrada llamado por el AgenteOrquestador.
    En modo consulta (sin DataFrames) retorna el ultimo estado de buffers.
    """
    try:
        db = get_client()
        # Consultar ultimo analisis completado
        runs = (
            db.table("analysis_runs")
            .select("id, created_at, total_skus, status")
            .eq("status", "completado")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if not runs.data:
            return "No hay analisis completados aun. Carga datos en la pantalla 'Carga de Datos'."

        run = runs.data[0]
        run_id = run["id"]

        # Zonas criticas
        criticos = (
            db.table("buffer_states")
            .select("nivel_riesgo")
            .eq("analysis_run_id", run_id)
            .eq("nivel_riesgo", "CRITICO")
            .execute()
        )
        zona_roja = (
            db.table("buffer_states")
            .select("zona_actual")
            .eq("analysis_run_id", run_id)
            .eq("zona_actual", "ROJA")
            .execute()
        )

        return (
            f"Ultimo analisis: {run['created_at'][:10]} | "
            f"SKUs totales: {run['total_skus']} | "
            f"Zona roja: {len(zona_roja.data)} | "
            f"Riesgo critico: {len(criticos.data)}"
        )
    except Exception as e:
        logger.error("Error consultando estado AgenteML: %s", e)
        return f"Error al consultar el estado del pipeline: {e}"
