"""
Paso 4 del pipeline AgenteML: Calculo de Buffers DDMRP y Analisis de Capacidad.

Para cada SKU calcula:
  - Zonas roja / amarilla / verde ajustadas por CV.
  - Flujo Neto = On-Hand + En Transito - Demanda Calificada.
  - Qualified Spikes: demanda puntual que supera la zona verde.
  - Estado de zona actual (ROJA / AMARILLA / VERDE).
  - Analisis de capacidad de linea (% disponible).
  - Deteccion de canibalismo: SKUs que comparten linea con riesgo critico simultaneo.
  - Nivel de riesgo: CRITICO / ADVERTENCIA / NORMAL.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ml.forecasting import SKUForecast

logger = logging.getLogger(__name__)

# ─── Parametros DDMRP ─────────────────────────────────────────────────────────

# Factores de zona como multiplos del Lead Time Demand
# En DDMRP real estos se calculan por ADU × LT × variability factor.
# Para este sistema se parametrizan por clasificacion ABC-XYZ.
_FACTOR_ROJO: dict[str, float] = {
    "AX": 0.25, "AY": 0.35, "AZ": 0.50,
    "BX": 0.30, "BY": 0.40, "BZ": 0.55,
    "CX": 0.35, "CY": 0.45, "CZ": 0.60,
}
_FACTOR_VERDE: dict[str, float] = {
    "AX": 0.50, "AY": 0.60, "AZ": 0.80,
    "BX": 0.55, "BY": 0.65, "BZ": 0.85,
    "CX": 0.60, "CY": 0.70, "CZ": 0.90,
}
_FACTOR_AMARILLO = 1.0   # Amarillo = de fin de rojo a inicio de verde

# Umbrales de riesgo
_UMBRAL_RIESGO_CRITICO_CAP = 0.90   # >= 90% capacidad usada → critico
_UMBRAL_RIESGO_ADV_CAP = 0.75      # >= 75% → advertencia


# ─── Estructuras de datos ─────────────────────────────────────────────────────

@dataclass
class BufferSKU:
    sku_code: str
    tipo: str                    # 'PT' | 'MAT'
    clasificacion: str           # e.g. 'AX', 'BZ'
    zona_roja: float
    zona_amarilla: float
    zona_verde: float
    on_hand: float
    en_transito: float
    demanda_calif: float
    flujo_neto: float
    qualified_spike: float | None
    zona_actual: str             # 'ROJA' | 'AMARILLA' | 'VERDE'
    hay_canibalismo: bool
    id_linea: str | None
    nivel_riesgo: str            # 'CRITICO' | 'ADVERTENCIA' | 'NORMAL'
    capacidad_dispo_pct: float | None


@dataclass
class BufferResult:
    buffers: dict[str, BufferSKU]     # sku_code -> BufferSKU
    skus_zona_roja: list[str]
    skus_riesgo_critico: list[str]
    skus_canibalismo: list[str]


# ─── Calculo de zonas ─────────────────────────────────────────────────────────

def _calcular_zonas(
    adu: float,       # Average Daily Usage
    lt_dias: int,     # Lead Time en dias (estimado)
    clasificacion: str,
) -> tuple[float, float, float]:
    """Retorna (zona_roja, zona_amarilla, zona_verde)."""
    lt_demand = adu * lt_dias
    fr = _FACTOR_ROJO.get(clasificacion, 0.40)
    fv = _FACTOR_VERDE.get(clasificacion, 0.70)

    zona_roja = lt_demand * fr
    zona_verde = lt_demand * fv
    zona_amarilla = zona_roja + (zona_verde - zona_roja) * _FACTOR_AMARILLO
    return zona_roja, zona_amarilla, zona_verde


def _zona_actual(flujo_neto: float, zona_roja: float, zona_amarilla: float) -> str:
    """Determina la zona actual del buffer segun el flujo neto."""
    if flujo_neto <= zona_roja:
        return "ROJA"
    if flujo_neto <= zona_amarilla:
        return "AMARILLA"
    return "VERDE"


# ─── Capacidad de linea ───────────────────────────────────────────────────────

def _calcular_capacidad(
    sku_code: str,
    proyeccion_diaria: float,
    df_cap: pd.DataFrame,
) -> tuple[float | None, str | None]:
    """
    Retorna (pct_capacidad_usada, id_linea) para un SKU.
    Devuelve (None, None) si el SKU no tiene linea asignada en df_cap.
    """
    if df_cap.empty:
        return None, None

    # Buscar linea que tenga este SKU en skus_asignados
    mask = df_cap["skus_asignados"].str.contains(sku_code, na=False, regex=False)
    if not mask.any():
        return None, None

    linea = df_cap[mask].iloc[0]
    capacidad_dia = float(linea["capacidad_max"]) * float(linea["turnos_dia"]) * 8
    if capacidad_dia == 0:
        return None, str(linea["id_linea"])

    pct_usado = min(proyeccion_diaria / capacidad_dia, 1.0)
    return pct_usado, str(linea["id_linea"])


# ─── Canibalismo ─────────────────────────────────────────────────────────────

def _detectar_canibalismo(
    buffers: dict[str, BufferSKU],
) -> set[str]:
    """
    Detecta canibalismo: SKUs que comparten linea y tienen riesgo CRITICO simultaneo.
    Retorna el set de sku_codes afectados.
    """
    # Agrupar por linea
    por_linea: dict[str, list[str]] = {}
    for sku, buf in buffers.items():
        if buf.id_linea and buf.nivel_riesgo == "CRITICO":
            por_linea.setdefault(buf.id_linea, []).append(sku)

    canibalismo: set[str] = set()
    for linea, skus in por_linea.items():
        if len(skus) > 1:
            for sku in skus:
                canibalismo.add(sku)
                buffers[sku].hay_canibalismo = True

    return canibalismo


# ─── Nivel de riesgo ─────────────────────────────────────────────────────────

def _nivel_riesgo(
    zona_actual: str,
    cap_pct: float | None,
    cv: float,
) -> str:
    if zona_actual == "ROJA":
        return "CRITICO"
    if zona_actual == "AMARILLA" and cap_pct is not None and cap_pct >= _UMBRAL_RIESGO_CRITICO_CAP:
        return "CRITICO"
    if zona_actual == "AMARILLA" or (cap_pct is not None and cap_pct >= _UMBRAL_RIESGO_ADV_CAP):
        return "ADVERTENCIA"
    return "NORMAL"


# ─── API publica ──────────────────────────────────────────────────────────────

def calcular_buffers(
    df_abcxyz: pd.DataFrame,
    forecast_result,           # ForecastResult
    df_cap: pd.DataFrame,
    on_hand: dict[str, float] | None = None,
    en_transito: dict[str, float] | None = None,
    demanda_calif: dict[str, float] | None = None,
    lt_dias: int = 30,
) -> BufferResult:
    """
    Calcula buffers DDMRP para todos los SKUs clasificados.

    Args:
        df_abcxyz:      DataFrame con clasificacion ABC-XYZ (incluye cv).
        forecast_result: ForecastResult con proyecciones diarias por SKU.
        df_cap:         DataFrame limpio de capacidad de lineas.
        on_hand:        Diccionario sku -> unidades en stock (default 0).
        en_transito:    Diccionario sku -> unidades en camino (default 0).
        demanda_calif:  Diccionario sku -> demanda calificada pendiente (default 0).
        lt_dias:        Lead Time estimado en dias (se puede extender a nivel SKU).

    Returns:
        BufferResult con buffers por SKU y listas de alertas.
    """
    on_hand = on_hand or {}
    en_transito = en_transito or {}
    demanda_calif = demanda_calif or {}
    forecasts = forecast_result.forecasts

    buffers: dict[str, BufferSKU] = {}

    for _, row in df_abcxyz.iterrows():
        sku = row["sku_code"]
        tipo = str(row.get("tipo", "PT"))
        clasificacion = str(row.get("clasificacion", "BX"))
        cv = float(row.get("cv", 0.0))

        # ADU: proyeccion diaria media
        fc = forecasts.get(sku)
        adu = float(np.mean(fc.proyeccion)) if fc else 0.0

        # Zonas
        zona_roja, zona_amarilla, zona_verde = _calcular_zonas(adu, lt_dias, clasificacion)

        # Estado financiero del buffer
        oh = float(on_hand.get(sku, 0.0))
        et = float(en_transito.get(sku, 0.0))
        dc = float(demanda_calif.get(sku, 0.0))
        flujo = oh + et - dc

        # Qualified Spike: demanda diaria que supere zona verde
        qs = adu if adu > zona_verde else None

        zona = _zona_actual(flujo, zona_roja, zona_amarilla)

        # Capacidad
        pct_cap, id_linea = _calcular_capacidad(sku, adu, df_cap)
        if pct_cap is not None:
            cap_dispo = 1.0 - pct_cap
        else:
            cap_dispo = None

        nivel = _nivel_riesgo(zona, pct_cap, cv)

        buffers[sku] = BufferSKU(
            sku_code=sku,
            tipo=tipo,
            clasificacion=clasificacion,
            zona_roja=zona_roja,
            zona_amarilla=zona_amarilla,
            zona_verde=zona_verde,
            on_hand=oh,
            en_transito=et,
            demanda_calif=dc,
            flujo_neto=flujo,
            qualified_spike=qs,
            zona_actual=zona,
            hay_canibalismo=False,       # Se actualiza en siguiente paso
            id_linea=id_linea,
            nivel_riesgo=nivel,
            capacidad_dispo_pct=cap_dispo,
        )

    # Deteccion de canibalismo
    canibalismo = _detectar_canibalismo(buffers)

    # Recalcular nivel de riesgo para SKUs con canibalismo
    for sku in canibalismo:
        buffers[sku].nivel_riesgo = "CRITICO"

    # Indices de alertas
    zona_roja_list = [s for s, b in buffers.items() if b.zona_actual == "ROJA"]
    critico_list = [s for s, b in buffers.items() if b.nivel_riesgo == "CRITICO"]

    logger.info(
        "Buffers calculados — %d SKUs | Zona Roja: %d | Criticos: %d | Canibalismo: %d",
        len(buffers), len(zona_roja_list), len(critico_list), len(canibalismo),
    )

    return BufferResult(
        buffers=buffers,
        skus_zona_roja=zona_roja_list,
        skus_riesgo_critico=critico_list,
        skus_canibalismo=list(canibalismo),
    )
