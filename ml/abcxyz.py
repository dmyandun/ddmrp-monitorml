"""
Paso 2 del pipeline AgenteML: Clasificacion ABC-XYZ.

ABC por Pareto 80/20/5:
  A = top SKUs que acumulan hasta el 80% de la demanda total.
  B = siguientes SKUs hasta el 95%.
  C = el resto (5%).

XYZ por Coeficiente de Variacion (CV = std / mean):
  X = CV < 0.5   (demanda estable)
  Y = 0.5 <= CV <= 1.0 (variacion moderada)
  Z = CV > 1.0   (muy variable / erratica)

La clasificacion se recalcula desde cero en cada carga.
Se calcula el delta CV respecto al periodo anterior.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Umbrales Pareto
_UMBRAL_A = 0.80
_UMBRAL_B = 0.95

# Umbrales CV
_UMBRAL_X = 0.50
_UMBRAL_Y = 1.00


# ─── Resultado ────────────────────────────────────────────────────────────────

@dataclass
class ABCXYZResult:
    df: pd.DataFrame
    """
    DataFrame con columnas:
      sku_code, tipo, demanda_total, pct_demanda, pct_acumulado,
      clasificacion_abc, cv, clasificacion_xyz, clasificacion, cv_anterior, delta_cv
    """
    skus_a: list[str]
    skus_b: list[str]
    skus_c: list[str]
    skus_x: list[str]
    skus_y: list[str]
    skus_z: list[str]


# ─── Logica ABC ───────────────────────────────────────────────────────────────

def _clasificar_abc(df_demanda: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula clasificacion ABC por Pareto sobre la demanda total por SKU.

    Args:
        df_demanda: DataFrame con columnas [sku_code, cantidad, tipo]
                    (puede ser PT o MAT unificado).

    Returns:
        DataFrame con [sku_code, tipo, demanda_total, pct_demanda, pct_acumulado, clasificacion_abc].
    """
    # Agregar demanda total por SKU
    totales = (
        df_demanda
        .groupby(["sku_code", "tipo"], as_index=False)["cantidad"]
        .sum()
        .rename(columns={"cantidad": "demanda_total"})
    )
    totales = totales.sort_values("demanda_total", ascending=False).reset_index(drop=True)

    demanda_global = totales["demanda_total"].sum()
    if demanda_global == 0:
        totales["pct_demanda"] = 0.0
        totales["pct_acumulado"] = 0.0
        totales["clasificacion_abc"] = "C"
        return totales

    totales["pct_demanda"] = totales["demanda_total"] / demanda_global
    totales["pct_acumulado"] = totales["pct_demanda"].cumsum()

    def _abc(row: pd.Series) -> str:
        if row["pct_acumulado"] <= _UMBRAL_A:
            return "A"
        if row["pct_acumulado"] <= _UMBRAL_B:
            return "B"
        return "C"

    totales["clasificacion_abc"] = totales.apply(_abc, axis=1)
    return totales


# ─── Logica XYZ ───────────────────────────────────────────────────────────────

def _clasificar_xyz(df_demanda: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula CV y clasificacion XYZ para cada SKU.

    La demanda se agrupa mensualmente para calcular CV inter-periodos.

    Returns:
        DataFrame con [sku_code, cv, clasificacion_xyz].
    """
    col_fecha = "fecha" if "fecha" in df_demanda.columns else "fecha_op"
    df = df_demanda.copy()
    df["periodo"] = pd.to_datetime(df[col_fecha]).dt.to_period("M")

    demanda_mensual = (
        df.groupby(["sku_code", "periodo"])["cantidad"]
        .sum()
        .reset_index()
    )

    def _cv(series: pd.Series) -> float:
        mean = series.mean()
        if mean == 0:
            return 0.0
        return float(series.std() / mean)

    cv_por_sku = (
        demanda_mensual
        .groupby("sku_code")["cantidad"]
        .apply(_cv)
        .reset_index()
        .rename(columns={"cantidad": "cv"})
    )

    def _xyz(cv: float) -> str:
        if cv < _UMBRAL_X:
            return "X"
        if cv <= _UMBRAL_Y:
            return "Y"
        return "Z"

    cv_por_sku["clasificacion_xyz"] = cv_por_sku["cv"].apply(_xyz)
    return cv_por_sku


# ─── Delta CV ─────────────────────────────────────────────────────────────────

def _calcular_delta_cv(
    df_actual: pd.DataFrame,
    df_anterior: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Agrega cv_anterior y delta_cv al DataFrame actual comparando con el periodo anterior.
    Si no hay datos anteriores, cv_anterior = NaN y delta_cv = NaN.
    """
    if df_anterior is None or df_anterior.empty:
        df_actual["cv_anterior"] = np.nan
        df_actual["delta_cv"] = np.nan
        return df_actual

    prev = df_anterior[["sku_code", "cv"]].rename(columns={"cv": "cv_anterior"})
    df_actual = df_actual.merge(prev, on="sku_code", how="left")
    df_actual["delta_cv"] = df_actual["cv"] - df_actual["cv_anterior"]
    return df_actual


# ─── API publica ──────────────────────────────────────────────────────────────

def clasificar_abcxyz(
    df_pt: pd.DataFrame,
    df_mat: pd.DataFrame,
    df_abcxyz_anterior: pd.DataFrame | None = None,
) -> ABCXYZResult:
    """
    Ejecuta la clasificacion ABC-XYZ completa sobre los datos limpios.

    Args:
        df_pt:                DataFrame limpio de PT (sku_code, fecha, cantidad, tipo).
        df_mat:               DataFrame limpio de MAT (sku_code, fecha_op, cantidad, tipo).
        df_abcxyz_anterior:   DataFrame de clasificacion del periodo anterior
                              (para calcular delta CV). Puede ser None.

    Returns:
        ABCXYZResult con el DataFrame completo de clasificaciones.
    """
    # Unificar PT y MAT con columna comun de fecha
    df_pt_u = df_pt[["sku_code", "fecha", "cantidad", "tipo"]].copy()
    df_mat_u = df_mat.rename(columns={"fecha_op": "fecha"})[["sku_code", "fecha", "cantidad", "tipo"]].copy()
    df_unificado = pd.concat([df_pt_u, df_mat_u], ignore_index=True)

    if df_unificado.empty:
        logger.warning("No hay datos para clasificar ABC-XYZ.")
        empty = pd.DataFrame(columns=[
            "sku_code", "tipo", "demanda_total", "pct_demanda", "pct_acumulado",
            "clasificacion_abc", "cv", "clasificacion_xyz", "clasificacion",
            "cv_anterior", "delta_cv",
        ])
        return ABCXYZResult(df=empty, skus_a=[], skus_b=[], skus_c=[], skus_x=[], skus_y=[], skus_z=[])

    # ABC
    df_abc = _clasificar_abc(df_unificado)

    # XYZ
    df_xyz = _clasificar_xyz(df_unificado)

    # Merge ABC + XYZ
    df_result = df_abc.merge(df_xyz, on="sku_code", how="left")
    df_result["clasificacion_xyz"] = df_result["clasificacion_xyz"].fillna("Z")
    df_result["cv"] = df_result["cv"].fillna(0.0)
    df_result["clasificacion"] = df_result["clasificacion_abc"] + df_result["clasificacion_xyz"]

    # Delta CV
    df_result = _calcular_delta_cv(df_result, df_abcxyz_anterior)

    # Indices por clasificacion
    skus_a = df_result.loc[df_result["clasificacion_abc"] == "A", "sku_code"].tolist()
    skus_b = df_result.loc[df_result["clasificacion_abc"] == "B", "sku_code"].tolist()
    skus_c = df_result.loc[df_result["clasificacion_abc"] == "C", "sku_code"].tolist()
    skus_x = df_result.loc[df_result["clasificacion_xyz"] == "X", "sku_code"].tolist()
    skus_y = df_result.loc[df_result["clasificacion_xyz"] == "Y", "sku_code"].tolist()
    skus_z = df_result.loc[df_result["clasificacion_xyz"] == "Z", "sku_code"].tolist()

    logger.info(
        "ABC-XYZ completado — A:%d B:%d C:%d | X:%d Y:%d Z:%d",
        len(skus_a), len(skus_b), len(skus_c),
        len(skus_x), len(skus_y), len(skus_z),
    )

    return ABCXYZResult(
        df=df_result,
        skus_a=skus_a, skus_b=skus_b, skus_c=skus_c,
        skus_x=skus_x, skus_y=skus_y, skus_z=skus_z,
    )
