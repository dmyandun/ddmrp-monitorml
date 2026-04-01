"""
Paso 1 del pipeline AgenteML: Limpieza de datos.

Procesa los tres DataFrames de entrada (PT, Materiales, Capacidad):
- TRIM y estandarizacion de texto (SKU codes, IDs de linea).
- Conversion de tipos (fechas, numericos).
- Marcado de nulos y registros invalidos.
- Normalizacion de nomenclaturas.

Retorna DataFrames limpios y un reporte de calidad.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── Resultado de limpieza ────────────────────────────────────────────────────

@dataclass
class CleaningReport:
    """Reporte de calidad generado por el proceso de limpieza."""
    total_pt: int = 0
    validos_pt: int = 0
    advertencias_pt: list[str] = field(default_factory=list)
    errores_pt: list[str] = field(default_factory=list)

    total_mat: int = 0
    validos_mat: int = 0
    advertencias_mat: list[str] = field(default_factory=list)
    errores_mat: list[str] = field(default_factory=list)

    total_cap: int = 0
    validos_cap: int = 0
    advertencias_cap: list[str] = field(default_factory=list)
    errores_cap: list[str] = field(default_factory=list)


@dataclass
class CleaningResult:
    df_pt: pd.DataFrame
    df_mat: pd.DataFrame
    df_cap: pd.DataFrame
    report: CleaningReport


# ─── Utilidades ───────────────────────────────────────────────────────────────

def _normalize_text(value: object) -> str:
    """Aplica TRIM, elimina caracteres de control y convierte a mayusculas."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"[\x00-\x1f\x7f]", "", text)   # Caracteres de control (CLEAN)
    text = re.sub(r"\s+", " ", text)               # Espacios multiples
    return text.upper()


def _parse_date(series: pd.Series, col_name: str, errors_list: list[str]) -> pd.Series:
    """Intenta parsear una columna de fechas; registra errores en errors_list."""
    parsed = pd.to_datetime(series, dayfirst=True, errors="coerce")
    nulls = parsed.isna().sum()
    if nulls > 0:
        errors_list.append(f"{col_name}: {nulls} fecha(s) invalida(s) → marcadas como NaT")
    return parsed


def _parse_numeric(series: pd.Series, col_name: str, errors_list: list[str]) -> pd.Series:
    """Convierte una columna a numerico; registra errores."""
    numeric = pd.to_numeric(series, errors="coerce")
    nulls = numeric.isna().sum()
    if nulls > 0:
        errors_list.append(f"{col_name}: {nulls} valor(es) no numerico(s) → NaN")
    return numeric


# ─── Limpieza por tipo de Excel ───────────────────────────────────────────────

def clean_pt(df_raw: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """
    Limpia el Excel de Productos Terminados.
    Columnas esperadas: SKU, Fecha, Cantidad_Vendida
    """
    report.total_pt = len(df_raw)
    df = df_raw.copy()

    # Normalizar nombres de columnas
    df.columns = [_normalize_text(c) for c in df.columns]

    # Mapear posibles variaciones de nombre de columna
    col_map = {}
    for col in df.columns:
        if re.search(r"SKU|CODIGO|CODE|PRODUCTO", col):
            col_map[col] = "sku_code"
        elif re.search(r"FECHA|DATE", col):
            col_map[col] = "fecha"
        elif re.search(r"CANTIDAD|QTY|VENTA|VENDIDA", col):
            col_map[col] = "cantidad"
    df = df.rename(columns=col_map)

    # Validar columnas minimas
    required = {"sku_code", "fecha", "cantidad"}
    missing = required - set(df.columns)
    if missing:
        report.errores_pt.append(f"Columnas faltantes en Excel PT: {missing}")
        return pd.DataFrame(columns=list(required))

    # Limpiar SKU
    df["sku_code"] = df["sku_code"].apply(_normalize_text)
    df = df[df["sku_code"] != ""]

    # Parsear fechas y cantidades
    df["fecha"] = _parse_date(df["fecha"], "fecha_pt", report.errores_pt)
    df["cantidad"] = _parse_numeric(df["cantidad"], "cantidad_pt", report.errores_pt)

    # Filtrar negativos
    neg_mask = df["cantidad"] < 0
    if neg_mask.any():
        report.advertencias_pt.append(f"{neg_mask.sum()} registro(s) con cantidad negativa → eliminados")
        df = df[~neg_mask]

    # Eliminar filas con nulos en campos criticos
    antes = len(df)
    df = df.dropna(subset=["sku_code", "fecha", "cantidad"])
    eliminados = antes - len(df)
    if eliminados > 0:
        report.advertencias_pt.append(f"{eliminados} fila(s) con nulos eliminadas")

    df["tipo"] = "PT"
    report.validos_pt = len(df)
    return df[["sku_code", "fecha", "cantidad", "tipo"]].reset_index(drop=True)


def clean_materials(df_raw: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """
    Limpia el Excel de Materiales.
    Columnas esperadas: ID_Material, Fecha_OP, Cantidad_Consumida, ID_OP, ID_PT_Asociado
    """
    report.total_mat = len(df_raw)
    df = df_raw.copy()
    df.columns = [_normalize_text(c) for c in df.columns]

    col_map = {}
    for col in df.columns:
        if re.search(r"ID_MAT|MATERIAL", col):
            col_map[col] = "sku_code"
        elif re.search(r"FECHA_OP|FECHA OP|DATE_OP|FECHA", col):
            col_map[col] = "fecha_op"
        elif re.search(r"CANTIDAD|QTY|CONSUMIDA|CONSUMO", col):
            col_map[col] = "cantidad"
        elif re.search(r"ID_OP|OP$|ORDEN", col):
            col_map[col] = "id_op"
        elif re.search(r"ID_PT|PT_ASOC|PRODUCTO", col):
            col_map[col] = "id_pt_asociado"
    df = df.rename(columns=col_map)

    required = {"sku_code", "fecha_op", "cantidad"}
    missing = required - set(df.columns)
    if missing:
        report.errores_mat.append(f"Columnas faltantes en Excel MAT: {missing}")
        return pd.DataFrame(columns=["sku_code", "fecha_op", "cantidad", "id_op", "id_pt_asociado", "tipo"])

    df["sku_code"] = df["sku_code"].apply(_normalize_text)
    df = df[df["sku_code"] != ""]
    df["fecha_op"] = _parse_date(df["fecha_op"], "fecha_op", report.errores_mat)
    df["cantidad"] = _parse_numeric(df["cantidad"], "cantidad_mat", report.errores_mat)

    neg_mask = df["cantidad"] < 0
    if neg_mask.any():
        report.advertencias_mat.append(f"{neg_mask.sum()} registro(s) con cantidad negativa → eliminados")
        df = df[~neg_mask]

    if "id_op" not in df.columns:
        df["id_op"] = np.nan
    if "id_pt_asociado" not in df.columns:
        df["id_pt_asociado"] = np.nan
    else:
        df["id_pt_asociado"] = df["id_pt_asociado"].apply(_normalize_text)

    antes = len(df)
    df = df.dropna(subset=["sku_code", "fecha_op", "cantidad"])
    eliminados = antes - len(df)
    if eliminados > 0:
        report.advertencias_mat.append(f"{eliminados} fila(s) con nulos eliminadas")

    df["tipo"] = "MAT"
    report.validos_mat = len(df)
    return df[["sku_code", "fecha_op", "cantidad", "id_op", "id_pt_asociado", "tipo"]].reset_index(drop=True)


def clean_capacity(df_raw: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """
    Limpia el Excel de Capacidad.
    Columnas esperadas: ID_Linea, SKUs_Asignados, Capacidad_Max, Turnos_Dia
    """
    report.total_cap = len(df_raw)
    df = df_raw.copy()
    df.columns = [_normalize_text(c) for c in df.columns]

    col_map = {}
    for col in df.columns:
        if re.search(r"ID_LINEA|LINEA|LINE", col):
            col_map[col] = "id_linea"
        elif re.search(r"SKU|PRODUCTO", col):
            col_map[col] = "skus_asignados"
        elif re.search(r"CAPAC|MAX|UNI|HORA", col):
            col_map[col] = "capacidad_max"
        elif re.search(r"TURNO|SHIFT", col):
            col_map[col] = "turnos_dia"
    df = df.rename(columns=col_map)

    required = {"id_linea", "capacidad_max", "turnos_dia"}
    missing = required - set(df.columns)
    if missing:
        report.errores_cap.append(f"Columnas faltantes en Excel CAPACIDAD: {missing}")
        return pd.DataFrame(columns=["id_linea", "skus_asignados", "capacidad_max", "turnos_dia"])

    df["id_linea"] = df["id_linea"].apply(_normalize_text)
    df = df[df["id_linea"] != ""]
    df["capacidad_max"] = _parse_numeric(df["capacidad_max"], "capacidad_max", report.errores_cap)
    df["turnos_dia"] = _parse_numeric(df["turnos_dia"], "turnos_dia", report.errores_cap)

    if "skus_asignados" not in df.columns:
        df["skus_asignados"] = ""
    else:
        df["skus_asignados"] = df["skus_asignados"].apply(_normalize_text)

    antes = len(df)
    df = df.dropna(subset=["id_linea", "capacidad_max", "turnos_dia"])
    eliminados = antes - len(df)
    if eliminados > 0:
        report.advertencias_cap.append(f"{eliminados} fila(s) con nulos eliminadas")

    report.validos_cap = len(df)
    return df[["id_linea", "skus_asignados", "capacidad_max", "turnos_dia"]].reset_index(drop=True)


# ─── API publica ──────────────────────────────────────────────────────────────

def clean_all(
    df_pt_raw: pd.DataFrame,
    df_mat_raw: pd.DataFrame,
    df_cap_raw: pd.DataFrame,
) -> CleaningResult:
    """
    Limpia los tres DataFrames de entrada y retorna un CleaningResult.

    Args:
        df_pt_raw:  DataFrame crudo del Excel de Productos Terminados.
        df_mat_raw: DataFrame crudo del Excel de Materiales.
        df_cap_raw: DataFrame crudo del Excel de Capacidad.
    """
    report = CleaningReport()
    df_pt = clean_pt(df_pt_raw, report)
    df_mat = clean_materials(df_mat_raw, report)
    df_cap = clean_capacity(df_cap_raw, report)

    logger.info(
        "Limpieza completada — PT: %d/%d | MAT: %d/%d | CAP: %d/%d",
        report.validos_pt, report.total_pt,
        report.validos_mat, report.total_mat,
        report.validos_cap, report.total_cap,
    )
    return CleaningResult(df_pt=df_pt, df_mat=df_mat, df_cap=df_cap, report=report)
