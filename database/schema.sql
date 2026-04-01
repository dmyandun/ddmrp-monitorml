-- ============================================================
-- DDMRP MonitorML — Esquema Supabase
-- Todas las tablas usan UUID como PK y timestamps con timezone
-- ============================================================

-- Extensiones necesarias
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ─── 1. analysis_runs ────────────────────────────────────────────────────────
-- Registro de cada ejecucion de analisis completo (carga de datos)
CREATE TABLE IF NOT EXISTS analysis_runs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    status          TEXT NOT NULL CHECK (status IN ('en_progreso', 'completado', 'error')),
    tipo_items      TEXT NOT NULL CHECK (tipo_items IN ('PT', 'MAT', 'AMBOS')),
    total_skus      INTEGER,
    skus_pt         INTEGER,
    skus_mat        INTEGER,
    periodo_inicio  DATE,
    periodo_fin     DATE,
    notas           TEXT
);

-- ─── 2. skus_master ──────────────────────────────────────────────────────────
-- Catalogo maestro de todos los SKUs (PT y Materiales)
CREATE TABLE IF NOT EXISTS skus_master (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    sku_code        TEXT NOT NULL UNIQUE,
    nombre          TEXT,
    tipo            TEXT NOT NULL CHECK (tipo IN ('PT', 'MAT')),
    unidad_medida   TEXT,
    id_linea        UUID REFERENCES capacity_lines(id),
    activo          BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 3. demand_history ───────────────────────────────────────────────────────
-- Historial de ventas de productos terminados (Excel PT)
CREATE TABLE IF NOT EXISTS demand_history (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    sku_id          UUID NOT NULL REFERENCES skus_master(id),
    fecha           DATE NOT NULL,
    cantidad        NUMERIC(18, 4) NOT NULL,
    es_spike        BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_demand_history_sku_fecha ON demand_history(sku_id, fecha);

-- ─── 4. material_consumption ─────────────────────────────────────────────────
-- Consumo de materiales por ordenes de produccion (Excel Materiales)
CREATE TABLE IF NOT EXISTS material_consumption (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    material_id     UUID NOT NULL REFERENCES skus_master(id),
    fecha_op        DATE NOT NULL,
    cantidad        NUMERIC(18, 4) NOT NULL,
    id_op           TEXT,
    id_pt_asociado  UUID REFERENCES skus_master(id),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_material_consumption_material_fecha ON material_consumption(material_id, fecha_op);

-- ─── 5. capacity_lines ───────────────────────────────────────────────────────
-- Lineas de produccion con capacidad (Excel Capacidad)
CREATE TABLE IF NOT EXISTS capacity_lines (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    id_linea        TEXT NOT NULL,
    nombre_linea    TEXT,
    capacidad_max   NUMERIC(18, 4) NOT NULL,    -- unidades/hora
    turnos_dia      NUMERIC(4, 2) NOT NULL,
    horas_turno     NUMERIC(4, 2) NOT NULL DEFAULT 8,
    capacidad_dia   NUMERIC(18, 4) GENERATED ALWAYS AS (capacidad_max * turnos_dia * horas_turno) STORED,
    skus_asignados  TEXT[],
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 6. abcxyz_classifications ───────────────────────────────────────────────
-- Clasificacion ABC-XYZ por SKU por analisis
CREATE TABLE IF NOT EXISTS abcxyz_classifications (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    sku_id          UUID NOT NULL REFERENCES skus_master(id),
    clasificacion_abc TEXT NOT NULL CHECK (clasificacion_abc IN ('A', 'B', 'C')),
    clasificacion_xyz TEXT NOT NULL CHECK (clasificacion_xyz IN ('X', 'Y', 'Z')),
    clasificacion   TEXT GENERATED ALWAYS AS (clasificacion_abc || clasificacion_xyz) STORED,
    coeficiente_var NUMERIC(10, 6) NOT NULL,    -- CV del periodo
    cv_anterior     NUMERIC(10, 6),             -- CV del periodo anterior
    delta_cv        NUMERIC(10, 6) GENERATED ALWAYS AS (coeficiente_var - cv_anterior) STORED,
    pct_acumulado   NUMERIC(6, 4),              -- % acumulado para Pareto
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_abcxyz_sku_run ON abcxyz_classifications(sku_id, analysis_run_id);

-- ─── 7. buffer_states ────────────────────────────────────────────────────────
-- Estado de buffers DDMRP por SKU por analisis
CREATE TABLE IF NOT EXISTS buffer_states (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    sku_id          UUID NOT NULL REFERENCES skus_master(id),
    zona_roja       NUMERIC(18, 4) NOT NULL,
    zona_amarilla   NUMERIC(18, 4) NOT NULL,
    zona_verde      NUMERIC(18, 4) NOT NULL,
    on_hand         NUMERIC(18, 4) NOT NULL,
    en_transito     NUMERIC(18, 4) NOT NULL DEFAULT 0,
    demanda_calif   NUMERIC(18, 4) NOT NULL DEFAULT 0,  -- Demanda Calificada
    flujo_neto      NUMERIC(18, 4) GENERATED ALWAYS AS (on_hand + en_transito - demanda_calif) STORED,
    qualified_spike NUMERIC(18, 4),
    zona_actual     TEXT NOT NULL CHECK (zona_actual IN ('ROJA', 'AMARILLA', 'VERDE')),
    hay_canibalismo BOOLEAN NOT NULL DEFAULT FALSE,
    id_linea_conf   UUID REFERENCES capacity_lines(id),    -- linea en conflicto
    nivel_riesgo    TEXT NOT NULL CHECK (nivel_riesgo IN ('CRITICO', 'ADVERTENCIA', 'NORMAL')),
    capacidad_dispo_pct NUMERIC(6, 4),         -- % capacidad disponible
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_buffer_states_sku_run ON buffer_states(sku_id, analysis_run_id);

-- ─── 8. ml_model_versions ────────────────────────────────────────────────────
-- Versiones de modelos ML por SKU
CREATE TABLE IF NOT EXISTS ml_model_versions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    sku_id          UUID NOT NULL REFERENCES skus_master(id),
    modelo_tipo     TEXT NOT NULL CHECK (modelo_tipo IN ('XGBOOST', 'LSTM', 'ENSEMBLE')),
    version         INTEGER NOT NULL DEFAULT 1,
    peso_xgb        NUMERIC(4, 3) NOT NULL DEFAULT 0.65,
    peso_lstm       NUMERIC(4, 3) NOT NULL DEFAULT 0.35,
    hiperparametros JSONB,                     -- JSON con params del modelo
    ruta_artefacto  TEXT,                      -- Path en storage Supabase
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 9. ml_mape_history ──────────────────────────────────────────────────────
-- Historial de metricas de error ML por SKU por periodo
CREATE TABLE IF NOT EXISTS ml_mape_history (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    sku_id          UUID NOT NULL REFERENCES skus_master(id),
    periodo_inicio  DATE NOT NULL,
    periodo_fin     DATE NOT NULL,
    mape            NUMERIC(10, 6) NOT NULL,    -- Mean Absolute Percentage Error
    r2              NUMERIC(10, 6),             -- R-squared
    mae             NUMERIC(18, 4),             -- Mean Absolute Error (unidades)
    proyeccion_ant  NUMERIC(18, 4),             -- Lo que el modelo predijo
    real_observado  NUMERIC(18, 4),             -- Lo que realmente ocurrio
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_mape_history_sku ON ml_mape_history(sku_id, periodo_inicio);

-- ─── 10. strategic_recommendations ──────────────────────────────────────────
-- Recomendaciones estrategicas generadas por AgenteML (LLM batch)
CREATE TABLE IF NOT EXISTS strategic_recommendations (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    analysis_run_id UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    sku_id          UUID NOT NULL REFERENCES skus_master(id),
    texto           TEXT NOT NULL,             -- Texto en lenguaje natural
    tipo            TEXT NOT NULL CHECK (tipo IN (
                        'AJUSTE_ZONA', 'CAMBIO_ESTRATEGIA', 'ALERTA_CANIBALISMO',
                        'PRE_BUFFER', 'GENERAL'
                    )),
    prioridad       INTEGER NOT NULL DEFAULT 3 CHECK (prioridad BETWEEN 1 AND 5),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 11. agent_configs ───────────────────────────────────────────────────────
-- Configuracion y estado de cada agente (gestionado por AgenteMeta)
CREATE TABLE IF NOT EXISTS agent_configs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    nombre          TEXT NOT NULL UNIQUE,      -- 'AgenteOrquestador', 'AgenteML', etc.
    version         INTEGER NOT NULL DEFAULT 1,
    system_prompt   TEXT,
    modelo_llm      TEXT NOT NULL DEFAULT 'claude-sonnet-4-6',
    skills          JSONB NOT NULL DEFAULT '[]'::jsonb,   -- Array de skills registradas
    num_skills      INTEGER GENERATED ALWAYS AS (jsonb_array_length(skills)) STORED,
    herramientas    JSONB NOT NULL DEFAULT '[]'::jsonb,
    agente_padre    TEXT REFERENCES agent_configs(nombre),
    estado          TEXT NOT NULL DEFAULT 'activo' CHECK (estado IN ('activo', 'inactivo', 'propuesto')),
    hash_version    TEXT,                      -- SHA256 del contenido de configuracion
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 12. agent_lab_research ──────────────────────────────────────────────────
-- Evidencia trazable recolectada por AgenteMeta para propuestas
CREATE TABLE IF NOT EXISTS agent_lab_research (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agente_objetivo TEXT NOT NULL REFERENCES agent_configs(nombre),
    tipo_evidencia  TEXT NOT NULL CHECK (tipo_evidencia IN (
                        'PATRON_ERROR', 'MAPE_CRECIENTE', 'UMBRAL_CV',
                        'NUEVA_SKILL', 'PROMPT_INEFICIENTE'
                    )),
    descripcion     TEXT NOT NULL,
    score_relevancia NUMERIC(4, 3) NOT NULL CHECK (score_relevancia BETWEEN 0 AND 1),
    datos_raw       JSONB,                     -- Evidencia numerica o registros
    aprobado        BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 13. agent_lab_recommendations ──────────────────────────────────────────
-- Propuestas del AgenteMeta (reactivas y proactivas)
CREATE TABLE IF NOT EXISTS agent_lab_recommendations (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    research_id     UUID REFERENCES agent_lab_research(id),
    agente_objetivo TEXT NOT NULL REFERENCES agent_configs(nombre),
    tipo            TEXT NOT NULL CHECK (tipo IN ('REACTIVO', 'PROACTIVO')),
    accion          TEXT NOT NULL CHECK (accion IN (
                        'CORRECCION_PATRON', 'AJUSTE_HIPERPARAMETROS',
                        'ACTUALIZACION_UMBRAL', 'NUEVA_HERRAMIENTA',
                        'NUEVO_PROMPT', 'CAMBIO_MODELO', 'NUEVO_SUBAGENTE'
                    )),
    descripcion     TEXT NOT NULL,
    justificacion   TEXT,
    propuesta_config JSONB,                    -- Config completa si es NUEVO_SUBAGENTE
    estado          TEXT NOT NULL DEFAULT 'pendiente' CHECK (estado IN (
                        'pendiente', 'aprobado', 'rechazado', 'aplicado'
                    )),
    aprobado_por    TEXT,                      -- chat_id del admin que aprobo
    aprobado_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── 14. agent_lab_changes ───────────────────────────────────────────────────
-- Audit log completo de cambios aplicados (hash antes/despues)
CREATE TABLE IF NOT EXISTS agent_lab_changes (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    recommendation_id UUID REFERENCES agent_lab_recommendations(id),
    agente_afectado TEXT NOT NULL REFERENCES agent_configs(nombre),
    descripcion     TEXT NOT NULL,
    hash_antes      TEXT NOT NULL,             -- SHA256 config antes del cambio
    hash_despues    TEXT NOT NULL,             -- SHA256 config despues del cambio
    config_antes    JSONB,                     -- Snapshot completo antes
    config_despues  JSONB,                     -- Snapshot completo despues
    aplicado_por    TEXT NOT NULL DEFAULT 'AgenteMeta',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ─── Row Level Security (RLS) ─────────────────────────────────────────────
-- Habilitado en todas las tablas; el service_role bypasea RLS por diseno
ALTER TABLE analysis_runs              ENABLE ROW LEVEL SECURITY;
ALTER TABLE skus_master                ENABLE ROW LEVEL SECURITY;
ALTER TABLE demand_history             ENABLE ROW LEVEL SECURITY;
ALTER TABLE material_consumption       ENABLE ROW LEVEL SECURITY;
ALTER TABLE capacity_lines             ENABLE ROW LEVEL SECURITY;
ALTER TABLE abcxyz_classifications     ENABLE ROW LEVEL SECURITY;
ALTER TABLE buffer_states              ENABLE ROW LEVEL SECURITY;
ALTER TABLE ml_model_versions          ENABLE ROW LEVEL SECURITY;
ALTER TABLE ml_mape_history            ENABLE ROW LEVEL SECURITY;
ALTER TABLE strategic_recommendations  ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_configs              ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_lab_research         ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_lab_recommendations  ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_lab_changes          ENABLE ROW LEVEL SECURITY;

-- Politica de acceso total para service_role (backend)
DO $$
DECLARE
    t TEXT;
    tables TEXT[] := ARRAY[
        'analysis_runs', 'skus_master', 'demand_history', 'material_consumption',
        'capacity_lines', 'abcxyz_classifications', 'buffer_states',
        'ml_model_versions', 'ml_mape_history', 'strategic_recommendations',
        'agent_configs', 'agent_lab_research', 'agent_lab_recommendations',
        'agent_lab_changes'
    ];
BEGIN
    FOREACH t IN ARRAY tables LOOP
        EXECUTE format(
            'CREATE POLICY "service_role_all" ON %I FOR ALL TO service_role USING (true) WITH CHECK (true)',
            t
        );
    END LOOP;
END;
$$;
