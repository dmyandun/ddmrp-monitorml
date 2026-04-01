# DDMRP MonitorML — Resumen de Arquitectura y Decisiones de Diseño

## Qué es la app

Ecosistema de planeación de demanda bajo metodología DDMRP para equipos de supply chain. Analiza dos tipos de ítems: productos terminados (demanda por ventas) y materiales (consumo por órdenes de producción), ambos con buffers independientes. Los datos se cargan mensual o semanalmente vía Excel. Desplegada en Hugging Face Spaces (Gradio) con Supabase como backend persistente y un bot de Telegram externo en Railway.

---

## Stack tecnológico

- **Frontend/UI:** Gradio (Python) en HuggingFace Spaces — tier gratuito. El Space puede dormir entre sesiones sin problema porque todo el estado vive en Supabase.
- **Backend persistente:** Supabase — guarda datos limpios, clasificaciones, modelo ML, buffers, recomendaciones, configuraciones de agentes y audit log.
- **Orquestación de agentes:** LangGraph con MemorySaver.
- **ML:** XGBoost (peso 0.65) + LSTM (peso 0.35) con reentrenamiento incremental en cada carga.
- **Bot Telegram:** proceso Python independiente en Railway que lee Supabase directamente sin depender del Space.

---

## Arquitectura de agentes (4 componentes, nombres en español)

### AgenteOrquestador
- Único punto de entrada. Implementado con LangGraph.
- Clasificación de intención en dos niveles: palabras clave primero (gratis, ~0ms), LLM como fallback solo si el score < 0.6.
- Enruta a AgenteML o AgenteMeta según contexto.
- MemorySaver para persistir estado de sesión.

### AgenteML
- Contiene todo el pipeline de planeación. Una sola llamada LLM al final.
- Pipeline interno en Python (NO son agentes LLM, son funciones):
  1. **Limpieza:** TRIM, CLEAN, estandarización de nomenclaturas, marcado de nulos. Procesa los tres Excels.
  2. **ABC-XYZ + CV:** Clasificación ABC por Pareto 80/20/5. XYZ por coeficiente de variación (CV<0.5=X, CV 0.5-1.0=Y, CV>1.0=Z). Calcula delta CV vs período anterior. Reclasificación automática en cada carga.
  3. **XGBoost + LSTM con ciclo de aprendizaje:** En cada carga: (a) calcula error real (proyección anterior vs datos reales del período) como MAPE y R² por SKU; (b) XGBoost hace reentrenamiento incremental partiendo del modelo anterior con datos nuevos incorporados; (c) LSTM hace fine-tuning de pocas épocas sobre pesos previos sin reentrenar desde cero; (d) para SKUs con CV>1.0 el peso LSTM sube automáticamente de 0.35 a 0.50; (e) historial de MAPE por SKU se guarda en Supabase.
  4. **Buffers + Capacidad:** Zonas roja/amarilla/verde ajustadas por CV. Flujo neto (On-Hand + En Tránsito - Demanda Calificada). Qualified Spikes. Cruce con capacidad de línea (unidades/hora × turnos/día). Detección de canibalismo entre SKUs que comparten línea con riesgo crítico simultáneo. Tres niveles de riesgo de rotura: crítico, advertencia, normal.
- **Llamada LLM (batch):** Con el PlanningResult completo genera en una sola llamada las recomendaciones estratégicas por SKU en texto natural: ajuste de zona en días según estacionalidad + CV, cambio de estrategia si la clasificación cambió, alerta de canibalismo, sugerencia de pre-buffer ante picos estacionales.

### AgenteMeta
- Meta-agente de auto-mejora. Nunca interviene en el pipeline de planeación.
- **Reactivo (auto-aplica sin aprobación):** corrección de patrones de error, ajuste de hiperparámetros si MAPE sube consistentemente, actualización de umbrales CV con evidencia.
- **Proactivo (requiere aprobación del admin vía canal Telegram separado):** añadir herramientas a agentes, reestructurar system prompts, cambiar modelos, crear nuevos sub-agentes.
- **Condiciones para proponer creación de sub-agentes (las 5 deben cumplirse):**
  1. El agente objetivo supera 8 skills registradas en Supabase (advertencia en 5, propuesta en 8).
  2. Clasificación proactiva — nunca auto-aplica.
  3. Evidencia trazable con score de relevancia ≥ 0.8 en Supabase.
  4. Propuesta incluye: nombre, system prompt, herramientas, modelo asignado y agente padre.
  5. Aprobación explícita del administrador con /aprobar [id].
- Herramientas del AgenteMeta: get_agent_config, apply_skill_update, create_recommendation, list_pending, create_agent.
- Audit log completo en Supabase con hash de versión antes/después de cada cambio.

### AgenteNotificador
- Proceso Python independiente en Railway. NO es un nodo LangGraph.
- Lee y escribe Supabase directamente sin depender del Space de HF.
- Sin LLM propio.
- **Canal del equipo de planeación:** /status [SKU] (zona, on-hand, flujo neto, CV, riesgo capacidad), /riesgo (ranking completo de riesgo crítico), /top_rojo (todos los SKUs en zona roja), /reporte (resumen ejecutivo del último análisis), /simular [SKU] [cantidad] (what-if sin modificar datos). Alertas proactivas si consumo real supera proyectado según umbral por clasificación XYZ.
- **Canal del administrador:** recibe propuestas proactivas del AgenteMeta, acepta /aprobar [id] y /rechazar [id], confirma cambios aplicados con hash de versión.

---

## Entradas de datos (3 Excels)

| Archivo | Contenido | Estructura |
|---|---|---|
| Excel Demanda PT | Historial de ventas de productos terminados | SKU, Fecha, Cantidad vendida |
| Excel Materiales | Consumo por órdenes de producción | ID_Material, Fecha_OP, Cantidad_Consumida, ID_OP, ID_PT_Asociado |
| Excel Capacidad | Líneas de producción | ID_Línea, SKUs asignados, Capacidad_Max (u/h), Turnos/día |

---

## Estructura de la UI (3 pantallas en Gradio)

### Pantalla 1 — Panel Principal
- Barra superior: fecha del último análisis + badge "N SKUs · PT + Materiales".
- Toggle "Ver: Todos / PT / Materiales" que filtra toda la pantalla.
- 3 KPIs: SKUs zona roja, SKUs riesgo crítico capacidad, MAPE promedio.
- Gráfico Chart.js: histórico (gris) vs proyectado 30 días (azul slate) + banda de confianza.
- Panel lateral de detalle del SKU seleccionado: tipo PT/MAT, zona, flujo neto, CV, capacidad disponible, clasificación ABC-XYZ, recomendación estratégica del AgenteML en texto natural.
- Tabla unificada buffers + capacidad: SKU, Tipo, Zona (badge), Flujo Neto, CV, Cap. Dispo. (%), Riesgo (badge crítico/advertencia/normal), Recomendación (tooltip expandible).
- Filas con canibalismo muestran badge "CANIBALISMO".
- Slider "Ajuste global de demanda (%)" — recalcula Flujo Neto en tiempo real.
- Clic en fila expande panel inline con: métricas ML del SKU (MAPE histórico por período como minigráfico, R², pesos XGBoost/LSTM activos), historial de alertas de buffer, análisis de capacidad de línea, y clasificación ABC-XYZ con delta CV. Este drill-down reemplaza pantallas separadas.

### Pantalla 2 — Carga de Datos
- Tres zonas de carga en disposición L: Excel PT y Excel Materiales en fila superior, Excel Capacidad a ancho completo debajo.
- Vista previa de 5 filas por archivo tras carga.
- Panel lateral con reporte de limpieza: registros válidos, advertencias y errores como números grandes.
- Nota visible: "Cada carga ejecuta reclasificación ABC-XYZ automática desde cero y actualiza el modelo ML con los datos del período: error previo calculado → fine-tuning incremental → nueva proyección."
- Botones: "Validar todo" y "Ejecutar análisis completo" (activa AgenteOrquestador → AgenteML → guarda en Supabase).

### Pantalla 3 — AgenteMeta
- 4 tarjetas compactas para los 4 componentes: nombre, versión, timestamp, estado (texto plano).
- Barra de progreso de skills por agente (marca advertencia en 5, marca propuesta en 8).
- Columna izquierda "Cambios aplicados": mejoras reactivas con descripción + hash corto + timestamp.
- Columna derecha "Pendientes de aprobación": propuestas proactivas con descripción, justificación con evidencia trazable, y botones de texto "Aprobar" / "Rechazar".
- Enlace "Ver log completo" al pie.
- Sección "Configuración del Bot" al fondo (sin simular interfaz Telegram): Canal Equipo (token, chat ID, toggle alertas, umbral por XYZ) y Canal Admin (chat ID admin, toggle notificaciones AgenteMeta) + estado de conexión como texto.

---

## Navegación (sidebar 200px)

- Logo "DDMRP MonitorML" + subtítulo "análisis mensual".
- 3 secciones: Panel Principal, Carga de Datos, AgenteMeta.
- Punto #2E4057 para sección activa. Punto #C0392B si hay alertas críticas.
- Botón "Nuevo Análisis" al fondo: muestra modal de confirmación, navega a Carga de Datos con zonas vacías, registra nuevo analysis_id en Supabase con estado "en progreso".

---

## Estilo visual

- Fondo base: #E8E8E4 (gris cálido neutro).
- Tarjetas: #F2F2EF.
- Bordes: 0.5px #C8C8C2.
- Sin sombras, sin gradientes, sin decoración.
- Tipografía: IBM Plex Mono para números y códigos SKU. IBM Plex Sans para etiquetas y textos.
- Acentos exclusivos: #C0392B (zona roja), #D4AC0D (zona amarilla), #1E8449 (zona verde), #2E4057 (marca/acciones primarias).
- Badges como rectángulos con borde fino, sin bordes redondeados.
- Todo el texto en español.

---

## Tablas Supabase necesarias (pendiente de detallar)

- analysis_runs
- skus_master
- demand_history (PT)
- material_consumption
- capacity_lines
- abcxyz_classifications
- buffer_states
- ml_model_versions
- ml_mape_history
- strategic_recommendations
- agent_configs
- agent_lab_research
- agent_lab_recommendations
- agent_lab_changes

---

## Pendiente para Claude Code

1. requirements.txt completo.
2. Esquema detallado de tablas Supabase con columnas y tipos.
3. Estructura de archivos del proyecto (app.py, agents/, telegram_bot/).
4. Implementación por capas siguiendo el patrón del PDF: Agent Framework → AgenteOrquestador → AgenteML → AgenteMeta → AgenteNotificador.
