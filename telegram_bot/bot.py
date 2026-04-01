"""
AgenteNotificador — proceso Python independiente en Railway.

NO es un nodo LangGraph. Lee y escribe Supabase directamente.
Sin LLM propio. Dos canales:
  - Canal del equipo de planeacion (TELEGRAM_CHAT_ID_EQUIPO)
  - Canal del administrador (TELEGRAM_CHAT_ID_ADMIN)

Alertas proactivas: si el consumo real supera la proyeccion segun umbral por XYZ:
  X: > 15% de desviacion
  Y: > 25% de desviacion
  Z: > 40% de desviacion (alta variabilidad esperada)

Punto de entrada: python -m telegram_bot.bot
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

# Permitir imports del proyecto raiz cuando se ejecuta desde Railway
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from telegram_bot.commands import (
    CHAT_ID_ADMIN,
    CHAT_ID_EQUIPO,
    cmd_aprobar,
    cmd_pendientes,
    cmd_rechazar,
    cmd_reporte,
    cmd_riesgo,
    cmd_simular,
    cmd_status,
    cmd_top_rojo,
)

load_dotenv()
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Umbrales de alerta proactiva por clasificacion XYZ
_UMBRALES_ALERTA: dict[str, float] = {
    "X": 0.15,
    "Y": 0.25,
    "Z": 0.40,
}

# Intervalo de monitoreo proactivo (segundos)
_INTERVALO_MONITOREO = int(os.environ.get("MONITOREO_INTERVALO_SEG", "3600"))


# ─── Validacion de canal ──────────────────────────────────────────────────────

def _es_canal_equipo(update: Update) -> bool:
    return str(update.effective_chat.id) == CHAT_ID_EQUIPO


def _es_canal_admin(update: Update) -> bool:
    return str(update.effective_chat.id) == CHAT_ID_ADMIN


def _canal_autorizado(update: Update) -> bool:
    return _es_canal_equipo(update) or _es_canal_admin(update)


# ─── Handlers del equipo de planeacion ───────────────────────────────────────

async def handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_equipo(update):
        return
    args = context.args
    if not args:
        await update.message.reply_text("Uso: /status [SKU]")
        return
    respuesta = await cmd_status(args[0])
    await update.message.reply_text(respuesta)


async def handle_riesgo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_equipo(update):
        return
    respuesta = await cmd_riesgo()
    await update.message.reply_text(respuesta)


async def handle_top_rojo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_equipo(update):
        return
    respuesta = await cmd_top_rojo()
    await update.message.reply_text(respuesta)


async def handle_reporte(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _canal_autorizado(update):
        return
    respuesta = await cmd_reporte()
    await update.message.reply_text(respuesta)


async def handle_simular(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_equipo(update):
        return
    args = context.args
    if len(args) < 2:
        await update.message.reply_text("Uso: /simular [SKU] [cantidad]")
        return
    try:
        cantidad = float(args[1])
    except ValueError:
        await update.message.reply_text("La cantidad debe ser un numero.")
        return
    respuesta = await cmd_simular(args[0], cantidad)
    await update.message.reply_text(respuesta)


# ─── Handlers del administrador ───────────────────────────────────────────────

async def handle_aprobar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_admin(update):
        await update.message.reply_text("Comando restringido al canal de administracion.")
        return
    args = context.args
    if not args:
        await update.message.reply_text("Uso: /aprobar [id]")
        return
    aprobado_por = str(update.effective_user.id)
    respuesta = await cmd_aprobar(args[0], aprobado_por)
    await update.message.reply_text(respuesta)


async def handle_rechazar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_admin(update):
        await update.message.reply_text("Comando restringido al canal de administracion.")
        return
    args = context.args
    if not args:
        await update.message.reply_text("Uso: /rechazar [id]")
        return
    rechazado_por = str(update.effective_user.id)
    respuesta = await cmd_rechazar(args[0], rechazado_por)
    await update.message.reply_text(respuesta)


async def handle_pendientes(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _es_canal_admin(update):
        return
    respuesta = await cmd_pendientes()
    await update.message.reply_text(respuesta)


# ─── Monitoreo proactivo ──────────────────────────────────────────────────────

async def _verificar_alertas_proactivas(app: Application) -> None:
    """
    Tarea periodica: verifica si el consumo real supera la proyeccion
    segun umbral por clasificacion XYZ y envia alertas al canal del equipo.
    """
    from supabase import create_client
    if not CHAT_ID_EQUIPO:
        return

    try:
        db = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_KEY"])

        # Comparar MAPE por clasificacion XYZ en el ultimo run
        run_res = (
            db.table("analysis_runs")
            .select("id")
            .eq("status", "completado")
            .order("created_at", desc=True)
            .limit(1)
            .execute()
        )
        if not run_res.data:
            return
        run_id = run_res.data[0]["id"]

        mape_res = (
            db.table("ml_mape_history")
            .select("sku_id, mape")
            .eq("analysis_run_id", run_id)
            .execute()
        )
        if not mape_res.data:
            return

        alertas = []
        for m in mape_res.data:
            # Obtener clasificacion XYZ del SKU
            clf = (
                db.table("abcxyz_classifications")
                .select("clasificacion_xyz")
                .eq("analysis_run_id", run_id)
                .eq("sku_id", m["sku_id"])
                .limit(1)
                .execute()
            )
            if not clf.data:
                continue
            xyz = clf.data[0]["clasificacion_xyz"]
            umbral = _UMBRALES_ALERTA.get(xyz, 0.25)
            mape_pct = float(m["mape"]) / 100

            if mape_pct > umbral:
                alertas.append(
                    f"ALERTA {xyz}: SKU {m['sku_id'][:8]}... | "
                    f"Desviacion {m['mape']:.1f}% > umbral {umbral*100:.0f}%"
                )

        if alertas:
            mensaje = "ALERTAS PROACTIVAS:\n" + "\n".join(alertas[:10])
            await app.bot.send_message(chat_id=CHAT_ID_EQUIPO, text=mensaje)

    except Exception as e:
        logger.error("Error en monitoreo proactivo: %s", e)


# ─── Construccion y arranque del bot ─────────────────────────────────────────

def build_app() -> Application:
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    app = Application.builder().token(token).build()

    # Comandos del equipo
    app.add_handler(CommandHandler("status", handle_status))
    app.add_handler(CommandHandler("riesgo", handle_riesgo))
    app.add_handler(CommandHandler("top_rojo", handle_top_rojo))
    app.add_handler(CommandHandler("reporte", handle_reporte))
    app.add_handler(CommandHandler("simular", handle_simular))

    # Comandos del admin
    app.add_handler(CommandHandler("aprobar", handle_aprobar))
    app.add_handler(CommandHandler("rechazar", handle_rechazar))
    app.add_handler(CommandHandler("pendientes", handle_pendientes))

    # Monitoreo proactivo via job queue
    app.job_queue.run_repeating(
        lambda ctx: asyncio.create_task(_verificar_alertas_proactivas(app)),
        interval=_INTERVALO_MONITOREO,
        first=60,
    )

    return app


def main() -> None:
    logger.info("Iniciando AgenteNotificador...")
    app = build_app()
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
