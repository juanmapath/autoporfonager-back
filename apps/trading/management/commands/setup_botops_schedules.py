import json
from datetime import datetime, timedelta

from django.core.management.base import BaseCommand
from django_celery_beat.models import PeriodicTask, CrontabSchedule

from apps.trading.guards import EXPECTED_CLOSE_KWARG

TZ = "America/New_York"

# Cierres NYSE posibles (hora NY). Los cierres anticipados (víspera de Independence Day, viernes
# tras Thanksgiving, Nochebuena) son siempre a las 13:00. Cada tarea relativa al cierre se registra
# una vez por cierre; el guard `only_for_session_close` solo deja correr la del cierre real de hoy.
SESSION_CLOSES = {
    "16:00": "",                      # sesión normal: conserva los nombres históricos
    "13:00": "[EarlyClose 13:00] ",   # cierre anticipado
}

# offset = minutos respecto al cierre (negativo = antes del cierre).
CLOSE_RELATIVE_SCHEDULES = [
    {
        "name": "[Prewarm] Market Data Full History & Fundamentals",
        "task": "prewarm_market_data",
        "offset": -30,
        "description": "Pre-calentamiento ({time} NY, cierre-30min): historial completo de instrumentos nuevos del universo y fundamentales faltantes, fuera de la ventana de cierre.",
    },
    {
        "name": "[1/6] Daily Algorithmic Trading Pipeline",
        "task": "run_daily_trading_pipeline",
        "offset": -10,
        "description": "Pipeline de preparación ({time} NY, cierre-10min): descarga market data, genera señales y rebalancea carteras. Las órdenes se envían en el despacho de cierre-3min.",
    },
    {
        "name": "[2/6] Conditional Fallback: Compute Quantitative Signals",
        "task": "fallback_compute_signals",
        "offset": -8,
        "description": "Respaldo ({time} NY, cierre-8min): recalcula señales solo si el paso de hoy quedó pendiente o falló.",
    },
    {
        "name": "[3/6] Conditional Fallback: Portfolio Rebalance & Allocation Orchestration",
        "task": "fallback_orchestrate",
        "offset": -7,
        "description": "Respaldo ({time} NY, cierre-7min): orquesta solo si el paso de hoy quedó pendiente o falló; avisa si las señales no están actualizadas.",
    },
    {
        "name": "[Watchdog] Daily Pipeline Completion Check",
        "task": "pipeline_watchdog",
        "offset": -4,
        "description": "Watchdog ({time} NY, cierre-4min): alerta por Telegram si el pipeline de hoy no terminó.",
    },
    {
        "name": "[4/6] Order Dispatch (Alpaca Market DAY & Simulated)",
        "task": "dispatch_moc_and_manual_orders",
        "offset": -3,
        "description": "Envío de órdenes ({time} NY, cierre-3min): órdenes de mercado DAY (admiten fracciones) justo antes del cierre.",
    },
    {
        "name": "[Watchdog] Post-Cutoff Missed Orders Check",
        "task": "pipeline_post_cutoff_check",
        "offset": 1,
        "description": "Chequeo ({time} NY, cierre+1min): alerta si hoy hay rebalanceos en missed_cutoff o intents sin enviar.",
    },
    {
        "name": "[5/6] Post-Close Broker Fills & Trade Reconciliation",
        "task": "reconcile_broker_fills",
        "offset": 5,
        "description": "Consulta a Alpaca tras el cierre ({time} NY, cierre+5min) los fills y precios de ejecución reales.",
    },
    {
        "name": "[Daily] Broker vs Logical Positions Reconciliation",
        "task": "reconcile_positions_vs_broker",
        "offset": 10,
        "description": "Compara posiciones lógicas con las reales en Alpaca ({time} NY, cierre+10min).",
    },
    {
        "name": "[Daily] Paper Dividends Accrual",
        "task": "accrue_paper_dividends",
        "offset": 12,
        "description": "Acredita dividendos de portafolios paper antes del snapshot ({time} NY, cierre+12min).",
    },
    {
        "name": "[6/6] Post-Market Daily Equity & Position Snapshot",
        "task": "accounting_daily_snapshot",
        "offset": 15,
        "description": "Snapshot contable oficial de cierre ({time} NY, cierre+15min).",
    },
]

FIXED_SCHEDULES = [
    {
        "name": "[Daily] Session Plan & Schedule Audit",
        "task": "send_session_plan",
        "minute": "00",
        "hour": "08",
        "day_of_week": "1-5",
        "description": "Plan del día (08:00 NY): hora de cierre NYSE de hoy, horario de cada paso y alerta si algún paso no tiene schedule para ese cierre.",
    },
    {
        "name": "[Daily] Broker Health Check (API key & account)",
        "task": "broker_health_check",
        "minute": "00",
        "hour": "09",
        "day_of_week": "1-5",
        "description": "Ping de inicio de jornada (09:00 NY) a cada cuenta Alpaca: avisa por Telegram si la API key fue revocada o la cuenta no puede operar.",
    },
    {
        "name": "[Weekly] Fundamentals Data Sync (Ranked Universe)",
        "task": "sync_fundamentals_universe",
        "minute": "00",
        "hour": "02",
        "day_of_week": "0",  # Sunday 02:00 AM NY
        "description": "Descarga semanal de balances, estados de resultados y flujos para activos en bots Ranked Allocation.",
    },
]


def close_relative_time(close_hhmm: str, offset_minutes: int) -> str:
    """'16:00' y -10 -> '15:50'."""
    close = datetime.strptime(close_hhmm, "%H:%M")
    return (close + timedelta(minutes=offset_minutes)).strftime("%H:%M")


def build_schedules() -> list:
    """Lista completa de schedules: los relativos al cierre (uno por cierre posible) y los fijos."""
    schedules = []
    for close_hhmm, prefix in SESSION_CLOSES.items():
        for s in CLOSE_RELATIVE_SCHEDULES:
            hhmm = close_relative_time(close_hhmm, s["offset"])
            hour, minute = hhmm.split(":")
            schedules.append({
                "name": f"{prefix}{s['name']}",
                "task": s["task"],
                "hour": hour,
                "minute": minute,
                "day_of_week": "1-5",
                "kwargs": {EXPECTED_CLOSE_KWARG: close_hhmm},
                "description": s["description"].format(time=hhmm) + f" Solo corre si hoy NYSE cierra a las {close_hhmm}.",
            })
    for s in FIXED_SCHEDULES:
        schedules.append({**s, "kwargs": {}})
    return schedules


class Command(BaseCommand):
    help = "Sets up automated trading and signal schedules in django-celery-beat."

    def handle(self, *args, **options):
        self.stdout.write(self.style.NOTICE("Configuring Automated Algorithmic Trading Schedules (America/New_York)..."))

        # Clean up legacy tasks if present
        for prefix in ("[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]"):
            PeriodicTask.objects.filter(name__startswith=prefix).delete()
        # Replaced by the close-3min dispatch; left enabled it would send orders at 15:55.
        PeriodicTask.objects.filter(name="[4/6] Fallback: Order Dispatch (Alpaca & Simulated)").delete()
        # Fallbacks incondicionales reemplazados por fallback_compute_signals / fallback_orchestrate,
        # que solo corren si el paso de hoy quedó pendiente o falló.
        PeriodicTask.objects.filter(name="[2/6] Fallback: Compute Quantitative Signals").delete()
        PeriodicTask.objects.filter(name="[3/6] Fallback: Portfolio Rebalance & Allocation Orchestration").delete()

        for s in build_schedules():
            crontab, _ = CrontabSchedule.objects.get_or_create(
                minute=s["minute"],
                hour=s["hour"],
                day_of_week=s["day_of_week"],
                day_of_month="*",
                month_of_year="*",
                timezone=TZ,
            )

            task, created = PeriodicTask.objects.update_or_create(
                name=s["name"],
                defaults={
                    "crontab": crontab,
                    "task": s["task"],
                    "kwargs": json.dumps(s["kwargs"]),
                    "enabled": True,
                    "description": s["description"],
                }
            )

            status_str = "Created" if created else "Updated"
            self.stdout.write(self.style.SUCCESS(f"  [OK] [{status_str}] {s['name']} -> {s['hour']}:{s['minute']} NY"))

        self.stdout.write(self.style.SUCCESS("\nAll automated schedules successfully registered in Celery Beat database."))
