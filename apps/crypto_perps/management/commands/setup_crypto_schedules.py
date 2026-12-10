from django.conf import settings
from django.core.management.base import BaseCommand
from django_celery_beat.models import CrontabSchedule, PeriodicTask


class Command(BaseCommand):
    help = "Registers isolated 24/7 Crypto UTC Celery Beat schedules on the dedicated crypto_247 queue."

    def handle(self, *args, **options):
        enabled = bool(getattr(settings, "CRYPTO_ENGINE_ENABLED", False))
        self.stdout.write(
            self.style.NOTICE(
                f"Configuring Crypto 24/7 UTC schedules (CRYPTO_ENGINE_ENABLED={enabled})..."
            )
        )

        # 1) 8h Pre-Close Cycle: 07:57, 15:57, 23:57 UTC every day (3 min before 08:00, 16:00, 00:00 UTC)
        cron_8h, _ = CrontabSchedule.objects.get_or_create(
            minute="57",
            hour="7,15,23",
            day_of_week="*",
            day_of_month="*",
            month_of_year="*",
            timezone="UTC",
        )
        PeriodicTask.objects.update_or_create(
            name="[Crypto 24/7] 8h Pre-Close Trading Cycle (UTC)",
            defaults={
                "crontab": cron_8h,
                "task": "crypto_run_8h_preclose_cycle",
                "queue": "crypto_247",
                "enabled": enabled,
                "description": (
                    "Ciclo pre-cierre 8h (07:57, 15:57, 23:57 UTC): descarga velas 8h (incluyendo vela "
                    "activa al 99.6%), evalúa TF_210_ATRSL y despacha órdenes MARKET + STOP_MARKET."
                ),
            },
        )

        # 2) 10-Minute Watchdog: SL guard, naked-position repair, transfers/funding sync & post-close consolidation
        PeriodicTask.objects.filter(name="[Crypto 24/7] 2-Min Watchdog (SL Guard & Consolidation)").delete()
        cron_wd, _ = CrontabSchedule.objects.get_or_create(
            minute="*/10",
            hour="*",
            day_of_week="*",
            day_of_month="*",
            month_of_year="*",
            timezone="UTC",
        )
        PeriodicTask.objects.update_or_create(
            name="[Crypto 24/7] 10-Min Watchdog (SL Guard, Funding & Transfers)",
            defaults={
                "crontab": cron_wd,
                "task": "crypto_run_watchdog",
                "queue": "crypto_247",
                "enabled": enabled,
                "description": (
                    "Watchdog 24/7 cada 10 min: consolida velas cerradas tras HH:00 UTC, sincroniza "
                    "funding y transferencias de Binance Futures, detecta SLs ejecutados, repara posiciones sin SL y refresca equity."
                ),
            },
        )

        self.stdout.write(
            self.style.SUCCESS("Crypto 24/7 schedules configured on queue 'crypto_247' (UTC).")
        )
