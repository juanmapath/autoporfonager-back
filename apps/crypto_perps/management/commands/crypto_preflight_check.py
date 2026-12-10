from django.core.management.base import BaseCommand
from apps.crypto_perps.binance_client import BinanceFuturesClient, BinanceAPIError
from apps.crypto_perps.marketdata import seed_recommended_universe


class Command(BaseCommand):
    help = "Verifies Binance USD-M Futures connectivity (geo-IP / HTTP 451 / clock drift) and optionally seeds the 12 recommended pairs."

    def add_arguments(self, parser):
        parser.add_argument(
            "--seed",
            action="store_true",
            help="Seed the 12 recommended pairs from PRODUCTION_SPEC_TF_210_ATRSL and download 450 8h warmup candles.",
        )

    def handle(self, *args, **options):
        client = BinanceFuturesClient(environment="live")
        self.stdout.write("Checking Binance USD-M Futures (https://fapi.binance.com)...")
        try:
            offset_ms = client.sync_server_time()
            info = client.get_exchange_info()
            perp_count = sum(
                1 for s in info.get("symbols", [])
                if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING"
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"[OK] Connected to Binance fapi | clock_offset={offset_ms}ms | active_USDT_perps={perp_count}"
                )
            )
        except BinanceAPIError as e:
            if e.status_code == 451:
                self.stderr.write(
                    self.style.ERROR(
                        "[BLOCKED HTTP 451] This IP is geo-restricted by Binance Futures. Configure BINANCE_PROXY_URL or deploy outside US."
                    )
                )
            else:
                self.stderr.write(self.style.ERROR(f"[ERROR] {e}"))
            return

        if options["seed"]:
            self.stdout.write("Seeding recommended universe (12 pairs + 450 8h warmup bars each)...")
            seeded = seed_recommended_universe(sync_warmup=True)
            self.stdout.write(self.style.SUCCESS(f"[OK] Seeded {len(seeded)} recommended pairs."))
