import json
import os
from decimal import Decimal
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from apps.strategies.leverage.simulator import SimCosts
from apps.strategies.models import BacktestRun, Strategy, StrategyVersion
from apps.strategies.ranking_backtest.evaluation import (
    RankingStudy, backtest_run_payload, json_safe, load_study_data, portfolio_series, spec_from_version,
    specs_from_yaml,
)
from apps.strategies.ranking_backtest.report_html import render_report
from apps.strategies.ranking_backtest.simulator import DEFAULT_MIN_HISTORY, non_price_metrics


def _find_portfolio(ref):
    from apps.portfolios.models import Portfolio

    if ref is None:
        return None
    qs = Portfolio.objects.all()
    p = qs.filter(id=int(ref)).first() if str(ref).isdigit() else None
    p = p or qs.filter(name__iexact=str(ref)).first()
    if p is None:
        raise CommandError(f"Portafolio no encontrado: {ref} (usa id o nombre).")
    return p


class Command(BaseCommand):
    help = ("Backtest de bots ranked_allocation con métricas de precio (05a): bot, pesos iguales, ranking "
            "invertido, ranking aleatorio, ejecución hold y benchmarks, con IC y retorno por puesto.")

    def create_parser(self, prog_name, subcommand, **kwargs):
        kwargs.setdefault("conflict_handler", "resolve")  # --version = ID de la versión del bot
        return super().create_parser(prog_name, subcommand, **kwargs)

    def add_arguments(self, parser):
        parser.add_argument("--version", type=int)
        parser.add_argument("--bot", help="slug o nombre del bot (versión live)")
        parser.add_argument("--config", help="YAML con el bot (y variantes declaradas) sin crearlo en la base")
        parser.add_argument("--start", default="2007-01-01")
        parser.add_argument("--end", default=None)
        parser.add_argument("--split", default="2017-01-01", help="inicio de la segunda mitad")
        parser.add_argument("--history-start", default=None,
                            help="inicio de la descarga (por defecto 2 años antes de --start)")
        parser.add_argument("--proxy", action="append", default=[], help="SYM=PROXY, p. ej. IBIT=BTC-USD")
        parser.add_argument("--portfolio", default=None,
                            help="id o nombre: frecuencia/tolerancia heredadas y correlación con sus posiciones")
        parser.add_argument("--min-history", type=int, default=DEFAULT_MIN_HISTORY)
        parser.add_argument("--slippage", type=float, default=None, help="por defecto el del backtest actual")
        parser.add_argument("--margin-spread", type=float, default=0.02)
        parser.add_argument("--maintenance", type=float, default=0.30)
        parser.add_argument("--cash-yield", action="store_true")
        parser.add_argument("--random-runs", type=int, default=200)
        parser.add_argument("--seed", type=int, default=7)
        parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 1)),
                            help="procesos para el ranking aleatorio")
        parser.add_argument("--report", default=None, help="ruta del HTML")
        parser.add_argument("--json", default=None, help="ruta del JSON")
        parser.add_argument("--save-run", action="store_true", help="guarda un BacktestRun por variante")
        parser.add_argument("--title", default=None)

    def handle(self, *args, **o):
        proxies = {}
        for p in o["proxy"]:
            if "=" not in p:
                raise CommandError("--proxy espera SYM=PROXY")
            k, v = p.split("=", 1)
            proxies[k.strip().upper()] = v.strip()
        portfolio = _find_portfolio(o["portfolio"])

        if o["config"]:
            specs = specs_from_yaml(o["config"])
            for s in specs:
                s.proxies = {**s.proxies, **proxies}
        else:
            if o["version"]:
                version = StrategyVersion.objects.select_related("strategy").filter(id=o["version"]).first()
            elif o["bot"]:
                st = Strategy.objects.filter(slug=o["bot"]).first() or \
                    Strategy.objects.filter(name__iexact=o["bot"]).first()
                version = st.versions.filter(status="live").first() if st else None
            else:
                raise CommandError("Indica --version <id>, --bot <slug|nombre> o --config <yaml>.")
            if not version:
                raise CommandError("Versión no encontrada.")
            bad = non_price_metrics(version.params or {})
            if bad:  # antes de leer instrumentos o descargar datos
                raise CommandError(f"{version.strategy.name}: el backtest de ranking B1 solo admite métricas de "
                                   f"precio; estas requieren fundamentales históricos (B2): {', '.join(bad)}.")
            bot_type = (version.params or {}).get("bot_type") or getattr(version.strategy, "kind", None)
            if bot_type != "ranked_allocation":
                raise CommandError(f"La versión {version.id} no es un bot ranked_allocation ({bot_type}).")
            specs = [spec_from_version(version, portfolio, proxies)]

        for spec in specs:  # antes de descargar nada
            bad = non_price_metrics(spec.params)
            if bad:
                raise CommandError(f"{spec.name}: el backtest de ranking B1 solo admite métricas de precio; estas "
                                   f"requieren fundamentales históricos (B2): {', '.join(bad)}.")

        costs_kw = dict(margin_spread=o["margin_spread"], maintenance=o["maintenance"], cash_yield=o["cash_yield"])
        if o["slippage"] is not None:
            costs_kw["slippage"] = o["slippage"]
        costs = SimCosts(**costs_kw)

        outs = []
        for spec in specs:
            self.stdout.write(f"== {spec.name}")
            try:
                data = load_study_data(spec, o["start"], o["end"], o["history_start"])
                pser = portfolio_series(portfolio, data.calendar, o["history_start"] or o["start"], o["end"]) \
                    if portfolio is not None else None
                study = RankingStudy(spec, data, start=o["start"], end=o["end"], split=o["split"],
                                     min_history=o["min_history"], costs=costs, random_runs=o["random_runs"],
                                     seed=o["seed"], portfolio_series=pser, workers=o["workers"])
                out = study.run(progress=lambda m: self.stdout.write(f"   {m}"))
            except ValueError as e:
                raise CommandError(str(e))
            outs.append(out)
            self._print(out)
            if o["save_run"]:
                self._save_run(spec, out, study.initial_cash)

        title = o["title"] or ("Backtest de ranking · " + (specs[0].name if len(specs) == 1 else
                                                           Path(o["config"]).stem))
        if o["report"]:
            Path(o["report"]).parent.mkdir(parents=True, exist_ok=True)
            Path(o["report"]).write_text(render_report(outs, title), encoding="utf-8")
            self.stdout.write(f"Reporte: {o['report']}")
        if o["json"]:
            Path(o["json"]).parent.mkdir(parents=True, exist_ok=True)
            Path(o["json"]).write_text(json.dumps([json_safe(x) for x in outs], indent=2, default=str),
                                       encoding="utf-8")
            self.stdout.write(f"JSON: {o['json']}")

    def _print(self, out):
        self.stdout.write(f"   {'Variante':<34}{'CAGR':>8}{'MaxDD':>8}{'Calmar':>8}{'Cal. 1ª':>8}{'Cal. 2ª':>8}"
                          f"{'Sortino':>8}")
        for k, v in out["variants"].items():
            m = v["metrics"]
            f = lambda x, pct=False: "   –" if x is None else (f"{x * 100:.1f}%" if pct else f"{x:.2f}")  # noqa: E731
            self.stdout.write(f"   {k:<34}{f(m['full']['cagr'], True):>8}{f(m['full']['max_dd'], True):>8}"
                              f"{f(m['full']['calmar']):>8}{f(m['half_a']['calmar']):>8}{f(m['half_b']['calmar']):>8}"
                              f"{f(m['full']['sortino']):>8}")
        st = out["validity"]["ic_stats"]
        rp = out["random_percentile"]
        self.stdout.write(f"   IC medio {st['mean']} t {st['t']} · percentil aleatorio (Calmar) {rp['calmar']} "
                          f"· correlación QQQ {out['correlation']['QQQ']}")
        self.stdout.write(f"   Lectura: {out['reading']}")
        for w in out["warnings"]:
            self.stdout.write(f"   Advertencia: {w}")

    def _save_run(self, spec, out, initial_cash):
        payload = backtest_run_payload(out, initial_cash)
        slug = spec.version.strategy.slug if spec.version is not None else \
            "ranking-" + "".join(c if c.isalnum() else "-" for c in spec.name.lower())[:50]
        run = BacktestRun.objects.create(
            version=spec.version, strategy_slug=slug[:64], instruments=spec.symbols,
            start_date=out["start"], end_date=out["end"], initial_capital=Decimal(str(initial_cash)),
            rebalance_override={"source": "ranking_backtest", "frequency": spec.frequency,
                                "tolerance": spec.tolerance, "mode": spec.tolerance_mode},
            status="done", metrics=payload["metrics"], equity_curve=payload["equity_curve"])
        self.stdout.write(f"   BacktestRun #{run.id} guardado")
