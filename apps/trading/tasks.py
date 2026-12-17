import json
import logging
import time
from datetime import date
from decimal import Decimal
from celery import shared_task
from django.db import connection, transaction
from django.db.models import Max, Prefetch
from django.utils import timezone

from apps.instruments.models import Instrument
from apps.marketdata.services import MarketDataService, load_daily_bars_frames
from apps.marketdata.models import Bar, LatestQuote
from apps.strategies.models import Strategy, StrategyVersion, StrategyInstrument, Signal
from apps.strategies.engines import get_engine
from apps.strategies.signals.sizing import resolve_leverage_policy
from apps.portfolios.models import Portfolio
from apps.trading.models import RebalanceRun, OrderIntent
from apps.trading.allocator import PortfolioAllocator
from apps.trading.execution import OrderDispatcher
from apps.trading.guards import only_for_session_close, skip_if_not_trading_day
from apps.trading.universe import pipeline_universe
from apps.trading.cash_sweep import order_intent_ids_sells_first
from apps.trading.pipeline import (
    get_or_create_today_pipeline, pipeline_step, record_timing, step_lock, step_skip_reason, update_pipeline,
)
from apps.accounting.models import LogicalPosition, EquitySnapshot
from apps.accounting.services import portfolio_equity
from apps.brokers.services import BrokerUnavailable, sync_alpaca_account, sync_broker_for_trading
from core.locks import redis_lock
from core.market_time import get_market_hours, get_ny_now
from core.money import quantize_amount

logger = logging.getLogger(__name__)


def sanitize_json_for_db(val):
    """
    Recursively sanitize objects for PostgreSQL JSON/JSONB.
    Replaces NaN, Inf, and -Inf with None (null in JSON).
    Converts numpy numeric types and Decimals to standard Python types.
    """
    import math
    import numpy as np
    from decimal import Decimal

    if val is None:
        return None
    if isinstance(val, dict):
        return {str(k): sanitize_json_for_db(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [sanitize_json_for_db(v) for v in val]
    if isinstance(val, (float, np.floating)):
        return None if (math.isnan(val) or math.isinf(val)) else float(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, Decimal):
        return float(val) if val.is_finite() else None
    if isinstance(val, bool):
        return val
    try:
        import pandas as pd
        if pd.isna(val):
            return None
    except Exception:
        pass
    return str(val)


@shared_task(name="marketdata_refresh", queue="marketdata")
def marketdata_refresh():
    """Descarga barras incrementales y LatestQuote de todos los instrumentos activos."""
    logger.info("Executing marketdata_refresh...")
    with step_lock("marketdata") as acquired:
        skip = step_skip_reason("marketdata", acquired, force=True)
        if skip:
            logger.info(skip)
            return skip
        return _marketdata_refresh()


def _marketdata_refresh():
    with pipeline_step("marketdata") as metrics:
        # Solo el universo en uso (bots live activos + posiciones abiertas), con HTTP concurrente.
        # Historial completo la primera vez (lo hace normalmente prewarm_market_data); luego incremental.
        instruments = list(pipeline_universe())
        metrics.update(MarketDataService().refresh_many(instruments))
    return f"Refreshed {len(instruments)} instruments"


@shared_task(name="prewarm_market_data", queue="pipeline")
@skip_if_not_trading_day("prewarm_market_data")
@only_for_session_close("prewarm_market_data")
def prewarm_market_data():
    """
    Pre-calentamiento (15:30 NY): descarga el historial completo de los instrumentos del universo
    que aún no lo tienen y los fundamentales que falten de los bots ranked_allocation, para que el
    pipeline de 15:50 no haga descargas pesadas dentro de la ventana de cierre.
    """
    from apps.fundamentals.models import FundamentalStatement
    from apps.fundamentals.services import ProviderChain, instruments_for_active_ranked_bots, sync_instrument

    logger.info("Executing prewarm_market_data...")
    svc = MarketDataService()
    synced, history_errors = 0, []
    for inst in pipeline_universe().filter(full_history_synced=False):
        if svc.ensure_history(inst, incremental=False) > 0:
            synced += 1
        else:
            history_errors.append(inst.symbol)

    fundamentals, fundamentals_errors = 0, []
    missing = [
        inst for inst in instruments_for_active_ranked_bots()
        if not FundamentalStatement.objects.filter(instrument=inst).exists()
    ]
    chain = ProviderChain() if missing else None
    for inst in missing:
        try:
            if sync_instrument(inst, chain).get("saved"):
                fundamentals += 1
            else:
                fundamentals_errors.append(inst.symbol)
        except Exception as e:
            logger.error(f"Prewarm: fundamentales de {inst.symbol} fallaron: {e}")
            fundamentals_errors.append(inst.symbol)

    if history_errors or fundamentals_errors:
        logger.warning(f"Prewarm incompleto. Historial: {history_errors}. Fundamentales: {fundamentals_errors}.")
    return (
        f"Prewarmed full history for {synced} instruments ({len(history_errors)} errors), "
        f"fundamentals for {fundamentals} instruments ({len(fundamentals_errors)} errors)"
    )


def get_frozen_ranking(version, as_of_date):
    """
    Devuelve el orden de ranking vigente (símbolos del puesto 1 al N) de un bot ranked_allocation,
    o None si hoy toca recalcularlo: no hay ranking previo, es fecha de rebalanceo DEL BOT
    (su frecuencia en `version.params`, o la del portafolio si no la define; el ranking es una
    propiedad del bot, no del portafolio) o algún portafolio que lo usa tiene un rebalanceo
    manual pendiente.
    """
    from apps.strategies.models import AllocationSnapshot
    from apps.trading.rebalance_policy import is_bot_rebalance_date

    last_snapshot = AllocationSnapshot.objects.filter(version=version).order_by("-as_of").first()
    if not last_snapshot:
        return None

    portfolios = Portfolio.objects.filter(
        status="active", allocations__strategy=version.strategy, allocations__enabled=True,
    ).distinct()
    for p in portfolios:
        if p.rebalance_pending or is_bot_rebalance_date(version, p, as_of_date):
            return None

    ranked = sorted(
        ((d.get("rank"), sym) for sym, d in (last_snapshot.diagnostics or {}).items() if isinstance(d, dict)),
        key=lambda item: (item[0] is None, item[0]),
    )
    if not ranked or any(rank is None for rank, _ in ranked):
        return None
    return [sym for _, sym in ranked]


@shared_task(name="compute_regimes_and_signals", queue="signals")
@skip_if_not_trading_day("compute_regimes_and_signals")
def compute_regimes_and_signals(force: bool = False):
    """
    Calcula régimen macro y corre compute_signals para cada versión de estrategia activa.
    Sin `force` se omite si el paso de hoy ya está `done` o `running`; nunca corren dos a la vez.
    """
    logger.info("Executing compute_regimes_and_signals...")
    with step_lock("signals") as acquired:
        skip = step_skip_reason("signals", acquired, force)
        if skip:
            logger.info(skip)
            return skip
        return _compute_regimes_and_signals()


def latest_signal_exposures(version_ids) -> dict:
    """
    Última target_exposure por (version_id, instrument_id) en una sola pasada (sin N+1):
    DISTINCT ON en Postgres; en otros motores, máximo as_of por grupo + una segunda consulta.
    """
    base = Signal.objects.filter(version_id__in=list(version_ids))
    if connection.vendor == "postgresql":
        rows = (
            base.order_by("version_id", "instrument_id", "-as_of")
            .distinct("version_id", "instrument_id")
            .values_list("version_id", "instrument_id", "target_exposure")
        )
        return {(v, i): exposure for v, i, exposure in rows}

    latest = {
        (r["version_id"], r["instrument_id"]): r["max_as_of"]
        for r in base.order_by().values("version_id", "instrument_id").annotate(max_as_of=Max("as_of"))
    }
    if not latest:
        return {}
    rows = base.filter(as_of__in=set(latest.values())).values_list("version_id", "instrument_id", "as_of", "target_exposure")
    return {(v, i): exposure for v, i, as_of, exposure in rows if latest.get((v, i)) == as_of}


def _compute_daily_regimes(versions, metrics):
    """Calcula y guarda el régimen del día de cada proveedor en uso. Devuelve ({proveedor: serie}, {proveedor: etiqueta})."""
    from apps.strategies.regimes.service import (
        build_series_from_bars, ensure_regime_instruments, provider_keys_for_versions, save_snapshots,
    )

    provider_keys = provider_keys_for_versions(versions)
    if not provider_keys:
        return {}, {}
    try:
        instruments = ensure_regime_instruments(provider_keys)
        missing = [i.symbol for i in instruments if not i.full_history_synced]
        if missing:
            logger.warning(f"Regimenes: instrumentos sin historial completo (los descarga prewarm_market_data): {missing}")
            metrics.update({"regime_missing_history": missing})
            return {}, {}
        frames = load_daily_bars_frames([i.id for i in instruments])
        bars = {i.symbol: frames[i.id] for i in instruments if i.id in frames}
        labels = save_snapshots(provider_keys, bars)
        metrics.update({"regimes": labels})
        return build_series_from_bars(provider_keys, bars), labels
    except Exception as e:
        logger.error(f"Regimenes: calculo fallido, los bots con regime_pf usan el apalancamiento base: {e}", exc_info=True)
        metrics.update({"regime_error": str(e)})
        return {}, {}


def _load_layer_inputs(versions, metrics):
    """Cierres de los instrumentos de referencia de las capas (VIX, HYG, ^IRX...) que usan los bots layered."""
    from apps.strategies.leverage.data import (
        ensure_reference_instruments, inputs_from_frames, reference_symbols_for_versions,
    )

    symbols = reference_symbols_for_versions(versions)
    if not symbols:
        return None
    try:
        instruments = ensure_reference_instruments(symbols)
        missing = [i.symbol for i in instruments if not i.full_history_synced]
        if missing:
            logger.warning(f"Capas: referencias sin historial completo (las capas que las usan se apagan): {missing}")
            metrics.update({"layer_missing_history": missing})
        frames = load_daily_bars_frames([i.id for i in instruments if i.full_history_synced])
        return inputs_from_frames({i.symbol: frames[i.id] for i in instruments if i.id in frames})
    except Exception as e:
        logger.error(f"Capas: no se pudieron cargar las referencias: {e}", exc_info=True)
        metrics.update({"layer_error": str(e)})
        return None


def _compute_regimes_and_signals():
    with pipeline_step("signals") as metrics:
        per_version = {}
        versions = list(
            StrategyVersion.objects.filter(status="live", strategy__is_active=True)
            .select_related("strategy")
            .prefetch_related(Prefetch(
                "instruments", queryset=StrategyInstrument.objects.select_related("instrument").order_by("id"),
            ))
        )
        signals_computed = 0
        today_ny = get_ny_now().date()

        # Caché de la corrida: barras de todo el universo en lote (no una lectura por bot e
        # instrumento), últimas señales por (versión, instrumento) e instrumentos por símbolo.
        cache_started = time.monotonic()
        all_instruments = {si.instrument_id: si.instrument for v in versions for si in v.instruments.all()}
        bars_cache = load_daily_bars_frames(all_instruments)
        last_exposures = latest_signal_exposures(v.id for v in versions)
        instruments_by_symbol = {inst.symbol: inst for inst in all_instruments.values()}
        missing_history = sorted({inst.symbol for inst in all_instruments.values() if not inst.full_history_synced})
        if missing_history:
            logger.warning(
                f"Instrumentos sin historial completo (se omiten; los descarga prewarm_market_data): {missing_history}"
            )
        metrics.update({"cache_seconds": round(time.monotonic() - cache_started, 3), "missing_history": missing_history})

        # Regimenes de mercado (proveedores usados por bots con leverage_policy regime_pf): se calculan y
        # guardan ANTES de las señales; el mismo calculo causal alimenta el apalancamiento de cada bot.
        regime_series, regime_labels = _compute_daily_regimes(versions, metrics)
        layer_inputs = _load_layer_inputs(versions, metrics)

        for v in versions:
            version_started = time.monotonic()
            strat = v.strategy
            engine = get_engine(strat.engine)

            instruments = v.instruments.all()
            ohlcv_dict = {}
            weights = {}

            for si in instruments:
                sym = si.instrument.symbol
                weights[sym] = si.weight

                # Sin historial completo, EMAs, Z-Scores y el Profit Factor walk-forward no usarían
                # todos los trades históricos: el instrumento se omite (no se descarga en la ventana).
                if not si.instrument.full_history_synced:
                    continue

                df = bars_cache.get(si.instrument_id)
                if df is not None:
                    # Copia por bot: los engines no deben poder alterar el caché compartido
                    ohlcv_dict[sym] = df.copy()

            if not ohlcv_dict:
                continue

            # Los bots cross_asset guardan el activo de señales como instrumento con rol signal_source
            engine_params = dict(v.params or {})
            if not engine_params.get("source_symbol"):
                source_si = next((si for si in instruments if si.role == "signal_source"), None)
                if source_si:
                    engine_params["source_symbol"] = source_si.instrument.symbol

            try:
                version_policy = resolve_leverage_policy(engine_params)
            except ValueError as e:
                logger.error(f"leverage_policy invalida en {strat.slug} v{v.version}: {e}")
                version_policy = None
            if version_policy and regime_series and version_policy.uses_regimes:
                engine_params["_regime_series"] = regime_series
            if version_policy and version_policy.type == "layered" and layer_inputs is not None:
                engine_params["_layer_inputs"] = layer_inputs

            # El ranking de los bots ranked_allocation solo se recalcula en fecha de rebalanceo del
            # portafolio; entre fechas se reutiliza el orden del último snapshot.
            if strat.kind == "ranked_allocation":
                frozen_ranking = get_frozen_ranking(v, today_ny)
                if frozen_ranking:
                    engine_params["frozen_ranking"] = frozen_ranking

            try:
                targets, diagnostics = engine.compute_signal(ohlcv_dict, engine_params, weights)

                # For ranked_allocation bots, audit the ranking into AllocationSnapshot
                if strat.kind == "ranked_allocation":
                    from apps.strategies.models import AllocationSnapshot
                    AllocationSnapshot.objects.create(
                        version=v,
                        as_of=timezone.now(),
                        weights={sym: str(targets.get(sym, Decimal("0.0"))) for sym in targets},
                        diagnostics=sanitize_json_for_db(diagnostics),
                    )

                now = timezone.now()
                new_signals = []
                for sym, exposure in targets.items():
                    inst = instruments_by_symbol.get(sym) or Instrument.objects.filter(symbol=sym).first()
                    if inst:
                        last_exposure = last_exposures.get((v.id, inst.id))
                        changed = (last_exposure != exposure) if last_exposure is not None else True
                        clean_diag = sanitize_json_for_db(diagnostics.get(sym, {}))
                        new_signals.append(Signal(
                            version=v,
                            instrument=inst,
                            as_of=now,
                            target_exposure=exposure,
                            changed=changed,
                            diagnostics=clean_diag,
                        ))
                Signal.objects.bulk_create(new_signals)
                signals_computed += len(new_signals)
            except Exception as e:
                logger.error(f"Error computing signal for {strat.slug} v{v.version}: {e}")
            per_version[f"{strat.slug}@v{v.version}"] = round(time.monotonic() - version_started, 3)

        metrics.update({"versions": len(per_version), "signals": signals_computed, "per_version": per_version})

    return f"Computed {signals_computed} signals"


@shared_task(name="orchestrate_portfolio_runs", queue="pipeline")
@skip_if_not_trading_day("orchestrate_portfolio_runs")
def orchestrate_portfolio_runs(force: bool = False):
    """
    Evalúa rebalanceo y genera targets e intents para portafolios activos.
    Sin `force` se omite si el paso de hoy ya está `done` o `running`; nunca corren dos a la vez.
    """
    logger.info("Executing orchestrate_portfolio_runs...")
    with step_lock("orchestration") as acquired:
        skip = step_skip_reason("orchestration", acquired, force)
        if skip:
            logger.info(skip)
            return skip
        return _orchestrate_portfolio_runs()


def claim_scheduled_run(portfolio: Portfolio, trade_date: date):
    """
    Crea el RebalanceRun programado del día para el portafolio, o devuelve None si ya existe uno
    (planned/executing/done). La fila del portafolio se bloquea con select_for_update y el chequeo
    se repite dentro de la misma transacción: en Postgres esto serializa a dos procesos que
    orquestan a la vez y es la garantía real contra runs (y órdenes) duplicados. El redis_lock del
    llamador solo evita trabajo repetido (sin Redis cae a `True` y no excluye nada; SQLite ignora
    select_for_update pero serializa las escrituras).
    El equity se fija después, fuera de la transacción, para no sostener el bloqueo durante HTTP.
    """
    with transaction.atomic():
        Portfolio.objects.select_for_update().get(pk=portfolio.pk)
        already_run = RebalanceRun.objects.filter(
            portfolio=portfolio,
            as_of__date=trade_date,
            trigger="scheduled",
            status__in=["planned", "executing", "done"],
        ).exists()
        if already_run:
            return None
        return RebalanceRun.objects.create(
            portfolio=portfolio,
            trigger="scheduled",
            as_of=timezone.now(),
            status="planned",
        )


def _orchestrate_portfolio_runs():
    with pipeline_step("orchestration") as metrics:
        portfolios = Portfolio.objects.filter(status="active", trading_enabled=True)
        created_runs = 0
        failed = []
        today_ny = get_ny_now().date()

        for p in portfolios:
            with redis_lock(f"orchestrate:{p.id}:{today_ny}", timeout=300, blocking_timeout=1) as acquired:
                if not acquired:
                    logger.info(f"Portfolio '{p.name}' (id={p.id}) lo está orquestando otro proceso. Omitiendo.")
                    continue

                # Idempotencia: evitar corridas duplicadas en el mismo día para el mismo portafolio
                run = claim_scheduled_run(p, today_ny)
                if run is None:
                    logger.info(f"Portfolio '{p.name}' (id={p.id}) ya fue rebalanceado hoy ({today_ny}). Omitiendo.")
                    continue

                try:
                    # Dimensionar sobre el capital real: saldo del broker recién sincronizado
                    # (o contabilidad interna sin broker).
                    # Si el broker live/auto no sincroniza (key revocada, cuenta cerrada) o está
                    # desvinculado, lanza BrokerUnavailable: hoy no se opera ese portafolio.
                    sync_broker_for_trading(p)
                    equity = portfolio_equity(p)
                    run.equity_base = equity["equity"]
                    run.decisions = {"equity_source": equity["source"]}
                    run.save(update_fields=["equity_base", "decisions"])

                    # Cambios de peso "next_rebalance": se aplican en fecha de rebalanceo del portafolio
                    # (o con rebalanceo manual) antes del allocator, que hace el reajuste hoy mismo.
                    from apps.portfolios.allocation_changes import apply_pending_allocation_changes
                    apply_pending_allocation_changes(p, today_ny)

                    allocator = PortfolioAllocator(run)
                    intents = allocator.generate_targets_and_intents()
                    if p.rebalance_pending:
                        p.rebalance_pending = False
                        p.save(update_fields=["rebalance_pending"])
                    if intents:
                        run.status = "executing"
                        run.save(update_fields=["status"])
                    else:
                        run.status = "done"
                        run.save(update_fields=["status"])
                    created_runs += 1
                except Exception as e:
                    # El run queda `failed`: el despacho lo ignora y el fallback puede reintentarlo.
                    logger.error(f"Orquestación falló para portafolio '{p.name}' (id={p.id}): {e}")
                    run.status = "failed"
                    run.decisions = {**(run.decisions or {}), "failure_reason": f"{type(e).__name__}: {e}"}
                    run.save(update_fields=["status", "decisions"])
                    failed.append(f"{p.id}: {type(e).__name__}: {e}")
                    if isinstance(e, BrokerUnavailable):
                        from apps.notifications.telegram import send_to_telegram
                        send_to_telegram(f"🚨 [SIN OPERAR HOY] Portafolio: {p.name}. {e}")

        metrics.update({"portfolios": portfolios.count(), "runs": created_runs, "failed": len(failed)})
        if failed:
            raise RuntimeError(f"Orquestación falló en {len(failed)} portafolio(s): {'; '.join(failed)}")

    return f"Orchestrated {created_runs} portfolio runs"


def dispatch_pending_intent(dispatcher: OrderDispatcher, intent_id: int) -> bool:
    """
    Despacha un intent solo si sigue `pending`, re-leyéndolo con select_for_update dentro de una
    transacción: dos despachos concurrentes nunca envían el mismo intent (el segundo lo ve
    `dispatched`/`cancelled` y lo omite). El client_order_id = idempotency_key sigue protegiendo
    del lado de Alpaca. Los errores del envío se capturan dentro de la transacción para conservar
    los estados que fija el dispatcher (p. ej. cancelled + missed_cutoff). True si se despachó.
    """
    with transaction.atomic():
        intent = (
            # of=("self",): Postgres no admite FOR UPDATE sobre el lado nulable del join (broker_account)
            OrderIntent.objects.select_for_update(of=("self",))
            .select_related("run__portfolio", "broker_account", "instrument")
            .get(pk=intent_id)
        )
        if intent.status != "pending":
            logger.info(f"Intent {intent_id} ya está {intent.status}: lo despachó otro proceso. Omitiendo.")
            return False
        try:
            dispatcher.dispatch_intent(intent)
            return True
        except Exception as e:
            logger.error(f"Failed to dispatch intent {intent_id}: {e}")
            return False


@shared_task(name="dispatch_moc_and_manual_orders", queue="execution")
@skip_if_not_trading_day("dispatch_moc_and_manual_orders")
@only_for_session_close("dispatch_moc_and_manual_orders")
def dispatch_moc_and_manual_orders():
    """
    Despacho (15:57 NY): envía órdenes de mercado DAY (admiten fracciones) a Alpaca y genera
    los fills simulados + avisos de Telegram. El nombre de la tarea se conserva por compatibilidad
    con los schedules ya registrados; ya no se usan órdenes MOC.
    """
    logger.info("Executing dispatch_moc_and_manual_orders...")
    started = time.monotonic()
    dispatch_started_ny = get_ny_now()
    active_runs = RebalanceRun.objects.filter(status="executing")
    dispatcher = OrderDispatcher()
    dispatched_count = 0

    for run in active_runs:
        # Ventas primero (las del cash sweep antes que las demas), luego las compras.
        for intent_id in order_intent_ids_sells_first(run):
            if dispatch_pending_intent(dispatcher, intent_id):
                dispatched_count += 1
        # No pisar estados terminales fijados durante el despacho (p. ej. missed_cutoff)
        run.refresh_from_db(fields=["status"])
        if run.status == "executing":
            run.status = "done"
            run.save(update_fields=["status"])

    try:
        record_timing("dispatch", {
            "seconds": round(time.monotonic() - started, 3),
            "orders": dispatched_count,
            "started_at_ny": dispatch_started_ny.isoformat(timespec="seconds"),
        })
    except Exception as e:
        logger.error(f"No se pudo registrar la métrica de despacho: {e}")
    return f"Dispatched {dispatched_count} orders"


@shared_task(name="run_daily_trading_pipeline", queue="pipeline")
@skip_if_not_trading_day("run_daily_trading_pipeline")
@only_for_session_close("run_daily_trading_pipeline")
def run_daily_trading_pipeline():
    """
    Cadena de preparación (cierre-10min: 15:50 NY, o 12:50 en cierre anticipado):
    1. Descarga cotizaciones y barras (marketdata_refresh)
    2. Calcula regímenes y señales cuantitativas (compute_regimes_and_signals)
    3. Rebalancea portafolios generando intenciones de orden (orchestrate_portfolio_runs)

    El envío de órdenes NO ocurre aquí: lo hace dispatch_moc_and_manual_orders en cierre-3min,
    para ejecutar lo más cerca posible del cierre con órdenes de mercado DAY.
    """
    logger.info(">>> [PIPELINE cierre-10min NY] Iniciando pipeline automatizado consecutivo...")
    trade_date = get_ny_now().date()
    hours = get_market_hours(trade_date)

    def mark_started(run):
        run.status = "running"
        run.started_at = timezone.now()
        run.finished_at = None
        if hours:
            run.market_close = hours[1]

    update_pipeline(trade_date, mark_started)
    try:
        r1 = marketdata_refresh()
        logger.info(f"[1/3] Market data refresh: {r1}")
    except Exception as e:
        logger.error(f"[1/3] Market data refresh falló: {e}")

    try:
        r2 = compute_regimes_and_signals()
        logger.info(f"[2/3] Regimes & signals: {r2}")
    except Exception as e:
        logger.error(f"[2/3] Compute signals falló: {e}")

    try:
        r3 = orchestrate_portfolio_runs()
        logger.info(f"[3/3] Portfolio rebalance: {r3}")
    except Exception as e:
        logger.error(f"[3/3] Portfolio rebalance falló: {e}")

    def mark_finished(run):
        steps_ok = all(run.step_status(step) == "done" for step in run.STEPS)
        run.status = "done" if steps_ok else "failed"
        run.finished_at = timezone.now()

    update_pipeline(trade_date, mark_finished)
    return "Daily trading pipeline completed successfully."


@shared_task(name="fallback_compute_signals", queue="pipeline")
@skip_if_not_trading_day("fallback_compute_signals")
@only_for_session_close("fallback_compute_signals")
def fallback_compute_signals():
    """
    Respaldo programado (15:52 NY) del paso de señales: solo corre si el paso de hoy está
    `pending` o `failed`; si el pipeline ya lo terminó o lo está corriendo, se omite.
    """
    status = get_or_create_today_pipeline().signals_status
    if status in ("done", "running"):
        msg = f"Skipped: signals already {status} today"
        logger.info(f"[FALLBACK señales] {msg}")
        return msg
    logger.warning(f"[FALLBACK señales] El paso de señales está '{status}'. Ejecutando respaldo.")
    return compute_regimes_and_signals()


@shared_task(name="fallback_orchestrate", queue="pipeline")
@skip_if_not_trading_day("fallback_orchestrate")
@only_for_session_close("fallback_orchestrate")
def fallback_orchestrate():
    """
    Respaldo programado (15:53 NY) de la orquestación: solo corre si el paso de hoy está
    `pending` o `failed`. Si las señales de hoy no quedaron `done`, avisa por Telegram que el
    rebalanceo usará las últimas señales disponibles (no actualizadas) y continúa, como hasta ahora.
    """
    from apps.notifications.telegram import send_to_telegram

    run = get_or_create_today_pipeline()
    if run.orchestration_status in ("done", "running"):
        msg = f"Skipped: orchestration already {run.orchestration_status} today"
        logger.info(f"[FALLBACK orquestación] {msg}")
        return msg
    if run.signals_status != "done":
        send_to_telegram(
            f"⚠️ [PIPELINE {run.trade_date}] Rebalanceo con señales no actualizadas: el paso de señales "
            f"está '{run.signals_status}'. La orquestación de respaldo usará las últimas señales disponibles."
        )
    logger.warning(f"[FALLBACK orquestación] El paso de orquestación está '{run.orchestration_status}'. Ejecutando respaldo.")
    return orchestrate_portfolio_runs()


def escape_markdown(text: str) -> str:
    """Escapa los caracteres de Markdown de Telegram para textos con nombres de pasos o errores."""
    for ch in ("\\", "_", "*", "`", "["):
        text = text.replace(ch, "\\" + ch)
    return text


def build_session_plan(trade_date: date) -> dict:
    """
    Plan de la sesión NYSE del día: hora de cierre y, por cada tarea relativa al cierre, el
    PeriodicTask habilitado que correrá hoy (el que tiene `expected_close` = cierre de hoy).
    `missing` lista las tareas sin schedule para el cierre de hoy: con ellas el día no se opera bien.
    """
    from django_celery_beat.models import PeriodicTask
    from apps.trading.guards import EXPECTED_CLOSE_KWARG
    from apps.trading.management.commands.setup_botops_schedules import CLOSE_RELATIVE_SCHEDULES

    hours = get_market_hours(trade_date)
    if not hours:
        return {"trade_date": trade_date, "open": False, "close": None, "steps": [], "missing": []}

    close_hhmm = hours[1].strftime("%H:%M")
    by_task = {}
    for pt in PeriodicTask.objects.filter(enabled=True, crontab__isnull=False).select_related("crontab"):
        try:
            kwargs = json.loads(pt.kwargs or "{}")
        except ValueError:
            kwargs = {}
        if kwargs.get(EXPECTED_CLOSE_KWARG) == close_hhmm:
            by_task[pt.task] = f"{int(pt.crontab.hour):02d}:{int(pt.crontab.minute):02d}"

    steps, missing = [], []
    for s in CLOSE_RELATIVE_SCHEDULES:
        at = by_task.get(s["task"])
        if at is None:
            missing.append(s["task"])
        else:
            steps.append({"task": s["task"], "at": at})
    steps.sort(key=lambda x: x["at"])
    return {
        "trade_date": trade_date, "open": True, "close": close_hhmm,
        "early_close": close_hhmm != "16:00", "steps": steps, "missing": missing,
    }


@shared_task(name="send_session_plan", queue="celery")
def send_session_plan():
    """
    Plan del día (08:00 NY): avisa por Telegram la hora de cierre NYSE de hoy y a qué hora corre
    cada paso. Si hoy no hay sesión lo dice (sirve de heartbeat del bot y de Telegram); si algún
    paso no tiene schedule para el cierre de hoy, la alerta es 🚨. Guarda el cierre en el
    DailyPipelineRun del día para auditoría.
    """
    from apps.notifications.telegram import send_to_telegram

    today = get_ny_now().date()
    plan = build_session_plan(today)
    if not plan["open"]:
        send_to_telegram(escape_markdown(f"📅 [PLAN {today}] NYSE cerrado hoy. No se opera."))
        return "Market closed"

    hours = get_market_hours(today)

    def set_close(run):
        run.market_close = hours[1]

    update_pipeline(today, set_close)

    icon = "🚨" if plan["missing"] else ("⚠️" if plan["early_close"] else "📅")
    kind = "CIERRE ANTICIPADO" if plan["early_close"] else "sesión normal"
    lines = [f"{icon} [PLAN {today}] NYSE cierra a las {plan['close']} NY ({kind})."]
    for step in plan["steps"]:
        lines.append(f"- {step['at']} {step['task']}")
    if plan["missing"]:
        lines.append("Sin schedule para el cierre de hoy (no correrán):")
        lines.extend(f"- {task}" for task in plan["missing"])
    send_to_telegram(escape_markdown("\n".join(lines)))
    return f"Plan sent: close {plan['close']}, {len(plan['steps'])} steps, {len(plan['missing'])} missing"


@shared_task(name="pipeline_watchdog", queue="celery")
@skip_if_not_trading_day("pipeline_watchdog")
@only_for_session_close("pipeline_watchdog")
def pipeline_watchdog():
    """
    Watchdog (15:56 NY, antes del despacho de 15:57): si el pipeline de hoy no terminó (`done`),
    avisa por Telegram con el estado y la duración de cada paso y el tiempo transcurrido.
    """
    from apps.notifications.telegram import send_to_telegram
    from apps.trading.models import DailyPipelineRun

    today = get_ny_now().date()
    run = DailyPipelineRun.objects.filter(trade_date=today).first()
    if run and run.status == "done":
        return "Pipeline OK"

    if not run:
        lines = [f"🚨 [PIPELINE {today}] No arrancó: no hay registro del pipeline 4 min antes del cierre."]
    else:
        lines = [f"🚨 [PIPELINE {today}] No terminó a tiempo (estado: {run.status})."]
        if run.started_at:
            elapsed = (timezone.now() - run.started_at).total_seconds()
            lines.append(f"Transcurrido desde el inicio: {elapsed:.0f} s")
        for step in DailyPipelineRun.STEPS:
            seconds = (run.timings or {}).get(step, {}).get("seconds")
            duration = f" ({seconds:.1f} s)" if seconds is not None else ""
            lines.append(f"- {step}: {run.step_status(step)}{duration}")
        for err in (run.errors or [])[-3:]:
            lines.append(f"Error en {err.get('step')}: {err.get('error')}")
    send_to_telegram(escape_markdown("\n".join(lines)))
    return "Alert sent"


@shared_task(name="pipeline_post_cutoff_check", queue="celery")
@skip_if_not_trading_day("pipeline_post_cutoff_check")
@only_for_session_close("pipeline_post_cutoff_check")
def pipeline_post_cutoff_check():
    """
    Chequeo post-corte (16:01 NY): avisa por Telegram si hoy hay RebalanceRun en `missed_cutoff`
    o intents que siguen `pending` (no se enviaron antes del corte).
    """
    from apps.notifications.telegram import send_to_telegram

    today = get_ny_now().date()
    missed = list(
        RebalanceRun.objects.filter(as_of__date=today, status="missed_cutoff")
        .select_related("portfolio").values_list("id", "portfolio__name")
    )
    pending = list(
        OrderIntent.objects.filter(run__as_of__date=today, status="pending")
        .select_related("instrument", "run__portfolio")
        .values_list("id", "instrument__symbol", "run__portfolio__name")
    )
    if not missed and not pending:
        return "Post-cutoff OK"

    lines = [f"🚨 [POST-CORTE {today}] Revisión de órdenes de hoy:"]
    for run_id, portfolio_name in missed:
        lines.append(f"- Run #{run_id} ({portfolio_name}): missed_cutoff")
    if pending:
        lines.append(f"Intents sin enviar: {len(pending)}")
        for intent_id, symbol, portfolio_name in pending[:10]:
            lines.append(f"- Intent #{intent_id} {symbol} ({portfolio_name})")
    send_to_telegram(escape_markdown("\n".join(lines)))
    return f"Alert sent: {len(missed)} missed_cutoff runs, {len(pending)} pending intents"


@shared_task(name="reconcile_broker_fills", queue="execution")
@skip_if_not_trading_day("reconcile_broker_fills")
@only_for_session_close("reconcile_broker_fills")
def reconcile_broker_fills():
    """
    Reconciliación post-mercado (16:05 NY):
    Consulta a Alpaca el estado real de todas las órdenes enviadas hoy,
    recupera precios promedio de ejecución (fill_price) y cantidades reales (qty),
    crea los registros Fill, actualiza posiciones (LogicalPosition) y refresca
    el balance de capital real en la cuenta del broker antes del snapshot diario.
    """
    from apps.trading.models import Order, Fill
    from alpaca.trading.client import TradingClient

    logger.info("Executing reconcile_broker_fills post-market (16:05 NY)...")
    pending_orders = Order.objects.filter(
        source="broker",
        status__in=["submitted", "accepted", "partially_filled"],
    ).exclude(broker_order_id="").select_related("portfolio", "broker_account", "instrument", "intent__run")

    dispatcher = OrderDispatcher()
    reconciled_fills = 0
    synced_accounts = set()
    errors = []  # se avisan juntas por Telegram al final: una orden sin conciliar no puede pasar en silencio

    for order in pending_orders:
        account = order.broker_account
        creds = account.credential.get_secrets() if account and account.credential else {}
        api_key = creds.get("key_id") or creds.get("api_key")
        api_secret = creds.get("secret_key") or creds.get("secret")
        is_paper = account.environment == "paper" if account else True

        if not api_key or not api_secret:
            errors.append(f"{order.client_order_id} ({order.instrument.symbol}): la cuenta no tiene credenciales para consultar Alpaca")
            continue

        try:
            client = TradingClient(api_key, api_secret, paper=is_paper)
            alp_order = client.get_order_by_id(order.broker_order_id)
            alp_status = str(alp_order.status).lower()

            if "filled" in alp_status:
                filled_qty = Decimal(str(alp_order.filled_qty or order.qty))
                fill_price = Decimal(str(alp_order.filled_avg_price or "0.00"))

                fill, created = Fill.objects.get_or_create(
                    order=order,
                    defaults={
                        "fill_price": fill_price,
                        "qty": filled_qty,
                        "commission": Decimal("0.00"),
                        "source": "broker_alpaca",
                        "filled_at": getattr(alp_order, "filled_at", None) or timezone.now(),
                    }
                )

                if created:
                    dispatcher._record_fill_bookkeeping(
                        fill=fill,
                        intent=order.intent,
                        instrument=order.instrument,
                        side=order.side,
                        qty=filled_qty,
                        price=fill_price
                    )
                    reconciled_fills += 1

                order.status = "filled"
                order.save(update_fields=["status"])
                logger.info(f"Reconciled fill for order {order.client_order_id}: {filled_qty} @ ${fill_price}")

            elif any(s in alp_status for s in ["cancel", "expired", "rejected"]):
                order.status = "cancelled" if "cancel" in alp_status else "rejected"
                order.save(update_fields=["status"])

            # Sincronizar el saldo real de la cuenta de Alpaca
            if account.id not in synced_accounts:
                alp_acc = client.get_account()
                if alp_acc and hasattr(alp_acc, "equity") and alp_acc.equity is not None:
                    account.managed_capital = Decimal(str(alp_acc.equity))
                    account.save(update_fields=["managed_capital"])
                    synced_accounts.add(account.id)
                    logger.info(f"Synced managed_capital for {account.display_name}: ${account.managed_capital}")

        except Exception as e:
            logger.error(f"Error reconciling order {order.id} ({order.broker_order_id}): {e}")
            errors.append(f"{order.client_order_id} ({order.instrument.symbol}): {e}")

    if errors:
        from apps.notifications.telegram import send_to_telegram
        lines = ["🚨 [CONCILIACIÓN DE FILLS] Órdenes sin conciliar:"] + [f"- {x}" for x in errors]
        send_to_telegram("\n".join(lines))

    # Cuentas desvinculadas con cierre de posiciones: su key se archiva cuando ya no hay órdenes abiertas.
    from apps.brokers.services import archive_credentials_after_closeout
    archive_credentials_after_closeout()
    return f"Reconciled {reconciled_fills} fills across {len(synced_accounts)} broker accounts"


POSITION_RECON_TOLERANCE = Decimal("0.0001")


def diff_positions(logical: dict, broker: dict, tolerance: Decimal = POSITION_RECON_TOLERANCE) -> list:
    """
    Compara cantidades por símbolo entre la contabilidad lógica y el broker.
    Devuelve [(symbol, logical_qty, broker_qty)] para cada símbolo que difiera más que la tolerancia.
    """
    mismatches = []
    for symbol in sorted(set(logical) | set(broker)):
        logical_qty = logical.get(symbol, Decimal("0"))
        broker_qty = broker.get(symbol, Decimal("0"))
        if abs(logical_qty - broker_qty) > tolerance:
            mismatches.append((symbol, logical_qty, broker_qty))
    return mismatches


@shared_task(name="reconcile_positions_vs_broker", queue="execution")
@skip_if_not_trading_day("reconcile_positions_vs_broker")
@only_for_session_close("reconcile_positions_vs_broker")
def reconcile_positions_vs_broker():
    """
    Red de seguridad post-cierre (16:10 NY): compara la suma de LogicalPosition por instrumento
    con las posiciones reales de cada cuenta Alpaca y alerta por Telegram si difieren.
    Solo informa; no corrige posiciones ni envía órdenes.
    """
    from django.db.models import Sum
    from alpaca.trading.client import TradingClient
    from apps.brokers.models import BrokerAccount
    from apps.notifications.telegram import send_to_telegram

    logger.info("Executing reconcile_positions_vs_broker...")
    accounts = BrokerAccount.objects.filter(
        provider="alpaca", execution_mode="auto", trading_enabled=True,
    ).select_related("credential", "portfolio")

    checked = 0
    accounts_with_mismatch = 0

    for account in accounts:
        creds = account.credential.get_secrets() if account.credential else {}
        api_key = creds.get("key_id") or creds.get("api_key")
        api_secret = creds.get("secret_key") or creds.get("secret")
        if not api_key or not api_secret:
            send_to_telegram(
                f"🚨 [CONCILIACIÓN] Portafolio: {account.portfolio.name}. Broker: {account.display_name}: "
                "cuenta auto sin credenciales de Alpaca, no se pudo conciliar."
            )
            continue

        try:
            client = TradingClient(api_key, api_secret, paper=account.environment == "paper")
            broker_qty = {p.symbol: Decimal(str(p.qty)) for p in client.get_all_positions()}
        except Exception as e:
            logger.error(f"Error fetching Alpaca positions for {account.display_name}: {e}")
            send_to_telegram(
                f"🚨 [CONCILIACIÓN] Portafolio: {account.portfolio.name}. Broker: {account.display_name}: "
                f"no se pudieron leer las posiciones de Alpaca ({e})."
            )
            continue

        logical_rows = (
            LogicalPosition.objects.filter(broker_account=account)
            .values("instrument__symbol")
            .annotate(total=Sum("qty"))
        )
        logical_qty = {r["instrument__symbol"]: r["total"] for r in logical_rows if r["total"]}

        checked += 1
        mismatches = diff_positions(logical_qty, broker_qty)
        if mismatches:
            accounts_with_mismatch += 1
            lines = [
                f"🚨 [DESCUADRE DE POSICIONES] Portafolio: {account.portfolio.name}",
                f"Broker: {account.display_name}",
            ]
            for symbol, l_qty, b_qty in mismatches:
                lines.append(f"- {symbol}: lógico {l_qty} vs broker {b_qty} (dif {b_qty - l_qty})")
            send_to_telegram("\n".join(lines))
            logger.warning(f"Position mismatch for {account.display_name}: {mismatches}")

    return f"Checked {checked} broker accounts, {accounts_with_mismatch} with position mismatches"


@shared_task(name="accrue_paper_dividends", queue="accounting")
@skip_if_not_trading_day("accrue_paper_dividends")
@only_for_session_close("accrue_paper_dividends")
def accrue_paper_dividends_task():
    """Acredita los dividendos de las posiciones de portafolios paper (antes del snapshot diario)."""
    from apps.accounting.dividends import accrue_paper_dividends
    result = accrue_paper_dividends()
    return f"Accrued {result['created']} paper dividends ({result['errors']} errors)"


@shared_task(name="accounting_daily_snapshot", queue="accounting")
@skip_if_not_trading_day("accounting_daily_snapshot")
@only_for_session_close("accounting_daily_snapshot")
def accounting_daily_snapshot():
    """
    Genera el EquitySnapshot diario de cada portafolio activo. Las cuentas Alpaca se sincronizan
    antes para que el equity sea el saldo real del broker; sin broker se usa el equity contable.
    """
    from apps.accounting.services import open_positions

    logger.info("Executing accounting_daily_snapshot...")
    today = get_ny_now().date()
    created = 0

    for port in Portfolio.objects.filter(status="active"):
        active_broker = port.broker_accounts.filter(trading_enabled=True).first()
        if active_broker and active_broker.provider == "alpaca":
            sync_alpaca_account(active_broker)

        summary = open_positions(port, refresh=True)["summary"]
        total_eq = summary["equity"]
        positions_val = summary["gross_exposure"]

        EquitySnapshot.objects.update_or_create(
            portfolio=port,
            date=today,
            defaults={
                "total_equity": total_eq,
                "cash_balance": total_eq - positions_val,
                "positions_value": positions_val,
                "source": "broker" if summary["equity_source"] == "broker" else "book",
            }
        )
        created += 1
        record_sleeve_pnl(port, today, total_eq)

    try:
        from apps.accounting.nav_tracker import record_live_nav_snapshots
        record_live_nav_snapshots(today)
    except Exception as e:
        logger.exception(f"Error registrando live NAV snapshots ({today}): {e}")

    return f"Created {created} daily equity snapshots"


def record_sleeve_pnl(portfolio, as_of: date, equity: Decimal) -> int:
    """
    Llena SleevePnlDaily de cada manga: sleeve_value del dia y pnl = variacion de valor menos el
    capital que entro/salio de la manga (reparto inicial, transferencias, aportes). Tambien deja el
    residual contra el equity en el log (no se esconde).
    """
    from apps.accounting.models import SleevePnlDaily
    from apps.accounting.sleeves import (
        ensure_sleeve_accounts, sleeve_diagnostics, external_flows, sleeve_values,
    )

    ensure_sleeve_accounts(portfolio, equity=equity)
    diag = sleeve_diagnostics(portfolio, equity)
    sleeves = dict(diag["sleeves"])
    # El cash sweep no tiene Allocation, pero su rendimiento tambien se atribuye dia a dia:
    # pnl = variacion de valor de mercado - compras netas + dividendos netos.
    sweep = Strategy.objects.filter(kind="cash_sweep").first()
    if sweep:
        sweep_info = sleeve_values(portfolio).get(sweep.id)
        if sweep_info and (sweep_info["cash"] != 0 or sweep_info["positions_value"] != 0):
            sleeves[sweep.id] = sweep_info
    written = 0
    for strategy_id, info in sleeves.items():
        prev = SleevePnlDaily.objects.filter(
            portfolio=portfolio, strategy_id=strategy_id, date__lt=as_of,
        ).order_by("-date").first()
        flows = external_flows(portfolio, strategy_id, prev.date if prev else None, as_of)
        pnl = info["value"] - (prev.sleeve_value if prev else Decimal("0")) - flows
        SleevePnlDaily.objects.update_or_create(
            portfolio=portfolio, strategy_id=strategy_id, date=as_of,
            defaults={
                "sleeve_value": quantize_amount(info["value"]), "pnl": quantize_amount(pnl),
                "positions_value": quantize_amount(info["positions_value"]),
            },
        )
        written += 1
    if diag["sleeves"]:
        logger.info(
            f"Sleeves {portfolio.name}: suma={diag['sleeves_total']:.2f} equity={equity:.2f} "
            f"no asignada/residual={diag['unassigned']:.2f}"
        )
    return written




@shared_task(name="sync_fundamentals_universe", queue="marketdata")
def sync_fundamentals_universe():
    """Weekly/daily task to sync financial statements for ranked_allocation universe."""
    logger.info("Executing sync_fundamentals_universe...")
    from apps.fundamentals.services import sync_active_universe
    res = sync_active_universe(force=False)
    logger.info(f"Fundamental sync completed: {res['synced']} instruments updated.")
    return res
