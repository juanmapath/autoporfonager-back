"""Guards de las tareas de trading: solo corren en días hábiles NYSE y en el horario de su sesión."""
import functools
import logging

from core.market_time import get_market_close_hhmm, get_ny_now, is_trading_day

logger = logging.getLogger(__name__)

NOT_TRADING_DAY = "Skipped: not a trading day"
OTHER_SESSION = "Skipped: schedule belongs to another session close"

# kwarg que Celery Beat pasa a las tareas relativas al cierre (ver setup_botops_schedules).
EXPECTED_CLOSE_KWARG = "expected_close"


def mark_pipeline_skipped(trade_date) -> None:
    """Si ya existe el DailyPipelineRun del día, marca como `skipped` el día y los pasos sin terminar."""
    from apps.trading.models import DailyPipelineRun

    run = DailyPipelineRun.objects.filter(trade_date=trade_date).first()
    if not run:
        return
    run.status = "skipped"
    for step in DailyPipelineRun.STEPS:
        if run.step_status(step) in ("pending", "running"):
            setattr(run, f"{step}_status", "skipped")
    run.save()


def skip_if_not_trading_day(task_name: str):
    """
    Decorador para tareas de trading: en un día no hábil NYSE (feriado o fin de semana) no ejecuta
    la tarea, deja log, marca el DailyPipelineRun del día como `skipped` si existe y devuelve
    NOT_TRADING_DAY. Se aplica debajo de @shared_task para conservar el `name=` de la tarea.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            today = get_ny_now().date()
            if not is_trading_day(today):
                logger.info(f"[{task_name}] {today} no es día hábil NYSE. Omitiendo.")
                mark_pipeline_skipped(today)
                return NOT_TRADING_DAY
            return func(*args, **kwargs)
        return wrapper
    return decorator


def only_for_session_close(task_name: str):
    """
    Decorador para tareas cuyo horario es relativo al cierre NYSE. Celery Beat registra cada tarea
    dos veces (cierre normal 16:00 y cierre anticipado 13:00) pasando `expected_close="HH:MM"`;
    la tarea solo corre si coincide con el cierre real de hoy, así en un cierre anticipado corre el
    juego de las 12:xx y el de las 15:xx se omite (y al revés en un día normal).
    Sin el kwarg (ejecución manual, tests, encadenada desde otra tarea) la tarea corre siempre.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            expected_close = kwargs.pop(EXPECTED_CLOSE_KWARG, None)
            if expected_close is not None:
                actual_close = get_market_close_hhmm(get_ny_now().date())
                if actual_close != expected_close:
                    logger.info(
                        f"[{task_name}] Schedule para cierre {expected_close}; hoy NYSE cierra a "
                        f"{actual_close}. Omitiendo (corre el schedule de la otra sesión)."
                    )
                    return OTHER_SESSION
            return func(*args, **kwargs)
        return wrapper
    return decorator
