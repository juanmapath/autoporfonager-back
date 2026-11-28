"""
Schedules relativos al cierre NYSE: cada tarea de cierre se registra para el cierre normal (16:00)
y el anticipado (13:00) y solo corre la del cierre real del día. Caso real: viernes 27-nov-2026
(tras Thanksgiving) NYSE cerró a las 13:00 y el pipeline de las 15:50 dejó las órdenes en missed_cutoff.
"""
import io
import json
from datetime import date, datetime
from unittest.mock import patch

import pytest
from django.core.management import call_command

from apps.trading import tasks
from apps.trading.guards import OTHER_SESSION, only_for_session_close
from apps.trading.management.commands.setup_botops_schedules import CLOSE_RELATIVE_SCHEDULES
from core.market_time import NY_TZ, get_market_close_hhmm

EARLY_CLOSE_DAY = date(2026, 11, 27)
REGULAR_DAY = date(2026, 11, 25)
HOLIDAY = date(2026, 11, 26)


def ny(d: date, hh: int, mm: int) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=NY_TZ)


def test_market_close_hhmm_knows_early_close_and_holidays():
    assert get_market_close_hhmm(REGULAR_DAY) == "16:00"
    assert get_market_close_hhmm(EARLY_CLOSE_DAY) == "13:00"
    assert get_market_close_hhmm(HOLIDAY) is None


@pytest.mark.parametrize("today, expected_close, runs", [
    (EARLY_CLOSE_DAY, "13:00", True),
    (EARLY_CLOSE_DAY, "16:00", False),
    (REGULAR_DAY, "16:00", True),
    (REGULAR_DAY, "13:00", False),
])
def test_session_guard_runs_only_the_schedule_of_todays_close(today, expected_close, runs):
    calls = []

    @only_for_session_close("dummy")
    def task(x=None):
        calls.append(x)
        return "ran"

    with patch("apps.trading.guards.get_ny_now", return_value=ny(today, 12, 50)):
        result = task(x=1, expected_close=expected_close)
    assert (result == "ran") is runs
    assert calls == ([1] if runs else [])
    if not runs:
        assert result == OTHER_SESSION


def test_session_guard_without_kwarg_always_runs():
    @only_for_session_close("dummy")
    def task():
        return "ran"

    with patch("apps.trading.guards.get_ny_now", return_value=ny(EARLY_CLOSE_DAY, 15, 57)):
        assert task() == "ran"


@pytest.mark.django_db
def test_dispatch_of_regular_session_is_skipped_on_early_close_day():
    with patch("apps.trading.guards.get_ny_now", return_value=ny(EARLY_CLOSE_DAY, 15, 57)), \
            patch.object(tasks, "OrderDispatcher") as dispatcher:
        assert tasks.dispatch_moc_and_manual_orders(expected_close="16:00") == OTHER_SESSION
    dispatcher.assert_not_called()


@pytest.mark.django_db
def test_schedules_register_regular_and_early_close_sets():
    from django_celery_beat.models import PeriodicTask

    call_command("setup_botops_schedules", stdout=io.StringIO())

    def at(task, close):
        rows = [
            pt for pt in PeriodicTask.objects.filter(task=task).select_related("crontab")
            if json.loads(pt.kwargs).get("expected_close") == close
        ]
        assert len(rows) == 1, (task, close, rows)
        return f"{rows[0].crontab.hour}:{rows[0].crontab.minute}", rows[0].crontab.timezone

    assert at("run_daily_trading_pipeline", "16:00")[0] == "15:50"
    assert at("run_daily_trading_pipeline", "13:00")[0] == "12:50"
    assert at("dispatch_moc_and_manual_orders", "16:00")[0] == "15:57"
    assert at("dispatch_moc_and_manual_orders", "13:00")[0] == "12:57"
    assert at("pipeline_post_cutoff_check", "13:00")[0] == "13:01"
    assert at("accounting_daily_snapshot", "13:00")[0] == "13:15"
    assert str(at("dispatch_moc_and_manual_orders", "13:00")[1]) == "America/New_York"

    plan = PeriodicTask.objects.get(task="send_session_plan")
    assert (plan.crontab.hour, plan.crontab.minute) == ("08", "00")
    assert json.loads(plan.kwargs) == {}

    # Idempotente: correrlo otra vez no duplica tareas.
    count = PeriodicTask.objects.count()
    call_command("setup_botops_schedules", stdout=io.StringIO())
    assert PeriodicTask.objects.count() == count


@pytest.mark.django_db
def test_session_plan_for_early_close_regular_and_holiday():
    call_command("setup_botops_schedules", stdout=io.StringIO())

    early = tasks.build_session_plan(EARLY_CLOSE_DAY)
    assert early["close"] == "13:00" and early["early_close"] and early["missing"] == []
    assert {"task": "dispatch_moc_and_manual_orders", "at": "12:57"} in early["steps"]
    assert len(early["steps"]) == len(CLOSE_RELATIVE_SCHEDULES)

    regular = tasks.build_session_plan(REGULAR_DAY)
    assert regular["close"] == "16:00" and not regular["early_close"]
    assert {"task": "dispatch_moc_and_manual_orders", "at": "15:57"} in regular["steps"]

    assert tasks.build_session_plan(HOLIDAY)["open"] is False


@pytest.mark.django_db
def test_send_session_plan_alerts_early_close_and_stores_market_close():
    from apps.trading.models import DailyPipelineRun

    call_command("setup_botops_schedules", stdout=io.StringIO())
    with patch.object(tasks, "get_ny_now", return_value=ny(EARLY_CLOSE_DAY, 8, 0)), \
            patch("apps.trading.pipeline.get_ny_now", return_value=ny(EARLY_CLOSE_DAY, 8, 0)), \
            patch("apps.notifications.telegram.send_to_telegram") as tg:
        tasks.send_session_plan()

    msg = tg.call_args.args[0]
    assert "CIERRE ANTICIPADO" in msg and "13:00" in msg and "12:57" in msg
    run = DailyPipelineRun.objects.get(trade_date=EARLY_CLOSE_DAY)
    assert run.market_close == ny(EARLY_CLOSE_DAY, 13, 0)


@pytest.mark.django_db
def test_send_session_plan_flags_missing_schedule():
    from django_celery_beat.models import PeriodicTask

    call_command("setup_botops_schedules", stdout=io.StringIO())
    PeriodicTask.objects.filter(name__startswith="[EarlyClose 13:00] [4/6]").update(enabled=False)
    with patch.object(tasks, "get_ny_now", return_value=ny(EARLY_CLOSE_DAY, 8, 0)), \
            patch("apps.notifications.telegram.send_to_telegram") as tg:
        tasks.send_session_plan()

    msg = tg.call_args.args[0]
    assert msg.startswith("🚨") and "dispatch" in msg


@pytest.mark.django_db
def test_send_session_plan_on_holiday_is_a_heartbeat():
    with patch.object(tasks, "get_ny_now", return_value=ny(HOLIDAY, 8, 0)), \
            patch("apps.notifications.telegram.send_to_telegram") as tg:
        assert tasks.send_session_plan() == "Market closed"
    assert "NYSE cerrado" in tg.call_args.args[0]


def test_telegram_resends_as_plain_text_when_markdown_is_rejected():
    from unittest.mock import MagicMock
    from apps.notifications.telegram import send_to_telegram

    bad, ok = MagicMock(status_code=400, text="can't parse entities"), MagicMock(status_code=200)
    with patch("apps.notifications.telegram.requests.post", side_effect=[bad, ok]) as post:
        assert send_to_telegram("x_y [a", bot_token="T", chat_id="1") is True
    assert post.call_args_list[0].kwargs["json"]["parse_mode"] == "Markdown"
    assert "parse_mode" not in post.call_args_list[1].kwargs["json"]
