"""Evaluación del backtest de ranking (05a §5): IC, variantes, aleatorio reproducible, reporte y comando."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from django.core.management import call_command

from apps.strategies.ranking_backtest import evaluation as E
from apps.strategies.ranking_backtest.data import ADJ
from apps.strategies.ranking_backtest.parallel import run_random
from apps.strategies.ranking_backtest.report_html import render_report
from apps.strategies.ranking_backtest.simulator import RankingSimulator
from tests.test_ranking_backtest import PARAMS, _bars


def _study_data(n=520, seeds=(1, 2, 3)):
    bars, idx = _bars(n=n, seeds=seeds)
    return E.StudyData(bars=bars, calendar=idx, splices=[],
                       benchmarks={"QQQ": bars["AAA"][ADJ], "SPY": bars["BBB"][ADJ]}), idx


# --------------------------------------------------------------------------- IC y puestos
def _fake_result(scores_sign: int):
    """3 activos con retornos por periodo conocidos; el score es (o no) monótono con el retorno siguiente."""
    idx = pd.bdate_range("2022-01-03", periods=61)
    growth = {"AAA": 0.03, "BBB": 0.01, "CCC": -0.02}   # retorno por periodo de 20 días
    bars = {}
    for s, g in growth.items():
        steps = np.repeat((1 + g) ** (1 / 20), 61)
        bars[s] = pd.DataFrame({ADJ: 100 * np.cumprod(steps)}, index=idx)
    rankings = []
    for d in idx[::20]:
        scores = {s: scores_sign * g for s, g in growth.items()}
        order = sorted(scores, key=lambda s: -scores[s])
        rankings.append({"date": str(d.date()), "order": order, "scores": scores})
    return SimpleNamespace(rankings=rankings, dates=idx), bars


def test_ic_is_one_for_monotone_score_and_minus_one_inverted():
    res, bars = _fake_result(+1)
    v = E.ranking_validity(res, bars)
    assert v["ic_stats"]["n"] == 3 and all(abs(x["ic"] - 1) < 1e-9 for x in v["ic"])
    assert [x["rank"] for x in v["per_rank"]] == [1, 2, 3]
    r = [x["annual_return"] for x in v["per_rank"]]
    assert r[0] > r[1] > r[2] and v["top_minus_bottom"] > 0
    res, bars = _fake_result(-1)
    v = E.ranking_validity(res, bars)
    assert all(abs(x["ic"] + 1) < 1e-9 for x in v["ic"])
    r = [x["annual_return"] for x in v["per_rank"]]
    assert r[0] < r[1] < r[2]


def test_percentile_of():
    assert E.percentile_of(0.5, [0.1, 0.2, 0.6, 0.7]) == 50.0
    assert E.percentile_of(0.3, [0.3, 0.3, 0.3, 0.3]) == 50.0              # empates: mitad
    assert E.percentile_of(None, [0.1]) is None
    assert E.percentile_of(1.0, [None, float("nan")]) is None


# --------------------------------------------------------------------------- variantes
def test_variant_params():
    p = {**PARAMS, "rank_weights": [0.5, 0.3, 0.0], "execution": {"mode": "strategy", "strategy_name": "x"}}
    eq = E.equal_weights_params(p, 3)
    assert eq["rank_weights"] == pytest.approx([0.8 / 3] * 3)           # misma exposición total
    assert E.inverted_params(p, 3)["rank_weights"] == [0.0, 0.3, 0.5]
    assert E.hold_params(p)["execution"] == {"mode": "hold"}
    assert E.random_params(p)["metrics"] == [] and p["metrics"]           # no muta el original
    assert p["rank_weights"] == [0.5, 0.3, 0.0]


def test_ranking_override_sets_order_on_rank_days():
    bars, idx = _bars()
    res = RankingSimulator(bars, E.random_params(PARAMS), start=idx[130], min_history=130,
                           ranking_override=lambda t, u: sorted(u, reverse=True)).run()
    assert res.rankings and all(r["order"] == ["CCC", "BBB", "AAA"] for r in res.rankings)


def _random_state(n=520):
    data, idx = _study_data(n=n)
    st = E.RankingStudy(E.BacktestSpec("t", list(data.bars), PARAMS), data, start=idx[260], random_runs=0)
    return {"bars": data.bars, "params": E.random_params(PARAMS), "kw": st._sim_kwargs()}


def test_random_variant_reproducible_with_seed():
    state = _random_state()
    a = run_random(state, [1, 2, 3])
    assert a == run_random(state, [1, 2, 3])
    assert len({round(x["cagr"], 10) for x in a}) > 1                   # semillas distintas, órdenes distintos


def test_random_parallel_matches_serial():
    state = _random_state(n=400)
    seeds = [11, 12, 13, 14]
    assert run_random(state, seeds, workers=2) == run_random(state, seeds, workers=1)


# --------------------------------------------------------------------------- estudio y reporte
def _run_study(params, random_runs=4):
    data, idx = _study_data()
    spec = E.BacktestSpec("Sintético", list(data.bars), params, frequency="monthly", tolerance=0.05)
    return E.RankingStudy(spec, data, start=idx[260], split=idx[390], min_history=253,
                          random_runs=random_runs).run()


def test_study_end_to_end_and_report():
    gold = {"mode": "strategy", "strategy_name": "TrendFollowing_GoldCross", "params": {"short_ma": 10, "long_ma": 30}}
    out = _run_study({**PARAMS, "execution": gold})
    assert set(out["variants"]) == {"bot", "equal", "inverted", "hold", "bench_QQQ", "bench_SPY"}
    for v in out["variants"].values():
        assert set(v["metrics"]) == {"full", "half_a", "half_b", "crises"}
    assert len(out["random"]) == 4 and out["random_percentile"]["calmar"] is not None
    assert out["validity"]["ic_stats"]["n"] > 0
    assert -1 <= out["correlation"]["QQQ"] <= 1
    assert set(out["reading"]) == {"beats_equal_both_halves", "ic_significant", "above_random_p80", "ranking_adds"}
    json.dumps(E.json_safe(out), default=str)                             # serializable
    page = render_report([out, out], "Prueba")
    assert page.startswith("<!doctype html>") and "Ranking aleatorio" in page and "Resumen" in page
    payload = E.backtest_run_payload(out, 100000.0)
    for k in ("roi_pct", "cagr_pct", "max_drawdown_pct", "sharpe_ratio", "sortino_ratio", "final_value",
              "benchmark_cagr_pct", "alpha_vs_benchmark", "trades"):
        assert k in payload["metrics"]
    assert payload["equity_curve"][-1]["date"] == out["end"]
    assert {"date", "strategy_value", "benchmark_value"} <= set(payload["equity_curve"][0])


def test_equal_weights_variant_matches_flat_rank_weights():
    out = _run_study({**PARAMS, "rank_weights": [1 / 3] * 3}, random_runs=0)
    assert np.allclose(out["_equities"]["bot"].values, out["_equities"]["equal"].values)


def test_specs_from_yaml_merges_variants(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text(
        "name: X\nsymbols: [qqq, gld]\nproxies: {IBIT: BTC-USD}\n"
        "rebalance: {frequency: quarterly, tolerance: 0.1}\n"
        "params:\n  rank_weights: [0.6, 0.4]\n  metrics: [{key: momentum_12m, weight: 1}]\n"
        "variants:\n  - name: A\n  - name: B\n    note: con vol\n"
        "    params: {metrics: [{key: volatility_3m, weight: 0.5, direction: asc}]}\n", encoding="utf-8")
    a, b = E.specs_from_yaml(p)
    assert a.symbols == ["QQQ", "GLD"] and a.frequency == "quarterly" and a.tolerance == 0.1
    assert a.params["metrics"][0]["key"] == "momentum_12m" and a.params["rank_weights"] == [0.6, 0.4]
    assert b.params["metrics"][0]["key"] == "volatility_3m" and b.note == "con vol"
    assert a.proxies == {"IBIT": "BTC-USD"}


# --------------------------------------------------------------------------- comando
@pytest.mark.django_db
def test_command_with_config_report_json_and_save_run(tmp_path, monkeypatch):
    from apps.strategies.models import BacktestRun

    data, idx = _study_data()
    monkeypatch.setattr("apps.strategies.management.commands.ranking_backtest.load_study_data",
                        lambda spec, start, end, hs=None: data)
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: Sint\nsymbols: [AAA, BBB, CCC]\nparams:\n  rank_weights: [0.5, 0.3, 0.2]\n"
                   "  metrics: [{key: momentum_6m, weight: 1}]\n", encoding="utf-8")
    rep, js = tmp_path / "r.html", tmp_path / "r.json"
    call_command("ranking_backtest", config=str(cfg), start=str(idx[260].date()), split=str(idx[390].date()),
                 random_runs=2, workers=1, report=str(rep), json=str(js), save_run=True)
    assert rep.read_text(encoding="utf-8").startswith("<!doctype html>")
    rows = json.loads(js.read_text(encoding="utf-8"))
    assert rows[0]["spec"]["name"] == "Sint" and "_equities" not in rows[0]
    run = BacktestRun.objects.get()
    assert run.status == "done" and run.instruments == ["AAA", "BBB", "CCC"]
    assert run.rebalance_override["source"] == "ranking_backtest" and run.equity_curve


def test_command_rejects_fundamental_metric_before_loading(tmp_path):
    from django.core.management.base import CommandError

    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: F\nsymbols: [AAA]\nparams:\n  metrics: [{key: sales_growth_yoy, weight: 1}]\n",
                   encoding="utf-8")
    with pytest.raises(CommandError, match="sales_growth_yoy"):
        call_command("ranking_backtest", config=str(cfg))
