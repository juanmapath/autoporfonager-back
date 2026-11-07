"""
Corridas del ranking aleatorio en procesos (05a §5.1). Sin imports de Django a nivel de módulo: en
Windows los procesos hijos arrancan con `spawn` y deben llamar a `django.setup()` antes de importar
el simulador (que importa modelos).
"""
import os
from typing import Any, Dict, List

_STATE: Dict[str, Any] = {}


def _init(state: Dict[str, Any]) -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.dev")
    import django

    django.setup()
    _STATE.clear()
    _STATE.update(state)


def random_row(seed: int, res) -> Dict[str, Any]:
    import pandas as pd

    from apps.strategies.ranking_backtest.evaluation import _rebase, period_metrics

    m = period_metrics(_rebase(pd.Series(res.equity, index=res.dates)))
    return {"seed": seed, "cagr": m["cagr"], "calmar": m["calmar"], "max_dd": m["max_dd"], "sortino": m["sortino"]}


def run_random_one(state: Dict[str, Any], seed: int) -> Dict[str, Any]:
    from apps.strategies.ranking_backtest.evaluation import RandomOrder
    from apps.strategies.ranking_backtest.simulator import RankingSimulator

    res = RankingSimulator(state["bars"], state["params"], ranking_override=RandomOrder(seed), **state["kw"]).run()
    return random_row(seed, res)


def _task(seed: int) -> Dict[str, Any]:
    return run_random_one(_STATE, seed)


def run_random(state: Dict[str, Any], seeds: List[int], workers: int = 1, progress=None) -> List[Dict[str, Any]]:
    log = progress or (lambda msg: None)
    if workers <= 1 or len(seeds) < 4:
        out = []
        for k, s in enumerate(seeds):
            if k % 25 == 0:
                log(f"aleatorio {k}/{len(seeds)}")
            out.append(run_random_one(state, s))
        return out
    from concurrent.futures import ProcessPoolExecutor

    log(f"aleatorio: {len(seeds)} corridas en {workers} procesos")
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(state,)) as ex:
        return list(ex.map(_task, seeds, chunksize=max(1, len(seeds) // (workers * 4))))
