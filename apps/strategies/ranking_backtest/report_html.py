"""Reporte HTML autocontenido del backtest de ranking (05a §5.3): mismo estilo y SVG que el de F5."""
import html
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from apps.strategies.leverage.report_html import BENCH_COLOR, PALETTE, _num, _pct, _svg_lines

VARIANT_LABELS = {
    "bot": "Bot", "equal": "Pesos iguales", "inverted": "Ranking invertido", "hold": "Mismo ranking, ejecución hold",
    "bench_QQQ": "QQQ 1x", "bench_SPY": "SPY 1x",
}
VARIANT_COLORS = {"bot": PALETTE[0], "equal": PALETTE[1], "inverted": PALETTE[4], "hold": PALETTE[2],
                  "bench_QQQ": BENCH_COLOR, "bench_SPY": "#a3a3a3"}
PERIODS = (("full", "Completo"), ("half_a", "1.ª mitad"), ("half_b", "2.ª mitad"))

STYLE = """
:root{--bg:#fff;--fg:#0f172a;--muted:#64748b;--line:#e2e8f0;--ok:#15803d;--okbg:#f0fdf4;--bad:#b91c1c;--badbg:#fef2f2;--win:#eff6ff;--bar:#2563eb;--neg:#dc2626}
@media (prefers-color-scheme: dark){:root{--bg:#0b1220;--fg:#e2e8f0;--muted:#94a3b8;--line:#1e293b;--ok:#4ade80;--okbg:#052e16;--bad:#f87171;--badbg:#450a0a;--win:#172554;--bar:#60a5fa;--neg:#f87171}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;padding:24px 16px;max-width:1400px;margin:auto}
h1{font-size:22px;margin:0 0 4px} h2{font-size:18px;margin:36px 0 8px;padding-top:12px;border-top:1px solid var(--line)} h3{font-size:15px;margin:22px 0 6px} .note{color:var(--muted)}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:8px;margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:12px} th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal} th{background:var(--bg)}
td.ok{color:var(--ok);background:var(--okbg)} td.bad{color:var(--bad);background:var(--badbg)} tr.win td{background:var(--win)}
.chart{width:100%;height:auto;margin:8px 0;border:1px solid var(--line);border-radius:8px}
.chart .grid{stroke:var(--line)} .chart .ax,.chart .lg{fill:var(--muted);font-size:11px} .chart .ct{fill:var(--fg);font-size:13px;font-weight:600}
.chart .bar{fill:var(--bar)} .chart .neg{fill:var(--neg)} .chart .mark{stroke:var(--neg);stroke-width:2}
.rec{border:1px solid var(--line);border-left:4px solid #2563eb;border-radius:8px;padding:12px 16px}
a{color:#2563eb} @media (prefers-color-scheme: dark){a{color:#93c5fd}}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}
"""


def _svg_bars(values: List[float], labels: List[str], width=900, height=220, title="", pct=True,
              marker: Optional[float] = None) -> str:
    """Barras verticales (negativas en rojo). `marker`: línea vertical en ese valor del eje x (histograma)."""
    if not values:
        return ""
    pad_l, pad_r, pad_t, pad_b = 60, 12, 26, 34
    lo, hi = min(0.0, min(values)), max(0.0, max(values))
    if hi - lo < 1e-12:
        hi = lo + 1
    n = len(values)
    w = (width - pad_l - pad_r) / n

    def y(v):
        return pad_t + (1 - (v - lo) / (hi - lo)) * (height - pad_t - pad_b)

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">',
             f'<text x="{pad_l}" y="16" class="ct">{html.escape(title)}</text>']
    for k in range(5):
        val = lo + (hi - lo) * k / 4
        lab = f"{val * 100:.0f}%" if pct else f"{val:.2f}"
        parts.append(f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(val):.1f}" y2="{y(val):.1f}" class="grid"/>'
                     f'<text x="{pad_l - 6}" y="{y(val) + 4:.1f}" class="ax" text-anchor="end">{lab}</text>')
    every = max(1, n // 12)
    for i, (v, lab) in enumerate(zip(values, labels)):
        x = pad_l + i * w
        top, bot = (y(v), y(0)) if v >= 0 else (y(0), y(v))
        cls = "bar" if v >= 0 else "neg"
        parts.append(f'<rect x="{x + w * 0.1:.1f}" y="{top:.1f}" width="{max(w * 0.8, 0.8):.1f}" '
                     f'height="{max(bot - top, 0.5):.1f}" class="{cls}"><title>{html.escape(lab)}: '
                     f'{(v * 100 if pct else v):.2f}{"%" if pct else ""}</title></rect>')
        if i % every == 0:
            parts.append(f'<text x="{x + w / 2:.1f}" y="{height - 10}" class="ax" text-anchor="middle">'
                         f'{html.escape(lab)}</text>')
    if marker is not None:
        parts.append(f'<line x1="{marker:.1f}" x2="{marker:.1f}" y1="{pad_t}" y2="{height - pad_b}" class="mark"/>')
    parts.append("</svg>")
    return "".join(parts)


def _histogram(dist: List[float], bot: Optional[float], title: str, bins=24) -> str:
    d = np.array([x for x in dist if x is not None and np.isfinite(x)], dtype=float)
    if len(d) == 0:
        return ""
    lo = min(d.min(), bot if bot is not None else d.min())
    hi = max(d.max(), bot if bot is not None else d.max())
    if hi - lo < 1e-9:
        hi = lo + 1e-3
    counts, edges = np.histogram(d, bins=bins, range=(lo, hi))
    frac = list(counts / counts.sum())
    labels = [f"{(edges[i] + edges[i + 1]) / 2:.2f}" for i in range(bins)]
    marker = None
    if bot is not None:
        width, pad_l, pad_r = 900, 60, 12
        marker = pad_l + (bot - lo) / (hi - lo) * (width - pad_l - pad_r)
    return _svg_bars(frac, labels, title=title, marker=marker)


def _metric_cells(m: Dict[str, Any]) -> str:
    return (f"<td>{_pct(m['cagr'])}</td><td>{_pct(m['max_dd'])}</td><td>{_num(m['calmar'])}</td>"
            f"<td>{_num(m['sortino'])}</td><td>{_num(m['sharpe'])}</td><td>{_pct(m['vol'])}</td>")


def _metrics_table(out: Dict[str, Any]) -> str:
    head = "".join(f'<th colspan="6">{lab}</th>' for _, lab in PERIODS)
    sub = "".join("<th>CAGR</th><th>Caída máx.</th><th>Calmar</th><th>Sortino</th><th>Sharpe</th><th>Vol.</th>"
                  for _ in PERIODS)
    rows = []
    for k, v in out["variants"].items():
        cls = ' class="win"' if k == "bot" else ""
        cells = "".join(_metric_cells(v["metrics"][p]) for p, _ in PERIODS)
        rows.append(f"<tr{cls}><td>{VARIANT_LABELS.get(k, k)}</td>{cells}</tr>")
    return (f'<div class="wrap"><table><thead><tr><th></th>{head}</tr><tr><th>Variante</th>{sub}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _crisis_table(out: Dict[str, Any]) -> str:
    crises = out["crises"]
    if not crises:
        return '<p class="note">No hay ventanas de crisis dentro del periodo.</p>'
    head = "".join(f"<th>{html.escape(c['name'])}<br><small>{c['start']} → {c['end']}</small></th>" for c in crises)
    qqq = {c["name"]: c["dd"] for c in out["variants"].get("bench_QQQ", {}).get("metrics", {}).get("crises", [])}
    rows = []
    for k, v in out["variants"].items():
        cells = []
        for c in v["metrics"]["crises"]:
            ref = qqq.get(c["name"])
            cls = ""
            if not k.startswith("bench") and c["dd"] is not None and ref is not None:
                cls = ' class="ok"' if c["dd"] > ref else ' class="bad"'
            cells.append(f"<td{cls}>{_pct(c['dd'])}</td>")
        rows.append(f"<tr><td>{VARIANT_LABELS.get(k, k)}</td>{''.join(cells)}</tr>")
    return (f'<div class="wrap"><table><thead><tr><th>Caída en la ventana</th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div><p class="note">Verde: cae menos que QQQ en esa ventana.</p>')


def _usage_table(out: Dict[str, Any]) -> str:
    rows = []
    for k, v in out["variants"].items():
        u = v.get("usage")
        if not u:
            continue
        rows.append(f"<tr><td>{VARIANT_LABELS.get(k, k)}</td><td>{u['time_invested'] * 100:.0f}%</td>"
                    f"<td>{_num(u['avg_exposure'])}x</td><td>{_pct(u['avg_cash'])}</td><td>{_num(u['turnover'], 2)}</td>"
                    f"<td>{_pct(u['interest_paid_pct'], 2)}</td><td>{_pct(u['slippage_pct'], 2)}</td>"
                    f"<td>{_pct(u['cash_yield_pct'], 2)}</td><td>{u['trades']}</td><td>{u['margin_calls']}</td></tr>")
    return ('<div class="wrap"><table><thead><tr><th>Variante</th><th>Tiempo invertido</th><th>Exposición media</th>'
            '<th>Caja media</th><th>Rotación/año</th><th>Interés margen<br><small>por año, % equity media</small></th>'
            '<th>Slippage y comisión<br><small>por año, % equity media</small></th><th>Rendimiento caja<br>'
            '<small>por año, % equity media</small></th><th>Órdenes</th>'
            f'<th>Llamadas margen</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _reading(out: Dict[str, Any]) -> str:
    r, st, rp = out["reading"], out["validity"]["ic_stats"], out["random_percentile"]
    eq, bot = out["variants"]["equal"]["metrics"], out["variants"]["bot"]["metrics"]

    def line(ok, text):
        return f'<li><b style="color:var({"--ok" if ok else "--bad"})">{"Sí" if ok else "No"}</b> · {text}</li>'

    items = [
        line(r["beats_equal_both_halves"],
             f"Calmar del bot mayor que el de pesos iguales en ambas mitades "
             f"(1.ª {_num(bot['half_a']['calmar'])} vs {_num(eq['half_a']['calmar'])}; "
             f"2.ª {_num(bot['half_b']['calmar'])} vs {_num(eq['half_b']['calmar'])})"),
        line(r["ic_significant"], f"IC medio positivo con t &gt; 2 (IC {_num(st['mean'], 3)}, t {_num(st['t'])}, "
                                  f"{st['n']} periodos)"),
        line(r["above_random_p80"], f"Calmar del bot en el percentil {_num(rp['calmar'], 0)} del ranking aleatorio "
                                    f"(umbral 80; CAGR en el percentil {_num(rp['cagr'], 0)})"),
    ]
    verdict = ("El ranking <b>aporta</b> según el criterio de lectura." if r["ranking_adds"]
               else "El ranking <b>no cumple</b> todos los puntos del criterio de lectura.")
    return (f'<div class="rec"><p>{verdict} El criterio es informativo: no cambia ningún bot.</p>'
            f'<ul>{"".join(items)}</ul></div>')


def _section(out: Dict[str, Any], idx: int, multi: bool) -> str:
    eqs, benches = out["_equities"], out["_benches"]
    series = []
    for k in ("bench_SPY", "bench_QQQ"):
        s = benches.get(k.split("_")[1])
        if s is not None:
            series.append({"label": VARIANT_LABELS[k], "values": s / float(s.iloc[0]), "color": VARIANT_COLORS[k],
                           "dash": True})
    for k in ("inverted", "equal", "hold", "bot"):
        if k in eqs:
            e = eqs[k]
            series.append({"label": VARIANT_LABELS[k], "values": e / float(e.iloc[0]), "color": VARIANT_COLORS[k]})
    dd = [{**s, "values": s["values"] / s["values"].cummax() - 1} for s in series]
    w = out["_weights"]
    wseries = [{"label": sym, "values": w[sym], "color": PALETTE[i % len(PALETTE)]}
               for i, sym in enumerate(w.columns) if w[sym].abs().sum() > 0]
    exposure = pd.Series(out["_bot"].exposure, index=out["_bot"].dates)
    wseries.append({"label": "Exposición total", "values": exposure, "color": BENCH_COLOR, "dash": True})
    v = out["validity"]
    ic_vals = [x["ic"] for x in v["ic"]]
    ic_labels = [x["date"][:7] for x in v["ic"]]
    pr = [x for x in v["per_rank"] if x["annual_return"] is not None]
    rnd = out["random"]
    bot_full = out["variants"]["bot"]["metrics"]["full"]
    spec = out["spec"]
    st = v["ic_stats"]
    pr_rows = "".join(f"<tr><td>{x['rank']}.º</td><td>{_pct(x['annual_return'])}</td><td>{x['periods']}</td></tr>"
                      for x in v["per_rank"])
    entries = ", ".join(f"{s} {d}" for s, d in out["universe_entries"].items())
    splices = "; ".join(f"{x['symbol']} usa {x['proxy']} hasta {x['until']}" for x in out["splices"]) or "ninguno"
    warns = "".join(f"<li>{html.escape(x)}</li>" for x in out["warnings"]) or "<li>Ninguna</li>"
    metrics_txt = ", ".join(f"{m['key']} ({m.get('weight', 1)}{', ' + m['direction'] if m.get('direction') else ''})"
                            for m in spec["params"].get("metrics", []))
    exec_ = spec["params"].get("execution") or {"mode": "hold"}
    exec_txt = exec_.get("mode", "hold") + (f" · {exec_.get('strategy_name')}" if exec_.get("strategy_name") else "")
    return f"""
<h2 id="v{idx}">{html.escape(spec['name'])}</h2>
<p class="note">{html.escape(spec.get('note') or '')}</p>
<p class="note">Activos: {', '.join(spec['symbols'])} · métricas: {html.escape(metrics_txt) or '–'}
· pesos por puesto: {spec['params'].get('rank_weights')} · ejecución: {html.escape(exec_txt)}
· rebalanceo {spec['frequency']}, tolerancia {spec['tolerance']:g} ({spec['tolerance_mode']})
· apalancamiento {spec['params'].get('leverage', 1)}{' (régimen)' if spec['params'].get('use_regimes') else ''}</p>
<h3>Lectura</h3>{_reading(out)}
<h3>Equity y caídas</h3>
{_svg_lines(series, log=True, title="Equity (escala log) · bot vs variantes y benchmarks")}
{_svg_lines(dd, pct_axis=True, title="Caídas desde máximos")}
{_svg_lines(wseries, height=260, pct_axis=True, title="Peso de cada activo y exposición total del bot")}
<h3>Métricas por periodo</h3>
<p class="note">Mitades: {out['start']} → {out['split']} y {out['split']} → {out['end']}. Cada mitad se mide con la equity reescalada al inicio de la mitad.</p>
{_metrics_table(out)}
<h3>Crisis</h3>{_crisis_table(out)}
<h3>Uso del capital y costes</h3>{_usage_table(out)}
<h3>Validez del ranking</h3>
<p class="note">IC de Spearman entre el score de cada re-ranking y el retorno de cada activo hasta el siguiente:
media {_num(st['mean'], 3)}, desviación {_num(st['std'], 3)}, positivos {_pct(st['pct_positive'], 0)}, t {_num(st['t'])}, {st['n']} periodos.</p>
{_svg_bars(ic_vals, ic_labels, pct=False, title="IC por re-ranking")}
<div class="grid2"><div>{_svg_bars([x['annual_return'] for x in pr], [f"{x['rank']}.º" for x in pr], width=600,
                                    title="Retorno anualizado del activo en cada puesto")}</div>
<div class="wrap"><table><thead><tr><th>Puesto</th><th>Retorno anualizado</th><th>Periodos</th></tr></thead>
<tbody>{pr_rows}</tbody></table><p class="note" style="padding:0 8px">1.º − último: {_pct(v['top_minus_bottom'])}</p></div></div>
<h3>Ranking aleatorio ({len(rnd)} corridas, semilla {out['seed']})</h3>
<p class="note">Misma ejecución y mismos pesos por puesto, con el orden de los activos sorteado en cada re-ranking.
El bot queda en el percentil {_num(out['random_percentile']['calmar'], 0)} por Calmar y {_num(out['random_percentile']['cagr'], 0)} por CAGR (línea roja).</p>
<div class="grid2"><div>{_histogram([r['calmar'] for r in rnd], bot_full['calmar'], "Calmar del ranking aleatorio")}</div>
<div>{_histogram([r['cagr'] for r in rnd], bot_full['cagr'], "CAGR del ranking aleatorio")}</div></div>
<h3>Diversificación</h3>
<p class="note">Correlación diaria con QQQ: {_num(out['correlation']['QQQ'])}{' · con el portafolio actual: ' + _num(out['correlation']['portfolio']) if out['correlation']['portfolio'] is not None else ''}.</p>
<h3>Datos</h3>
<p class="note">Entrada al universo (con {out['min_history']} barras de historia): {html.escape(entries)}.<br>
Empalmes de proxy: {html.escape(splices)}.<br>Llamadas de margen: {', '.join(out['margin_calls']) or 'ninguna'}.</p>
<p class="note">Advertencias:</p><ul class="note">{warns}</ul>
"""


def _summary_table(outs: List[Dict[str, Any]]) -> str:
    rows = []
    for i, o in enumerate(outs):
        f = o["variants"]["bot"]["metrics"]
        e = o["variants"]["equal"]["metrics"]["full"]
        st = o["validity"]["ic_stats"]
        rows.append(
            f'<tr><td><a href="#v{i}">{html.escape(o["spec"]["name"])}</a></td><td>{_pct(f["full"]["cagr"])}</td>'
            f'<td>{_pct(f["full"]["max_dd"])}</td><td>{_num(f["full"]["calmar"])}</td><td>{_num(f["half_a"]["calmar"])}</td>'
            f'<td>{_num(f["half_b"]["calmar"])}</td><td>{_num(e["calmar"])}</td><td>{_num(st["mean"], 3)}</td>'
            f'<td>{_num(st["t"])}</td><td>{_num(o["random_percentile"]["calmar"], 0)}</td>'
            f'<td>{_num(o["correlation"]["QQQ"])}</td>'
            f'<td class="{"ok" if o["reading"]["ranking_adds"] else "bad"}">{"Sí" if o["reading"]["ranking_adds"] else "No"}</td></tr>')
    q = outs[0]["variants"].get("bench_QQQ", {}).get("metrics", {}).get("full")
    if q:
        rows.append(f'<tr><td>QQQ 1x</td><td>{_pct(q["cagr"])}</td><td>{_pct(q["max_dd"])}</td><td>{_num(q["calmar"])}</td>'
                    f'<td colspan="8"></td></tr>')
    return ('<div class="wrap"><table><thead><tr><th>Variante declarada</th><th>CAGR</th><th>Caída máx.</th><th>Calmar</th>'
            '<th>Calmar 1.ª mitad</th><th>Calmar 2.ª mitad</th><th>Calmar pesos iguales</th><th>IC medio</th><th>t del IC</th>'
            '<th>Percentil aleatorio</th><th>Correlación QQQ</th><th>Ranking aporta</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def render_report(outs: List[Dict[str, Any]], title: str, intro: str = "") -> str:
    o0 = outs[0]
    c = o0["costs"]
    multi = len(outs) > 1
    summary = f"<h2>Resumen</h2>{_summary_table(outs)}" if multi else ""
    sections = "".join(_section(o, i, multi) for i, o in enumerate(outs))
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="note">{o0['start']} → {o0['end']} · señales con cierre sin ajustar, cartera valorada con cierre ajustado
· slippage {c['slippage'] * 100:.2f}% · margen ^IRX + {c['margin_spread'] * 100:.1f}% · mantenimiento {c['maintenance']:.0%}
· rendimiento de caja {'sí' if c['cash_yield'] else 'no'} · {o0['random_runs']} rankings aleatorios por variante.</p>
{intro}
<p class="note">Criterio de lectura (informativo): el ranking aporta si el bot supera a pesos iguales en Calmar en ambas mitades,
el IC medio es positivo con t &gt; 2 y el bot queda por encima del percentil 80 del ranking aleatorio.</p>
{summary}{sections}
</body></html>"""
