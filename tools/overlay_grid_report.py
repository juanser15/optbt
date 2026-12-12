"""Heatmap report of the overlay sensitivity grid: python tools/overlay_grid_report.py GRID.parquet OUT-vN.html"""
import json
import sys

import pandas as pd

g = pd.read_parquet(sys.argv[1])
data = json.dumps([dict(t=r.tenor, b=int(round(r.body * 100)), w=int(round(r.wing * 100)), ratio=round(r.wing_ratio_med, 2),
                        cagr=round(r.cagr * 100, 2), sharpe=round(r.sharpe, 3), dd=round(r.max_dd * 100, 1),
                        wm=round(r.worst_month * 100, 1), g22=round(r.g2022 * 100, 1), c20=round(r.c2020 * 100, 1),
                        q18=round(r.q418 * 100, 1)) for r in g.itertuples()])
HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>SPY overlay — sensitivity grid</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" onload="renderMathInElement(document.body,{delimiters:[{left:'\\(',right:'\\)',display:false}]})"></script>
<style>body{font-family:Inter,system-ui,sans-serif;max-width:1080px;margin:24px auto;padding:0 16px;color:#1f2328}h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 2px}p{font-size:14px;line-height:1.55;color:#444}.row{display:grid;grid-template-columns:1fr 1fr;gap:16px}.c{height:260px}.note{font-size:12px;color:#666}.concl{border-left:3px solid #257de0;background:#f7f9fc;padding:4px 16px}</style></head><body>
<h1>SPY overlay for a grind lower: sensitivity grid</h1>
<p>Overlay: +1 call and +1 put at the body delta, short call and put wings at the wing delta in a shared gamma-neutral ratio \(n=\frac{\Gamma^C_b+\Gamma^P_b}{\Gamma^C_w+\Gamma^P_w}\), no delta hedge. Monthly roll into the nearest monthly with at least 28 DTE (1m) or at least 56 DTE (2m), one body per 100 SPY shares. CBOE SPY, 2012-03 to 2023-08: 137 rolls, 1,096 option trades per cell. SPY alone: Sharpe 0.75, max DD −33.7%, worst month −12.5%.</p>
<h2>Sharpe of SPY + overlay (SPY = 0.75)</h2><div class="row"><div id="s1" class="c"></div><div id="s2" class="c"></div></div>
<h2>Overlay P&amp;L in the 2022 grind, Jan 3 – Oct 12 (% of SPY notional; SPY −24.1%)</h2><div class="row"><div id="g1" class="c"></div><div id="g2" class="c"></div></div>
<h2>Overlay P&amp;L in the 2020 crash, Feb 19 – Mar 23 (%; SPY −33.4%)</h2><div class="row"><div id="x1" class="c"></div><div id="x2" class="c"></div></div>
<h2>Max drawdown of SPY + overlay (%; SPY −33.7%)</h2><div class="row"><div id="d1" class="c"></div><div id="d2" class="c"></div></div>
<p class="note">Rows: body delta. Columns: wing delta. Hover shows the median wing ratio, CAGR, worst month and Q4 2018. One roll (2019-11-01) is skipped in every cell because the Dec-19 expiry has no two-sided quote; no invariant violations.</p>
<div class="concl"><p><b>Conclusion.</b> The result is not tied to one cell. All 18 calibrations make money in the 2022 grind (+1.2% to +8.1% of notional while SPY fell 24%). 16 of 18 beat SPY's Sharpe, and the two that do not tie it. The surface is smooth and monotone. Wings further out of the money (10Δ) mean a higher ratio (2.2–2.4): more gain in the grind (+6.1% to +8.1% at 1m) and a deeper crash loss (−2.7% to −2.9%). Wings at 20Δ give less of both. The body delta barely matters, and the 1-month tenor beats the 2-month one in the grind (+2.9% to +8.1% vs +1.2% to +3.7%). The 40Δ/15Δ/1m pick sits in the middle of the surface, not at a peak: Sharpe 0.83, +5.7% in 2022, −0.6% in the crash, and drawdown the same as SPY. The wing delta is the dial that sets the trade-off between grind hedge and crash cost.</p></div>
<script>
const D=__DATA__;const B=[35,40,45],W=[10,15,20];
const pick=(t,b,w)=>D.find(r=>r.t==t&&r.b==b&&r.w==w);
const grid=(t,k)=>B.map(b=>W.map(w=>pick(t,b,w)[k]));
const txt=t=>B.map(b=>W.map(w=>{const r=pick(t,b,w);return `body ${b}Δ, wings ${w}Δ (${t})<br>ratio ${r.ratio}<br>CAGR ${r.cagr}%<br>worst month ${r.wm}%<br>Q4-18 ${r.q18}%`}));
function hm(id,t,k,cs,fmt,mid){Plotly.newPlot(id,[{type:'heatmap',z:grid(t,k),x:W.map(w=>w+'Δ wing'),y:B.map(b=>b+'Δ body'),text:txt(t),hovertemplate:'%{text}<br><b>%{z}</b><extra></extra>',colorscale:cs,zmid:mid,showscale:false,texttemplate:fmt,textfont:{size:13}}],{title:{text:t==='1m'?'1-month tenor':'2-month tenor',font:{size:12},x:0.02},margin:{l:80,r:10,t:28,b:36},paper_bgcolor:'#fff'},{displayModeBar:false,responsive:true})}
const blue=[[0,'#f2f6fb'],[1,'#257de0']],div=[[0,'#c9522b'],[0.5,'#f5f5f5'],[1,'#257de0']],red=[[0,'#c9522b'],[1,'#f5f5f5']];
for(const [n,t] of [['1','1m'],['2','2m']]){hm('s'+n,t,'sharpe',div,'%{z:.2f}',0.7509);hm('g'+n,t,'g22',blue,'%{z:.1f}%');hm('x'+n,t,'c20',red,'%{z:.1f}%');hm('d'+n,t,'dd',red,'%{z:.1f}%')}
</script></body></html>"""
open(sys.argv[2], "w").write(HTML.replace("__DATA__", data))
