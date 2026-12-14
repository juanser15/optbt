(function(){
const D=DATA;
const RC=["#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17"];
const RUNS=D.runs.map((r,i)=>Object.assign({},r,{c:RC[i]}));
const BOOK={grind:{name:"Grind · γ-neutral",c:RC[0]},tail_05:{name:"Tail · 0.5×(−25Δ,+3×5Δ)",c:RC[2]},tail_gn:{name:"Tail · γ-neutral",c:RC[4]}};
const $=id=>document.getElementById(id);
const CFG={displayModeBar:false,responsive:true};
const AX={gridcolor:"#ebe8e1",zerolinecolor:"#b9b4a8",linecolor:"#cfcabe",tickfont:{size:11,color:"#5a5650"},title:{font:{size:11,color:"#5a5650"}},automargin:true};
const FONT={family:"'Source Sans 3','Segoe UI',Helvetica,Arial,sans-serif",size:12,color:"#22201c"};
const LAY=(o)=>Object.assign({margin:{l:56,r:14,t:10,b:40},paper_bgcolor:"rgba(0,0,0,0)",plot_bgcolor:"#fff",font:FONT,
  hoverlabel:{bgcolor:"#fff",bordercolor:"#cfcabe",font:{size:12,family:FONT.family}},legend:{orientation:"h",y:-0.18,font:{size:11}},showlegend:true},o);
const ax=(o)=>Object.assign({},AX,o||{});
function seg(id,opts,cur,fn,multi){const el=$(id);el.innerHTML="";const st=new Set(multi?cur:[cur]);
  opts.forEach(o=>{const b=document.createElement("button");b.textContent=o.label;if(o.c){b.style.setProperty("--dot",o.c);b.classList.add("dot")}
    if(st.has(o.v))b.classList.add("on");
    b.onclick=()=>{if(multi){if(st.has(o.v)){if(st.size>1)st.delete(o.v)}else st.add(o.v)}else{st.clear();st.add(o.v)}
      [...el.children].forEach((x,i)=>x.classList.toggle("on",st.has(opts[i].v)));fn(multi?[...st]:o.v)};el.appendChild(b)});fn(multi?[...st]:cur)}
const f2=(x,d=2)=>(x>=0?"+":"−")+Math.abs(x).toFixed(d);

// ---------- Fig 1: Greeks vs spot ----------
const C=D.concept;
const GU={delta:["Delta","% delta"],gamma:["Gamma","% delta per 1% move"],vega:["Vega","% of notional per vol pt"],vanna:["Vanna","% delta per vol pt"],volga:["Volga","bp per (vol pt)²"]};
seg("sel-greek",Object.keys(GU).map(k=>({v:k,label:GU[k][0]})),"vanna",g=>{
  Plotly.react("fig-greeks",Object.keys(BOOK).map(b=>({x:C.S,y:C[b][g],type:"scatter",mode:"lines",name:BOOK[b].name,line:{color:BOOK[b].c,width:2},
    hovertemplate:"S %{x:.1f}: %{y:.3f}<extra>"+BOOK[b].name+"</extra>"})),
    LAY({xaxis:ax({title:{text:"SPY (entry = 100)"}}),yaxis:ax({title:{text:GU[g][1]}}),hovermode:"x unified",
      shapes:[{type:"line",x0:100,x1:100,yref:"paper",y0:0,y1:1,line:{color:"#9a958b",width:1,dash:"dot"}}]}),CFG)});

// ---------- Fig 2: worked day ----------
(function(){const W=D.worked;const keys=["delta","gamma","vega","vanna","volga","theta"];
  const vals=keys.map(k=>W.reduce((s,l)=>s+l[k]*l.qty*100,0));
  const model=vals.reduce((a,b)=>a+b,0),act=W.reduce((s,l)=>s+(l.mid1-l.mid0)*l.qty*100,0);
  const cats=["Delta","Gamma","Vega","Vanna","Volga","Theta","Residual","Actual"],y=vals.concat([act-model,act]);
  Plotly.newPlot("fig-worked",[{type:"bar",x:cats,y:y,marker:{color:y.map((v,i)=>i==7?"#22201c":(v>=0?"#257de0":"#c25b3a"))},
    text:y.map(v=>f2(v,1)),textposition:"outside",cliponaxis:false,hovertemplate:"%{x}: %{y:+.2f} $<extra></extra>"}],
    LAY({showlegend:false,yaxis:ax({title:{text:"$ per 100 SPY shares"}}),xaxis:ax({}),margin:{l:56,r:14,t:22,b:30}}),CFG)})();

// ---------- Fig 3: regimes ----------
(function(){const sig=k=>0.16-0.7*k,b=-0.7,S0=100,S1=95;const K=[];for(let x=80;x<=112;x+=0.25)K.push(x);
  const reg=[{n:"Before (S = 100)",f:K=>sig(Math.log(K/S0)),c:"#22201c",d:"solid"},{n:"After, sticky moneyness (R = 0)",f:K=>sig(Math.log(K/S1)),c:RC[2],d:"solid"},
    {n:"After, sticky strike (R = 1)",f:K=>sig(Math.log(K/S1))+b*Math.log(S1/S0),c:RC[0],d:"dash"},{n:"After, local vol (R = 2)",f:K=>sig(Math.log(K/S1))+2*b*Math.log(S1/S0),c:RC[1],d:"solid"}];
  const tr=reg.map(r=>({x:K,y:K.map(k=>r.f(k)*100),type:"scatter",mode:"lines",name:r.n,line:{color:r.c,width:2,dash:r.d},hovertemplate:"K %{x:.1f}: %{y:.2f}%<extra>"+r.n+"</extra>"}));
  tr.push({x:reg.map(()=>90),y:reg.map(r=>r.f(90)*100),mode:"markers",type:"scatter",marker:{color:reg.map(r=>r.c),size:9,line:{color:"#fff",width:1.5}},showlegend:false,hovertemplate:"90 strike: %{y:.2f}%<extra></extra>"});
  Plotly.newPlot("fig-regimes",tr,LAY({xaxis:ax({title:{text:"strike"}}),yaxis:ax({title:{text:"implied vol, %"}}),
    shapes:[{type:"line",x0:90,x1:90,yref:"paper",y0:0,y1:1,line:{color:"#9a958b",width:1,dash:"dot"}}]}),CFG)})();

// ---------- Fig 4: effective gamma ----------
(function(){const bs=Object.keys(BOOK),tr=[],lay=LAY({grid:{rows:1,columns:3,pattern:"independent"},hovermode:"x unified",margin:{l:56,r:14,t:28,b:40},annotations:[]});
  bs.forEach((b,i)=>{const xa="x"+(i?i+1:""),ya="y"+(i?i+1:"");
    [["gamma","Γ (plain)","solid"],["geff13","Γ_eff, β = −1.3","dash"],["geff20","Γ_eff, β = −2.0","dot"]].forEach(([k,n,d])=>
      tr.push({x:C.S,y:C[b][k],xaxis:xa,yaxis:ya,type:"scatter",mode:"lines",name:n,legendgroup:n,showlegend:i==0,line:{color:BOOK[b].c,width:2,dash:d},hovertemplate:"%{y:.2f}<extra>"+n+"</extra>"}));
    lay["xaxis"+(i?i+1:"")]=ax({title:{text:"SPY (entry = 100)"}});lay["yaxis"+(i?i+1:"")]=ax(i?{}:{title:{text:"% delta per 1% move"}});
    lay.annotations.push({text:BOOK[b].name,xref:xa+" domain",yref:ya+" domain",x:0,y:1.12,showarrow:false,xanchor:"left",font:{size:12}})});
  lay.legend={orientation:"h",y:-0.2,font:{size:11},itemclick:false};
  Plotly.newPlot("fig-geff",tr,lay,CFG)})();

// ---------- Fig 5: payoff ----------
Plotly.newPlot("fig-payoff",Object.keys(BOOK).map(b=>({x:C.S,y:C[b].payoff,type:"scatter",mode:"lines",name:BOOK[b].name,line:{color:BOOK[b].c,width:2},
  hovertemplate:"S_T %{x:.1f}: %{y:+.2f}<extra>"+BOOK[b].name+"</extra>"})),
  LAY({xaxis:ax({title:{text:"SPY at expiry (entry = 100)"}}),yaxis:ax({title:{text:"P&L per share, incl. premium ($ = % of notional)"}}),hovermode:"x unified",
    shapes:[{type:"line",x0:100,x1:100,yref:"paper",y0:0,y1:1,line:{color:"#9a958b",width:1,dash:"dot"}}]}),CFG);

// ---------- Tables ----------
const pc=(x,d=1)=>(x*100).toFixed(d)+"%";
(function(){const H=["Book","Delta %","Gamma","Γ_eff (that day’s β)","Vanna","Vega bp","Volga bp","Skew bp","Theta bp/day"],K=["e_delta","e_gamma","e_geff","e_vanna","e_vega","e_volga","e_skew","e_theta"];
  $("tbl-entry").innerHTML="<tr>"+H.map(h=>"<th>"+h+"</th>").join("")+"</tr>"+RUNS.map(r=>"<tr><td><i class='sw' style='background:"+r.c+"'></i>"+r.name+"</td>"+K.map(k=>"<td>"+f2(D.entry[r.k][k],2)+"</td>").join("")+"</tr>").join("")})();
(function(){const rows=[{name:"SPY alone",c:"#22201c",m:D.spy_metrics}].concat(RUNS.map(r=>({name:r.name,c:r.c,m:r.metrics})));
  $("tbl-metrics").innerHTML="<tr><th>Book</th><th>CAGR</th><th>Sharpe</th><th>Vol</th><th>Max DD</th><th>Worst month</th><th>Trades</th></tr>"+
   rows.map(x=>`<tr><td><i class='sw' style='background:${x.c}'></i>${x.name}</td><td>${pc(x.m.cagr)}</td><td>${x.m.sharpe.toFixed(2)}</td><td>${pc(x.m.vol)}</td><td>${pc(x.m.max_dd)}</td><td>${pc(x.m.worst_month)}</td><td>${x.m.trades??"—"}</td></tr>`).join("")})();
(function(){const ev=["COVID drop","COVID rebound","Q4 2018","2022 grind"],M=[["S","SPY",v=>v.toFixed(0)],["atm","ATM vol",v=>(v*100).toFixed(1)],["b","Slope b",v=>v.toFixed(2)],["norm","b / ATM",v=>v.toFixed(1)],
   ["p10","90% put − ATM (vp)",v=>(v*100).toFixed(1)],["rr25","RR25 (vp)",v=>(v*100).toFixed(1)],["rr25n","RR25 / ATM",v=>v.toFixed(2)],["beta","Spot–vol beta (vp per 1%)",v=>v.toFixed(2)],["ssr","SSR",v=>v.toFixed(2)]];
  $("tbl-skew").innerHTML="<tr><th>Measure</th>"+ev.map(e=>"<th>"+e+"</th>").join("")+"</tr>"+M.map(([k,n,f])=>"<tr><td>"+n+"</td>"+ev.map(e=>{const s=D.skew_snap[e][k];return `<td>${f(s[0])} → ${f(s[1])} <span class='rng'>[${f(s[2])}, ${f(s[3])}]</span></td>`}).join("")+"</tr>").join("")})();
(function(){$("tbl-recon").innerHTML="<tr><th>Book</th><th>Attribution</th><th>Engine</th><th>Gap</th></tr>"+RUNS.map(r=>{const x=D.recon[r.k];return `<tr><td><i class='sw' style='background:${r.c}'></i>${r.name}</td><td>${f2(x.attrib,2)}</td><td>${f2(x.engine,2)}</td><td>${f2(x.attrib-x.engine,2)}</td></tr>`}).join("")})();

// ---------- Fig 6: events ----------
const BK=[["delta","Delta"],["gamma","Gamma"],["vanna","Vanna"],["volga","Volga"],["theta","Theta"],["vega_level","Vega · level"],["vega_roll","Vega · roll"],["vega_slope","Vega · slope"],
  ["vega_shape","Vega · shape"],["vega_resid","Vega · resid"],["vega_outside","Vega · outside"],["residual","Residual"],["actual","Total"]];
seg("sel-event",Object.keys(D.event_windows).map(e=>({v:e,label:e})),"COVID drop",e=>{
  Plotly.react("fig-events",RUNS.map(r=>{const x=D.events[r.k][e];return{type:"bar",orientation:"h",y:BK.map(b=>b[1]),x:BK.map(b=>x[b[0]]),name:r.name,marker:{color:r.c},
    customdata:BK.map(()=>x.engine),hovertemplate:"%{y}: %{x:+.2f}%<br>engine total %{customdata:+.2f}%<extra>"+r.name+"</extra>"}}),
   LAY({barmode:"group",bargap:0.18,xaxis:ax({ticksuffix:"%",title:{text:"% of SPY notional — "+e+" ("+D.event_windows[e][0]+" → "+D.event_windows[e][1]+")"}}),yaxis:ax({autorange:"reversed"}),hovermode:"closest",margin:{l:96,r:14,t:10,b:50}}),CFG)});

// ---------- Fig 7/8/9: windows ----------
const WINS={covid:["COVID 2020","2020-02-03","2020-06-15"],g22:["2022 grind","2021-12-15","2022-10-31"],q418:["Q4 2018","2018-09-10","2018-12-31"]};
let curW="covid",curR=[RUNS[0].k,RUNS[2].k,RUNS[4].k];
function rng(arr,a,b){let i0=arr.findIndex(x=>x>=a),i1=-1;for(let i=arr.length-1;i>=0;i--)if(arr[i]<=b){i1=i;break}return[i0,i1]}
function rolls(rk,a,b){const s=D.series[rk];const out=[];for(let i=1;i<s.d0.length;i++){if(s.d0[i]>=a&&s.d0[i]<=b){/* roll = day when entry happened: gamma jump not used; use expiry-week marker via e_delta? */}}return out}
function drawExp(){const[nm,a,b]=WINS[curW];const P=[["e_delta","Delta, %"],["e_gamma","Gamma (solid) vs Γ_eff (dash), % per 1%"],["e_vanna","Vanna, % delta per vol pt"],["e_vega","Vega, bp per vol pt"],["e_skew","Skew exposure, bp per 0.1 steepening"]];
  const tr=[],lay=LAY({grid:{rows:P.length,columns:1,pattern:"independent",roworder:"top to bottom"},hovermode:"x unified",showlegend:true,margin:{l:60,r:14,t:16,b:40},annotations:[],height:900});
  P.forEach(([k,t],j)=>{const xa="x"+(j?j+1:""),ya="y"+(j?j+1:"");
    curR.forEach(rk=>{const r=RUNS.find(x=>x.k==rk),s=D.series[rk],[i0,i1]=rng(s.d0,a,b);if(i0<0||i1<i0)return;
      tr.push({x:s.d0.slice(i0,i1+1),y:s[k].slice(i0,i1+1),xaxis:xa,yaxis:ya,type:"scatter",mode:"lines",line:{color:r.c,width:2,shape:"hv"},name:r.name,legendgroup:r.k,showlegend:j==0,hovertemplate:"%{y:.2f}<extra>"+r.name+"</extra>"});
      if(k=="e_gamma")tr.push({x:s.d0.slice(i0,i1+1),y:s.e_geff.slice(i0,i1+1),xaxis:xa,yaxis:ya,type:"scatter",mode:"lines",line:{color:r.c,width:2,dash:"dash",shape:"hv"},name:r.name+" Γ_eff",legendgroup:r.k,showlegend:false,hovertemplate:"Γ_eff %{y:.2f}<extra>"+r.name+"</extra>"})});
    lay["xaxis"+(j?j+1:"")]=ax({type:"date",matches:j?"x":undefined,showticklabels:j==P.length-1});lay["yaxis"+(j?j+1:"")]=ax({});
    lay.annotations.push({text:t,xref:xa+" domain",yref:ya+" domain",x:0,y:1.13,showarrow:false,xanchor:"left",font:{size:11.5,color:"#3a3731"}})});
  lay.legend={orientation:"h",y:-0.06,font:{size:11}};
  Plotly.react("fig-exp",tr,lay,CFG);
  // cumulative buckets for the first selected run
  const rk=curR[0],r=RUNS.find(x=>x.k==rk),s=D.series[rk],[i0,i1]=rng(s.d,a,b);
  const L=[["p_delta","Delta",RC[0]],["p_gamma","Gamma",RC[1]],["p_vanna","Vanna",RC[2]],["p_volga","Volga",RC[3]],["p_theta","Theta",RC[4]],["p_vega_level","Vega · level",RC[5]],
    ["p_vega_roll","Vega · roll","#6a4ce2"],["p_vega_slope","Vega · slope","#ec4647"],["other","Vega · shape+resid+outside","#9a958b"],["p_actual","Total","#22201c"]];
  const cum=a=>{let t=0;return a.map(v=>(t+=v)/100)};
  const tr2=L.map(([k,n,c])=>{const y=k=="other"?s.p_vega_shape.slice(i0,i1+1).map((v,i)=>v+s.p_vega_resid[i0+i]+s.p_vega_outside[i0+i]):s[k].slice(i0,i1+1);
    return{x:s.d.slice(i0,i1+1),y:cum(y),type:"scatter",mode:"lines",name:n,line:{color:c,width:k=="p_actual"?2.6:1.8},hovertemplate:"%{y:+.2f}%<extra>"+n+"</extra>"}});
  Plotly.react("fig-cum",tr2,LAY({xaxis:ax({type:"date"}),yaxis:ax({ticksuffix:"%",title:{text:r.name+" — cumulative, % of notional"}}),hovermode:"x unified",legend:{orientation:"h",y:-0.15,font:{size:11}}}),CFG);
  // skew panels
  const S=D.skew,[j0,j1]=rng(S.d,a,b),Q=[["S","SPY",v=>v,""],["atm","ATM vol, %",v=>v*100,""],["b","Slope b (vol per unit k)",v=>v,""],["norm","b / ATM",v=>v,""],["rr25","RR25, vol pts (approx.)",v=>v*100,""],
    ["rr25n","RR25 / ATM",v=>v,""],["beta","Spot–vol beta, vol pts per 1%",v=>v,""],["ssr","SSR = beta / b",v=>v,""]];
  const tr3=[],lay3=LAY({grid:{rows:4,columns:2,pattern:"independent"},showlegend:false,hovermode:"x unified",margin:{l:50,r:14,t:20,b:30},annotations:[],height:820});
  Q.forEach(([k,t,f],j)=>{const xa="x"+(j?j+1:""),ya="y"+(j?j+1:"");
    tr3.push({x:S.d.slice(j0,j1+1),y:S[k].slice(j0,j1+1).map(f),xaxis:xa,yaxis:ya,type:"scatter",mode:"lines",line:{color:j==0?"#22201c":"#257de0",width:2},hovertemplate:"%{y:.2f}<extra>"+t+"</extra>"});
    lay3["xaxis"+(j?j+1:"")]=ax({type:"date",matches:j?"x":undefined});lay3["yaxis"+(j?j+1:"")]=ax({});
    lay3.annotations.push({text:t,xref:xa+" domain",yref:ya+" domain",x:0,y:1.16,showarrow:false,xanchor:"left",font:{size:11.5,color:"#3a3731"}})});
  Plotly.react("fig-skew",tr3,lay3,CFG)}
seg("sel-window",Object.keys(WINS).map(k=>({v:k,label:WINS[k][0]})),curW,w=>{curW=w;drawExp()});
seg("sel-run",RUNS.map(r=>({v:r.k,label:r.name,c:r.c})),curR,v=>{curR=v;drawExp()},true);
})();
