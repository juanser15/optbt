import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings("ignore")
import sys; sys.path.insert(0,'/home/claude/optbt')
from optbt.pricing.bs import bs_greeks, bs_price
from scipy.stats import norm as N
OUT={}
# ---------- concept: representative books at S=100, 30 DTE, smile sigma(k)=0.16-0.7k+2.0k^2 ----------
T=30/365; r=0.0; q=0.0
sig=lambda k: 0.16-0.7*k+2.0*k*k
def strike_for_delta(dlt, ty):
    lo,hi=50.0,150.0   # delta is monotone decreasing in K for both calls and puts
    for _ in range(100):
        K=0.5*(lo+hi); g=bs_greeks(100.0,np.array([K]),T,sig(np.log(K/100)),r,q,np.array([ty]))['delta'][0]
        if g>dlt: lo=K
        else: hi=K
    return float(K)
def mk(legs):  # legs: (type, delta, qty or None for ratio)
    return [(ty,strike_for_delta(d,ty),qq) for ty,d,qq in legs]
def gam(ty,K,S=100.0): return bs_greeks(S,np.array([K]),T,sig(np.log(K/100)),r,q,np.array([ty]))['gamma'][0]
def prem(ty,K): return float(bs_price(100.0,K,T,sig(np.log(K/100)),r,q,ty))
gc,gp,wc,wp=[strike_for_delta(.40,'C'),strike_for_delta(-.40,'P'),strike_for_delta(.15,'C'),strike_for_delta(-.15,'P')]
ratio_g=(gam('C',gc)+gam('P',gp))/(gam('C',wc)+gam('P',wp))
p25,p5=strike_for_delta(-.25,'P'),strike_for_delta(-.05,'P')
ratio_t=gam('P',p25)/gam('P',p5)
BOOKS={'grind':[('C',gc,1),('P',gp,1),('C',wc,-ratio_g),('P',wp,-ratio_g)],
       'tail_gn':[('P',p25,-1),('P',p5,ratio_t)],
       'tail_05':[('P',p25,-0.5),('P',p5,1.5)]}
OUT['concept_books']={k:[dict(type=t,K=round(K,2),qty=round(qq,3),prem=round(prem(t,K),3),iv=round(float(sig(np.log(K/100))),4)) for t,K,qq in v] for k,v in BOOKS.items()}
Sg=np.linspace(78,112,137)
prof={'S':Sg.round(2).tolist()}
for name,book in BOOKS.items():
    cost=sum(qq*prem(t,K) for t,K,qq in book)
    pay=sum(qq*(np.maximum(Sg-K,0) if t=='C' else np.maximum(K-Sg,0)) for t,K,qq in book)-cost
    agg={g:np.zeros_like(Sg) for g in ['delta','gamma','vega','vanna','volga','theta']}
    for t,K,qq in book:
        s=sig(np.log(K/100))  # sticky strike
        g=bs_greeks(Sg,np.full_like(Sg,K),T,s,r,q,np.array([t]*len(Sg)))
        for x in agg: agg[x]+=qq*g[x]
    prof[name]=dict(payoff=(pay).round(4).tolist(),  # per share, = % of 100-share notional at S=100
        delta=(agg['delta']*100).round(3).tolist(),             # % delta
        gamma=(agg['gamma']*Sg*0.01*100).round(4).tolist(),     # % delta per 1% move
        vega=(agg['vega']*0.01*100/100).round(4).tolist(),      # % of notional per vol pt (x100 = bp)
        vanna=(agg['vanna']*0.01*100).round(4).tolist(),        # % delta per vol pt
        volga=(agg['volga']*1e-4*100/100*1e4).round(4).tolist(),# bp per vol pt^2
        geff13=((agg['gamma']+2*(-1.3/ (Sg))*agg['vanna']+(-1.3/Sg)**2*agg['volga'])*Sg*0.01*100).round(4).tolist(),
        geff20=((agg['gamma']+2*(-2.0/ (Sg))*agg['vanna']+(-2.0/Sg)**2*agg['volga'])*Sg*0.01*100).round(4).tolist(),
        cost=round(cost,4))
OUT['concept']=prof
OUT['concept_ratios']=dict(grind=round(ratio_g,3),tail=round(ratio_t,3))
# smile before/after for sticky-strike illustration
kk=np.linspace(-0.25,0.10,71)
OUT['smile_demo']=dict(k=kk.round(4).tolist(),s0=sig(kk).round(5).tolist())
# ---------- empirical ----------
RUNS=[('overlay-opex-v1','Grind · γ-neutral'),('grind-costneutral-opex-v1','Grind · cost-neutral'),('tail-bs25x5-s0-5-n3-v1','Tail · 0.5×(−25Δ,+3×5Δ)'),
      ('tail-bs25x5-s1-0-n3-v1','Tail · 1×(−25Δ,+3×5Δ)'),('tail-bs25x5-gammaneutral-v1','Tail · γ-neutral'),('tail-bs25x5-costneutral-v1','Tail · cost-neutral')]
EV={'COVID drop':('2020-02-20','2020-03-23'),'COVID rebound':('2020-03-24','2020-06-08'),'Q4 2018':('2018-09-21','2018-12-24'),
    '2022 grind':('2022-01-04','2022-10-12'),'Aug 2015':('2015-08-14','2015-08-25'),'Feb 2018':('2018-01-26','2018-02-08'),'Full sample':('2012-03-16','2023-08-14')}
B=['delta','gamma','vanna','volga','theta','vega_level','vega_roll','vega_slope','vega_shape','vega_resid','vega_outside','residual','actual','vega','vega_spot','vega_surprise']
ev={}
v2=json.load(open('/tmp/attr2.json'))
met={x['k']:x['metrics'] for x in v2['runs']}
OUT['spy_metrics']=v2['spy']['metrics']
OUT['runs']=[dict(k=k,name=n,metrics=met[k]) for k,n in RUNS]
series={}
WIN=[('2020-02-03','2020-06-15'),('2021-12-15','2022-10-31'),('2018-09-10','2018-12-31')]
for k,n in RUNS:
    A=pd.read_parquet(f'runs/web/{k}/attrib-v8/attribution.parquet')
    D=pd.read_parquet(f'runs/web/{k}/daily.parquet')
    ev[k]={}
    for e,(a,b) in EV.items():
        w=A.loc[a:b]; nn=w.notional.mean()
        rec={x:round(float(w[x].sum()/nn*100),3) for x in B}
        rec['engine']=round(float(D.loc[a:b].opt_pnl.sum()/D.loc[a:b].notional.mean()*100),3)
        ev[k][e]=rec
    nsh=A.notional/A.S0
    X=pd.DataFrame({'d':A.index.strftime('%Y-%m-%d'),'d0':pd.to_datetime(A.t0).dt.strftime('%Y-%m-%d'),'S':A.S1,
        'e_delta':100*A.book_delta_sh/nsh,'e_gamma':100*A.book_gamma_sh_1pct/nsh,'e_geff':100*A.book_gamma_eff_1pct/nsh,
        'e_vega':A.book_vega_vpt/A.notional*1e4,'e_vanna':100*A.book_vanna_sh_vpt/nsh,'e_volga':A.book_volga_vpt2/A.notional*1e4,
        'e_skew':-A.book_skew_vega*0.1/A.notional*1e4,'e_theta':A.book_theta_day/A.notional*1e4,
        **{'p_'+x:A[x]/A.notional*1e4 for x in B}},index=A.index)
    keep=pd.concat([X.loc[a:b] for a,b in WIN]).sort_index()
    series[k]={c:(keep[c].round(3).tolist() if c not in('d','d0') else keep[c].tolist()) for c in keep.columns}
    # entry exposures medians
    E=pd.read_parquet(f'runs/web/{k}/attrib-v8/entry_greeks.parquet'); ent=A.t0.isin(E.index)
    OUT.setdefault('entry',{})[k]={c:round(float(X[c][ent.values].median()),3) for c in ['e_delta','e_gamma','e_geff','e_vega','e_vanna','e_volga','e_skew','e_theta']}
OUT['events']=ev; OUT['series']=series; OUT['event_windows']=EV
# reconciliation
OUT['recon']={k:dict(attrib=ev[k]['Full sample']['actual'],engine=ev[k]['Full sample']['engine']) for k,_ in RUNS}
# skew cm30
d=pd.read_parquet('runs/web/skew-cm30-v1.parquet')
sd=d.atm*np.sqrt(30/365)
d['rr25']=-2*d.b*0.6745*sd   # approx 25-delta risk reversal (put minus call), linear-smile approximation
d['rr25n']=d.rr25/d.atm
OUT['skew_full']={'d':d.index[::5].strftime('%Y-%m-%d').tolist(),**{c:d[c].iloc[::5].round(4).tolist() for c in ['S','atm','b','norm','p10','rr25','rr25n','beta','ssr']}}
keep=pd.concat([d.loc[a:b] for a,b in WIN]).sort_index()
OUT['skew']={'d':keep.index.strftime('%Y-%m-%d').tolist(),**{c:keep[c].round(4).tolist() for c in ['S','atm','b','norm','p10','rr25','rr25n','beta','ssr']}}
def snap(a,b):
    x=d.loc[a:b]; f,l=x.iloc[0],x.iloc[-1]
    return {c:[round(float(f[c]),4),round(float(l[c]),4),round(float(x[c].min()),4),round(float(x[c].max()),4)] for c in ['S','atm','b','norm','p10','rr25','rr25n','beta','ssr']}
OUT['skew_snap']={e:snap(*EV[e]) for e in ['COVID drop','COVID rebound','Q4 2018','2022 grind']}
OUT['skew_stats']={c:[round(float(d[c].quantile(x)),3) for x in (.1,.25,.5,.75,.9)] for c in ['beta','ssr','b','norm','rr25','rr25n']}
OUT['worked']=json.load(open('/tmp/worked.json'))
json.dump(OUT,open('/home/claude/note_build/data.json','w'),separators=(',',':'))
print('ratios',OUT['concept_ratios'],OUT['concept_books'])
print(json.dumps(OUT['skew_snap'])[:1500])
print(OUT['entry'])
import os; print(os.path.getsize('/home/claude/note_build/data.json')/1e6,'MB')
