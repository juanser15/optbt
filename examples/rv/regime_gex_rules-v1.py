"""Companion of regime_condor_study-v1.py (paths are the ones of the research workspace)."""
import sys; sys.path.insert(0,'/home/claude/val/z'); from s1 import *
import importlib.util as u
m=u.spec_from_file_location('g','/home/claude/optbt/examples/rv/regime_condor_study-v1.py'); g=u.module_from_spec(m); m.loader.exec_module(g); from dataclasses import replace
from optbt.structures.sources import HourSource; from optbt.structures.engine import run_many
D=pd.read_parquet('/home/claude/val/z/study_daily_hour.parquet'); ses=D.index; cut=pd.Timestamp('2025-01-01'); N=len(ses)
G=pd.read_csv('/home/claude/val/z/mgex.csv',parse_dates=['d']).set_index('d').rk
gi=G.index.searchsorted(ses)-1; ri=oi.searchsorted(ses)-1; gv=G.to_numpy(); 
src=HourSource('/home/claude/hourly/store','SPXW','/home/claude/market_raw')
K=[(t,k,f) for t in ('14:00',) for k in (0,1,2) for f in (0.,.5,1.)]+[('11:00',2,f) for f in (0.,.5,1.)]
W=[(w,f) for w in ('5 puntos','10 puntos','0,25%','0,5%','1%','2%') for f in (0.,.5,1.)]
R=run_many([replace(g.spec(t,'larga 5 delta',ten=k),spread_frac=f) for t,k,f in K]+[replace(g.spec('14:00',w),spread_frac=f) for w,f in W],src,'2023-01-01',None)
di={d:i for i,d in enumerate(ses)}; Z={}
for q,r in zip(K+W,R): e=r.trades.set_index('id').entry; c=r.contrib.assign(e=lambda x:x.id.map(e)).dropna(); Z[q]=(c.e.map(di).to_numpy(int),c.day.map(di).to_numpy(int),c.ret.to_numpy(),len(r.trades))
def port(P):  # [(key, weight by entry day)]
    r=np.zeros(N)
    for k,w in P: e,d,v,_=Z[k]; np.add.at(r,d,v*np.asarray(w,float)[e])
    return pd.Series(r,ses)
def sig(s=0,s2=None): 
    o=np.roll(ov,s)[ri]; a0=gi.min(); w=gv[a0:gi.max()+1]; q=np.roll(w,s if s2 is None else s2)[gi-a0]; return o,q
one=np.ones(N)
def rules(o,q,f):
    A,B,T=('14:00',0,f),('14:00',1,f),('14:00',2,f)
    return {'0DTE siempre':[(A,one)],'2 dias siempre':[(T,one)],'mitad y mitad siempre':[(A,.5*one),(T,.5*one)],'2d on / 0DTE off':[(T,~o),(A,o)],'2d on y GEX no bajo / 0DTE off':[(T,~o&(q>=1/3)),(A,o)],'1d on y GEX no bajo / 0DTE off':[(B,~o&(q>=1/3)),(A,o)],
     '0DTE si off o GEX no bajo':[(A,o|(q>=1/3))],'0DTE salvo on+GEX bajo, +2d en on no bajo (50/50)':[(A,np.where(o,1,np.where(q>=1/3,.5,0))),(T,np.where(~o&(q>=1/3),.5,0))],'2d GEX alto y on':[(T,~o&(q>=2/3))]}
o,q=sig(); base={}
for f in (0.,.5,1.):
    for n,P in rules(o,q,f).items():
        r=port(P); s=S(r); base[n,f]=s['sharpe']; act=sum(int(np.sum(np.asarray(w)[np.unique(Z[k][0])]>0)) for k,w in P); print(f"{f} {n:52s} n{act} cagr {s['cagr']:.2%} sh {s['sharpe']:.2f} vol {s['vol']:.2%} dd {s['dd']:.1%} | {S(r[:cut])['sharpe']:.2f} {S(r[cut:])['sharpe']:.2f}")
rng=np.random.default_rng(1); L={n:[] for n in rules(o,q,0.)}
for _ in range(1500):
    a,b=rng.integers(20,len(ov)-20),rng.integers(20,gi.max()-gi.min()-20); x=rules(*sig(a,b),0.)
    for n in L: r=port(x[n]).to_numpy(); L[n].append(r.mean()/r.std(ddof=1)*252**.5)
for n in L: z=np.array(L[n]); print(n,'azar mediana',np.median(z).round(2),'p',(z>=base[n,0.]).mean().round(3))
for w in W:
    e,d,v,n=Z[w]; r=np.zeros(N); np.add.at(r,d,v); on=np.zeros(N); np.add.at(on,d,np.where(o[e],0,v)); of_=r-on; s=S(pd.Series(r,ses)); print(w,n,f"{s['cagr']:.2%} {s['sharpe']:.2f} {s['vol']:.2%} {s['dd']:.1%} on {S(pd.Series(on,ses))['sharpe']:.2f} off {S(pd.Series(of_,ses))['sharpe']:.2f}")
import pickle; pickle.dump(dict(Z=Z,o=o,q=q),open('/home/claude/val/z/s8.pkl','wb'))
