"""Companion of regime_condor_study-v1.py (paths are the ones of the research workspace)."""
import sys; sys.path.insert(0,'/home/claude/val/z'); from s1 import *
t,D,C=load('hour'); ses=D.index; pd.set_option('display.width',250)
G=pd.read_csv('/home/claude/val/z/mgex.csv',parse_dates=['d']).set_index('d'); vix=pd.read_csv('/home/claude/market_raw/indicators.csv',parse_dates=['Date']).set_index('Date').VIX
def prev(s,d): i=s.index.searchsorted(d)-1; return s.to_numpy()[i]
rk=pd.Series(prev(G.rk,ses),ses); vx=pd.Series(prev(vix,ses),ses); of=pd.Series(prev(rg,ses),ses)
sqr=G.sq.rolling(252,min_periods=20).rank(pct=True) ; b=pd.cut(rk,[-.01,1/3,2/3,1.01],labels=['bajo','medio','alto']); print(b.value_counts().to_dict(), pd.crosstab(b,of)); print('gex',pd.Series(prev(G.gex,ses),ses).groupby(b).median().round(1).to_dict(),'vix',vx.groupby(b).median().to_dict())
x=pd.read_parquet('/home/claude/val/z/intra.parquet'); x['g']=b.reindex(x.index); x['vx']=vx.reindex(x.index); bp=lambda a,c:(c/a-1)*1e4; y=x.drop(pd.Timestamp('2025-04-09')); r=lambda s:np.sqrt((s**2).mean()); hh=[10,11,12,13,14,15]
print('RMS tramo'); print(y.groupby('g').apply(lambda z:pd.Series({'noche':r(bp(z.prev,z.F10)),**{h:r(bp(z[f'F{h}'],z[f'F{h+1}'] if h<15 else z.C)) for h in hh}})).round(1))
for h in hh:
    q=y.assign(i=y[f'S{h}'],m=bp(y[f'F{h}'],y.C).abs()).dropna(subset=['i']); print(h,q.groupby('g').apply(lambda z:pd.Series(dict(impl=z.i.mean(),real=z.m.mean(),queda=1-z.m.mean()/z.i.mean(),se=((z.i-z.m).std()/len(z)**.5)/z.i.mean(),pierde=(z.m>z.i).mean()))).round(3).to_dict('index'))
C['g']=C.k.map(lambda _:0); e=t[['k','id','entry']]; C=C.drop(columns='g').merge(e,on=['k','id']); C['g']=b.reindex(C.entry).astype(str).to_numpy(); t['g']=b.reindex(t.entry).astype(str).to_numpy(); t['rk']=rk.reindex(t.entry).to_numpy()
gd=G.index; gv=G.rk.to_numpy()
def pg(u):
    m=u.groupby('entry').ret.sum(); ix=gd.searchsorted(m.index)-1; v=m.to_numpy(); lo0,hi0=ix.min(),ix.max(); w=gv[lo0:hi0+1]; ix=ix-lo0
    f=lambda s:(lambda q:v[q>=2/3].mean()-v[q<1/3].mean())(np.roll(w,s)[ix]); z=np.array([f(s) for s in range(20,len(w)-20)]); return f(0)*1e4,(np.abs(z)>=abs(f(0))).mean()
for st in ('hora','ala','plazo'):
    R=[]
    for k in [c for c in D.columns if c.startswith(st)]:
        u=t[t.k==k]; c=C[C.k==k]; f=lambda z:S(z.groupby('day').ret.sum().reindex(ses,fill_value=0.)); a=f(c); d,p=pg(u); o=u.groupby('g')
        R.append(dict(k=k[len(st)+1:],n=len(u),cagr=a['cagr'],sh=a['sharpe'],dd=a['dd'],**{'bp_'+g:o.ret.mean()[g]*1e4 for g in ('bajo','medio','alto')},**{'q_'+g:o.points.sum()[g]/o.premium.sum()[g] for g in ('bajo','medio','alto')},**{'sh_'+g:f(c[c.g==g])['sharpe'] for g in ('bajo','medio','alto')},alto_bajo=d,p=p,bp_on=u[~u.off].ret.mean()*1e4,bp_off=u[u.off].ret.mean()*1e4,p_reg=pval(u)))
    print(pd.DataFrame(R).round(3).to_string())
def hac(y,X,L=5):
    A=np.c_[np.ones(len(y)),X]; I=np.linalg.inv(A.T@A); c=I@A.T@y; g=A*(y-A@c)[:,None]; M=g.T@g
    for l in range(1,L+1): q=g[l:].T@g[:-l]; M+=(1-l/(L+1))*(q+q.T)
    V=I@M@I; return c[1:],c[1:]/np.sqrt(np.diag(V))[1:]
t.to_parquet('/home/claude/val/z/t_g.parquet'); C.to_parquet('/home/claude/val/z/c_g.parquet')
print('=====REG')
for k in ('hora|11:00|14:00','hora|11:00|16:00','hora|14:00|16:00','plazo|0|14:00','plazo|1|14:00','plazo|2|11:00','plazo|14|11:00'):
    u=t[t.k==k].groupby('entry').ret.sum()*1e4; X=pd.DataFrame(dict(gex=rk,vix=np.log(vx),off=of.astype(float))).reindex(u.index); X=(X-X.mean())/X.std(); c_,t_=hac(u.to_numpy(),X.to_numpy()); print(k,dict(zip(X,c_.round(2))),'t',dict(zip(X,t_.round(2))))
    print(u.groupby([b.reindex(u.index),of.reindex(u.index)]).agg(['mean','size']).round(1).unstack().to_string()); print('  por año',u.groupby([u.index.year,b.reindex(u.index)]).mean().unstack().round(1).to_dict('index'))
t.to_parquet('/home/claude/val/z/t_g.parquet'); C.to_parquet('/home/claude/val/z/c_g.parquet')
