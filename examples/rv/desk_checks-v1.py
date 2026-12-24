"""Desk checks on the Combo: without 9 April 2025, strangle on low GEX, open 14-day condors and a cap on them, FOMC days. Arguments of app_value-v1.py."""
import contextlib, importlib.util as u, io, sys, warnings; warnings.simplefilter("ignore")
import numpy as np, pandas as pd, pickle
m=u.spec_from_file_location("a","examples/rv/app_value-v1.py"); a=u.module_from_spec(m)
import pickle as pk; _d=pk.dump; pk.dump=lambda *x,**k:None
with contextlib.redirect_stdout(io.StringIO()): m.loader.exec_module(a)
D,ST,G,W,al,st=a.D,a.ST,a.G,a.W,a.al,a.st; sh=lambda x:x.mean()/x.std()*252**.5
r={h:G[("condor",f"{h}:00",0)].r.reindex(D) for h in range(10,16)}
late,lo,hi=ST.hmm==1,ST.rich==0,ST.rich==2; both=late&lo
hw=sum(W[(t,.10,h)][0] for t in "PC" for h in (10,11))/100*.18
def book(lo,hi,hwz=1):
    cap=pd.Series(np.where(late&lo,.75,1.),D); g=ST.gex>=1
    return a.day((14,15),late,cap)[0]+a.day((11,12,13),lo,cap)[0]+REST+hw.where(hi,0)*hwz
g=ST.gex>=1; REST=a.multi(2,(ST.hmm==0)&g,1)[0]+a.multi(14,g,2)[0]; b=book(lo,hi); d=pd.Timestamp("2025-04-09")


p=lambda n,x:print(n,{k:round(float(v),2) for k,v in st(x).items()})
b=book(lo,hi);d=pd.Timestamp("2025-04-09")
p("combo",b);p("combo sin 9abr en nada",b.drop(d));n0=book(lo,hi,0);p("sin strangle",n0);p("sin strangle, sin 9abr",n0.drop(d));y=b.copy();y[d]-=hw[d];p("combo con strangle=0 el 9abr",y)
lg=ST.gex==0
print("strangle % prima por dia? media hw en GEX bajo por IVRV",hw.groupby([ST.gex,ST.rich]).agg(["count","mean","sum"]).round(4).to_string())
for nm,q in (("alto o GEX bajo",hi|lg),("alto y GEX bajo",hi&lg),("solo GEX bajo",lg),("GEX bajo y no IVRV bajo + alto",hi|(lg&(ST.rich==1)))): p("strangle si "+nm,n0+hw.where(q,0)); print(int(q.sum()),"dias")
# 14 dias abiertos a la vez
t=pd.read_parquet(a.o/"trades.parquet");t=t[(t.s=="condor")&(t.t=="14:00")]
for k,qq,r in ((14,g,.2),(2,(ST.hmm==0)&g,.5)):
    u_=t[t.k==k].copy();u_=u_[u_.entry.map(qq).fillna(False).astype(bool)];ex=pd.to_datetime(u_.expiry);op=pd.Series([((u_.entry<=x)&(ex>x)).sum() for x in D],D);print(k,"abiertos cierre: media",op.mean().round(1),"max",op.max(),op.idxmax(),"riesgo max %",round(op.max()*r,2));
    if k==14:o14=op;m14=u_
x14=a.multi(14,g,2)[0];w=x14.nsmallest(5);print("peores dias 14d",w.round(2).to_dict());print("peores 10 ruedas 14d",x14.rolling(10).sum().min().round(2));
for A,B in (("2024-07-31","2024-08-09"),("2025-04-02","2025-04-11")):print(A,B,"14d",x14[A:B].sum().round(2),"combo",b[A:B].sum().round(2),"abiertos",o14[A:B].max())
ent=m14.sort_values("entry");
for cap in (3,5,7,10):
    keep=[];
    for e,ex_ in zip(ent.entry,pd.to_datetime(ent.expiry)):
        if sum(1 for (a1,b1) in keep if b1>e)<cap: keep.append((e,ex_))
    q=pd.Series(D.isin([z[0] for z in keep]),D);z=b-x14+a.multi(14,q,2)[0];p(f"max {cap} condors 14d ({len(keep)})",z)
q=pickle.load(open(a.o/"grid.pkl","rb"))["grid"];q=q[q.j.map(lambda j:j[0]=="delta" and j[1]==0)|q.j.map(lambda j:j==("base",0,"14:00"))].copy();q["j"]=q.j.map(str);z=q.pivot(index="j",columns="f",values="sharpe");z["d"]=z.gex-z.always;print(z.round(3).to_string())

F=pd.to_datetime("2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13 2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10 2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28".split())
fm=pd.Series(D.isin(F),D);print("FOMC",fm.sum(),"dias; combo suma",b[fm].sum().round(2),"media",b[fm].mean().round(3),"resto",b[~fm].mean().round(3))
cap=pd.Series(np.where(late&lo,.75,1.),D);z=lambda k:a.day((14,15),late&k,cap)[0]+a.day((11,12,13),lo&k,cap)[0]
print("0DTE vendidos en FOMC",z(al)[fm].sum().round(2),"strangle en FOMC",hw.where(hi,0)[fm].sum().round(2),"dias con 0DTE",((late|lo)&fm).sum(),z(al)[fm].round(2)[z(al)[fm]!=0].to_dict())
p("sin vender 0DTE en FOMC",b-z(al)+z(~fm))
