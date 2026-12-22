import pandas as pd,numpy as np,sys
B='/home/claude/val/z/'
rg=pd.read_csv('/mnt/user-data/uploads/ea8fd8be-spx-regime-history_1.csv',parse_dates=['date']).set_index('date').riskOff.astype(bool)
sp=pd.read_csv('/home/claude/market_raw/SPX.csv',parse_dates=['Date']).set_index('Date').Close
def load(nm):
    t=pd.read_parquet(B+f'study_{nm}.parquet'); D=pd.read_parquet(B+f'study_daily_{nm}.parquet'); t['off']=rg.to_numpy()[rg.index.searchsorted(t.entry)-1]; C=pd.read_parquet(B+f'study_contrib_{nm}.parquet')
    t['k']=t.study+'|'+t.a+'|'+t.b; C=C.merge(t[['k','id','off']],on=['k','id'],how='inner'); return t,D,C
def S(r): 
    e=(1+r).cumprod(); return dict(cagr=e.iloc[-1]**(252/len(r))-1,sharpe=r.mean()/r.std()*252**.5 if r.std()>0 else np.nan,vol=r.std()*252**.5,dd=(e/e.cummax().clip(lower=1)-1).min())
def split(C,D,k):
    c=C[C.k==k]; f=lambda x:x.groupby('day').ret.sum().reindex(D.index,fill_value=0.); return f(c),f(c[~c.off]),f(c[c.off])
o=rg['2022-10-01':'2026-09-02']; oi=o.index; ov=o.to_numpy()
def pval(t):
    m=t.groupby('entry').points.sum()/t.groupby('entry').premium.sum().mean() if False else t.groupby('entry').ret.sum(); ix=oi.searchsorted(m.index)-1; v=m.to_numpy()
    f=lambda s:(lambda q:v[q].mean()-v[~q].mean())(np.roll(ov,s)[ix]); r=f(0); z=np.array([f(s) for s in range(20,len(ov)-20,1)]); return (np.abs(z)>=abs(r)).mean()
if __name__=='__main__':
    t,D,C=load(sys.argv[1]); pd.set_option('display.width',250); print(len(D),D.index[0],D.index[-1])
    for st in ('hora','ala','plazo'):
        R=[]
        for k in [x for x in D.columns if x.startswith(st)]:
            u=t[t.k==k]; a,on,of=split(C,D,k); s,s1,s2=S(a),S(on),S(of); w=u.max_loss+u.premium
            q=lambda z:dict(n=len(z),bp=z.ret.mean()*1e4,queda=z.points.sum()/z.premium.sum(),cw=(z.premium/(z.max_loss+z.premium)).mean(),win=(z.points>0).mean(),full=(z.points<-.95*z.max_loss).mean())
            x1,x2=q(u[~u.off]),q(u[u.off]); R.append(dict(k=k[len(st)+1:],n=len(u),sh=s['sharpe'],cagr=s['cagr'],dd=s['dd'],sh_on=s1['sharpe'],sh_off=s2['sharpe'],bp_on=x1['bp'],bp_off=x2['bp'],q_on=x1['queda'],q_off=x2['queda'],cw_on=x1['cw'],cw_off=x2['cw'],w_on=x1['win'],w_off=x2['win'],p=pval(u)))
        print(pd.DataFrame(R).round(3).to_string())
