"""Does the model favor Army? Retrain with every Army player removed and compare. Then measure how sure the program gaps are."""
import sys,json,pickle; sys.path.insert(0,'scripts')
from model import *; from scipy.stats import norm; import warnings; warnings.filterwarnings('ignore')
D=pd.read_pickle('data/scored.pkl'); st=pickle.load(open('data/state.pkl','rb')); B=st['B']; SCH=st['SCH']; c=B['c']; CR=B['CR']; CC=B['CC']; per2=dict(zip(CR.cid,CR.per))
arm={per2.get(x) for x in c[c.tid=='6'].cid}|set(CC[(CC.tid=='6')&CC.per.notna()].per); arm={x for x in arm if x==x and x is not None}
sig=lambda x:1/(1+np.exp(-x)); _n=D[D.yr==2026]; CUT=_n.groupby('pos').cutp.first(); SG=_n.groupby('pos').sgp.first(); out={}
mix=lambda m,t:(1-BLEND)*m[1].predict(t)+BLEND*gb_predict(m[4],t)
def sc(X,M):
    o=[]
    for p in 'FD':
        t=X[X.pos==p]; a,b=st['calI'][p]; li=a+b*mix(M[p],t); lp=st['calP'][0]+st['calP'][1]*lp_raw(M[p],t); o.append(pd.Series(sig(lp)*norm.sf((CUT[p]-li)/SG[p]),index=t.index))
    return pd.concat(o)
X=D[(D.yr==2026)&D.li.notna()&(D.tg>=10)]; v0=sc(X,train(D,2026)); v1=sc(X,train(D,2026,drop=list(arm)))
r0,r1=v0.rank(pct=True)*100,v1.rank(pct=True)*100; am=X.commit.eq('6'); d=(r1-r0)
print('Army commits: mean change in rank when Army is removed',round(d[am].mean(),2),'max',round(d[am].abs().max(),2),'| everyone else',round(d[~am].mean(),2),round(d[~am].abs().max(),2))
# residuals for Army recruits from a model that never saw an Army player
h=okI(D[D.yr.between(2018,2025)&D.li.notna()]).copy(); rs=[]
for y in range(2018,2026):
    M=train(D,y,drop=list(arm))
    for p in 'FD': t=h[(h.yr==y)&(h.pos==p)&(h.ftid=='6')]; a,b=st['calI'][p]; rs.append(t.z-(a+b*mix(M[p],t))) if len(t) else None
rs=pd.concat(rs); h['e']=h.z-h.li; print('Army gap, normal model',round(h[h.ftid=='6'].e.mean(),3),'never saw Army',round(rs.mean(),3))
mu=h.e.mean(); g=h.groupby('ftid').e.agg(['size','mean','std']); g=g[g['size']>=5]; g['se']=h.e.std()/np.sqrt(g['size']); g['gap']=g['mean']-mu
tau2=max(0,np.average((g.gap**2-g.se**2),weights=g['size'])); g['sh']=g.gap*tau2/(tau2+g.se**2); g['s']=g.index.map(SCH); g['lo']=g.gap-1.96*g.se; g['hi']=g.gap+1.96*g.se
print('overall mean',round(mu,3),'between-school sd',round(tau2**.5,3),'schools',len(g),'clear of zero',int(((g.lo>0)|(g.hi<0)).sum()),'expected by luck',round(.05*len(g),1)); print(g.sort_values('gap',ascending=False)[['s','size','gap','lo','hi','sh']].round(2).to_string())
json.dump(dict(chg=float(d[am].mean()),mx=float(d[am].abs().max()),oth=float(d[~am].abs().max()),gap=float(h[h.ftid=='6'].e.mean()),blind=float(rs.mean()),mu=float(mu),tau=float(tau2**.5),clear=int(((g.lo>0)|(g.hi<0)).sum()),n=len(g)),open('data/bias.json','w',encoding='utf-8'))
