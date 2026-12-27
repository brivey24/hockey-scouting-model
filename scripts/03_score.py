"""Score every American junior season with a model that never saw that season, measure accuracy, write site/data.json."""
import sys,json; sys.path.insert(0,'scripts')
from model import *; from scipy.stats import norm,spearmanr; from sklearn.metrics import roc_auc_score,brier_score_loss; import datetime as dt,warnings; warnings.filterwarnings('ignore')
B=build(); D=B['D'].reset_index(drop=True); R=B['R']; CR=B['CR'];CC=B['CC'];c=B['c'];A=B['A']; ARMY='6'
SCH={t.split('/')[1]:t.split('/')[0].replace('-',' ') for t in open('scripts/schools.txt',encoding='utf-8').read().split()}
fix={'St Lawrence':'St. Lawrence','St Cloud State':'St. Cloud State','St Thomas':'St. Thomas','Mass Lowell':'UMass Lowell','Minnesota Duluth':'Minnesota Duluth','Massachusetts':'UMass','Connecticut':'UConn','Lake Superior':'Lake Superior State'}; SCH={k:fix.get(v,v) for k,v in SCH.items()}
G=list(GROUPS); CUT={p:R[(R.p==p)&(R.exp>=14)].z.quantile(.6) for p in 'FD'}
sig=lambda x:1/(1+np.exp(-x))
# early college scoring = first two college seasons
e2=c.merge(R[['cid','first']],on='cid'); e2=e2[e2.yr<=e2['first']+1].groupby('cid')[['pts','gp']].sum(); e2=e2[e2.gp>=12]; e2['ppg2']=e2.pts/e2.gp
per2=dict(zip(CR.cid,CR.per)); q=e2.copy(); q['per']=q.index.map(per2); D['ppg2']=D.per.map(q.dropna().drop_duplicates('per').set_index('per').ppg2)
ftid=c.sort_values('yr').drop_duplicates('cid').assign(per=lambda x:x.cid.map(per2)).dropna(subset=['per']).drop_duplicates('per').set_index('per').tid; D['ftid']=D.per.map(ftid)
# ---- walk-forward scoring
hold=[];parts={}
calI={'F':(.0,.9),'D':(.0,.9)}; calP=(-.25,1.05); H=[];HP=[]
def apply(M,X,ci,cp):
    out=[]
    for p in 'FD':
        t=X[X.pos==p]; 
        if not len(t): continue
        P_,I_=M[p][0],M[p][1]
        a,b=ci[p]; pp=P_.parts(t)*cp[1]*(1-BLENDP); gp=gbP_predict(M[p][5],t); ii=I_.parts(t)*b*(1-BLEND); gx=gb_predict(M[p][4],t)
        o=pd.DataFrame(np.hstack([pp,ii]),index=t.index,columns=['P_'+g for g in G]+['I_'+g for g in G]); o['bP']=cp[0]+cp[1]*((1-BLENDP)*P_.b+BLENDP*gp); o['bI']=a+b*((1-BLEND)*I_.b+BLEND*gx); o['g0']=gx; o['lin']=a+b*I_.b+I_.parts(t).sum(1)*b; out.append(o)
    o=pd.concat(out); o['lp']=o.bP+o[['P_'+g for g in G]].sum(1); o['li']=o.bI+o[['I_'+g for g in G]].sum(1); return o
FIRST=2018; res=[];SG={'F':.51,'D':.49}; PM={}
for y in range(FIRST,2027):
    M=train(D,y)
    if H:   # calibrate only on earlier held-out seasons
        h=pd.concat(H)
        for p in 'FD':
            z=h[h.pos==p]; k=.5**(y-1-z.yr); n=k.sum()**2/(k**2).sum(); b,a=np.polyfit(z.li0,z.z,1,w=np.sqrt(k)); w=n/(n+40); calI[p]=(w*a,w*b+(1-w)*.9)
        hp=pd.concat(HP); m=LogisticRegression(C=1e3).fit(hp[['lp0']],hp.d1); w=len(hp)/(len(hp)+800); calP=(w*m.intercept_[0]+(1-w)*-.25,w*m.coef_[0][0]+(1-w)*1.05)
    X=D[(D.yr==y)]; o=apply(M,X,calI,calP); raw=apply(M,X,{'F':(0,1),'D':(0,1)},(0,1)); res.append(o)
    t=okI(X).copy(); t['li0']=raw.li.reindex(t.index); H.append(t[['pos','li0','z','yr']]) if y<=2025 else None
    if y<=2024: t=okP(X); t=t[~t.lg.isin(CHL)].copy(); t['lp0']=raw.lp.reindex(t.index); HP.append(t[['lp0','d1']])
print('calibration',calI,calP)
S_=pd.concat(res); D=D.join(S_); D.loc[(D.lg=='nahl')&(D.yr==2020),['li','lp','lin','g0']]=np.nan   # no earlier NAHL season to learn from
h=okI(D[D.yr.between(FIRST,2025)&D.li.notna()]).copy(); h['e']=h.z-h.li; SG=h.groupby('pos').e.std().to_dict()
D['cut']=D.pos.map(CUT)
# honest odds: for each season, learn from earlier held-out seasons how often a given projection really became a good player
from scipy.optimize import minimize
D['cutp']=np.nan; D['sgp']=np.nan; h['hit']=(h.z>=h.pos.map(CUT)).astype(float)
for y in range(FIRST,2027):
    for p in 'FD':
        q=h[(h.pos==p)&(h.yr<y)]; k=.7**(y-1-q.yr.values); x_=q.li.values; y_=q.hit.values
        nll=lambda v:-(k*np.log(np.clip(np.where(y_>0,norm.sf((v[0]-x_)/np.exp(v[1])),norm.cdf((v[0]-x_)/np.exp(v[1]))),1e-6,1))).sum()+25*(v[0]-CUT[p])**2+25*(v[1]-np.log(.55))**2
        v=minimize(nll,[CUT[p],np.log(.55)],method='Nelder-Mead').x if len(q)>40 else [CUT[p],np.log(.55)]
        i=(D.yr==y)&(D.pos==p); D.loc[i,'cutp']=v[0]; D.loc[i,'sgp']=np.exp(v[1])
        if y==2026: CUTP=dict(globals().get('CUTP',{}),**{p:float(v[0])}); SGP=dict(globals().get('SGP',{}),**{p:float(np.exp(v[1]))})
print('line and spread for the odds',CUTP,SGP,'true line',CUT,'raw spread',SG)
D['sg']=D.sgp; D['bl1']=norm.sf((D.cutp-D.li)/D.sgp); D['pd1']=sig(D.lp); D['V']=D.pd1*D.bl1
# points per game from projected impact
h=okI(D[D.yr.between(FIRST,2025)&D.li.notna()]).copy(); PPG={}
for p in 'FD':
    z=h[(h.pos==p)&h.ppg2.notna()]; k=np.polyfit(z.li,z.ppg2,2); PPG[p]=[float(v) for v in k]
D['pj']=[max(.02,np.polyval(PPG[p],l)) if l==l else np.nan for p,l in zip(D.pos,D.li)]
D['conf']=np.where(D.bl1>=.6,'Yes',np.where(D.bl1<.35,'No','Toss-up'))
# ---- accuracy report, all on held-out seasons
h=okI(D[D.yr.between(FIRST,2025)&D.li.notna()]).copy(); h['e']=h.z-h.li; h['hit']=h.z>=h.cut
def conc(a,b,n=200000,rng=np.random.default_rng(0)):
    a,b=np.asarray(a),np.asarray(b); i,j=rng.integers(0,len(a),(2,n)); k=(b[i]!=b[j])&(a[i]!=a[j]); return float(np.mean((a[i]>a[j])[k]==(b[i]>b[j])[k]))
def big(a,b,n=300000,rng=np.random.default_rng(1)):
    a,b=np.asarray(a),np.asarray(b); i,j=rng.integers(0,len(a),(2,n)); k=np.abs(b[i]-b[j])>=30; return float(np.mean((a[i]>a[j])[k]==(b[i]>b[j])[k]))
h['rawp']=h.pts/h.gp
def rep(q): 
    z=q[q.ppg2.notna()]; er=(z.ppg2-z.pj)
    return dict(n=len(q),r=round(float(spearmanr(q.li,q.z)[0]),3),raw=round(float(spearmanr(q.rawp,q.z)[0]),3),pair=round(np.mean([conc(q[q.pos==p].li,q[q.pos==p].z) for p in q.pos.unique()]),3),mae=round(float(er.abs().mean()),3),in10=round(float((er.abs()<=.1).mean()),3),in20=round(float((er.abs()<=.2).mean()),3))
rnge={}
for p in 'FD':
    z=h[(h.pos==p)&h.ppg2.notna()]; rel=(z.ppg2-z.pj)/(z.pj+.12); rnge[p]=[float(rel.quantile(.1)),float(rel.quantile(.9))]
D['lo']=[max(0,a+rnge[p][0]*(a+.12)) for a,p in zip(D.pj,D.pos)]; D['hi']=[a+rnge[p][1]*(a+.12) for a,p in zip(D.pj,D.pos)]
# range check done honestly: band set on 2021-23, tested on 2024-25
cov=[]
for p in 'FD':
    z=h[(h.pos==p)&h.ppg2.notna()]; rel=(z.ppg2-z.pj)/(z.pj+.12); a=rel[z.yr<=2022]; b=rel[z.yr>=2023]; cov.append(((b>=a.quantile(.1))&(b<=a.quantile(.9))))
ACC={'all':rep(h),'pos':{p:rep(h[h.pos==p]) for p in 'FD'},'yr':{str(y):rep(h[h.yr==y]) for y in range(FIRST,2026)},'lg':{l:rep(h[h.lg==l]) for l in LG if (h.lg==l).sum()>=30},'conf':{k:rep(h[h.conf==k]) for k in('Yes','Toss-up','No')},'us':rep(h[h.nat=='US']),'cov80':round(float(pd.concat(cov).mean()),3)}
z=h[h.ppg2.notna()]; ACC['mae_base']=round(float(np.mean([ (z[z.pos==p].ppg2-z[z.pos==p].ppg2.mean()).abs().mean() for p in 'FD'])),3)
ACC['big']=round(np.mean([big(h[h.pos==p].li,h[h.pos==p].imp) for p in 'FD']),3)
bins=[0,.15,.25,.35,.45,.6,.75,1.01]; h['q']=pd.cut(h.bl1,bins,right=False)
ACC['cal']=[dict(lo=bins[i],hi=min(1,bins[i+1]),n=int(g.size),pred=round(float(d.bl1.mean()),3),act=round(float(d.hit.mean()),3)) for i,(k,d) in enumerate(h.groupby('q',observed=False)) for g in [d.bl1] if len(d)]
ACC['base_hit']=round(float(h.hit.mean()),3); t=h[h.bl1>=.6]; ACC['top_hit']=[int(len(t)),round(float(t.hit.mean()),3)]; t=h[h.bl1<.25]; ACC['low_hit']=[int(len(t)),round(float(t.hit.mean()),3)]
t=h.sort_values('bl1',ascending=False).groupby('yr').head(25); ACC['top25']=[int(len(t)),round(float(t.hit.mean()),3)]
p=okP(D[D.yr.between(FIRST,2024)&D.lp.notna()]); p=p[~p.lg.isin(CHL)]
ACC['d1']=dict(n=len(p),rate=round(float(p.d1.mean()),3),auc=round(roc_auc_score(p.d1,p.pd1),3),raw=round(roc_auc_score(p.d1,p.pts/p.gp),3),acc=round(float(((p.pd1>=.5)==p.d1).mean()),3))
bb=[0,.1,.25,.4,.6,.8,1.01]; p=p.assign(q=pd.cut(p.pd1,bb,right=False)); ACC['d1cal']=[dict(lo=bb[i],hi=min(1,bb[i+1]),n=len(d),pred=round(float(d.pd1.mean()),3),act=round(float(d.d1.mean()),3)) for i,(k,d) in enumerate(p.groupby('q',observed=False))]
print(json.dumps(ACC,indent=0)[:6000])
# team strength question
ACC['team']=[dict(q=i+1,n=len(d),gd=round(float(d.gd.mean()),2),ppg=round(float(d.rawp.mean()),3),e=round(float(d.e.mean()),3)) for i,(k,d) in enumerate(h.groupby(pd.qcut(h.gd,4)))]; print(ACC['team'])
# ---------- second opinions: two unrelated models, also trained only on earlier seasons
from sklearn.neighbors import NearestNeighbors
KF=['r_ev','r_pp','fin','agec','rpm','htc','gd','prevd','lgs']; KW=np.array([3,2,.6,1,.6,.5,.4,.8,1.5]); D['lgs']=D.L*2; D['o1']=np.nan; D['o2']=np.nan
for y in range(FIRST,2027):
    for p in 'FD':
        a_=okI(D); tr=a_[(a_.yr<y)&(a_.pos==p)]; X=(D.yr==y)&(D.pos==p)&D.li.notna(); te=D[X]
        D.loc[X,'o1']=norm.sf((te.cutp-(2*te.li-te.lin))/te.sgp)   # the pattern finder alone, on the same corrected scale
        mu,sd=tr[KF].mean(),tr[KF].std().replace(0,1).fillna(1); nn=NearestNeighbors(n_neighbors=30).fit(((tr[KF]-mu)/sd*KW).values); ix=nn.kneighbors(((te[KF]-mu)/sd*KW).values)[1]
        D.loc[X,'o2']=(tr.z.values>=CUT[p]).astype(float)[ix].mean(1)
h=okI(D[D.yr.between(FIRST,2025)&D.li.notna()]).copy(); h['hit']=h.z>=h.cut; Y=h[h.bl1>=.6]; N=h[h.bl1<.35]
yv=(Y.o1>=.6)&(Y.o2>=.55); nv=(N.o1<.35)&(N.o2<.35); nb=(N.o1>=.35)&(N.o2>=.35)
c2=c.assign(per=c.cid.map(per2)).dropna(subset=['per']).sort_values('yr'); fr=c2.drop_duplicates('per').set_index('per'); lt=c2[c2.yr>c2.per.map(fr.yr)].groupby('per').apply(lambda d:np.average(d.z,weights=d.tgm),include_groups=False)
q=c2.groupby('per').agg(g=('gp','sum'),t=('tgm','sum')); sh=Y.per.map(q.g)/Y.per.map(q.t); fz,lz=Y.per.map(fr.z),Y.per.map(lt); ok=lz.notna()
f2=lambda x:[int(len(x)),round(float(x.mean()),3)]
ACC['catch']=dict(yes_agree=f2(Y[yv].hit),yes_split=f2(Y[~yv].hit),no_agree=f2(N[nv].hit),no_split=f2(N[~nv].hit),no_both=f2(N[nb].hit),miss_out=round(float((sh[~Y.hit]<.7).mean()),3),hit_out=round(float((sh[Y.hit]<.7).mean()),3),misses=int((~Y.hit).sum()),fr_good=f2((lz>=Y.cut)[ok&(fz>=0)]),fr_bad=f2((lz>=Y.cut)[ok&(fz<0)]))
print('catch',ACC['catch'])
json.dump(dict(ACC=ACC,CUT=CUTP,SG=SGP,PPG=PPG,RNG=rnge,f=B['f']),open('data/accuracy.json','w',encoding='utf-8'),default=float,indent=1)
D.to_pickle('data/scored.pkl'); json.dump(dict(ACC=ACC,CUT=CUTP,SG=SGP,PPG=PPG,RNG=rnge,f=B['f']),open('data/accuracy.json','w',encoding='utf-8'),default=float,indent=1)
import pickle; pickle.dump(dict(B=B,SCH=SCH,calI=calI,calP=calP,CONF_F=__import__('features').CONF_F),open('data/state.pkl','wb'))
