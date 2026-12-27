"""Two-stage projection. P: does he reach Division I. I: how good is he once there. Both are transparent linear models on engineered features."""
import numpy as np,pandas as pd
from sklearn.linear_model import RidgeCV,LogisticRegression
from features import *
GROUPS={'ev':['r_ev'],'pp':['r_pp'],'fin':['fin','luck','shr'],'age':['agec','age_r'],'team':['gd','gd_r'],'twoway':['rpm'],'size':['htc','bulk'],'growth':['prevd','dp','yrs1'],'use':['use'],'pim':['pimr'],'league':['l_'+l for l in LG[1:]]+['chl_us']}
F=[x for g in GROUPS.values() for x in g]; GI=np.array([i for i,g in enumerate(GROUPS.values()) for _ in g])
def design(X):
    D=X.copy(); mu={'F':.21,'D':.13}; D['rc']=D.r-D.pos.map(mu)
    D['agec']=D.age-19; D['age_r']=D.agec*D.rc*5; D['gd_r']=D.gd*D.rc*5
    D['htc']=D.ht-D.pos.map({'F':71.8,'D':73}); D['bulk']=D.bulk/10
    D['prevd']=np.where(D.hp,D.prev-D.pos.map(mu)*.85,0); D['yrs1']=D.yrs-1
    for l in LG[1:]: D['l_'+l]=(D.lg==l).astype(float)
    D['chl_us']=(D.lg.isin(['ohl','whl','lhjmq'])&(D.nat0=='US')).astype(float)
    return D
class Stage:
    def __init__(s,kind): s.kind=kind
    def fit(s,D,y,w=None):
        Z=D[F].values.astype(float); s.m=Z.mean(0); s.s=np.where(Z.std(0)<1e-6,1,Z.std(0)); Z=(Z-s.m)/s.s
        if s.kind=='P': m=LogisticRegression(C=.05,max_iter=2000).fit(Z,y,w); s.c=m.coef_[0]; s.b=m.intercept_[0]
        else: m=RidgeCV(alphas=[10,30,60,100,200,400]).fit(Z,y,w); s.c=m.coef_; s.b=m.intercept_; s.alpha=m.alpha_
        return s
    def parts(s,D):
        Z=(D[F].values.astype(float)-s.m)/s.s*s.c
        return np.stack([Z[:,GI==i].sum(1) for i in range(len(GROUPS))],1)
    def predict(s,D): return s.b+s.parts(D).sum(1)
def build():
    A,CS,CG,CR,CC,T=load(); R,c=college_impact(CS,CR)
    gt=CS.groupby(['yr','tid']).agg(g=('g','sum'),gp=('gp','max')); gt['gfg']=gt.g/gt.gp; c=c.merge(gt.gfg.reset_index(),on=['yr','tid'])
    X,f,growth,moves,S=snapshots(A,c,CR,T); D=design(X)
    per=dict(zip(CR.cid,CR.per)); R['per']=R.cid.map(per); Rp=R[R.per.notna()].sort_values('cgp').drop_duplicates('per',keep='last').set_index('per')
    D['cfirst']=D.per.map(Rp['first']); D['z']=D.per.map(Rp.z); D['imp']=D.per.map(Rp.imp); D['cexp']=D.per.map(Rp.exp)
    com=CC[CC.per.notna()].drop_duplicates('per').set_index('per'); D['commit']=D.per.map(com.tid); D['commit_cl']=D.per.map(com.cl)
    D=D[~(D.cfirst<=D.yr)]                       # drop junior rows from players already in college
    D['d1']=(D.cfirst.notna()|D.commit.notna()).astype(int)
    last=D.groupby('per').yr.transform('max')==D.yr; D['lastjr']=last&D.cfirst.notna()&(D.cfirst-D.yr<=2)
    return dict(D=D,R=R,c=c,A=A,S=S,CR=CR,CC=CC,CG=CG,T=T,f=f,growth=growth,moves=moves)
CHL=['ohl','whl','lhjmq']
def okP(D): return D[(D.age.between(15.5,21.3))&~(D.lg.isin(CHL)&(D.yr<2024))&(D.tg>=10)]
def okI(D): return D[D.lastjr&(D.cexp>=14)&(D.tg>=10)]
REC=.75
def train(D,yr=None,drop=None,rec=REC):
    """yr: walk-forward. Only junior seasons before yr are used for training."""
    P,I=okP(D),okI(D); P=P[P.lg!='ncdc']   # NCDC rows exist only for players who reached D1
    if yr: P,I=P[P.yr<yr],I[I.yr<yr]
    else: P=P[P.yr<=2024]
    # Anyone still playing junior hockey that season is left out. His outcome isn't known yet, and using his own earlier year would leak it into the test.
    end=D.groupby('per').yr.max(); P=P[P.per.map(end)<(yr or D.yr.max())]
    assert not len(I[I.per.map(end)>=yr]) if yr else True
    if drop is not None: P,I=P[~P.per.isin(drop)],I[~I.per.isin(drop)]
    top=P.yr.max(); M={}
    for p in 'FD':
        a=P[P.pos==p]; b=I[I.pos==p]
        M[p]=(Stage('P').fit(a,a.d1,rec**(top-a.yr)),Stage('I').fit(b,b.z,np.sqrt(b.cexp.clip(0,120))*rec**(top-b.yr)),len(a),len(b),fit_gb(b),fit_gbP(a,rec**(top-a.yr)))
    return M

BLEND=.5
def fit_gb(b):
    """Second half of the college projection: a small machine learning model that can pick up combinations. Tested on held-out classes, the 50/50 blend beat either half alone."""
    import lightgbm as lgb
    w=np.sqrt(b.cexp.clip(0,120))*REC**(b.yr.max()-b.yr)
    return [lgb.LGBMRegressor(n_estimators=220,learning_rate=.025,num_leaves=7,min_child_samples=40,subsample=.7,subsample_freq=1,colsample_bytree=.5,reg_lambda=5,verbose=-1,random_state=i,deterministic=True,force_row_wise=True,num_threads=2).fit(b[F],b.z,w) for i in range(4)]
BLENDP=.5
def fit_gbP(a,w):
    """Same idea for the makes-Division-I step. It helped most in the USHL."""
    import lightgbm as lgb
    return [lgb.LGBMClassifier(n_estimators=250,learning_rate=.03,num_leaves=8,min_child_samples=60,subsample=.7,subsample_freq=1,colsample_bytree=.5,reg_lambda=5,verbose=-1,random_state=i,deterministic=True,force_row_wise=True,num_threads=2).fit(a[F],a.d1,w) for i in range(4)]
def gbP_predict(ms,X): return np.mean([m.predict(X[F],raw_score=True) for m in ms],0)
def lp_raw(m,X): return (1-BLENDP)*m[0].predict(X)+BLENDP*gbP_predict(m[5],X)
def gb_predict(ms,X): return np.mean([m.predict(X[F]) for m in ms],0)
