"""Shared feature engineering: league translation, era adjustment, college impact outcome."""
import numpy as np,pandas as pd,collections
LG=['ushl','nahl','bchl','ohl','whl','lhjmq','ajhl','ojhl','cchl','sjhl','mjhl','ncdc']
MAIN=LG[:6]   # leagues still being recruited from; the others are kept for past players
def load():
    return [pd.read_pickle(f'data/{n}.pkl') for n in('junior','college','college_g','roster','commits','teams')]
CONF={'HEA':'9 10 17 25 26 27 29 38 41 46 55','B1G':'31 32 34 43 44 60 58','NCHC':'61 16 20 30 36 37 40 52 57','ECAC':'12 14 15 18 19 22 45 47 48 53 54 59','CCHA':'2 64 7 11 21 24 33 35 42 63','AHA':'5 28 6 1 8 13 23 39 49 50 51','IND':'4 3 433 62 422'}
CF={t:k for k,v in CONF.items() for t in v.split()}
CONF_F={}
def conf_strength(c):
    """Conference difficulty from players who transferred: how did the same player's scoring change?"""
    a=c[c.gp>=10][['cid','yr','tid','gp','pts','cl']].copy(); a['k']=a.tid.map(CF); n=a.assign(yr=a.yr-1); m=a.merge(n,on=['cid','yr'],suffixes=('','2'))
    K=list(CONF); d=np.log((m.pts2+3)/(m.gp2+8))-np.log((m.pts+3)/(m.gp+8)); w=np.sqrt(1/(1/m.gp+1/m.gp2)).values
    X=np.zeros((len(m),len(K)+1)); X[:,-1]=1
    for i,(u,v) in enumerate(zip(m.k,m.k2)): X[i,K.index(v)]+=1; X[i,K.index(u)]-=1
    X=X*w[:,None]; X=np.vstack([X,np.eye(len(K)+1)[:-1]*12]); y=np.append(d*w,np.zeros(len(K)))
    b=np.linalg.lstsq(X,y,rcond=None)[0][:-1]; wt=c.groupby(c.tid.map(CF)).gp.sum()[K].values; b=b-np.average(b,weights=wt)
    CONF_F.update({k:float(np.exp(-v)) for k,v in zip(K,b)}); return CONF_F,int((m.k!=m.k2).sum())
def college_impact(CS,CR):
    """Per player: how good he was in college vs others of the same position, class and season."""
    c=CS.copy(); pos=dict(zip(CR.cid,CR.pos)); c['p']=[('D' if p=='D' else 'F') if p else pos.get(i,'F') for p,i in zip(c.pos,c.cid)]
    c=c[(c.pos!='G')&~c.cid.map(pos).eq('G')]
    c['tgm']=c.groupby(['yr','tid']).gp.transform('max')
    c['cl']=c.cls.map({'Fr':1,'So':2,'Jr':3,'Sr':4,'Gr':4}).fillna(4)
    cf,nm=conf_strength(c); c['cfac']=c.tid.map(CF).map(cf); c['pts_raw']=c.pts; c['apts']=c.pts*c.cfac; CONF_F['_n']=nm
    lg=c.groupby(['yr','p']).apply(lambda d:d.apts.sum()/d.gp.sum(),include_groups=False).to_dict()
    c['rate']=[(pt+6*lg[(y,p)]*.7)/(g+6) for pt,g,y,p in zip(c.apts,c.gp,c.yr,c.p)]
    c['share']=(c.gp/c.tgm).clip(0,1)
    tm=c.groupby(['yr','tid']).apply(lambda d:d.pm.sum()/d.gp.sum(),include_groups=False).rename('tpm').reset_index()
    c=c.merge(tm,on=['yr','tid']); c['rpm']=(c.pm-c.gp*c.tpm)/(c.gp+15)
    # z-scores against regulars so the scale is not set by the end of the bench
    reg=c[c.share>=.5]; out=[]
    for (y,p,k),d in c.groupby(['yr','p','cl']):
        r=reg[(reg.yr==y)&(reg.p==p)&(reg.cl==k)]
        z=lambda col:((d[col]-r[col].mean())/r[col].std()).clip(-3,4)
        zr,zp=z('rate'),z('rpm'); zs=((d.share-.75)/.28).clip(-2.7,.9)+np.log(d.cfac)*1.5
        if d.toi.notna().any(): zt=((d.toi-r.toi.mean())/r.toi.std()).clip(-3,3).fillna(zs); tr=.5*zs+.5*zt
        else: tr=zs
        w=(.60,.25,.15) if p=='F' else (.42,.36,.22)
        out.append(pd.Series(w[0]*zr+w[1]*tr+w[2]*zp,index=d.index))
    c['z']=pd.concat(out)
    c=c.sort_values(['yr','cid']).reset_index(drop=True); g=c.groupby('cid'); w=lambda d:np.average(d.z,weights=d.tgm)
    R=pd.DataFrame({'z':g.apply(w,include_groups=False),'cgp':g.gp.sum(),'cpts':g.pts.sum(),'cg':g.g.sum(),'ca':g.a.sum(),'first':g.yr.min(),'lasty':g.yr.max(),'ns':g.yr.nunique(),'exp':g.tgm.sum(),'p':g.p.first(),'tid':g.tid.last()}).reset_index()
    # shrink short careers to the middle
    R['z']=R.z*R.exp/(R.exp+12)
    R['imp']=0.0
    for p in 'FD':
        m=R.p==p; R.loc[m,'imp']=R[m].z.rank(pct=True)*100
    return R,c
def league_strength(S,Cc,per_of):
    """Which league is harder? Solved from every player who changed leagues in back-to-back seasons (college included)."""
    a=S[S.gp>=12][['per','yr','lg','gp','epts','age','pos']].rename(columns={'epts':'pts'})
    b=Cc[Cc.gp>=8].copy(); b['per']=b.cid.map(per_of); b=b[b.per.notna()]
    b=b.assign(lg='ncaa',pos=b.p,epts=b.pts*3.0/b.gfg.clip(lower=.5))[['per','yr','lg','gp','epts','pos']].rename(columns={'epts':'pts'})
    age=a.set_index(['per','yr']).age.to_dict(); b['age']=np.nan
    x=pd.concat([a,b]).sort_values('gp').drop_duplicates(['per','yr'],keep='last')
    n=x.assign(yr=x.yr-1); m=x.merge(n,on=['per','yr'],suffixes=('','2'))
    m['age']=m.age.fillna(20)
    m['d']=np.log((m.pts2+2)/(m.gp2+4))-np.log((m.pts+2)/(m.gp+4)); m['w']=np.sqrt(1/(1/m.gp+1/m.gp2))
    L=LG+['ncaa']; X=np.zeros((len(m),len(L)+2)); 
    for i,(u,v) in enumerate(zip(m.lg,m.lg2)): X[i,L.index(v)]+=1; X[i,L.index(u)]-=1
    X[:,-2]=1; X[:,-1]=m.age-18
    X=np.vstack([X*m.w.values[:,None],np.eye(len(L)+2)[-3:-2]*1e4]); y=np.append(m.d*m.w,0)
    X=np.delete(X,L.index('ncaa'),1)[:-1]; y=y[:-1]
    be=np.linalg.lstsq(X,y,rcond=None)[0]
    # be[l] = log scoring level of league l relative to NCAA => factor to turn junior points into college points
    f={l:float(np.exp(-be[i])) for i,l in enumerate(LG)}
    n=m.groupby(['lg','lg2']).size().unstack(fill_value=0)
    return f,dict(base_growth=float(be[-2]),age_slope=float(be[-1])),n
def snapshots(A,Cc,CR,T):
    """One row per player-season with every feature the model uses."""
    S=A[A.kind=='s'].copy(); S['dob']=pd.to_datetime(S.dob)
    S['age']=(pd.to_datetime(S.yr.astype(str)+'-12-31')-S.dob).dt.days/365.25
    lgf=T.groupby(['lg','yr']).gfg.mean().to_dict(); S['era']=[3.0/lgf[(l,y)] for l,y in zip(S.lg,S.yr)]
    S['gd']=S.gd.fillna(0).clip(-3,3); S['gfg']=S.gfg.fillna(S.lg.map(T.groupby('lg').gfg.mean())); S['tgp']=S.tgp.fillna(60)
    S['pts']=S.g+S.a; S['epts']=S.pts*S.era
    per_of=dict(zip(CR.cid,CR.per))
    f,growth,moves=league_strength(S,Cc,per_of)
    S['L']=S.lg.map(f); k=S.era*S.L
    S['ev']=(S.pts-S.ppg-S.ppa)*k; S['pp']=(S.ppg+S.ppa)*k; S['ng']=S.g*k; S['na']=S.a*k
    sh=S[(S.sog>0)].groupby(['lg','yr','pos']).apply(lambda d:pd.Series({'s':d.sog.sum()/d.gp.sum(),'n':len(d),'pct':d.g.sum()/d.sog.sum()}),include_groups=False).reset_index()
    cov=S.groupby(['lg','yr','pos']).apply(lambda d:(d.sog>0).mean(),include_groups=False).rename('cov').reset_index()
    sh=sh.merge(cov); sh=sh[(sh['cov']>.9)&(sh.s>.7)]
    S=S.merge(sh[['lg','yr','pos','s','pct']],on=['lg','yr','pos'],how='left')
    S['hs']=S.s.notna(); S['shr']=np.where(S.hs,(S.sog+10*S.s)/(S.gp+10)/S.s-1,0)
    S['luck']=np.where(S.hs,(S.g-S.sog*S.pct)/(S.gp+20),0)      # goals above what his shot volume normally yields
    S['main']=S.groupby(['per','yr']).gp.transform('max')==S.gp
    g=S.groupby(['per','yr']); tot=g[['gp','ev','pp','ng','na','pts','g','a','pim']].sum()
    M=S[S.main].sort_values('gp').drop_duplicates(['per','yr'],keep='last').set_index(['per','yr'])
    pm=M.groupby(['pos']).apply(lambda d:pd.Series({c:(tot.loc[d.index,c].sum()/tot.loc[d.index,'gp'].sum()) for c in('ev','pp','ng')}),include_groups=False)
    X=M.copy()
    X['tg']=tot.gp; K=12
    for c in('ev','pp','ng'): X['r_'+c]=(tot[c]+K*X.pos.map(pm[c])*.85)/(tot.gp+K)
    X['r']=X.r_ev+X.r_pp
    X['fin']=X.r_ng-.40*X.r*np.where(X.pos=='D',.62,1)
    has=X.groupby(['lg','yr']).pm.transform(lambda v:(v.fillna(0)!=0).mean()>.3)   # some leagues don't publish plus-minus
    X['rpm']=np.where(has,(X.pm.fillna(0)-X.gp*X.gd*.42)/(X.gp+20),0)
    X['pimr']=np.log1p((X.pim/X.gp).clip(0,6))
    X['use']=(X.gp/X.tgp).clip(0,1)
    X['share']=(X.pts/X.gp)/X.gfg
    X=X.reset_index(); r=X.set_index(['per','yr']).r.to_dict(); a=X.set_index(['per','yr']).tg.to_dict()
    pr=[];
    for p,y,rt in zip(X.per,X.yr,X.r):
        q=[(r[(p,y-i)],a[(p,y-i)]*w) for i,w in((1,1),(2,.5)) if (p,y-i) in r]
        pr.append(sum(u*v for u,v in q)/sum(v for _,v in q) if q else np.nan)
    X['prev']=pr; X['hp']=X.prev.notna()
    X['dp']=np.where(X.hp,(X.r-X.prev*1.18),0)        # growth beyond a normal year
    X['yrs']=X.groupby('per').yr.rank(method='first').clip(1,4)
    X['age']=X.age.fillna(X.groupby(['lg','pos']).age.transform('median')); X['ht']=X.ht.fillna(X.groupby('pos').ht.transform('median')); X['wt']=X.wt.where(X.wt.between(130,260)); X['wt']=X.wt.fillna(X.groupby('pos').wt.transform('median'))
    X['bulk']=X.wt-(X.ht-72)*5.2-186
    return X,f,growth,moves,S
