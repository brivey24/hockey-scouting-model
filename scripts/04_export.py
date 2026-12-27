import json
import sys,json,pickle,re; sys.path.insert(0,'scripts')
from model import *; from scipy.stats import norm,spearmanr; from sklearn.linear_model import Ridge; import warnings; warnings.filterwarnings('ignore')
st=pickle.load(open('data/state.pkl','rb')); B=st['B']; import features; features.CONF_F.update(st['CONF_F']); SCH=st['SCH']; D=pd.read_pickle('data/scored.pkl'); J=json.load(open('data/accuracy.json',encoding='utf-8')); ACC=J['ACC']; CR=B['CR'];CC=B['CC'];R=B['R'];c=B['c'];A=B['A'];CG=B['CG']; G=list(GROUPS); ARMY='6'
sig=lambda x:1/(1+np.exp(-x)); per2=dict(zip(CR.cid,CR.per)); nm=dict(zip(CR.cid,CR.name))
home=A[A.home_chn.notna()].drop_duplicates('per').set_index('per').home_chn.to_dict()
# ---------- goalies
CG['sa']=CG.sv+CG.ga; la=CG.groupby('yr').apply(lambda d:d.sv.sum()/d.sa.sum(),include_groups=False); CG['ex']=CG.sv-CG.sa*CG.yr.map(la); CG['tm']=CG.groupby(['yr','tid'])['min'].transform('sum')
g=CG.sort_values('yr').groupby('cid').agg(ex=('ex','sum'),sv=('sv','sum'),sa=('sa','sum'),mi=('min','sum'),tm=('tm','sum'),first=('yr','min'),gp=('gp','sum'),tid=('tid','last')).reset_index()
g['per']=g.cid.map(per2); z=lambda s:(s-s.mean())/s.std(); g['z']=.5*z(g.ex/(g.sa+500))+.5*z(g.mi/g.tm); g['imp']=g.z.rank(pct=True)*100
gp_=g[g.per.notna()].drop_duplicates('per').set_index('per')
K=A[(A.kind=='g')&(A.sa>0)&A.ga.notna()&(A['min']>0)].copy(); K['w']=K.gp
m=K.sort_values('gp').drop_duplicates(['per','yr'],keep='last').set_index(['per','yr'])
t=K.groupby(['per','yr'])[['gp','min','sa','ga','w','l','so']].sum(); m[['tg','tmin','tsa','tga']]=t[['gp','min','sa','ga']]; m=m.reset_index()
ls=K.groupby(['lg','yr']).apply(lambda d:1-d.ga.sum()/d.sa.sum(),include_groups=False).to_dict()
m['sx']=[(1-a/s-ls[(l,y)])*s/(s+500)*100 for a,s,l,y in zip(m.tga,m.tsa.clip(lower=1),m.lg,m.yr)]
m['age']=((pd.to_datetime(m.yr.astype(str)+'-12-31')-pd.to_datetime(m.dob)).dt.days/365.25); m['age']=m.age.fillna(19.3); m['ht']=m.ht.fillna(74)
m['lm']=np.log(m.tmin.clip(lower=60)); m['gd']=m.gd.fillna(0)
for l in LG[1:]: m['l_'+l]=(m.lg==l)*1.
m[['sx','age','ht','lm','gd']]=m[['sx','age','ht','lm','gd']].replace([np.inf,-np.inf],np.nan).fillna({'sx':0,'age':19.3,'ht':74,'lm':6,'gd':0}); m['cf']=m.per.map(gp_['first']); m['z']=m.per.map(gp_.z); m=m[~(m.cf<=m.yr)]
com=CC[CC.per.notna()].drop_duplicates('per').set_index('per'); m['commit']=m.per.map(com.tid); m['commit_cl']=m.per.map(com.cl); m['d1']=(m.cf.notna()|m.commit.notna())*1
FG=['sx','age','ht','lm','gd']+['l_'+l for l in LG[1:]]; m['li']=np.nan;m['lp']=np.nan; ev=[]
for y in range(2018,2027):
    P=m[(m.yr<y)&(m.yr<=2024)&(m.tmin>300)&~(m.lg.isin(CHL)&(m.yr<2024))]; I=m[(m.yr<y)&m.cf.notna()&(m.cf-m.yr<=2)&(m.tmin>300)].sort_values('yr').drop_duplicates('per',keep='last')
    mu,sd=P[FG].mean(),P[FG].std().replace(0,1).fillna(1); X=m.yr==y; Z=lambda q:(q[FG]-mu)/sd
    pm=LogisticRegression(C=.1,max_iter=2000).fit(Z(P),P.d1); im=Ridge(alpha=60).fit(Z(I),I.z)
    m.loc[X,'lp']=pm.decision_function(Z(m[X])); m.loc[X,'li']=im.predict(Z(m[X]))
last=m.cf.notna()&(m.cf-m.yr<=2)&(m.groupby('per').yr.transform('max')==m.yr); e=m[last&m.yr.between(2018,2025)&(m.tmin>300)]
ACC['goalie']=dict(n=len(e),r=round(float(spearmanr(e.li,e.z)[0]),3)); print('goalies',ACC['goalie'])
sgG=float((e.z-e.li).std()); cutG=float(g.z.quantile(.6)); print('sg',sgG,cutG)
# ---------- skater rows
D0=D.copy(); D=D[D.yr>=2018]; keep=D[(D.nat!='INT')&(D.tg>=10)&D.li.notna()].copy(); xkeep=okI(D[(D.nat=='INT')&D.yr.between(2018,2025)&D.li.notna()]).copy()   # international players who went on to D1: used for testing only
sid=sorted(SCH,key=lambda k:SCH[k]); si={k:i for i,k in enumerate(sid)}
tid_last=R.set_index('cid').tid.to_dict(); Rp=R[R.cid.map(per2).notna()].copy(); Rp['per']=Rp.cid.map(per2); Rp=Rp.sort_values('cgp').drop_duplicates('per',keep='last').set_index('per')
f1=lambda v,n=3:None if v is None or v!=v else round(float(v),n)
def town(r):
    h=home.get(r.per); 
    if h: return h
    return (r.town or '')+((', '+r.st) if r.st else '')
def act(p):
    if p not in Rp.index: return None
    q=Rp.loc[p]; return [si[q.tid],int(q['first']),int(q.cgp),int(q.cg),int(q.ca),round(float(q.imp)) if q.exp>=14 else None]
# ---------- where each stat ranks among every player at his position in that league and season
W0=D[(D.tg>=10)].copy(); g0=W0.groupby(['lg','yr','pos'])
W0['q0']=(W0.g+W0.a)/W0.gp; W0['q1']=W0.g/W0.gp; W0['q2']=W0.a/W0.gp; W0['q3']=(W0.ppg+W0.ppa)/W0.gp; W0['q4']=W0.pm/W0.gp; W0['q5']=np.where(W0.hs,W0.sog/W0.gp,np.nan)
PCT=pd.DataFrame({q:W0.groupby(['lg','yr','pos'])[q].rank(pct=True)*100 for q in['q0','q1','q2','q3','q4','q5','ht','wt']}).clip(1,99).round()
RK=pd.DataFrame({'r':W0.groupby(['lg','yr','pos']).q0.rank(ascending=False,method='min'),'n':W0.groupby(['lg','yr','pos']).q0.transform('size')})
i0=lambda v:None if v!=v else int(v)
rows=[]
def row(r):
    return [int(r.per),r['first']+' '+r['last'],r.pos,r.lg,int(r.yr),r.tname if isinstance(r.tname,str) else r.team,f1(r.age,1),f1(r.ht,1),f1(r.wt,0),town(r),1 if r.nat=='US' else 0,int(r.gp),int(r.g),int(r.a),int(r.ppg+r.ppa),f1(r.pm,0),f1(r.pim,0),f1(r.gd,2),f1(r.r,3),[f1(r['P_'+k]) for k in G],[f1(r['I_'+k]) for k in G],f1(r.bP),f1(r.bI),si[r.commit] if isinstance(r.commit,str) else None,r.commit_cl if isinstance(r.commit_cl,str) else None,act(r.per),int(r.d1),i0(r.sog) if r.hs else None,[i0(v) for v in PCT.loc[r.name]],[int(RK.r[r.name]),int(RK.n[r.name])],[f1(r.o1,2),f1(r.o2,2)],f1(r.li-r.lin,3)]
for _,r in keep.iterrows(): rows.append(row(r))
xrows=[row(r) for _,r in xkeep.iterrows()]
grow=[]
m['sv_']=1-m.tga/m.tsa.clip(lower=1); m['ga_']=m.tga*60/m.tmin
mq=m[m.tmin>=300]; gq=mq.groupby(['lg','yr']); GP_=pd.DataFrame({'sv':gq.sv_.rank(pct=True)*100,'ga':gq.ga_.rank(pct=True,ascending=False)*100,'mi':gq.tmin.rank(pct=True)*100,'ht':gq.ht.rank(pct=True)*100}).clip(1,99).round(); GR=pd.DataFrame({'r':gq.sv_.rank(ascending=False,method='min'),'n':gq.sv_.transform('size')})
mk=m[(m.yr>=2018)&(m.nat!='INT')&(m.tmin>=300)]
for _,r in mk.iterrows():
    a=None
    if r.per in gp_.index: q=gp_.loc[r.per]; a=[si[q.tid],int(q['first']),int(q.gp),round(float(q.sv/q.sa),3) if q.sa>0 else 0,int(q.mi),round(float(q.imp)) if q.mi>200 else None]
    grow.append([int(r.per),r['first']+' '+r['last'],'G',r.lg,int(r.yr),r.tname if isinstance(r.tname,str) else r.team,f1(r.age,1),f1(r.ht,1),f1(r.wt,0),town(r),1 if r.nat=='US' else 0,int(r.gp),round(1-r.tga/r.tsa,3),round(r.tga*60/r.tmin,2),int(r.tmin),None,None,f1(r.gd,2),f1(r.sx,2),None,None,f1(r.lp),f1(r.li),si[r.commit] if isinstance(r.commit,str) else None,r.commit_cl if isinstance(r.commit_cl,str) else None,a,int(r.d1),None,[i0(v) for v in GP_.loc[r.name]],[int(GR.r[r.name]),int(GR.n[r.name])]])
# ---------- comparable past players
W=D[D.lastjr&(D.cexp>=30)&D.li.notna()]; Pc=['I_'+k for k in G if k!='league']+['lp']
comps={}
def comp(r):
    q=W[(W.pos==r.pos)&(W.per!=r.per)]; d=((q[Pc]-r[Pc].astype(float))**2).copy(); d['lp']*=.03; s=(d.sum(1)+ (q.age-r.age)**2*.004+(q.ht-r.ht)**2*.0008+(q.lg!=r.lg)*.004).nsmallest(3); o=[]
    for i in s.index: v=q.loc[i]; z=Rp.loc[v.per]; o.append([v['first']+' '+v['last'],v.lg,int(v.yr),si[z.tid],round(float(z.imp)),round(float(z.cpts/z.cgp),2),str(z.cid)])
    return o
armyc=set(CC[(CC.tid==ARMY)&CC.per.notna()].per)
for _,r in keep[(keep.yr==2026)|keep.per.isin(armyc)].iterrows(): comps[f'{int(r.per)}-{int(r.yr)}']=comp(r)
# ---------- Army: commits and alumni
ac=[]
for r in CC[CC.tid==ARMY].itertuples():
    p=None if r.per!=r.per else int(r.per); f,l=[x.strip() for x in reversed(r.name.split(','))]
    ac.append([p,f'{f} {l}','G' if r.pos=='G' else 'D' if r.pos=='D' else 'F',r.cl,r.last,r.home,r.ht,r.wt])
al=[]; full=pd.read_pickle('data/scored.pkl'); acid=set(c[c.tid==ARMY].cid); aper={per2.get(x) for x in acid if per2.get(x)==per2.get(x) and per2.get(x) is not None}
M0=train(full,None,drop=list(aper)); ci,cp=st['calI'],st['calP']; miss=[]
for x in sorted(acid,key=int):
    p=per2.get(x); q=R[R.cid==x].iloc[0]; cx=c[(c.cid==x)]; base=[re.sub(r' *\(\w\)','',nm.get(x,x)),q.p,int(q['first']),int(q.lasty),int(q.cgp),int(q.cg),int(q.ca),round(float(q.imp)) if q.exp>=14 else None]
    j=full[(full.per==p)&(full.tg>=10)&(q['first']-full.yr<=2)].sort_values('yr') if p==p and p is not None else full[:0]
    if not len(j): miss.append(nm.get(x)); al.append(base+[None]*7+[CR[CR.cid==x]['last'].iloc[0] if (CR.cid==x).any() else '',int(((cx.yr==2026)&(cx.tid==ARMY)).any()),None if q.tid==ARMY else SCH.get(q.tid),x]); continue
    v=j.iloc[-1]
    if v.li==v.li: li,lp=v.li,v.lp
    else:
        a,b=ci[v.pos]; I_=M0[v.pos][1]; P_=M0[v.pos][0]; t=j.iloc[[-1]]; li=a+b*float((1-BLEND)*I_.predict(t)[0]+BLEND*gb_predict(M0[v.pos][4],t)[0]); lp=cp[0]+cp[1]*float(lp_raw(M0[v.pos],t)[0])
    al.append(base+[v.lg,int(v.yr),int(v.gp),int(v.g),int(v.a),f1(li),f1(lp),CR[CR.cid==x]['last'].iloc[0],int(((cx.yr==2026)&(cx.tid==ARMY)).any()),None if q.tid==ARMY else SCH.get(q.tid),x])
print('army skaters',len(al),'no junior stats in these leagues',len(miss))
h=okI(D[D.yr.between(2018,2025)&D.li.notna()]).copy(); h['e']=h.z-h.li; pv=h.groupby('ftid').agg(n=('e','size'),e=('e','mean'),li=('li','mean'),z=('z','mean')).reset_index(); pv=pv[pv.n>=12].sort_values('e',ascending=False); pv['s']=pv.ftid.map(SCH); print(pv.round(2).to_string())
# ---------- Army roster now, with expected scoring rate (last two seasons, pulled toward average)
now=c[(c.tid==ARMY)&(c.yr==2026)]; AR=[]
for v in now.itertuples():
    h2=c[(c.cid==v.cid)&(c.yr>=2025)]; wt=np.where(h2.yr==2026,1,.6); mu=.30 if v.p=='F' else .20
    AR.append([re.sub(r' *\(\w\)','',' '.join(reversed([q.strip() for q in nm.get(v.cid,v.name).split(',')]))),v.p,v.cls,int(v.gp),int(v.g),int(v.a),round(float(((h2.pts_raw*wt).sum()+10*mu)/((h2.gp*wt).sum()+10)),3),v.cid])
print('army roster',len(AR),pd.Series([a[2] for a in AR]).value_counts().to_dict())
# Full Army roster, including players who haven't dressed
RO=[l.rstrip().split('|') for l in open('data/raw/army_roster.txt',encoding='utf-8') if l.strip()]
nn_=lambda t:re.sub(r'[^a-z]','',re.sub(r'\(\w\)','',t).lower()); cidn={nn_(' '.join(reversed([q.strip() for q in n.split(',')]))):k for k,n in zip(CR.cid,CR.name)}
have={nn_(' '.join(reversed([q.strip() for q in a[0].split(',')]))) for a in al}; gl=[];agk=[]; played={nn_(a[0]) for a in AR}
for num_,n_,p_,k_,last_ in RO:
    cid=cidn.get(nn_(n_)); per=per2.get(cid); per=None if per!=per else per
    if p_=='G':
        gl.append([n_,k_,cid]); q=g[g.cid==cid]; jr=m[(m.per==per)&(m.tmin>=300)].sort_values('yr') if per is not None else m[:0]; v=jr.iloc[-1] if len(jr) else None
        agk.append([n_,k_,int(q.gp.iloc[0]) if len(q) else 0,round(float(q.sv.iloc[0]/q.sa.iloc[0]),3) if len(q) and q.sa.iloc[0]>0 else None,round(float(q.imp.iloc[0])) if len(q) and q.mi.iloc[0]>200 else None,v.lg if v is not None else None,int(v.yr) if v is not None else None,int(v.gp) if v is not None else None,round(float(1-v.tga/v.tsa),3) if v is not None else None,f1(v.li) if v is not None and v.li==v.li else None,last_,cid]); continue
    if nn_(n_) in have: continue
    j=full[(full.per==per)&(full.tg>=10)].sort_values('yr') if per is not None else full[:0]; v=j.iloc[-1] if len(j) else None
    al.append([n_,p_,2026,2026,0,0,0,None]+([v.lg,int(v.yr),int(v.gp),int(v.g),int(v.a),f1(v.li),f1(v.lp)] if v is not None and v.li==v.li else [None]*7)+[last_,1,None,cid])
    if nn_(n_) not in played: AR.append([n_,p_,k_,0,0,0,round(float(v.pj),3) if v is not None and v.pj==v.pj else (.2 if p_=='F' else .12),cid])
print('full roster',len(RO),'skaters',len(AR),'missing',[r_[1] for r_ in RO if cidn.get(nn_(r_[1])) is None])
# NAHL's own site flags players as committed even when the school isn't D1 or isn't listed yet
fl={'nahl'+q[1] for q in (l.split('|') for l in open('data/raw/nahl.txt',encoding='utf-8')) if q[0] in('s15192','g15192') and q[9]=='true'}
nc=sorted({int(p) for i,p in zip(A.pid,A.per) if i in fl})
print('goalies',agk,'NAHL committed flags',len(nc))
# expected percentile lookup for a projected z (how the projection maps on the actual college scale)
qz={p:[round(float(v),3) for v in R[(R.p==p)&(R.exp>=14)].z.quantile(np.arange(0,1.001,.01))] for p in 'FD'}; qz['G']=[round(float(v),3) for v in g.z.quantile(np.arange(0,1.001,.01))]
# ---------- every school: current commits (all nationalities) and how past recruits did against projection
from features import CF
pid_=lambda v:None if v is None or v!=v else int(v); pc_=lambda p,z:int(np.clip(np.searchsorted(qz[p],z),1,99)); csl=[]; LT=D[(D.yr>=2025)&(D.tg>=10)&D.li.notna()].sort_values('yr').drop_duplicates('per',keep='last').set_index('per'); GT=m[(m.yr>=2025)&(m.tmin>=300)&m.li.notna()].sort_values('yr').drop_duplicates('per',keep='last').set_index('per')
for r_ in CC.itertuples():
    n_=' '.join(reversed([q.strip() for q in r_.name.split(',')])); p_='G' if r_.pos=='G' else 'D' if r_.pos in('D','LD','RD') else 'F'; v=LT.loc[r_.per] if r_.per in LT.index else GT.loc[r_.per] if r_.per in GT.index else None
    if v is None: csl.append([si[r_.tid],r_.cl,n_,p_,r_.last,None,None,None,None,None,None,pid_(r_.per)]); continue
    G_=r_.per not in LT.index; csl.append([si[r_.tid],r_.cl,n_,'G' if G_ else v.pos,v.lg,int(v.yr),int(v.gp),None if G_ else int(v.g),None if G_ else int(v.a),f1(v.li),f1(v.lp),pid_(r_.per)])
hh=okI(D[D.yr.between(2018,2025)&D.li.notna()]).copy(); hh['pj_']=[pc_(p,z) for p,z in zip(hh.pos,hh.li)]; hh['dl']=hh.imp-hh.pj_; m0=hh.dl.mean(); sd0=hh.dl.std(); tm=[]
for t_,k_ in CF.items():
    q=hh[hh.ftid==t_]; n=len(q); tm.append([si[t_],k_,n]+([round(float(q.pj_.mean()),1),round(float(q.imp.mean()),1),round(float(q.dl.mean()-m0),1),round(float(1.96*sd0/np.sqrt(n)),1)] if n>=5 else [None]*4))
bias=json.load(open('data/bias.json',encoding='utf-8'))
# ---------- scoring only: college points per 35 games against what junior scoring alone predicts (schedule-adjusted, no ice time or plus-minus)
q_=okI(D[D.yr.between(2018,2025)&D.li.notna()]).copy(); cidl=R[R.per.notna()].sort_values('cgp').drop_duplicates('per',keep='last').set_index('per').cid; ap_=c.groupby('cid').agg(ap=('apts','sum'),gp=('gp','sum'))
q_['cid']=q_.per.map(cidl); q_=q_[q_.cid.notna()]; q_['y']=q_.cid.map(ap_.ap/ap_.gp); q_=q_[q_.cid.map(ap_.gp)>=20]
for p_ in 'FD':
    w_=q_[q_.pos==p_]; q_.loc[w_.index,'e']=w_.y-np.polyval(np.polyfit(w_.r,w_.y,1),w_.r)
so_={t:(len(v),float(v.e.mean()*35),float(1.96*q_.e.std()*35/len(v)**.5)) for t,v in q_.groupby('ftid')}
for t_,x_ in zip(CF.keys(),tm): v=so_.get(t_); x_+=[v[0],round(v[1],2),round(v[2],1)] if v and v[0]>=5 else [None]*3
print('scoring only: Army',so_.get(ARMY),'rank',sorted([-v[1] for v in so_.values() if v[0]>=5]).index(-so_[ARMY][1])+1)
# junior team depth this season, to judge role and possible moves
jd={}
for (l_,t_),v in D[(D.yr==2026)&(D.gp>=8)].groupby(['lg','tname']):
    jd[l_+'|'+t_.replace(', ',' ')]=[int(v.tg.max()),f1(v.gd.iloc[0],2)]+[[round(float(a),2) for a in sorted((v[v.pos==p_].pts/v[v.pos==p_].gp),reverse=True)] for p_ in 'FD']
hands={q[0]:q[1:] for q in (l.rstrip('\n').split('|') for l in open('data/raw/army_hands.txt',encoding='utf-8') if '|' in l)}
# ---------- every college player's career, so any name on the site can be opened
yrg=c.groupby(['yr','tid']).gp.max().reset_index(); yrg={f'{int(y)}-{si[t]}':int(n) for y,t,n in zip(yrg.yr,yrg.tid,yrg.gp) if t in si}
crx=CR.drop_duplicates('cid').set_index('cid'); imp=R[R.exp>=14].set_index('cid').imp.to_dict(); gimp={k:v for k,v,mi in zip(g.cid,g.imp,g.mi) if mi>200}
US50=set('AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC'.split())
cpl={}; tx=lambda v:'' if v is None or v!=v else re.sub(r'\s+',' ',str(v)).strip()
def base_(k,p,nme):
    q=crx.loc[k] if k in crx.index else None; per=per2.get(k); hh_=home.get(per) if per==per and per is not None else None
    n_=re.sub(r' *\(\w\)','',' '.join(reversed([v.strip() for v in tx(nm.get(k,nme)).split(',')])))
    return [n_,p,pid_(per),tx(q.ht) if q is not None else '',tx(q.wt) if q is not None else '',tx(q.home) if q is not None else tx(hh_),tx(q['last']) if q is not None else '',None,[],1 if q is not None and str(q.st) in US50 else 0]
for v in c.sort_values('yr').itertuples():
    if v.tid not in si: continue
    if v.cid not in cpl: cpl[v.cid]=base_(v.cid,v.p,v.name); cpl[v.cid][7]=round(float(imp[v.cid])) if v.cid in imp else None
    cpl[v.cid][8].append([int(v.yr),si[v.tid],tx(v.cls),int(v.gp),int(v.g),int(v.a),f1(v.pm,0)])
for v in CG.sort_values('yr').itertuples():
    if v.tid not in si: continue
    if v.cid not in cpl: cpl[v.cid]=base_(v.cid,'G',v.name if hasattr(v,'name') else ''); cpl[v.cid][7]=round(float(gimp[v.cid])) if v.cid in gimp else None
    if cpl[v.cid][1]=='G': cpl[v.cid][8].append([int(v.yr),si[v.tid],tx(getattr(v,'cls','')),int(v.gp),round(float(v.sv/v.sa),3) if v.sa>0 else 0,int(v.min),None])
# junior seasons for people who have no row of their own (international players, and seasons before 2021-22)
hasrow={(q[0],q[4]) for q in rows+grow+xrows}; want={v[2] for v in cpl.values() if v[2] is not None}|{q[-1] for q in csl if q[-1] is not None}
jsn={}
for v in A[A.per.isin(want)].sort_values('yr').itertuples():
    if (int(v.per),int(v.yr)) in hasrow: continue
    t_=v.tname if isinstance(getattr(v,'tname',None),str) else tx(v.team)
    jsn.setdefault(str(int(v.per)),[]).append([int(v.yr),v.lg,t_.replace(', ',' '),int(v.gp)]+([round(float(1-v.ga/v.sa),3) if v.sa and v.sa>0 else 0,None] if v.kind=='g' else [int(v.g),int(v.a)]))
# ---------- how it does on players who are not obvious
def pair(q,c_):
    ok=n=0
    for p in 'FD':
        t=q[q.pos==p]; a_,b_=t[c_].values,t.z.values; d_=a_[:,None]-a_; e_=b_[:,None]-b_; mm=(d_!=0)&(e_!=0); ok+=((d_*e_>0)&mm).sum(); n+=mm.sum()
    return round(float(ok/n),3)
hh['raw']=hh.pts/hh.gp; hh['cf_']=hh.ftid.map(CF); nt=hh.tname.fillna('').str.contains('NTDP|Team USA'); AH=hh[hh.cf_=='AHA'].copy(); tough=[]
for lab,q in(('Everyone',hh),('Without NTDP players',hh[~nt]),('Without NTDP or any other sure thing',hh[~nt&(hh.bl1<.75)]),('USHL, no NTDP',hh[~nt&(hh.lg=='ushl')]),('NAHL',hh[hh.lg=='nahl']),('Went to an AHA school',AH),('NAHL player who went to an AHA school',AH[AH.lg=='nahl'])):
    sd_=np.std([pair(q.sample(len(q),replace=True,random_state=i),'li') for i in range(60 if len(q)<700 else 12)]); tough.append([lab,len(q),pair(q,'li'),pair(q,'raw'),round(float(1.96*sd_),3)])
am=set(c[c.tid.map(CF)=='AHA'].cid); cutA={p:R[R.cid.isin(am)&(R.p==p)&(R.exp>=14)].z.quantile(.6) for p in 'FD'}; AH['good']=AH.z>=AH.pos.map(cutA); AH['q_']=pd.qcut(AH.groupby('pos').li.rank(pct=True),4,labels=False)
ACC['tough']=tough; ACC['all']['pair']=tough[0][2]; ACC['us']['pair']=pair(hh[hh.nat=='US'],'li'); ACC['ahaq']=[[int(len(q)),round(float(q.good.mean()),3)] for _,q in AH.groupby('q_')]; ACC['nont']=round(float(1-nt.mean()),3); print('tough',*tough,ACC['ahaq'],sep='\n')
# ---------- scores saved for "who's rising"
import os,glob
cur={f'{q[0]}-{q[3]}':[q[2],round(q[22]+sum(q[20]),3),round(q[21]+sum(q[19]),3),q[11],q[12],q[13]] for q in rows if q[4]==2026}; cur.update({f'{q[0]}-{q[3]}':['G',q[22],q[21],q[11],None,None] for q in grow if q[4]==2026}); json.dump(cur,open('data/current_scores.json','w'))
sh_={}
for l in open('data/raw/js.txt',encoding='utf-8'):
    q=l.split('|')
    if q[1]=='26' and q[8].strip() in('L','R'): sh_[q[0]+q[2]]=q[8].strip()
shoots={str(int(p)):sh_[i] for i,p in zip(A.pid,A.per) if i in sh_}
asof_=open('data/asof.txt',encoding='utf-8').read().strip(); hs_=sorted(os.path.basename(f)[:-5] for f in glob.glob('data/history/*.json') if os.path.basename(f)[:-5]<asof_); old_=[d for d in hs_ if (pd.Timestamp(asof_)-pd.Timestamp(d)).days>=5]; pick=old_[-1] if old_ else hs_[-1] if hs_ else None
HIST=dict(date=pick,v=json.load(open(f'data/history/{pick}.json'))) if pick else None
from features import CONF_F
for q in rows+grow+xrows:
    if q[3]=='lhjmq': q[5]=q[5].replace(', ',' ')

# ---------- closest past Army recruit: a same-age match on size and how he plays, not on his overall score
idx={a[18]:i for i,a in enumerate(al)}; c2p={x:per2.get(x) for x in acid}
def nearest(k=3):
    A=full[full.tg>=10].copy(); A['ppsh']=(A.r_pp/(A.r_ev+A.r_pp)).fillna(0); A['ast']=A.r-A.r_ng
    # same scale for every feature: how unusual he is among American junior hockey players at his position
    FT=[('ht',1.1),('wt',1.0),('age',1.3),('r',1.8),('r_ng',1.0),('ast',.8),('ppsh',.5),('pimr',.6),('shr',.5),('use',.3)]
    out={}
    for p in 'FD':
        ref=A[(A.pos==p)&(A.yr>=2021)&A.lg.isin(MAIN)]; mu={f:ref[f].mean() for f,_ in FT}; sd={f:ref[f].std() for f,_ in FT}
        rec=[]
        for x,per in c2p.items():
            if per is None or per!=per or al[idx[x]][1]!=p: continue
            first=R[R.cid==x]['first'].iloc[0]
            for v in A[(A.per==per)&(A.pos==p)&(A.yr<first)].itertuples(): rec.append((x,v))
        Z=np.array([[(getattr(v,f)-mu[f])/sd[f] for f,_ in FT] for _,v in rec]); hs=np.array([bool(v.hs) for _,v in rec]); lg=np.array([v.lg for _,v in rec]); w0=np.array([w for _,w in FT]); si_=[f for f,_ in FT].index('shr')
        cur=A[(A.pos==p)&(A.yr==2026)&(A.nat=='US')]
        for v in cur.itertuples():
            z=np.array([(getattr(v,f)-mu[f])/sd[f] for f,_ in FT]); W=np.tile(w0,(len(rec),1)); W[~(hs&bool(v.hs)),si_]=0
            d=np.sqrt((W*np.clip(Z-z,-3,3)**2).sum(1)/W.sum(1))+np.where(lg==v.lg,0,.12); o=[];seen=set()
            for i in np.argsort(d):
                x,q=rec[i]
                if x in leav and x not in seen and q.per!=v.per: seen.add(x); REP[x].append([int(v.per),round(float(d[i]),2),q.lg,int(q.yr),int(q.gp),int(q.g),int(q.a),f1(q.age,1)])
            seen=set()
            for i in np.argsort(d):
                x,q=rec[i]
                if x in seen or q.per==v.per: continue
                seen.add(x); o.append([idx[x],q.lg,int(q.yr),int(q.gp),int(q.g),int(q.a),f1(q.ht,0),f1(q.wt,0),f1(q.age,1),int(q.pim),round(float(d[i]),2)])
                if len(o)==k: break
            out[int(v.per)]=o
    return out
leav={x[7] for x in AR if x[2]=='Jr'}; import collections; REP=collections.defaultdict(list); near=nearest(); rep_={k:sorted(v,key=lambda q:q[1])[:40] for k,v in REP.items()}; _d=sorted(v[0][10] for v in near.values()); near_q=[_d[len(_d)//4],_d[len(_d)*3//4]]; print('closest Army recruit for',len(near),'players; distance quartiles',near_q)

# ---------- points depend on the conference: the same player scores more in Atlantic Hockey than in Hockey East
hp=okI(D[D.yr.between(2018,2025)&D.li.notna()]).copy(); hp=hp[hp.ppg2.notna()]; cfk={k:float(np.exp(-.75*np.log(v))) for k,v in CONF_F.items() if k!='_n'}; hp['f_']=hp.ftid.map(CF).map(cfk).fillna(1); PPGB={}
for p in 'FD':
    q=hp[hp.pos==p]; PPGB[p]=[float(v) for v in np.polyfit(q.li,q.ppg2/q.f_,2)]; a=q[q.ftid.map(CF)=='AHA']; print('AHA points',p,'actual',round(a.ppg2.mean(),3),'old',round(a.pj.mean(),3),'new',round(float((np.polyval(PPGB[p],a.li)*a.f_).mean()),3))


# ---------- find another: for any recent college player, which junior hockey players look like he did at the same age
def find_like(k=20):
    out={}; info={}; posof=R.set_index('cid').p.to_dict()
    recent=set(c[c.yr>=2025].cid)|acid|set(CG[CG.yr>=2025].cid)
    A=full[full.tg>=10].copy(); A['ppsh']=(A.r_pp/(A.r_ev+A.r_pp)).fillna(0); A['ast']=A.r-A.r_ng; A['ppg_']=A.pts/A.gp; A['gpg']=A.g/A.gp; A['apg']=A.a/A.gp; A['pimg']=A.pim/A.gp; A['spg']=np.where(A.hs,A.sog/A.gp,np.nan)
    gk=['lg','yr','pos']; PC=['ppg_','gpg','apg','ppsh','pimg','spg','ht','wt','gd']
    for f in PC: A['q_'+f]=A.groupby(gk)[f].rank(pct=True)*100
    FT=[('ht',1.1),('wt',1.0),('age',1.3),('r',3.0),('r_ng',1.6),('ast',1.3),('ppsh',.5),('pimr',.6),('shr',.5),('use',.3)]; fs=[f for f,_ in FT]; w0=np.array([w for _,w in FT]); ish=fs.index('shr')
    first=R.set_index('cid')['first'].to_dict(); byper={}
    for x in recent:
        p=per2.get(x)
        if p is not None and p==p: byper[p]=x
    for pos in 'FD':
        ref=A[(A.pos==pos)&(A.yr>=2021)&A.lg.isin(MAIN)]; mu=ref[fs].mean().values; sd=ref[fs].std().values
        r=A[(A.pos==pos)&A.per.isin(byper)]; r=r[[v.yr<first.get(byper[v.per],0) for v in r.itertuples()]]
        q=A[(A.pos==pos)&(A.yr==2026)&(A.nat=='US')&A.lg.isin(MAIN)&(A.gp>=8)]; Zq=(q[fs].values-mu)/sd; Zr=(r[fs].values-mu)/sd; hq=q.hs.values.astype(bool); lq=q.lg.values; pq=q.per.values.astype(int)
        best={}
        for i,v in enumerate(r.itertuples()):
            W=np.tile(w0,(len(q),1)); W[~(hq&bool(v.hs)),ish]=0; d=np.sqrt((W*np.clip(Zq-Zr[i],-3,3)**2).sum(1)/W.sum(1))+np.where(lq==v.lg,0,.12); x=byper[v.per]
            best[x]=d if x not in best else np.minimum(best[x]+.0,d)
        for x,d in best.items():
            o=np.argsort(d)[:k]; out[x]=[[int(pq[j]),round(float(d[j]),2)] for j in o]
        for v in r.sort_values(['per','yr']).drop_duplicates('per',keep='last').itertuples():
            info[byper[v.per]]=[v.lg,int(v.yr),int(v.gp),int(v.g),int(v.a),f1(v.age,1),f1(v.ht,0),f1(v.wt,0),int(v.pim),[None if getattr(v,'q_'+f)!=getattr(v,'q_'+f) else int(round(getattr(v,'q_'+f))) for f in PC],pctl_(pos,v.li) if v.li==v.li else None]
    # goalies: save percentage against his league, workload, team, size, age
    M=m[(m.tmin>300)].copy(); GF=[('sx',1.6),('age',1.2),('ht',1.0),('wt_',.7),('lm',.8),('gd',.9)]; M['wt_']=pd.to_numeric(M.wt,errors='coerce').where(lambda x:x.between(140,260)).fillna(185); gf=[f for f,_ in GF]; gw=np.array([w for _,w in GF]); mu=M[M.yr>=2021][gf].mean().values; sd=M[M.yr>=2021][gf].std().values
    M['svp']=1-M.tga/M.tsa; M['wk']=M.tmin
    for f in('svp','wk','ht','wt_','gd'): M['q_'+f]=M.groupby(['lg','yr'])[f].rank(pct=True)*100
    q=M[(M.yr==2026)&M.lg.isin(MAIN)&(M.nat=='US')]; Zq=(q[gf].values-mu)/sd
    for v in M[M.per.isin(byper)].sort_values('yr').itertuples():
        x=byper[v.per]
        if v.yr>=first.get(x,9999) and x in first: continue
        d=np.sqrt((gw*np.clip(Zq-(np.array([getattr(v,f) for f in gf])-mu)/sd,-3,3)**2).sum(1)/gw.sum())+np.where(q.lg.values==v.lg,0,.12); o=np.argsort(d)[:k]
        out[x]=[[int(q.per.values[j]),round(float(d[j]),2)] for j in o]; info[x]=[v.lg,int(v.yr),int(v.tg),round(float(v.svp),3),int(v.tmin),f1(v.age,1),f1(v.ht,0),f1(v.wt_,0),None,[int(round(getattr(v,'q_'+f))) for f in('svp','wk','ht','wt_','gd')],None]
    q_={}
    for p in 'FDG':
        v=[out[x][0][1] for x in out if out[x] and ((p=='G')==(len(info[x][9])==5)) and (p=='G' or posof.get(x)==p)]; q_[p]=[round(float(np.quantile(v,.4)),2),round(float(np.quantile(v,.9)),2)]
    return out,info,q_
_ref={p:np.sort(D0[(D0.pos==p)&D0.lastjr&D0.li.notna()&D0.yr.between(2018,2025)].li.values) for p in 'FD'}
def pctl_(p,l): return int(round(np.searchsorted(_ref[p],l)/len(_ref[p])*100))
# ---------- players who changed leagues this season: every stop, and which team has him now
mv_={l.split('|')[0] for l in open('data/raw/moves.txt',encoding='utf-8') if '|' in l and l[0]!='#'}; A6=A[(A.yr==2026)&(A.gp>0)]; stops={}; undecided=[]
lastc={int(p):l for p,l in zip(CC.per,CC['last']) if p==p and p is not None}
for p_,v in A6[A6.nat!='INT'].groupby('per'):
    if v.lg.nunique()<2: continue
    now_=[q in mv_ for q in v.pid]
    if sum(now_)!=1: undecided.append(' '.join(v.iloc[0][['first','last']])); continue
    stops[str(int(p_))]=[[q.lg,(q.tname if isinstance(q.tname,str) else q.team).replace(', ',' '),int(q.gp)]+([round(float(1-q.ga/q.sa),3) if q.sa and q.sa>0 else 0,None] if q.kind=='g' else [int(q.g),int(q.a)])+[int(n)] for q,n in zip(v.itertuples(),now_)]
print('changed leagues',len(stops),'| check their rosters and add to moves.txt:',undecided)
off__=[int(p) for p in pd.read_pickle('data/not_committed.pkl').query('tid==@ARMY').per if p==p and p is not None]
like,linfo,likeq=find_like(); print('find another',len(like),len(json.dumps(like))//1000,'KB', {nm.get(x,x):(linfo[x],like[x][:3]) for x in like if 'Gadowsky' in str(nm.get(x,'')) or 'JJ' in str(nm.get(x,''))})

# ---------- who Army can realistically get: makes D1 x goes to an Atlantic Hockey level school x above average there
import lightgbm as lgb
def aha_board():
    X=D0.copy(); X['usd']=(X.nat=='US')*1.; X['cf']=X.ftid.map(CF); FF=F+['usd']; h=X[X.lastjr&(X.tg>=10)&X.ftid.notna()&(X.lg!='ncdc')].copy(); h['aha']=(h.cf=='AHA').astype(int)
    r=X[X.lastjr&X.z.notna()&(X.cexp>=14)&(X.cf=='AHA')]; md={p:float(r[r.pos==p].z.median()) for p in 'FD'}
    def pred(y,q):
        a=h[h.yr<y]; w=REC**(y-1-a.yr); mu,sd=a[FF].mean(),a[FF].std().replace(0,1); Z=lambda t:(t[FF]-mu)/sd
        l=LogisticRegression(C=.03,max_iter=3000).fit(Z(a),a.aha,w).decision_function(Z(q)); g=np.mean([lgb.LGBMClassifier(n_estimators=120,learning_rate=.03,num_leaves=6,min_child_samples=60,colsample_bytree=.5,subsample=.7,subsample_freq=1,reg_lambda=5,verbose=-1,random_state=i,num_threads=2,deterministic=True,force_row_wise=True).fit(a[FF],a.aha,w).predict(q[FF],raw_score=True) for i in range(3)],0)
        q=q.copy(); q['pa']=sig((l+g)/2); q['up']=norm.sf((q.pos.map(md)-q.li)/q.sgp); q['v']=q.pd1*q.pa*q.up; return q
    def rows(y): q=X[X.age.between(15.5,21.3)&(X.yr==y)&X.lg.isin(MAIN)&(X.nat=='US')&X.li.notna()&(X.tg>=15)]; return q if y>=2024 else q[~q.lg.isin(CHL)]
    T=[]; C_=[]
    for y in range(2018,2025):
        q=pred(y,rows(y)); w=(q.cf=='AHA')&q.cfirst.notna(); q['a']=w; q['win']=w&(q.z>=q.pos.map(md)); T.append([len(q),int(q.nlargest(50,'v').a.sum()),int(q.nlargest(50,'v').win.sum()),int(q.nlargest(100,'V').a.sum()),int(q.a.sum())])
    for y in range(2018,2026): q=h[(h.yr==y)&h.lg.isin(MAIN)]; q=pred(y,q); C_.append(q[['pa','aha']])
    C_=pd.concat(C_); b=[dict(n=int(len(d)),pred=round(float(d.pa.mean()),3),act=round(float(d.aha.mean()),3)) for _,d in C_.groupby(pd.cut(C_.pa,[0,.1,.2,.3,1]),observed=True)]; T=np.array(T); cur=pred(2026,rows(2026))
    return {int(r.per):[f1(r.pa),f1(r.up),round(float(r.v),4)] for r in cur.itertuples()},dict(years=len(T),aha50=int(T[:,1].sum()),win50=int(T[:,2].sum()),n50=50*len(T),talent100=int(T[:,3].sum()),n100=100*len(T),base=round(float(T[:,4].sum()/T[:,0].sum()),3),cal=b,avg=round(float(h[h.yr>=2018].aha.mean()),3))
aboard,ab_acc=aha_board(); print('Army board',ab_acc)
def sched():
    T,G=[],[]
    if not os.path.exists('data/raw/schedule.txt'): return [T,G]
    for l in open('data/raw/schedule.txt',encoding='utf-8'):
        p=l.rstrip('\n').split('|')
        if p[0]=='t': T.append([*p[1:5],*(float(x) if x else None for x in p[5:7])])
        elif p[0]=='g': G.append([int(p[1]),p[2],int(p[3]),int(p[4])])
    return [T,G]
import os
chem=json.load(open('data/chem.json')) if os.path.exists('data/chem.json') else dict(pairs=[],trios=[],jr=[],grit={},notes=dict(together=[],top9=[]),box={},games=0)
_am=[l.rstrip('\n').split('|') for l in open('data/raw/army_schedule.txt',encoding='utf-8') if l.strip() and l[0]!='#']; armyg=dict(g=[[int(p[0]),p[1],p[2],p[3],p[4],float(p[5]),float(p[6])] for p in _am if p[0]!='maybe'],m=[[int(p[1]),int(p[2]),p[3]] for p in _am if p[0]=='maybe'])
_h=okI(D[D.yr.between(2018,2025)&D.li.notna()]); _l=_h[_h.groupby('pos').li.rank(pct=True)<.5]; _bo=[len(_l),int((_l.imp>=70).sum())]
import base64,glob
logo_=next((f for x in('logo_clear.png','logo.svg','logo.png','logo.webp','logo.jpg') for f in glob.glob('data/'+x)),None); LOGO=None   # optional: a logo file the user puts in the data folder
if logo_ and os.path.getsize(logo_)<400000: LOGO='data:image/'+{'svg':'svg+xml','jpg':'jpeg'}.get(logo_[-3:],logo_.rsplit('.',1)[1])+';base64,'+base64.b64encode(open(logo_,'rb').read()).decode()
elif logo_: print('The logo file is over 400 KB, so it was left out. Save a smaller one.')
# ---------- this week: who committed or decommitted since the last weekly build
os.makedirs('data/history/commits',exist_ok=True); snap={f'{SCH[sid[q[0]]] if isinstance(sid,list) else q[0]}|{q[2]}':[q[2],q[3],q[0],q[1],q[11]] for q in csl}
hc=sorted(os.path.basename(f)[:-5] for f in glob.glob('data/history/commits/*.json')); hc=[d for d in hc if (pd.Timestamp(asof_)-pd.Timestamp(d)).days>=5]; news=dict(since=None,add=[],gone=[],dec=[])
if hc:
    was=json.load(open(f'data/history/commits/{hc[-1]}.json')); a_=[v for k,v in snap.items() if k not in was]; g_=[v for k,v in was.items() if k not in snap]
    # a jump this big means a source changed, not that hundreds of players moved in a week
    if len(a_)+len(g_)<=90: news.update(since=hc[-1],add=a_,gone=g_)
    else: print('CHECK: commitment list changed by',len(a_)+len(g_),'since',hc[-1],'so commitment news was left out')
json.dump(snap,open(f'data/history/commits/{asof_}.json','w'))
import re
byn=collections.defaultdict(set)
for q in rows+grow:
    if q[4]==2026 and q[10]: byn[q[1].lower()].add(q[0])
now_={v[0].lower() for v in snap.values()}
for l in open('data/raw/tracker.txt',encoding='utf-8') if os.path.exists('data/raw/tracker.txt') else []:
    q=l.rstrip('\n').split('|')
    if q[0]!='x' or len(q)<7: continue
    ds=re.findall(r'(\d{1,2})/(\d{1,2})/(\d{2})\b',q[6]); ids=byn.get(q[2].lower(),())
    if not ds or len(ids)!=1 or q[2].lower() in now_: continue
    try: d_=pd.Timestamp(2000+int(ds[-1][2]),int(ds[-1][0]),int(ds[-1][1]))
    except ValueError: continue
    if 0<=(pd.Timestamp(asof_)-d_).days<=75: news['dec'].append([int(next(iter(ids))),max((n for n in SCH.values() if q[4].startswith(n)),key=len,default=q[4]),d_.strftime('%y%m%d')])
news['dec'].sort(key=lambda x:x[2],reverse=True); print('news',{k:len(v) if isinstance(v,list) else v for k,v in news.items()})

# ---------- predictions on the record: saved once a season and never changed, so next year shows what was right and wrong
import hashlib,secrets
from scipy.stats import norm as _nm
season=lambda d:d.year+(d.month>=7); t_=pd.Timestamp(asof_); os.makedirs('data/locked',exist_ok=True); lk=sorted(glob.glob('data/locked/*.json'))
if not any(season(pd.Timestamp(os.path.basename(f)[:-5]))==season(t_) for f in lk) and (t_.month==12 or t_.month<=4):
    Cz={**J['CUT'],'G':cutG}; Sz={**J['SG'],'G':sgG}; vv=lambda p,li,lp:(1/(1+np.exp(-lp)),1-_nm.cdf((Cz[p]-li)/Sz[p])); LL=[(q,q[2],q[22]+sum(q[20]),q[21]+sum(q[19])) for q in rows]+[(q,'G',q[22],q[21]) for q in grow]
    ref_={g:np.sort([np.prod(vv(p,li,lp)) for q,p,li,lp in LL if (p=='G')==g and q[4]>=2021 and q[3] in MAIN]) for g in(True,False)}; done_=set(nc); board_={}
    ok_=[q[0] for q,p,_,_ in LL if p!='G' and q[4]==2026 and q[10] and q[23] is None and q[25] is None and q[0] not in done_ and str(q[0]) in {str(k) for k in aboard} and q[6] is not None and q[6]<21]
    ab_={str(k):v for k,v in aboard.items()}
    for i,p_ in enumerate(sorted(set(ok_),key=lambda x:-ab_[str(x)][2])): board_[p_]=i+1
    L_={}
    for q,p,li,lp in LL:
        if q[4]!=2026 or not q[10]: continue
        a_,b_=vv(p,li,lp); s_=int(max(1,min(99,round(np.searchsorted(ref_[p=='G'],a_*b_,side='right')/len(ref_[p=='G'])*100))))
        if q[0] not in L_ or q[11]>L_[q[0]][7]: L_[q[0]]=[q[0],q[1],p,s_,round(float(a_),3),round(float(b_),3),board_.get(q[0]),q[11],q[23]]
    f_=f'data/locked/{asof_}.json'; json.dump(dict(date=asof_,salt=secrets.token_hex(16),cols='id name pos score makes_d1 good_d1_player army_board_rank games committed_to'.split(),players=list(L_.values())),open(f_,'w')); lk.append(f_); print('locked projections for',len(L_),'players')
lock=None
if lk:
    raw_=open(sorted(lk)[-1],'rb').read(); z_=json.loads(raw_); lock=dict(date=z_['date'],sha=hashlib.sha256(raw_).hexdigest(),p=[[q[0],q[3],q[4],q[5],q[6],q[8]] for q in z_['players']])
out=dict(logo=LOGO,news=news,lock=lock,demo=os.path.exists('data/raw/DEMO'),stops=stops,left=off__,likeq=likeq,bo=_bo,like=like,linf=linfo,am=armyg,ab=aboard,aba=ab_acc,rep=rep_,ppgb=PPGB,cfk=cfk,near=near,nearq=near_q,chem=chem,sc=sched(),conf=CONF_F,asof=open('data/asof.txt',encoding='utf-8').read().strip(),hist=HIST,cpl=cpl,jsn=jsn,yrg=yrg,jd=jd,hands=hands,shoots=shoots,groups=G,sch=[SCH[k] for k in sid],army=si[ARMY],rows=rows,xrows=xrows,grows=grow,comps=comps,ac=ac,al=al,ar=AR,gl=gl,nc=nc,agk=agk,csl=csl,tm=tm,bias=bias,prog=[[r.s,int(r.n),f1(r.e),f1(r.li),f1(r.z)] for r in pv.itertuples()],acc=ACC,cut={**J['CUT'],'G':cutG},sg={**J['SG'],'G':sgG},ppg=J['PPG'],rng=J['RNG'],lgf=J['f'],qz=qz,
 counts=dict(jr=int(len(A)),col=int(len(c)+len(CG)),link=int(CR[CR.cid.isin(c.cid)].per.notna().sum()),comm=int(len(CC))))
txt=json.dumps(out,separators=(',',':'),default=float); assert 'NaN' not in txt and 'Infinity' not in txt; open('site/data.json','w',encoding='utf-8').write(txt); import os; print(len(rows),len(grow),os.path.getsize('site/data.json'))
