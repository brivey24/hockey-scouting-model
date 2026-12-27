"""Raw text -> clean tables: junior player-seasons, college seasons, links between them."""
import re,unicodedata,datetime as dt,collections
import pandas as pd,numpy as np
import geonamescache
R='data/raw/'
rd=lambda f:[l.rstrip('\n').split('|') for l in open(R+f+'.txt',encoding='utf-8') if l.strip()]
def norm(s):
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower()
    s=re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?",'',s); return re.sub(r'[^a-z ]','',s.replace('-',' ')).strip()
def split_name(n):
    n=n.strip()
    if ',' in n: l,f=n.split(',',1); return f.strip(),l.strip()
    a=n.split() or ['']; return a[0],' '.join(a[1:]) if len(a)>1 else ''
def ht(s):
    s=re.sub(r'[^\d.]+',' ',s.replace('½','.5')).split()
    if not s: return np.nan
    if len(s)==1:
        m=re.match(r'^([4-7])\.(\d{1,2})$',s[0])
        if m: s=[m[1],m[2] if len(m[2])==2 else m[2]]
        else: return np.nan
    try: v=int(float(s[0]))*12+float(s[1])
    except: return np.nan
    return v if 62<=v<=83 else np.nan
def num(x):
    try: return float(x)
    except: return np.nan
def date(s):
    s=' '.join(s.split())
    for f in('%b %d, %Y','%Y-%m-%d','%m/%d/%Y'):
        try:
            d=dt.datetime.strptime(s,f).date()
            return d if 1987<d.year<2013 else None
        except: pass
STATES=set('AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC'.split())
ST={'Ala':'AL','Alaska':'AK','Ariz':'AZ','Ark':'AR','Calif':'CA','Colo':'CO','Conn':'CT','Del':'DE','Fla':'FL','Ga':'GA','Hawaii':'HI','Idaho':'ID','Ill':'IL','Ind':'IN','Iowa':'IA','Kan':'KS','Ky':'KY','La':'LA','Maine':'ME','Md':'MD','Mass':'MA','Mich':'MI','Minn':'MN','Miss':'MS','Mo':'MO','Mont':'MT','Neb':'NE','Nev':'NV','NH':'NH','NJ':'NJ','NM':'NM','NY':'NY','NC':'NC','ND':'ND','Ohio':'OH','Okla':'OK','Ore':'OR','Pa':'PA','RI':'RI','SC':'SC','SD':'SD','Tenn':'TN','Texas':'TX','Utah':'UT','Vt':'VT','Va':'VA','Wash':'WA','WVa':'WV','Wis':'WI','Wyo':'WY','DC':'DC'}
def chn_us(h):
    t=h.split(',')[-1].replace('.','').replace(' ','')
    return ST.get(t) or (t if t in STATES else None)
gc=geonamescache.GeonamesCache(min_city_population=500) if 'min_city_population' in geonamescache.GeonamesCache.__init__.__code__.co_varnames else geonamescache.GeonamesCache()
us,fo=collections.Counter(),collections.Counter()
for c in gc.get_cities().values():
    k=norm(c['name']); (us if c['countrycode']=='US' else fo)[k]=max((us if c['countrycode']=='US' else fo)[k],c['population'])
def posn(p):
    p=p.upper()
    if 'D' in re.split(r'[^A-Z]',p) or p in('LD','RD','DEFENCE','/DEFENCE') or 'DEFEN' in p: return 'D'
    if 'GOAL' in p or p=='G': return 'G'
    return 'F'
def is_us(hc,bc,prov):
    if prov.strip().upper() in STATES and not re.search('Canada',hc): return True
    if hc: return bool(re.search('United States|USA',hc))
    if prov.strip(): return False
    return bool(re.search('United States|USA',bc))
sk,gk=[],[]
for p in rd('js'):
    c,y,pid,name,b,pos,h,w,sh,town,prov,hc,bc,team=p[:14]; v=list(map(num,p[14:29]))
    f,l=split_name(name); us_=is_us(hc,bc,prov)
    nat='US' if us_ else ('INT' if (hc or bc or prov) else '?')
    sk.append([c,2000+int(y),c+pid,f,l,date(b),posn(pos),ht(h),num(w),town,prov if us_ else '',nat,team]+v)
C=['lg','yr','pid','first','last','dob','pos','ht','wt','town','st','nat','team','gp','g','a','ppg','ppa','shp','sog','pim','pm','eng','gwg','hits','foa','fow','rookie']
NY={'10868':2020,'10867':2021,'10869':2022,'11081':2023,'11093':2024,'11108':2025,'15192':2026}
def nat_city(t):
    k=norm(t)
    if not k: return '?'
    if us[k] and us[k]>=0.15*fo[k]: return 'US'
    if fo[k]: return 'INT'
    return '?'
for p in rd('nahl'):
    if len(p)<17 or p[0][1:] not in NY: continue
    y=NY[p[0][1:]]; f,l=p[2].strip().split(' ',1) if ' ' in p[2].strip() else (p[2],'')
    f,l=[x.title() if x.isupper() else x for x in(f,l)]
    l=re.sub(r"\b(Mc|O')([a-z])",lambda m:m[1]+m[2].upper(),l)
    tm=max((t.split(':') for t in p[8].split(',') if ':' in t),key=lambda t:num(t[1]) or 0,default=['?',0])[0]
    base=['nahl',y,'nahl'+p[1],f,l,date(p[3]),posn(p[4]),ht(p[5]),num(p[6]),p[7],'',nat_city(p[7]),tm]
    v=list(map(num,p[10:]))
    if p[0][0]=='s':
        gp,g,a,ppg,ppa,shg,sha,sog,pim,pm,eng,gwg=v[:12]
        sk.append(base+[gp,g,a,ppg,ppa,shg+sha,sog,pim,pm,eng,gwg,np.nan,np.nan,np.nan,np.nan])
    else:
        gp,mi,sa,ga,so,wi,lo=v[:7]; gk.append(base+[gp,mi,sa,ga,so,wi,lo])
for p in rd('jg'):
    c,y,pid,name,b,h,w,town,prov,hc,bc,team=p[:12]; gp,mi,sa,sv,ga,so,wi,lo=map(num,p[12:20]); f,l=split_name(name)
    us_=is_us(hc,bc,prov)
    gk.append([c,2000+int(y),c+pid,f,l,date(b),'G',ht(h),num(w),town,prov if us_ else '','US' if us_ else ('INT' if hc or bc or prov else '?'),team,gp,mi,sa,ga,so,wi,lo])
S=pd.DataFrame(sk,columns=C); G=pd.DataFrame(gk,columns=C[:13]+['gp','min','sa','ga','so','w','l'])
S=S[S.pos!='G']; 
for D in(S,G): D['kind']='s' if D is S else 'g'
# ---- team strength
T=[]
for p in rd('jt'):
    T.append([p[0],2000+int(p[1]),p[2],re.sub(r'^[a-z\d*]+ - ','',p[3]),num(p[4]),num(p[8]),num(p[9])])
T=pd.DataFrame(T,columns=['lg','yr','team','tname','tgp','gf','ga']).drop_duplicates(['lg','yr','team'])
NN={'ABD':'Aberdeen Wings','AMA':'Amarillo Wranglers','ANC':'Anchorage Wolverines','AUS':'Austin Bruins','BIS':'Bismarck Bobcats','CHI':'Chippewa Steel','COR':'Corpus Christi IceRays','DAN':'Danbury Hat Tricks','ELP':'El Paso Rhinos','ELM':'Elmira Aviators','FAI':'Fairbanks Ice Dogs','HOU':'Houston Bulls','JAN':'Janesville Jets','JTN':'Johnstown Tomahawks','KNR':'Kenai River Brown Bears','LON':'Lone Star Brahmas','MNE':'Maine Nordiques','MYD':'Maryland Black Bears','MNM':'Minnesota Mallards','MNW':'Minnesota Wilderness','MIN':'Minot Minotauros','NHM':'New Hampshire Mountain Kings','NWH':'New Hampshire Mountain Kings','NJY':'New Jersey Titans','NMX':'New Mexico Ice Wolves','NIA':'North Iowa Bulls','NTE':'Northeast Generals','ODA':'Odessa Jackalopes','OKL':'Oklahoma Warriors','PHI':'Philadelphia Rebels','ROC':'Rochester Jr. Americans','SHR':'Shreveport Mudbugs','SPR':'Springfield Jr. Blues','STC':'St. Cloud Norsemen','WAT':'Watertown Shamrocks','WIS':'Wisconsin Windigo','GJN':'Grand Junction River Hawks','OGD':'Ogden Mustangs','CHP':'Chippewa Steel','MOT':'Minot Minotauros','SHV':'Shreveport Mudbugs','WFW':'Wichita Falls Warriors','JMT':'Jamestown Rebels','COL':'Colorado Grit','BIL':'Billings Cattle Punchers','IF':'Idaho Falls Spud Kings','PUE':'Pueblo Peppers'}
q=pd.DataFrame([[ 'nahl',NY[p[0]],p[1].replace('Rochester Jr Americans','Rochester Jr. Americans'),num(p[2]),num(p[3]),num(p[4])] for p in rd('nahl_standings')],columns=['lg','yr','tname','tgp','gf','ga'])
n=S[S.lg=='nahl'][['lg','yr','team']].drop_duplicates()
n['tname']=[('Minnesota Magicians' if y in(2020,2021) and t in('MNM','MAG') else 'Amarillo Bulls' if y==2020 and t=='AMA' else NN.get(t,t)) for t,y in zip(n.team,n.yr)]
n=n.merge(q,on=['lg','yr','tname'],how='left'); bad=n[n.gf.isna()]; 
if len(bad): print('NAHL codes without standings',bad[['yr','team','tname']].values.tolist())
n=n[n.gf.notna()]
T=pd.concat([T,n])
T['gd']=(T.gf-T.ga)/T.tgp; T['gfg']=T.gf/T.tgp
# ---- college
cs=[]
for p in rd('cs'):
    m=re.match(r'(.+), ([A-Z]+), (\w+)$',p[3]) or re.match(r'(.+), ()(\w+)$',p[3])
    v=list(map(num,p[4:16])); toi=np.nan
    if len(p)>=18 and ':' in p[16]: a,b=p[16].split(':'); toi=int(a)+int(b)/60
    cs.append([int(p[0]),p[1],p[2],m[1] if m else p[3],m[2] if m else '',m[3] if m else '']+v+[toi])
CS=pd.DataFrame(cs,columns=['yr','tid','cid','name','pos','cls','gp','g','a','pts','ppgm','sog','shp','pim','gwg','ppg','shg','pm','toi'])
CG=pd.DataFrame([[int(p[0]),p[1],p[2],*map(num,p[4:14])] for p in rd('cg')],columns=['yr','tid','cid','gp','w','l','t','ga','min','gaa','so','sv','svp'])
CR=pd.DataFrame([p[:9] for p in rd('cr')],columns=['cid','name','grp','ht','wt','dob','home','last','draft'])
CC=pd.DataFrame([p[:9] for p in rd('cc')],columns=['tid','cl','name','pos','ht','wt','dob','home','last'])
# ---- the public commitment tracker: fills in commitments the main list is missing, removes decommits, and sets Army's arrival years
import json as _j
SN=_j.load(open('data/raw/schools.json',encoding='utf-8')); TKN=[(v,k) for k,v in SN.items()]+[('Alaska Fairbanks','4'),('Miami Ohio','30'),('Nebraska Omaha','37'),('St. Cloud','52')]
def tk_school(n):
    b=[(len(v),k) for v,k in TKN if n==v or n.startswith(v+' ')]; return max(b)[1] if b else None
cln=lambda n:' '.join(re.sub(r'\(.*?\)|"[^"]*"',' ',n).split()); lk=lambda n,d:(norm(n).split()[-1:] or [''])[0]+'|'+str(d)
TR=[l.rstrip('\n').split('|') for l in open('data/raw/tracker.txt',encoding='utf-8') if l.count('|')>=6]
for q in TR: q.append(tk_school(q[4])); q.append(date(q[3])); q[2]=cln(q[2])
CC['k_']=[lk(split_name(n)[1] or n,date(d)) for n,d in zip(CC.name,CC.dob)]
act_={lk(q[2],q[-1]):q for q in TR if q[0]=='c' and q[-1] and q[-2]}; gone_={(lk(q[2],q[-1]),q[-2]) for q in TR if q[0]=='x' and q[-1]}
off_={tuple(l.split('|')[:2]) for l in open('data/raw/not_committed.txt',encoding='utf-8') if '|' in l and l[0]!='#'}
dz=[(k,t) in gone_ and t!='6' and not(k in act_ and act_[k][-2]==t) for k,t in zip(CC.k_,CC.tid)]; print('tracker says decommitted:',[f'{n} ({SN.get(t)})' for n,t,z in zip(CC.name,CC.tid,dz) if z]); CC=CC[[not z for z in dz]].copy()
print('different school:',[(n,SN.get(t),SN.get(act_[k][-2])) for n,k,t in zip(CC.name,CC.k_,CC.tid) if k in act_ and act_[k][-2]!=t])
CC['tid']=[act_[k][-2] if k in act_ else t for k,t in zip(CC.k_,CC.tid)]
CC['cl']=[str(2000+int(act_[k][1])) if t=='6' and k in act_ and act_[k][-2]=='6' else c for k,t,c in zip(CC.k_,CC.tid,CC.cl)]
have_=set(CC.k_); add_=[]
for k,q in act_.items():
    if k in have_: continue
    f_,l_=split_name(q[2]); add_.append([q[-2],str(2000+int(q[1])),f'{l_}, {f_}','G' if q[5]=='G' else 'D' if 'D' in q[5] else 'F','','',q[-1].isoformat(),'','',False])
a6=[q for q in TR if q[0]=='x' and q[-2]=='6' and q[-1] and not(lk(q[2],q[-1]) in act_)]; k6={lk(q[2],q[-1]) for q in a6}; CC['off']=[t=='6' and ((t,n) in off_ or k in k6) for t,n,k in zip(CC.tid,CC.name,CC.k_)]
for q in a6:
    if lk(q[2],q[-1]) not in have_: f_,l_=split_name(q[2]); add_.append(['6',str(2000+int(q[1])),f'{l_}, {f_}','G' if q[5]=='G' else 'D' if 'D' in q[5] else 'F','','',q[-1].isoformat(),'','',True])
print('tracker adds',len(add_),'| schools not matched:',sorted({q[4] for q in TR if q[-2] is None}))
CC=pd.concat([CC.drop(columns='k_'),pd.DataFrame(add_,columns=['tid','cl','name','pos','ht','wt','dob','home','last','off'])],ignore_index=True); CC['off']=CC.off.fillna(False).astype(bool); print('no longer coming to Army:',CC[CC.off].name.tolist())
for D in(CR,CC):
    D['dob']=D.dob.map(date); D['f']=[norm(split_name(x)[0]) for x in D.name]; D['l']=[norm(split_name(x)[1]) for x in D.name]
    D['st']=D.home.map(chn_us)
CR['pos']=CR.grp.map({'Def':'D','For':'F','Goa':'G'})
# ---- one person id across leagues
A=pd.concat([S,G]).reset_index(drop=True); A['f']=A['first'].map(norm); A['l']=A['last'].map(norm)
fl=lambda a,b:a==b or a[:3]==b[:3] or a in b or b in a
NICK=[('william','will','billy','bill','liam'),('matthew','matt'),('joseph','joe','joey'),('michael','mike','mikey'),('alexander','alex','sasha','lex','xander'),('robert','rob','bobby','robbie','bob'),('john','jack','johnny','jonathan','jon'),('james','jim','jimmy','jamie'),('nicholas','nick','nico','nicky'),('zachary','zach','zack','zac'),('christopher','chris','topher'),('anthony','tony','ant'),('andrew','drew','andy'),('thomas','tom','tommy'),('charles','charlie','chuck','chaz'),('edward','eddie','ted','teddy'),('theodore','teddy','ted','theo'),('richard','rick','ricky'),('daniel','dan','danny'),('samuel','sam','sammy'),('benjamin','ben'),('jacob','jake'),('luke','lucas','lukas'),('steven','stephen','steve'),('patrick','pat'),('timothy','tim'),('henry','hank','harry'),('maxwell','max','maximilian'),('phillip','philip','phil'),('joshua','josh'),('cameron','cam'),('gabriel','gabe'),('david','dave','davey'),('vincent','vinny','vincenzo','vince'),('dominic','dom','dominick')]
nk=collections.defaultdict(set)
for i,g in enumerate(NICK):
    for x in g: nk[x].add(i)
def same_first(a,b):
    if not a or not b: return False
    return a==b or bool(nk[a]&nk[b]) or (len(a)>2 and len(b)>2 and a[:3]==b[:3])
groups=collections.defaultdict(list); person={}; P=[]
for i,r in A.iterrows():
    if r.pid in person: continue
    key=(r.l,r.dob) if r.dob else None; hit=None
    if key:
        for q in groups[key]:
            if same_first(P[q]['f'],r.f): hit=q;break
    if hit is None:
        hit=len(P); P.append(dict(f=r.f,l=r.l,dob=r.dob,first=r['first'],last=r['last']))
        if key: groups[key].append(hit)
    person[r.pid]=hit
A['per']=A.pid.map(person)
# the same player entered with two birthdates (a typo in one league): same full name, same position, never in the same league and season twice, and dates that differ by one part
_g=A.groupby('per').agg(f=('f','first'),l=('l','first'),d=('dob','first'),D=('pos',lambda v:'G' if (v=='G').any() else 'D' if (v=='D').mean()>.5 else 'F')); _ly=A.groupby('per').apply(lambda d:set(zip(d.lg,d.yr)),include_groups=False); _m={}
for (f_,l_),v in _g[_g.d.notna()].groupby(['f','l']):
    if len(v)!=2 or not f_: continue
    x,y=v.index; a_,b_=v.d[x],v.d[y]
    if v.D[x]==v.D[y] and a_.year==b_.year and (a_.month==b_.month or a_.day==b_.day) and not(_ly[x]&_ly[y]) and max(abs(p[1]-q[1]) for p in _ly[x] for q in _ly[y])<=5: _m[max(x,y)]=min(x,y)
A['per']=A.per.replace(_m); person={k:_m.get(v,v) for k,v in person.items()}
for (l_,d_),v in list(groups.items()): groups[(l_,d_)]=[_m.get(q,q) for q in v]
print('same player, two birthdates:',len(_m),[f"{_g.f[k]} {_g.l[k]}" for k in list(_m)[:60]])
def find(f,l,d,last=''):
    if d:
        for q in groups.get((l,d),[]):
            if same_first(P[q]['f'],f): return q
    return None
byname=collections.defaultdict(set)
for i,q in enumerate(P):
    if i not in _m: byname[(q['l'],q['f'])].add(i)
def link(D):
    out=[];how=[]
    for r in D.itertuples():
        q=find(r.f,r.l,r.dob); h='dob'
        if q is None:
            # same full name, unique, and birthdates within a typo of each other or one missing
            c=[x for x in byname.get((r.l,r.f),[]) if not P[x]['dob'] or not r.dob or abs((P[x]['dob']-r.dob).days)<=31 or (P[x]['dob'].month,P[x]['dob'].day)==(r.dob.month,r.dob.day) or (P[x]['dob'].year==r.dob.year and (P[x]['dob'].day==r.dob.day or P[x]['dob'].month==r.dob.month))]
            if len(c)==1: q=c[0];h='name'
        out.append(q);how.append(h if q is not None else '')
    D['per']=out;D['how']=how
link(CR);link(CC)
# ---- NCDC: its site lists no birthdates, so only players whose college bio says they came from the NCDC or USPHL are matched, by name
cst={r[0]:0 for r in rd('cs')}; fy={}
for r in rd('cs')+rd('cg'): fy[r[2]]=min(fy.get(r[2],9999),int(r[0]))
cand=collections.defaultdict(list); six_=re.compile(r'\((NCDC|USPHL|USPHLP|USPHL Prem\w*|EHL|USP3HL)\)\s*$')
for i,r in CR.iterrows():
    if six_.search(str(r['last'])) and r.cid in fy: cand[r.l].append(i)
NC=[]; nn=collections.defaultdict(list)
for q in rd('ncdc'):
    f0,l0=split_name(q[2]); nn[(norm(l0),norm(f0),int(q[1]))].append((q,f0,l0))
for (l0,f0,y),v in nn.items():
    y+=2000; h=[i for i in cand.get(l0,[]) if same_first(CR.f[i],f0) and 0<fy[CR.cid[i]]-y<=4 and CR.pos[i]!='G']
    if len(h)!=1: continue
    i=h[0]; r=CR.loc[i]; q,f1_,l1_=max(v,key=lambda t:num(t[0][4]) or 0)
    if num(q[4])<8: continue
    if r.per is None or r.per!=r.per:
        P.append(dict(f=r.f,l=r.l,dob=r.dob,first=f1_,last=l1_)); CR.at[i,'per']=len(P)-1; CR.at[i,'how']='name'
    gp,g,a,pt,pim,ppg,shg,gwg,otg=map(num,q[4:13]); w=num(r.wt)
    NC.append(['ncdc',y,'ncdc%d'%int(CR.per[i]),f1_,l1_,r.dob,r.pos if r.pos else 'F',ht(r.ht),w,r.home.split(',')[0],r.st if isinstance(r.st,str) else '','US' if isinstance(r.st,str) else 'INT',q[3] or '?',gp,g,a,ppg,round(ppg*1.4),shg,np.nan,pim,np.nan,np.nan,gwg,np.nan,np.nan,np.nan,np.nan])
NC=pd.DataFrame(NC,columns=C); NC['kind']='s'; NC['f']=NC['first'].map(norm); NC['l']=NC['last'].map(norm); NC['per']=[int(x[4:]) for x in NC.pid]; A=(pd.concat([A,NC]) if len(NC) else A).reset_index(drop=True); print('NCDC seasons matched to college players',len(NC),NC.per.nunique())
nt=collections.defaultdict(lambda:[0,0])
for q in rd('ncdc'): nt[(2000+int(q[1]),q[3] or '?')][0]+=num(q[5]); nt[(2000+int(q[1]),q[3] or '?')][1]=max(nt[(2000+int(q[1]),q[3] or '?')][1],num(q[4]))
T=pd.concat([T,pd.DataFrame([['ncdc',y,t,'NCDC' if t=='?' else t,gp,g if t!='?' else np.nan,np.nan] for (y,t),(g,gp) in nt.items()],columns=['lg','yr','team','tname','tgp','gf','ga'])]); T['gd']=(T.gf-T.ga)/T.tgp; T['gfg']=T.gf/T.tgp
L=lambda s:s.str.extract(r'\(([^)]+)\)\s*$')[0]
CR['ll']=L(CR['last']);CC['ll']=L(CC['last'])
six=['USHL','NAHL','BCHL','OHL','WHL','QMJHL']
x=CR[CR.cid.isin(CS[CS.yr>=2021].cid)&CR.ll.isin(six)]
print('college players from the six leagues linked:',x.groupby('ll').per.agg(lambda s:f'{s.notna().sum()}/{len(s)}').to_dict(), CR.how.value_counts().to_dict())
print('commits linked',CC.groupby('ll').per.agg(lambda s:f'{s.notna().sum()}/{len(s)}')[six].to_dict())
# best nationality for each person
A['nat0']=np.where(A.lg=='nahl','?',A.nat)     # junior-feed nationality only, the version the model may see
N={};H={}
def put(p,v,rank):
    if v!='?' and (p not in N or rank<N[p][1]): N[p]=(v,rank)
for r in A.itertuples(): put(r.per,r.nat,3 if r.lg=='nahl' else 1)
for D in(CR,CC):
    for r in D.itertuples():
        if pd.notna(r.per) and r.home: put(r.per,'US' if isinstance(r.st,str) else 'INT',2); H[r.per]=r.home
N={k:v[0] for k,v in N.items()}
A['nat']=A.per.map(N).fillna('?'); A['home_chn']=A.per.map(H)
A=A.merge(T[['lg','yr','team','tname','tgp','gd','gfg']],on=['lg','yr','team'],how='left')
print('no team match',A[A.gd.isna()].groupby(['lg','yr']).size().to_dict())
print('nationality by league-year');print(A[A.kind=='s'].pivot_table(index='lg',columns='yr',values='pid',aggfunc=lambda s:0 if 0 else len(s)).fillna(0).astype(int));print(A[(A.nat=='US')].pivot_table(index='lg',columns='yr',values='pid',aggfunc='count').fillna(0).astype(int));print(A[A.nat=='?'].pivot_table(index='lg',columns='yr',values='pid',aggfunc='count'))
print('unmapped NAHL codes',[t for t in n.team.unique() if t not in NN]); print('missing dob',A.dob.isna().groupby(A.lg).mean().round(3).to_dict(),'ht',A.ht.isna().groupby(A.lg).mean().round(3).to_dict())
# ---- permanent player numbers. Coaches' saved updates point at these, so a player keeps his number in every weekly build
import os as _o
_reg={}
if _o.path.exists('data/raw/player_ids.txt'): _reg={k:int(v) for k,v in (l.rstrip('\n').split('|') for l in open('data/raw/player_ids.txt',encoding='utf-8') if '|' in l)}
_keys=collections.defaultdict(set)
for p_,i_ in zip(A.per,A.pid):
    if not str(i_).startswith('ncdc'): _keys[int(p_)].add(str(i_))
for p_,i_ in zip(CR.per,CR.cid):
    if p_==p_ and p_ is not None: _keys[int(p_)].add('c'+str(i_))
_new={}; _used=set(); _next=max(list(_reg.values())+[max(_keys)])+1
for p_ in sorted(_keys,key=lambda q:min([_reg.get(k,10**9) for k in _keys[q]]+[10**9])):
    old=sorted({_reg[k] for k in _keys[p_] if k in _reg}-_used); n_=old[0] if old else (p_ if not _reg else _next)
    if not old and _reg: _next+=1
    _new[p_]=n_; _used.add(n_)
for D_ in(A,CR,CC): D_['per']=[_new.get(int(x),x) if x==x and x is not None else x for x in D_.per]
for p_,ks in _keys.items():
    for k in ks: _reg[k]=_new[p_]
open('data/raw/player_ids.txt','w',encoding='utf-8').write(''.join(f'{k}|{v}\n' for k,v in sorted(_reg.items()))); assert len(set(_new.values()))==len(_new); print('player numbers kept',len(_new))
CC[CC.off].to_pickle('data/not_committed.pkl'); CC=CC[~CC.off].drop(columns='off').reset_index(drop=True)
for nme,D in dict(junior=A,college=CS,college_g=CG,roster=CR,commits=CC,teams=T).items(): D.to_pickle(f'data/{nme}.pkl'); D.to_csv(f'data/{nme}.csv',index=False)
