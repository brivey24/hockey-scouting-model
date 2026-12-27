"""Who has played together, and who plays a heavier game. Writes data/chem.json for the lineup page.
Sources: Army box scores (data/raw/army_box.txt), shared junior teams (data/junior.pkl) and staff notes (data/raw/army_lines.txt)."""
import json,os,re,collections,itertools,numpy as np,pandas as pd
rd=lambda n:[l.rstrip('\n').split('|') for l in open(f'data/raw/{n}.txt',encoding='utf-8') if l.strip() and l[0]!='#'] if os.path.exists(f'data/raw/{n}.txt') else []
roster=[p[0].strip() for p in rd('army_hands')]
key=lambda n:(n.split()[-1].lower(),n[0].lower())
full={}
for n in roster:
    f,l=n.split(' ',1); full[(l.lower(),f.lower())]=n; full.setdefault((l.lower(),f[0].lower()),n)
def who(s):   # "Last, First" or "Last,First"
    if ',' not in s: return None
    l,f=[x.strip().lower() for x in s.split(',',1)]; return full.get((l,f)) or full.get((l,f[:1]))
pair=collections.Counter(); trio=collections.Counter(); st=collections.defaultdict(lambda:np.zeros(4)); FO={}; SEASON=max([r[1] for r in rd('army_box')] or ['0']); games=set()
for r in rd('army_box'):
    if r[0]=='g':      # g|season|game|scorer|assists
        on=[x for x in [who(r[3])]+[who(a) for a in r[4].split(';')] if x]
        on=sorted(set(on)); games.add(r[2])
        for a in itertools.combinations(on,2): pair[a]+=1
        if len(on)==3: trio[tuple(on)]+=1
    elif r[0]=='p':    # p|season|game|player|pim|blocks|fow|fol
        games.add(r[2]); n=who(r[3])
        if n:
            fo=[int(x) for x in r[6].split('-')] if len(r)>6 and re.match(r'\d+-\d+$',r[6]) else [0,0]
            if r[1]==SEASON: st[n]+=[1,float(r[4] or 0),float(r[5] or 0),0]
            FO[n]=[FO.get(n,[0,0])[0]+fo[0],FO.get(n,[0,0])[1]+fo[1]]
J=pd.read_pickle('data/junior.pkl'); J=J[J.kind=='s'].copy(); J['n']=J['first']+' '+J['last']
LN=dict(ushl='USHL',nahl='NAHL',bchl='BCHL',ohl='OHL',whl='WHL',lhjmq='QMJHL',ajhl='AJHL',ojhl='OJHL',cchl='CCHL',sjhl='SJHL',mjhl='MJHL',ncdc='NCDC')
G=pd.read_pickle('data/junior.pkl'); G['n']=G['first']+' '+G['last']; T=collections.defaultdict(list)
for x in G[G.n.isin(roster)&(G.gp>=8)].itertuples(): T[(x.yr,x.lg,x.team,x.tname if isinstance(x.tname,str) else x.team)].append((x.n,int(x.gp)))
jr=collections.defaultdict(list)
for (y,l,t,tn),v in sorted(T.items(),key=lambda q:q[0][0]):
    for a,b in itertools.combinations(sorted(set(v)),2):
        if a[0]!=b[0]: jr[tuple(sorted((a[0],b[0])))].append([int(y),tn,LN[l]])
# grit: penalty minutes and weight against junior hockey players in the same league, plus blocked shots at Army once he has 5 games
J['pr']=J.pim/J.gp; A=J[(J.gp>=15)&(J.yr>=2021)].copy()
A['pp']=A.groupby(['lg','pos']).pr.rank(pct=True); A['wp']=A.groupby('pos').wt.rank(pct=True)
L=A[A.n.isin(roster)].sort_values('yr').drop_duplicates('n',keep='last').set_index('n')
CO=pd.read_pickle('data/college.pkl'); CO=CO[CO.yr==int(SEASON)]; gp_={who(re.sub(r' *\(\w\)','',q)) if ',' in q else (q if q in roster else full.get((q.split(' ',1)[-1].lower(),q[0].lower()))):g for q,g,t in zip(CO.name,CO.gp,CO.tid) if str(t)=='6'}   # box scores list players who didn't play
blk={n:v[2]/gp_[n] for n,v in st.items() if gp_.get(n,0)>=5}; pos=dict(zip(L.index,L.pos)); grit={}
for n in L.index:
    v=[L.pp[n],L.wp[n]]; v=[x for x in v if x==x]
    peers=[b for m,b in blk.items() if pos.get(m)==pos[n]]
    if n in blk and len(peers)>4: v.append(np.mean([b<=blk[n] for b in peers]))
    if v: grit[n]=int(round(np.mean(v)*98+1))
notes=dict(together=[],top9=[])
for r in rd('army_lines'):
    if r[0]=='together': notes['together'].append(r[1:])
    elif r[0]=='top9': notes['top9'].append(r[1])
json.dump(dict(pairs=[[*k,v] for k,v in pair.most_common()],trios=[[*k,v] for k,v in trio.most_common()],jr=[[*k,v] for k,v in jr.items()],grit=grit,notes=notes,games=len(games),fo=FO,box={n:[int(v[0]),int(v[1]),int(v[2])] for n,v in st.items()}),open('data/chem.json','w'))
print('blocks per game',{k:round(v,1) for k,v in sorted(blk.items(),key=lambda q:-q[1])}); print('faceoffs (won, taken)',{k:v for k,v in sorted(FO.items(),key=lambda q:-q[1][1]) if v[1]>4}); print(len(games),'games;',pair.most_common(12)); print(trio.most_common(6)); print(sorted(grit.items(),key=lambda q:-q[1]))
