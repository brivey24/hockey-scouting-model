"""Make a fake hockey world so the project can run without the real data.

Every player here is invented: names, birthdates, sizes, stats and college careers. Team and school names are real,
because the code needs them, but the records and rosters are random. Nothing here says anything about a real person.

How it works: each player gets a hidden talent number. His stats in junior hockey and later in college both come from
that talent plus luck. The model never sees the talent, so if it works, it has to find it through the stats.

Writes data/raw/. Run from the project folder: python demo/make_demo_data.py
"""
import json, os, sys, datetime as dt, numpy as np
R = np.random.default_rng(7)
W = json.load(open('demo/teams.json', encoding='utf-8'))
if os.path.exists('data/raw/js.txt') and not os.path.exists('data/raw/DEMO'): sys.exit('data/raw already holds real data, so nothing was changed.')
os.makedirs('data/raw', exist_ok=True)
NOW, PER_CLASS = 2026, 740          # seasons are named by the year they start

# ---- invented names, built from syllables so they are not anyone in particular
A1 = 'Bra Cal Dar El Fin Gar Hol Jor Kel Lan Mar Nol Or Per Quin Ro Sel Tor Vin Wes'.split(); A2 = 'den vin ric lan ton ley mer an son den'.split()
B1 = 'Ash Birch Crow Dun Elm Fair Glen Hart Iron Kings Lock Marsh North Oak Penn Quarry Ridge Stone Thorn Wick'.split(); B2 = 'burn croft dale field ford gate ham hurst land ley mere more stead ton ward well wood worth'.split()
used = set()
def name():
    while True:
        n = R.choice(A1) + R.choice(A2), R.choice(B1) + R.choice(B2)
        if n not in used or R.random() < .02: used.add(n); return n
US = [('Burnsville','MN','Minn.'),('Troy','MI','Mich.'),('Wayne','NJ','N.J.'),('Natick','MA','Mass.'),('Naperville','IL','Ill.'),('Fairport','NY','N.Y.'),('Hershey','PA','Pa.'),('Verona','WI','Wis.'),('Plano','TX','Texas'),('Aurora','CO','Colo.')]
CA = [('Oakville','ON','Ont.'),('Red Deer','AB','Alta.'),('Kelowna','BC','B.C.'),('Regina','SK','Sask.'),('Brandon','MB','Man.'),('Laval','QC','Que.')]
# how hard each league is, on the scale of talent. A harder league means fewer points for the same player.
HARD = dict(ohl=1.15, whl=1.1, lhjmq=1.0, ushl=1.05, bchl=.55, nahl=.4, ajhl=.2, ojhl=-.1, cchl=-.05, sjhl=-.1, mjhl=-.25)
GAMES = dict(ohl=68, whl=68, lhjmq=64, ushl=62, bchl=54, nahl=59, ajhl=55, ojhl=54, cchl=55, sjhl=56, mjhl=58)
FIRST = dict(ohl=2018, whl=2019, lhjmq=2018, ushl=2014, bchl=2014, nahl=2020, ajhl=2014, ojhl=2014, cchl=2014, sjhl=2014, mjhl=2014)
UP = dict(ohl='OHL', whl='WHL', lhjmq='QMJHL', ushl='USHL', bchl='BCHL', nahl='NAHL', ajhl='AJHL', ojhl='OJHL', cchl='CCHL', sjhl='SJHL', mjhl='MJHL')
CONF = dict(HEA='9 10 17 25 26 27 29 38 41 46 55', B1G='31 32 34 43 44 60 58', NCHC='61 16 20 30 36 37 40 52 57', ECAC='12 14 15 18 19 22 45 47 48 53 54 59', CCHA='64 7 11 21 24 33 35 42 63', AHA='6 1 8 13 23 39 49 50 51', IND='4 3 433 62 422')
CONF = {k: ' '.join(v.split()[:6 if k == 'AHA' else 5]) for k, v in CONF.items()}   # about 35 schools is plenty
CF = {t: k for k, v in CONF.items() for t in v.split()}; LEVEL = dict(HEA=1.9, B1G=1.9, NCHC=1.75, ECAC=1.35, CCHA=1.35, AHA=1.0, IND=.95)
SCH = W['schools']; ARMY = '6'
NY = {2020: '10868', 2021: '10867', 2022: '10869', 2023: '11081', 2024: '11093', 2025: '11108', 2026: '15192'}
team_q = {(l, y, t): R.normal(0, .35) for l in HARD for y in range(2014, 2027) for t in W['junior'][l]}
out = {k: [] for k in 'js jg jt nahl nahl_standings cs cg cr cc ncdc tracker army_roster army_hands army_schedule army_box army_lines moves not_committed schedule'.split()}
iso = lambda d: d.isoformat(); feet = lambda h: (h // 12, h % 12)
pid = 1000; cid = 50000; frac = lambda y: .45 if y == NOW else 1.0
def junior_row(p, l, y, first=False):
    """one season in one league"""
    age = y + 1 - p['b'].year; q = team_q[(l, y, p['tm'])]; n = max(1, int(GAMES[l] * frac(y) * R.uniform(.55, 1)))
    if p['pos'] == 'G':
        n = max(3, int(n * R.uniform(.35, .75))); sa = int(n * R.normal(29 - 2 * q, 2)); sv = np.clip(R.normal(.900 + .009 * (p['t'] - HARD[l] + .25 * (age - 19)) + .004 * q, .009), .84, .95); ga = max(1, int(sa * (1 - sv))); w = int(n * np.clip(.5 + .2 * q + 3 * (sv - .9), .1, .9))
        return dict(n=n, mi=n * 59, sa=sa, ga=ga, so=int(R.poisson(n * .05)), w=w, l=n - w)
    rate = np.exp(-1.35 + .42 * (p['t'] - HARD[l]) + .20 * (age - 18) + .25 * q + R.normal(0, .22)) * (.55 if p['pos'] == 'D' else 1) * 2.1
    pts = R.poisson(rate * n); g = R.binomial(pts, np.clip(R.normal(p['sh'], .04), .1, .65)); a = pts - g; pp = R.binomial(pts, .27); ppg = min(g, R.binomial(pp, .35))
    return dict(n=n, g=g, a=a, ppg=ppg, ppa=min(a, pp - ppg), shp=int(R.poisson(.4)), sog=int(max(g, R.poisson(n * 1.9 * (.7 if p['pos'] == 'D' else 1)))), pim=int(R.poisson(n * p['pim'])), pm=int(R.normal(8 * q + 2 * (p['t'] - .5), 7)), gwg=int(R.binomial(g, .15)))
pool = []
for birth in range(1995, 2010):
    for _ in range(PER_CLASS):
        us = R.random() < .5; pos = R.choice(['F', 'D', 'G'], p=[.58, .32, .10]); f, la = name(); h = int(round(R.normal(73.8 if pos == 'G' else 72.6 if pos == 'D' else 71.6, 2))); c = US[R.integers(len(US))] if us else CA[R.integers(len(CA))]
        pool.append(dict(f=f, l=la, us=us, pos=pos, h=h, w=int(R.normal(182 + 5 * (h - 72), 9)), b=dt.date(birth, 1, 1) + dt.timedelta(int(R.integers(365))), t=R.normal(.15, 1), sh=R.normal(.38, .05) if pos == 'F' else .24, pim=R.gamma(3, .22), c=c, hand=R.choice(['L', 'R'], p=[.62, .38]), wants=R.random()))
army = []; commits = []
for p in pool:
    b = p['b']; start = b.year + (17 if p['t'] > .6 else 18); col = None; last = ''; ids = {}
    goes = R.random() < 1 / (1 + np.exp(-2.1 * (p['t'] - (.55 if p['us'] else 1.0)) + .3)); enter = b.year + int(R.choice([19, 20, 21], p=[.15, .4, .45]))
    for y in range(start, min(enter, NOW + 1) if goes else min(b.year + 20, NOW + 1)):
        s = p['t'] + .3 * (y - b.year - 18) + R.normal(0, .35)
        opt = [l for l in (['ushl', 'nahl', 'bchl'] + (['ohl', 'whl'] if R.random() < (.35 if y >= 2024 else .06) else []) if p['us'] else ['ohl', 'whl', 'lhjmq', 'bchl', 'ajhl', 'ojhl', 'cchl', 'sjhl', 'mjhl', 'ushl']) if y >= FIRST[l] and (y != NOW or l in ('ohl', 'whl', 'lhjmq', 'ushl', 'bchl', 'nahl'))]
        opt = [l for l in opt if s > HARD[l] - .75 and not (goes and y < 2024 and l in ('ohl', 'whl', 'lhjmq'))]
        if not opt: continue
        w = np.exp(np.array([HARD[l] for l in opt]) * 1.2); l = str(R.choice(opt, p=w / w.sum())); p['tm'] = str(R.choice(list(W['junior'][l]))); x = junior_row(p, l, y); last = f"{W['junior'][l][p['tm']].replace(',', '').rsplit(' ', 1)[0]} ({UP[l]})"
        if l not in ids: pid += 1; ids[l] = pid
        i = ids[l]; ft, inch = feet(p['h']); town, st, _ = p['c']; nat = 'United States' if p['us'] else 'Canada'
        if l == 'nahl':
            k = NY[y]; base = [str(8000000 + i), f"{p['f']} {p['l']}", iso(b), {'F': 'forward', 'D': 'defence', 'G': 'goalie'}[p['pos']], f"{ft}'{inch}", p['w'], town, f"{p['tm']}:{x['n']}", 'false']
            out['nahl'].append(['g' + k] + base + [x[q] for q in ('n', 'mi', 'sa', 'ga', 'so', 'w', 'l')] if p['pos'] == 'G' else ['s' + k] + base + [x['n'], x['g'], x['a'], x['ppg'], x['ppa'], x['shp'], 0, 0, x['pim'], x['pm'], 0, x['gwg']])
        elif p['pos'] == 'G': out['jg'].append([l, y - 2000, i, f"{p['f']} {p['l']}", b.strftime('%b %d, %Y'), f'{ft}-{inch}', p['w'], town, st, nat, nat, p['tm'], x['n'], x['mi'], x['sa'], x['sa'] - x['ga'], x['ga'], x['so'], x['w'], x['l']])
        elif x['n'] >= 8: out['js'].append([l, y - 2000, i, f"{p['f']} {p['l']}", b.strftime('%b %d, %Y'), p['pos'], f'{ft}-{inch}', p['w'], p['hand'], town, st, nat, nat, p['tm'], x['n'], x['g'], x['a'], x['ppg'], x['ppa'], x['shp'], x['sog'] if l in ('ohl', 'whl', 'lhjmq', 'ushl') else 0, x['pim'], x['pm'] if l != 'bchl' else 0, 0, x['gwg'], 0, 0, 0, 0])
    if not goes or not last: continue
    want = p['t'] + R.normal(0, .5); cf = 'HEA B1G NCHC'.split() if want > 1.5 else 'ECAC CCHA NCHC'.split() if want > .9 else 'AHA AHA IND CCHA'.split(); t = str(R.choice(CONF[str(R.choice(cf))].split()))
    if CF[t] == 'AHA' and p['us'] and R.random() < .06: t = ARMY
    home = f"{p['c'][0]}, {p['c'][2]}"; g3 = {'F': 'For', 'D': 'Def', 'G': 'Goa'}[p['pos']]; ln = f"{p['l']}, {p['f']}"; ft, inch = feet(p['h'])
    if enter > NOW:
        if R.random() < .6 and enter <= NOW + 2: commits.append([t, enter, ln, p['pos'], f'{ft}-{inch}', p['w'], iso(b), home, last, ''])
        continue
    cid += 1; out['cr'].append([cid, ln, g3, f'{ft}-{inch}', p['w'], f'{b.month}/{b.day}/{b.year}', home, last, '']); lv = 1.0
    for k, y in enumerate(range(enter, min(enter + 4, NOW + 1))):
        cls = ['Fr', 'So', 'Jr', 'Sr'][k]
        if k and R.random() < .07: t = str(R.choice(list(CF)))
        gm = 36 if y != NOW else 17; use = 1 / (1 + np.exp(-1.6 * (p['t'] - LEVEL[CF[t]] + .55 + .35 * k + R.normal(0, .35)))); n = max(1, int(gm * use))
        if t == ARMY and y == NOW: army.append((p, cls, last, cid, ln, n))
        if p['pos'] == 'G':
            if use < .45: continue
            n = max(1, int(n * .7)); sa = int(n * 28); sv = np.clip(R.normal(.905 + .008 * (p['t'] - LEVEL[CF[t]]), .009), .85, .95); ga = max(1, int(sa * (1 - sv))); w = n // 2; out['cg'].append([y, t, cid, f"{p['f']} {p['l']}, {cls}", n, w, n - w, 0, ga, n * 59, round(ga / n, 2), int(R.poisson(.06 * n)), sa - ga, f'{sv:.3f}'[1:]]); continue
        rate = np.exp(-1.0 + .5 * (p['t'] - LEVEL[CF[t]]) + .13 * k + R.normal(0, .2)) * (.6 if p['pos'] == 'D' else 1); pts = R.poisson(rate * n); g = R.binomial(pts, p['sh']); sog = int(max(g, R.poisson(n * 1.8))); toi = 9 + 9 * use + R.normal(0, 1)
        out['cs'].append([y, t, cid, f"{p['f']} {p['l']}, {p['pos']}, {cls}", n, g, pts - g, pts, round(pts / n, 2), sog, round(100 * g / max(sog, 1), 1), int(R.poisson(n * p['pim'] * .6)), int(R.binomial(g, .15)), int(R.binomial(g, .25)), 0, int(R.normal(0, 6)), f'{int(toi)}:{int(toi % 1 * 60):02d}' if y >= 2024 else '', ''])
# ---- standings follow team strength
for (l, y, t), q in team_q.items():
    if y < FIRST[l]: continue
    n = int(GAMES[l] * frac(y)); gf, ga = int(n * (3.2 + q)), int(n * (3.2 - q)); w = int(n * np.clip(.5 + .3 * q, .1, .9)); nm = W['junior'][l][t]
    if l == 'nahl': out['nahl_standings'].append([NY[y], nm, n, gf, ga])
    else: out['jt'].append([l, y - 2000, t, nm, n, w, n - w, 0, gf, ga])
out['cc'] = commits; out['ncdc'] = [['ncdc', 20, 'Demo Placeholder', 'DEMO', 20, 5, 5, 10, 4, 1, 0, 0, 0]]
# ---- the school the site is built around
for k, (p, cls, last, c, ln, n) in enumerate(army):
    nm = f"{p['f']} {p['l']}"; out['army_roster'].append([k + 1, nm, p['pos'], cls, last]); out['army_hands'].append([nm, p['hand']] + (['C'] if p['pos'] == 'F' and k % 3 == 0 else [])); 
    for g in range(10): out['army_box'].append(['p', NOW, 900 + g, ln.replace(', ', ','), int(R.poisson(.5)), int(R.poisson(.8)), (lambda n: f'{R.binomial(n, .5)}-{n}')(int(R.integers(6, 18))) if k % 3 == 0 and p['pos'] == 'F' else '-'])
sk = [ln for p, cls, last, c, ln, n in army if p['pos'] != 'G']
for g in range(10):
    for _ in range(3): s = R.choice(sk, 3, replace=False); out['army_box'].append(['g', NOW, 900 + g, s[0], '; '.join(s[1:])])
for c in commits:
    if c[0] == ARMY: l, f = c[2].split(', '); out['army_hands'].append([f'{f} {l}', str(R.choice(['L', 'R']))])
fr = dt.date(2027, 1, 15)
while fr < dt.date(2027, 2, 28):
    for d in (0, 1): x = fr + dt.timedelta(d); out['army_schedule'].append([x.strftime('%y%m%d'), '1900', 'Opponent', 'home', 'West Point, NY', 41.39, -73.96])
    fr += dt.timedelta(7)
out['army_schedule'].append(['maybe', 270302, 270320, 'the conference playoffs'])
rk = W['rinks']; out['schedule'] = [['t', *r] for r in rk]; by = {}
for i, r in enumerate(rk): by.setdefault(r[0], []).append(i)
d = dt.date(2026, 12, 28)
while d < dt.date(2027, 3, 1):
    for l, v in by.items():
        v = list(R.permutation(v)); m = len(v) // 2 if d.weekday() in (4, 5) else 1
        for k in range(m): out['schedule'].append(['g', d.strftime('%y%m%d'), '1900', v[2 * k], v[2 * k + 1]])
    d += dt.timedelta(1)
for k, v in out.items(): open(f'data/raw/{k}.txt', 'w', encoding='utf-8').write(''.join('|'.join(map(str, r)) + '\n' for r in v))
json.dump(SCH, open('data/raw/schools.json', 'w')); open('data/raw/DEMO', 'w').write('Made-up players. See demo/make_demo_data.py\n'); open('data/asof.txt', 'w').write('2026-12-27')
print({k: len(v) for k, v in out.items()}, 'school roster', len(army))
