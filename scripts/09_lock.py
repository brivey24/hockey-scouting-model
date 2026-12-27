"""Make the staff website: one locked copy of the site, and a separate private entrance for each person.
How it works: the site is encrypted once with a random key (AES-256-GCM). That key is then locked separately for each person
with a key made from his own password (PBKDF2, 600,000 rounds). Without a password, nobody can read anything, not even the web host.
private/people.json holds each person's lock, never his password. Keep that folder on this computer.

python scripts/09_lock.py                 lock the newest version for everyone (no typing)
python scripts/09_lock.py add Name        add a person and make him a password
python scripts/09_lock.py reset Name      new password for him
python scripts/09_lock.py same             give everyone the same password (it asks you for it)
python scripts/09_lock.py remove Name     take his access away"""
import os,html,gzip,base64,json,re,secrets,sys,hashlib
try: from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except ImportError: sys.exit('Run setup.bat once more. It adds a small library this step needs.')
N=600000; b=lambda x:base64.b64encode(x).decode(); PF='private/people.json'; os.makedirs('private',exist_ok=True); os.makedirs('share',exist_ok=True)
people=json.load(open(PF)) if os.path.exists(PF) else {}; W=open('scripts/words.txt').read().split()
derive=lambda pw,salt:hashlib.pbkdf2_hmac('sha256',pw.encode(),salt,N,32); pid=lambda n:re.sub(r'[^a-z0-9]','',n.lower())
cmd,names=(sys.argv[1],sys.argv[2:]) if len(sys.argv)>1 else ('',[])
if cmd in('add','reset'):
    new=[]
    for n in names:
        k=pid(n)
        if not k: sys.exit('That name needs at least one letter.')
        if cmd=='add' and k in people: print(n,'already has a site.'); continue
        if cmd=='reset' and k not in people: sys.exit(n+' does not have a site yet.')
        pw='-'.join(secrets.choice(W) for _ in range(4)); s=os.urandom(16); people[k]=dict(name=people.get(k,{}).get('name',n),salt=b(s),key=b(derive(pw,s))); new.append((people[k]['name'],k,pw))
    if new:
        with open('private/PASSWORDS_TO_SEND.txt','a',encoding='utf-8') as f:
            for n,k,pw in new: f.write(f'{n}\n  link ends in: /{k}\n  password: {pw}\n\n')
        print('New passwords are in private/PASSWORDS_TO_SEND.txt. Send each person only his own, then delete that file.')
elif cmd=='same':
    # capital letters don't matter when signing in, so nobody gets stuck on a phone keyboard
    pw=(os.environ.get('SITE_PASSWORD') or input('Password for everyone: ')).strip()
    if len(pw)<8: sys.exit('Use at least 8 characters.')
    for p in people.values(): s=os.urandom(16); p.update(salt=b(s),key=b(derive(pw.lower(),s)))
    if os.path.exists('private/PASSWORDS_TO_SEND.txt'): os.remove('private/PASSWORDS_TO_SEND.txt')
    print('Everyone now has the same password.')
elif cmd=='remove':
    for n in names:
        if people.pop(pid(n),None) is None: print(n,'was not on the list.')
        os.path.exists(f'share/{pid(n)}.html') and os.remove(f'share/{pid(n)}.html')
elif cmd: sys.exit(__doc__)
if not people: sys.exit('Nobody has a site yet. Add someone first: python scripts/09_lock.py add Name')
json.dump(people,open(PF,'w'),indent=1)
# ---- lock the site
ck,iv=os.urandom(32),os.urandom(12); blob=AESGCM(ck).encrypt(iv,gzip.compress(open('hockey-scouting.html','rb').read(),9),None); open('share/site.bin','wb').write(blob)
keys=dict(v=hashlib.sha256(blob).hexdigest()[:12],iv=b(iv),people={})
for k,p in people.items(): i=os.urandom(12); keys['people'][k]=dict(s=p['salt'],iv=b(i),ck=b(AESGCM(base64.b64decode(p['key'])).encrypt(i,ck,None)))
json.dump(keys,open('share/keys.json','w'))
CSS=':root{color-scheme:light}*{box-sizing:border-box}body{margin:0;min-height:100vh;background:#fff;color:#16181b;font:16px/1.5 Franklin Gothic Book,Arial,sans-serif;border-top:56px solid #000}main{max-width:400px;padding:44px 20px}h1{font-size:34px;line-height:1.1;letter-spacing:-.02em;margin:0 0 8px}label{display:block;font-weight:600;margin:24px 0 6px}input[type=password]{width:100%;font:inherit;font-size:18px;padding:11px;border:1px solid #777;border-radius:4px}.c{font-weight:400;display:flex;gap:9px;align-items:center;margin:14px 0}.c input{width:18px;height:18px}button{font:inherit;font-weight:700;padding:11px 22px;background:#d6b65c;border:1px solid #b8963b;border-radius:4px;cursor:pointer}:focus-visible{outline:3px solid #0b4f8a;outline-offset:2px}nav{display:grid;gap:10px;margin-top:18px}nav a{display:block;padding:15px 18px;border:1px solid #777;border-radius:4px;color:#16181b;font-size:19px;font-weight:600;text-decoration:none}nav a:hover{background:#f3ecd8}.o{display:inline-block;margin-top:8px;color:#0b4f8a}#e{color:#b5121b;font-weight:600;min-height:1.5em}'
HEAD='<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>The Long Change</title><style>'+CSS+'</style></head><body><main><h1>The Long Change</h1>'
PAGE=HEAD+'''<p id="hi"></p><form id="f"><input type="text" name="username" autocomplete="username" value="@@ID" hidden><label for="p">Your password</label><input id="p" type="password" autocomplete="current-password" autofocus required><label class="c"><input type="checkbox" id="r" checked> Keep me signed in on this device</label><button id="b">Open</button><p id="e" role="alert"></p></form><a class="o" href="index.html">Not you? Pick your name</a></main>
<script>const ID="@@ID",WHO_=@@WHO,N=@@N,SK='jcs-stay-'+ID,q=i=>document.getElementById(i),u=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),st={g:()=>{try{return localStorage.getItem(SK)}catch{return null}},s:v=>{try{v?localStorage.setItem(SK,v):localStorage.removeItem(SK)}catch{}}};
q('hi').textContent=WHO_.n+"'s site. You only need to type this once on your own phone or computer.";
async function raw(p){const K=await(await fetch('keys.json?t='+Date.now(),{cache:'no-store'})).json();if(!K.people[ID])throw new Error('gone');const k=await crypto.subtle.importKey('raw',new TextEncoder().encode(p),'PBKDF2',false,['deriveBits']);return new Uint8Array(await crypto.subtle.deriveBits({name:'PBKDF2',salt:u(K.people[ID].s),iterations:N,hash:'SHA-256'},k,256))}
async function go(r){const K=await(await fetch('keys.json?t='+Date.now())).json(),me=K.people[ID];if(!me)throw new Error('gone');const kk=await crypto.subtle.importKey('raw',r,'AES-GCM',false,['decrypt']);let c;try{c=await crypto.subtle.decrypt({name:'AES-GCM',iv:u(me.iv)},kk,u(me.ck))}catch{throw new Error('pw')}
const z=await(await fetch('site.bin?v='+K.v)).arrayBuffer(),ck=await crypto.subtle.importKey('raw',c,'AES-GCM',false,['decrypt']),h=await new Response(new Blob([await crypto.subtle.decrypt({name:'AES-GCM',iv:u(K.iv)},ck,z)]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
document.open();document.write(h.replace('<head>','<head><script>window.WHO='+JSON.stringify(WHO_)+'<\\/script>'));document.close()}
const say=x=>{q('e').textContent=!window.crypto?.subtle?'Open this page with https:// at the front of the address.':x.message==='pw'?'That password is not right. Check it and try again.':x.message==='gone'?'This site has been turned off.':'It did not load. Check your connection and try again.';q('b').textContent='Open';q('b').disabled=false};
q('f').onsubmit=async e=>{e.preventDefault();q('e').textContent='';q('b').textContent='Opening';q('b').disabled=true;try{const r=await raw(q('p').value.toLowerCase().replace(/^[\\s"'\u201c\u201d\u2018\u2019]+|[\\s"'\u201c\u201d\u2018\u2019.,]+$/g,''));const keep=q('r').checked;if(keep)st.s(btoa(String.fromCharCode(...r)));else st.s(null);await go(r)}catch(x){if(x.message==='pw')st.s(null);say(x);q('p').select()}};
if(st.g()){q('b').textContent='Opening';q('b').disabled=true;go(u(st.g())).catch(x=>{if(x.message==='pw'||x.message==='gone')st.s(null);say(x)})}</script></body></html>'''
for k,p in people.items():
    t=PAGE.replace('@@WHO',json.dumps(dict(id=k,n=p['name']))).replace('@@N',str(N)).replace('@@ID',k); open(f'share/{k}.html','w',encoding='utf-8').write(t)
open('share/index.html','w',encoding='utf-8').write(HEAD+'<p>Who are you?</p><nav>'+''.join(f'<a href="{k}.html">{html.escape(p["name"])}</a>' for k,p in people.items())+'</nav></main></body></html>'); open('share/.nojekyll','w').close()
print(f'Locked for {len(people)}:',', '.join(p['name'] for p in people.values()),f'| {len(blob)/1e6:.1f} MB')
