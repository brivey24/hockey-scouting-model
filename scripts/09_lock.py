"""Make one password-protected page to put online: share/index.html
The whole site (page, players, projections) is encrypted. Without the password the file is unreadable, even to the web host.
Run it, type the password when asked, then upload share/index.html. The password is never saved."""
import os,gzip,base64,getpass,json,sys
try: from cryptography.hazmat.primitives.ciphers.aead import AESGCM; from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC; from cryptography.hazmat.primitives import hashes
except ImportError: sys.exit('Run setup.bat once more. It adds a small library this step needs.')
import re
def opens(pw):
    """does this password open the page that is out there now? None if there is no page yet"""
    try: t=open('share/index.html',encoding='utf-8').read()
    except FileNotFoundError: return None
    S,I=[base64.b64decode(re.search(k+'="([^"]+)"',t)[1]) for k in 'SI']; n=int(re.search(r'N=(\d+)',t)[1]); d=base64.b64decode(re.search(r'type="text/plain">([^<]+)',t)[1])
    try: AESGCM(PBKDF2HMAC(algorithm=hashes.SHA256(),length=32,salt=S,iterations=n).derive(pw.encode())).decrypt(I,d,None); return True
    except Exception: return False
pw=os.environ.get('SITE_PASSWORD') or getpass.getpass('Password for the shared page (typing is hidden): ')
if len(pw)<10: sys.exit('Use at least 10 characters. Three or four random words is best.')
if not os.environ.get('SITE_PASSWORD'):
    ok=opens(pw)
    if ok is False and input('This is not the password on the current page. Coaches would need the new one. Type YES to change it: ').strip()!='YES': sys.exit('Nothing was changed.')
    if not ok and pw!=getpass.getpass('Type it again: '): sys.exit('Those did not match. Nothing was changed.')
N=600000; salt,iv=os.urandom(16),os.urandom(12)
key=PBKDF2HMAC(algorithm=hashes.SHA256(),length=32,salt=salt,iterations=N).derive(pw.encode())
blob=AESGCM(key).encrypt(iv,gzip.compress(open('hockey-scouting.html','rb').read(),9),None); b=lambda x:base64.b64encode(x).decode()
page='''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex,nofollow"><title>The Long Change</title>
<style>:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;min-height:100vh;background:#fff;color:#000;font:16px/1.45 "Segoe UI",system-ui,Arial,sans-serif;border-top:56px solid #000}main{max-width:400px;padding:44px 20px}h1{font:700 40px/1 "Arial Narrow","Roboto Condensed",Arial,sans-serif;margin:0 0 8px}label{display:block;font-weight:600;margin:26px 0 6px}input{width:100%;font:inherit;font-size:18px;padding:11px;border:1px solid #777;border-radius:2px}button{margin-top:12px;font:inherit;font-weight:600;padding:12px 22px;background:#000;color:#fff;border:0;border-radius:2px;cursor:pointer}:focus-visible{outline:3px solid #17468f;outline-offset:2px}#e{color:#b5121b;font-weight:600;min-height:1.5em;margin:10px 0}</style></head><body><main><h1>The Long Change</h1><p>Army hockey recruiting. For staff only.</p>
<form id="f"><label for="p">Password</label><input id="p" type="password" autocomplete="current-password" autofocus required><button id="b">Open</button><p id="e" role="alert"></p></form></main>
<script>const S="@@S",I="@@I",N=@@N;</script><script id="d" type="text/plain">@@D</script>
<script>const u=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),q=i=>document.getElementById(i);
async function open_(p){const k0=await crypto.subtle.importKey('raw',new TextEncoder().encode(p),'PBKDF2',false,['deriveKey']),k=await crypto.subtle.deriveKey({name:'PBKDF2',salt:u(S),iterations:N,hash:'SHA-256'},k0,{name:'AES-GCM',length:256},false,['decrypt']);const z=await crypto.subtle.decrypt({name:'AES-GCM',iv:u(I)},k,u(q('d').textContent));return new Response(new Blob([z]).stream().pipeThrough(new DecompressionStream('gzip'))).text()}
q('f').onsubmit=async e=>{e.preventDefault();q('e').textContent='';q('b').textContent='Opening';q('b').disabled=true;try{const h=await open_(q('p').value);document.open();document.write(h);document.close()}catch(x){q('e').textContent=crypto.subtle?'That password is not right. Check capital letters and try again.':'Open this page with https:// at the front of the address.';q('b').textContent='Open';q('b').disabled=false;q('p').select()}}</script></body></html>'''
for a,v in(('@@S',b(salt)),('@@I',b(iv)),('@@N',str(N)),('@@D',b(blob))): page=page.replace(a,v,1)
os.makedirs('share',exist_ok=True); open('share/index.html','w',encoding='utf-8').write(page); print('Made share/index.html,',round(len(page)/1e6,1),'MB. ')
