h=open('site/index.html',encoding='utf-8').read(); d=open('site/data.json',encoding='utf-8').read().replace('</','<\\/')
i=h.rindex('<script>'); open('hockey-scouting.html','w',encoding='utf-8').write(h[:i]+'<script>window.DATA='+d+'</script>\n'+h[i:])
