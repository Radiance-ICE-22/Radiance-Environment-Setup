"""Tables of docs/SEMANTIC_PIPELINE_CRITIQUE.md from critique_geometry.py's output:  critique_geometry_report.py <dir>"""
import json,glob,sys,os
import numpy as np
S=sys.argv[1]; R=[]
for f in sorted(glob.glob(S+'/geo_*.json')):
    d=json.load(open(f)); print(d['scene'],'Gaussians seen by <5 views %.3f, by 0 %.3f'%(d['nv_lt5'],d['nv_lt1']),len(d['recs'])); 
    for r in d['recs']: r['scene']=d['scene']; R.append(r)
P=[r for r in R if not r['neg']]; N=[r for r in R if r['neg']]; A=[r for r in P if r['acc'] and r['hit']]
f=lambda L,k: sum(bool(r[k]) for r in L)
def rep(n,L):
    g=np.array([r['gap'] for r in L]); gd=np.array([r['gap_dense'] for r in L]); 
    print(f"{n}: n={len(L)} gap<0.15 {np.sum(g<.15)}  gap<0 {np.sum(g<0)} | dense<0.15 {np.sum(gd<.15)} dense<0 {np.sum(gd<0)} | sparse ok but dense<0: {np.sum((g>=.15)&(gd<0))} | LoS blocked {f(L,'los_blocked')} | inside goal box {sum(r['d_box']<=0 for r in L)}, <0.19 m of box {sum(r['d_box']<.19 for r in L)} | centroid dist med {np.median([r['d_cen'] for r in L]):.2f} p90 {np.percentile([r['d_cen'] for r in L],90):.2f} >1.5m {sum(r['d_cen']>1.5 for r in L)} | err med {np.median([r['err'] for r in L]):.2f} >0.75 {sum(r['err']>.75 for r in L)}")
for s in sorted({r['scene'] for r in R}): rep(s,[r for r in A if r['scene']==s])
rep('ALL',A)
uniq={}
for r in A: uniq.setdefault((r['scene'],tuple(np.round(np.array(r['centroid'])/0.5).astype(int))),r)
rep('ONE PER PLACE',list(uniq.values()))
print('ambiguous among accepted right',f(A,'amb'),'/',len(A),' accepted wrong',sum(r['acc'] and not r['hit'] for r in P),' absents',f(N,'acc'),'/',len(N))
print('peak top-100 seen by <5 views: median %.2f, share of queries with >half: pos %.2f neg %.2f'%(np.median([r['peak_lt5'] for r in R]),np.mean([r['peak_lt5']>.5 for r in P]),np.mean([r['peak_lt5']>.5 for r in N])))
z=lambda ac,h: (sum(r[ac] and r[h] for r in P),sum(r[ac] and not r[h] for r in P),sum(r[ac] for r in N))
print('no-judge check at 0.072: baseline right/wrong/absent',z('acc','hit'),' visibility filter',z('f_acc','f_hit'),' right goal chosen',f(P,'hit'),f(P,'f_hit'))
for r in R: r['l_acc']=(r.get('score_local') or 0)>=.072
print('peak from chosen candidate:',z('l_acc','hit'), 'reranked',sum((r['rank'] or 1)>1 for r in R),'accepted&reranked',sum((r['rank'] or 1)>1 and r['acc'] for r in R))
def fit(sc,h,fr=.02):
    neg=sorted([(r.get(sc) or 0) for r in N],reverse=True); t=neg[int(fr*len(neg))]+1e-9
    return round(t,4),sum((r.get(sc) or 0)>t and r[h] for r in P),sum((r.get(sc) or 0)>t and not r[h] for r in P)
print('refit at 2% absents (thr,right,wrong): base',fit('score','hit'),'filter',fit('f_score','f_hit'),'local',fit('score_local','hit'),' 5%:',fit('score','hit',.05),fit('f_score','f_hit',.05),fit('score_local','hit',.05))
print('right goal chosen but 0/1 goal-check views',sum(r['hit'] and r.get('owl_views',0)<=1 for r in P),' 0 views',sum(bool(r['hit']) and r.get('owl_views',0)==0 for r in P),[r['scene']+':'+r['text'] for r in P if r['hit'] and r.get('owl_views',0)==0])
v=[r['view_ratio'] for r in uniq.values() if r.get('view_ratio')]; print('far/near (p90/p10) view distance per object: median %.1f, p90 %.1f'%(np.median(v),np.percentile(v,90)))
print('worst approach:'); 
for r in sorted(uniq.values(),key=lambda r:r['gap_dense'])[:12]: print('  ',r['scene'],r['text'],'sparse gap',r['gap'],'dense',round(r['gap_dense'],2),'d_cen',round(r['d_cen'],2),'inside' if r['d_box']<=0 else '')
print('longest:',[(r['scene'],r['text'],round(r['d_cen'],1)) for r in sorted(uniq.values(),key=lambda r:-r['d_cen'])[:8]])
print('errors > .75 yet hit:',[(r['scene'],r['text'],r['err'],round(r['diag'],1)) for r in A if r['err']>.75][:20])
from collections import defaultdict
print('objects behind the present queries (0.5 m cells):',len(uniq),'of',len(A),'accepted-right queries')
