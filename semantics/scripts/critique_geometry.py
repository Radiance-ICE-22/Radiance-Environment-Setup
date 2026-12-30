"""Approach-point clearance, peak-Gaussian visibility and local peak for every stored query of a scene (CPU, kitchen env, judge off).
  python critique_geometry.py <scene> <dir>/geo_<scene>.json      then critique_geometry_report.py <dir>
SEMANTIC_PIPELINE_CRITIQUE.md; ~10 min for a large scene."""
import sys, json, os, time, glob
import numpy as np
from pathlib import Path
from dataclasses import replace
R='/home/yutharsan/Radiance'
sys.path.insert(0, R+'/Radiance-Environment-Setup/semantics')
import torch; torch.set_num_threads(3)
from scipy.spatial import cKDTree
from radiance_semantics import evaluate as E
from radiance_semantics.annotations import load, path_for, instances, instance_boxes
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *
from radiance_semantics.query import _rel
from radiance_semantics.store import read_table
from radiance_semantics.verify import QueryVerifier, verify_result, sigmoid
s=sys.argv[1]; out=sys.argv[2]
run=find_scene_run(Path(R+'/figs'),s); data=load(path_for(run))
b=run.backend_dir('lift',''); 
b=b if (b/'index.json').exists() else run.backend_dir('lift','')
table=read_table(b); sc=E.load_scene(run.scene_dir); enc=TextEncoder(); st=replace(Settings(),judge=False)
V=QueryVerifier(); v=V.verifier(run.scene_dir)
geom=np.asarray(table.geom,np.float32); X=geom[:,:3].astype(np.float64); op=geom[:,3]; w=np.asarray(table.weight)
# number of training views that see each Gaussian (depth-tested at 320 px, 5 cm / 3 %)
nv=np.zeros(len(X),np.int32)
for stem,(c2w,fx,fy,cx,cy,W,H) in v.cams.items():
    D=v.depth(stem)
    if D is None: continue
    pc=(X-c2w[:3,3])@c2w[:3,:3]; z=-pc[:,2]; ok=z>0.1
    zz=np.where(ok,z,1); u=((cx+fx*pc[:,0]/zz)*D.shape[1]/W); y=((cy-fy*pc[:,1]/zz)*D.shape[0]/H)
    ok&=(u>=0)&(u<D.shape[1])&(y>=0)&(y<D.shape[0]); i=np.flatnonzero(ok)
    d=D[y[i].astype(int),u[i].astype(int)]
    nv[i[(z[i]<=d+np.maximum(0.05,0.03*d))]]+=1
solid=(op>=0.5)&(geom[:,4]<0.3)
T=cKDTree(X[solid])
qs=[q for q in data['queries'] if (q.get('negative') or q.get('position') is not None)]
if s=='src_open_fixed': pass
full=lambda t: None
class Filt:                                  # same table, Gaussians seen by < 5 views get weight 0 (LERF's visibility filter)
    pass
F=Filt(); F.__dict__.update(clip_scales=table.clip_scales,clip=table.clip,geom=table.geom,weight=np.where(nv>=5,w,0),dino=None,index=table.index)
C=np.array([c[0][:3,3] for c in v.cams.values()]); fwd=-np.array([c[0][:3,2] for c in v.cams.values()])
recs=[]
for q in qs:
    t=q['text']; res,rel=run_query(table,sc,t,enc,st,return_relevancy=True)
    val=(op>=0.1)&(rel>0); idx=np.flatnonzero(val); top=idx[np.argpartition(rel[idx],-100)[-100:]]
    r={'text':t,'set':q.get('set'),'neg':bool(q.get('negative')),'peak':res['peak'],'peak_lt5':float((nv[top]<5).mean()),'peak_lt1':float((nv[top]<1).mean()),'n':len(res['candidates'])}
    V.apply(res,run.scene_dir,t,st)
    r['acc']=res['accepted']; r['score']=res['verify'].get('accept_score'); r['rank']=res['verify'].get('chosen_relevancy_rank')
    sco=lambda rs: E.score_instances(rs,instances(q),instance_boxes(q)) if not q.get('negative') else {}
    r['hit']=sco(res).get('hit_box'); r['hit_old']=sco(res).get('hit')
    if res['candidates']:
        c=res['candidates'][0]; lo,hi=np.array(c['box']['lo']),np.array(c['box']['hi']); cen=np.array(c['centroid']); a=np.array(c['approach'])
        p=to_splat(np.stack([lo,hi])); l2,h2=p.min(0)-.05,p.max(0)+.05
        m=val&np.all((X>=l2)&(X<=h2),axis=1); rr=np.sort(rel[m])[::-1][:100]
        loc=float(rr.mean()) if len(rr) else 0.
        r.update(local_peak=loc,score_local=loc*c['owl']*sigmoid(c.get('contrast') or 0.0),owl_views=c['owl_views'],amb=res['ambiguous'],
          diag=float(np.linalg.norm(hi-lo)),err=sco(res).get('error'),gap=c['gap'],gap_ok=c['gap_ok'],
          d_cen=float(np.linalg.norm(a-cen)),d_box=box_distance(a,lo,hi),dz=float(a[2]-cen[2]),centroid=cen.tolist(),approach=a.tolist())
        ap=to_splat(a); cs=to_splat(cen); dk=T.query(ap,k=5)[0]; r['gap_dense']=float(dk[-1]-0.19)
        seg=np.linspace(0,1,60)[:,None]; P=ap+(cs-ap)*seg; inb=np.all((P>=l2-.1)&(P<=h2+.1),axis=1); k=int(np.argmax(inb)) if inb.any() else 60
        r['los_blocked']=bool((T.query(P[:k],k=5)[0][:,-1]<0.05).any()) if k else False
        d=cs-C; n=np.linalg.norm(d,axis=1); see=(fwd*d).sum(1)/n>0.82; r['view_ratio']=float(np.percentile(n[see],90)/np.percentile(n[see],10)) if see.sum()>3 else None
    rf,relf=run_query(F,sc,t,enc,st,return_relevancy=True); V.apply(rf,run.scene_dir,t,st)
    r['f_acc']=rf['accepted']; r['f_score']=rf['verify'].get('accept_score'); r['f_hit']=sco(rf).get('hit_box'); r['f_peak']=rf['peak']
    recs.append(r)
json.dump({'scene':s,'nv_lt5':float((nv[(op>=.1)&(w>0)]<5).mean()),'nv_lt1':float((nv[(op>=.1)&(w>0)]<1).mean()),'recs':recs},open(out,'w'))
print(s,len(recs),'done')
