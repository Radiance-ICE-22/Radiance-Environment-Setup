"""Why the camera-side approach point is tight or blocked, and whether a usable one exists (CPU, seconds per scene; run critique_geometry.py first).
  python critique_approach_before.py <scene> <dir>   reads <dir>/geo_<scene>.json, writes <dir>/appr_<scene>.json"""
import sys,json,glob,numpy as np; from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics')
from scipy.spatial import cKDTree
from radiance_semantics import evaluate as E
from radiance_semantics.annotations import load,path_for
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.store import read_table
from radiance_semantics.verify import OwlVerifier
s=sys.argv[1]; run=find_scene_run(Path(R+'/figs'),s); t=read_table(run.backend_dir('lift','')); g=np.asarray(t.geom,np.float32); sc=E.load_scene(run.scene_dir); v=OwlVerifier(run.scene_dir); st=Settings()
G={r['text']:r for r in json.load(open(f'{sys.argv[2]}/geo_{s}.json'))['recs'] if not r['neg'] and r['acc'] and r['hit']}
rec={}
for f in glob.glob(f'{run.semantics_dir}/{run.run}/eval/*/L-C.json')+glob.glob(f'{run.semantics_dir}/{run.run}/eval/L-C.json')+[f'{R}/sem_arch_2026-12-24/adopt/{s}/pool4/L-C.json']:
    for r in (json.load(open(f))['records'] if Path(f).exists() else []):
        if r['text'] in G and r['top'] and np.allclose(r['top']['centroid'],G[r['text']]['centroid'],atol=.02): rec[r['text']]=r['top']
X=g[(g[:,3]>=.5)&(g[:,4]<.3),:3].astype(float); T=cKDTree(X); K=sc.kdtree(); lo_w,hi_w=sc.camera_box(.5)
def clear(a,b,l,h):            # first solid hit on a→b before the goal box (+0.1 m)
    P=a+(b-a)*np.linspace(0,1,80)[:,None]; i=np.all((P>=l-.1)&(P<=h+.1),axis=1); k=int(np.argmax(i)) if i.any() else 80
    return k==0 or not (T.query(P[:k],k=5)[0][:,-1]<.05).any()
rng=np.random.default_rng(0); out=[]; val=[]
ann={q['text']:q for q in load(path_for(run))['queries']}
for x,c in rec.items():
    b=to_splat(np.stack([c['box']['lo'],c['box']['hi']])); l,h=b.min(0),b.max(0); cen=to_splat(c['centroid']); a=to_splat(c['approach'])
    d,i=K.query(a,k=5); own=np.all((sc.sparse_xyz[i]>=l-.15)&(sc.sparse_xyz[i]<=h+.15),axis=1).mean()
    los=clear(a,cen,l,h)
    # does any usable point exist? 36 directions, 0.8..2.5 m from the centroid, 3 heights in the waypoint box
    A=[]
    for r in np.arange(.8,2.6,.2):
        for th in np.arange(0,2*np.pi,np.pi/18):
            for z in np.unique(np.clip([cen[2],a[2],(lo_w[2]+hi_w[2])/2],lo_w[2],hi_w[2])): A.append([cen[0]+r*np.cos(th),cen[1]+r*np.sin(th),z])
    A=np.array(A); A=A[np.all((A>=lo_w-1e-6)&(A<=hi_w+1e-6),axis=1)]; gd=K.query(A,k=5)[0][:,-1]-.19 if len(A) else np.zeros(0); ok=A[gd>=.15] if len(A) else A
    ok=ok[np.argsort(np.linalg.norm(ok-a,axis=1))]; best=next((p for p in ok if clear(p,cen,l,h)),None)
    out.append(dict(scene=s,text=x,gap=c['gap'],own=float(own),los=bool(los),exists_gap=bool(len(ok)),exists=best is not None,move=float(np.linalg.norm(best-a)) if best is not None else None,half=float(np.max(h[:2]-l[:2])/2),pos=ann[x]['position'],inst=int(G[x].get('rank') or 1)))
    for stem in rng.permutation(list(v.cams))[:25]:      # validate the proxy against rendered depth
        c2w=v.cams[stem][0]; W,H=v.cams[stem][5:7]; u,y,z=v.project(stem,cen[None]); D=v.depth(stem)
        if D is None or not(0<=u[0]<W and 0<=y[0]<H and z[0]>.5): continue
        dv=D[int(y[0]*D.shape[0]/H),int(u[0]*D.shape[1]/W)]; ext=np.linalg.norm(h-l)/2
        if abs(dv-(z[0]-ext))<.15: continue                # borderline
        val.append((bool(dv<z[0]-ext-.15),not clear(c2w[:3,3],cen,l,h)))
json.dump(dict(out=out,val=val),open(f'{sys.argv[2]}/appr_{s}.json','w'))
