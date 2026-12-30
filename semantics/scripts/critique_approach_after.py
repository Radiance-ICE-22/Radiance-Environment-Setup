"""find_approach on every right goal, checked against rendered depth (GPU, ~15 s; run critique_approach_before.py for the 4 scenes first).
  python critique_approach_after.py <dir>   writes <dir>/after.json
The numbers of the first search (30 Dec) come from this script at afb1552; its visibility test has 15 cm of slack, critique_view_exact.py is the exact one."""
import sys,json,glob,time,numpy as np,torch; from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics')
from radiance_semantics import evaluate as E
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.store import read_table
from radiance_semantics.cameras import in_workspace, load_pipeline
from radiance_semantics.lift import gaussians_from_model
from radiance_semantics.render import render_features, viewmat_from_c2w
st=Settings(); O=[]
def vis(g,a,cen,l,h,W=320,H=240,f=200.):
    """share of the object's central box points whose rendered depth (from a, facing the object) is not in front of the box"""
    b=(a-cen); b=b/np.linalg.norm(b); r=np.cross([0,0,1.],b); r/=max(np.linalg.norm(r),1e-9); u=np.cross(b,r)
    c2w=torch.tensor(np.column_stack([r,u,b,a]),dtype=torch.float32,device='cuda'); vm=viewmat_from_c2w(c2w); K=torch.tensor([[f,0,W/2],[0,f,H/2],[0,0,1.]],device='cuda')
    z=(-(g.means-c2w[:3,3])@c2w[:3,2])[:,None]
    with torch.no_grad(): d=render_features(g,torch.cat([z,torch.ones_like(z)],1),vm,K,W,H)[0]
    D=(d[...,0]/d[...,1].clamp_min(1e-6)).cpu().numpy()
    q=cen+(np.random.default_rng(0).uniform(-.25,.25,(40,3))*(h-l)); pc=(q-a)@np.column_stack([r,u,b]); zz=-pc[:,2]; x=(W/2+f*pc[:,0]/zz).astype(int); y=(H/2-f*pc[:,1]/zz).astype(int); ok=(zz>.1)&(x>=0)&(x<W)&(y>=0)&(y<H)
    near=np.linalg.norm(np.maximum(0,np.maximum(l-a,a-h)))               # distance to the box
    return float((D[y[ok],x[ok]]>=near-.15).mean()) if ok.any() else 0.
for s in ['backroom','flightroom','mid_gate','src_open_fixed']:
    run=find_scene_run(Path(R+'/figs'),s); t=read_table(run.backend_dir('lift','')); sc=E.load_scene(run.scene_dir)
    with in_workspace(run): _,p,_,_=load_pipeline(run); g=gaussians_from_model(p.model); del p
    txt={o['text'] for o in json.load(open(f'{sys.argv[1]}/appr_{s}.json'))['out']}
    top={}
    for f in glob.glob(f'{run.semantics_dir}/{run.run}/eval/*/L-C.json')+glob.glob(f'{run.semantics_dir}/{run.run}/eval/L-C.json')+[f'{R}/sem_arch_2026-12-24/adopt/{s}/pool4/L-C.json']:
        for r in (json.load(open(f))['records'] if Path(f).exists() else []):
            if r['text'] in txt and r['top'] and r.get('hit_box'): top[r['text']]=r['top']
    sol=solid_grid(t); tr=__import__('scipy.spatial',fromlist=['x']).cKDTree(t.geom[(t.geom[:,3]>=.5)&(t.geom[:,4]<.3),:3]); T=[]
    for x,c in top.items():
        b=to_splat(np.stack([c['box']['lo'],c['box']['hi']])); l,h=b.min(0),b.max(0); cen=to_splat(c['centroid']); a=approach_point(cen,sc,st)[0]
        t0=time.time(); n,seen,mv=find_approach(a,cen,(l,h),sc,sol,st); T.append(time.time()-t0)
        O.append(dict(scene=s,text=x,g0=gap(a,sc,st),g1=gap(n,sc,st),dense1=float(tr.query(n,k=5)[0][-1]-.19),mv=mv,seen=seen>=.5,v0=vis(g,a,cen,l,h),v1=vis(g,n,cen,l,h) if mv else None,a=a.tolist(),n=n.tolist(),cen=cen.tolist()))
    print(s,len(top),'search ms median %.0f max %.0f'%(1e3*np.median(T),1e3*max(T)),flush=True); del g; torch.cuda.empty_cache()
json.dump(O,open(sys.argv[1]+'/after.json','w'))
M=[o for o in O if o['mv']]; f=lambda L,k,t: sum(o[k]<t for o in L)
print('goals',len(O),'moved',len(M),'median move %.2f max %.2f'%(np.median([o['mv'] for o in M]),max(o['mv'] for o in M)))
print('gap<.15 before/after',f(O,'g0',.15),f(O,'g1',.15),' gap<0',f(O,'g0',0),f(O,'g1',0),' dense<0 after',f(O,'dense1',0),'dense<.15 after',f(O,'dense1',.15),' distance to centroid after: max %.2f'%max(np.linalg.norm(np.array(o['n'])-o['cen']) for o in O))
print('rendered visibility of the object, moved goals: before median %.2f, after %.2f; <50%% visible before %d after %d of %d; got worse by >.2: %d'%(np.median([o['v0'] for o in M]),np.median([o['v1'] for o in M]),sum(o['v0']<.5 for o in M),sum(o['v1']<.5 for o in M),len(M),sum(o['v1']<o['v0']-.2 for o in M)))
K=[o for o in O if not o['mv']]; print('not moved: <50%% visible %d of %d'%(sum(o['v0']<.5 for o in K),len(K)), [(o['scene'],o['text']) for o in K if o['v0']<.5][:12])
print('worse:',[(o['scene'],o['text'],round(o['v0'],2),round(o['v1'],2),round(o['mv'],2)) for o in M if o['v1']<o['v0']-.2])
