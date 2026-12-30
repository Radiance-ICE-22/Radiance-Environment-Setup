"""Is the object really in view from the approach point? Per-pixel test on rendered depth (GPU, ~10 s; needs after.json from critique_approach_after.py).
  python critique_view_exact.py <dir>

Share of the object's box (central half) whose first surface along the ray is the box or behind, tolerance 3 cm; aimed (camera turned to the object) and level (the drone's own camera, frame included)"""
import sys,json,glob,numpy as np,torch; from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics'); AP=sys.argv[1]
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.cameras import in_workspace, load_pipeline
from radiance_semantics.lift import gaussians_from_model
from radiance_semantics.render import render_features, viewmat_from_c2w
def share(g,a,cen,l,h,level,W=640,H=360,f=463.,tol=.03):
    b=cen-a; b=b*np.array([1,1,0.]) if level else b; b=b/np.linalg.norm(b); fwd=b; r=np.cross(fwd,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,fwd)
    M=np.column_stack([r,u,-fwd]); c2w=torch.tensor(np.column_stack([M,a]),dtype=torch.float32,device='cuda'); K=torch.tensor([[f,0,W/2],[0,f,H/2],[0,0,1.]],device='cuda')
    z=(-(g.means-c2w[:3,3])@c2w[:3,2])[:,None]
    with torch.no_grad(): d=render_features(g,torch.cat([z,torch.ones_like(z)],1),viewmat_from_c2w(c2w),K,W,H)[0]
    D=(d[...,0]/d[...,1].clamp_min(1e-6)).cpu().numpy()
    q=cen+(np.random.default_rng(0).uniform(-.25,.25,(400,3))*(h-l)); v=q-a; pc=v@M; zz=-pc[:,2]; x=np.floor(W/2+f*pc[:,0]/zz).astype(int); y=np.floor(H/2-f*pc[:,1]/zz).astype(int); fr=(zz>.05)&(x>=0)&(x<W)&(y>=0)&(y<H)
    with np.errstate(divide='ignore',invalid='ignore'): t0=np.minimum((l-a)/v,(h-a)/v).max(1)
    ent=np.clip(t0,0,1)*zz; free=np.zeros(len(q),bool); free[fr]=D[y[fr],x[fr]]>=ent[fr]-tol
    return float(free[fr].mean()) if fr.any() else 0.,float(free.mean()),float(fr.mean())
O=json.load(open(AP+'/after.json')); out=[]
for s in ['backroom','flightroom','mid_gate','src_open_fixed']:
    run=find_scene_run(Path(R+'/figs'),s)
    with in_workspace(run): _,p,_,_=load_pipeline(run); g=gaussians_from_model(p.model); del p
    B={}
    for fn in glob.glob(f'{run.semantics_dir}/{run.run}/eval/*/L-C.json')+glob.glob(f'{run.semantics_dir}/{run.run}/eval/L-C.json')+[f'{R}/sem_arch_2026-12-24/adopt/{s}/pool4/L-C.json']:
        for r in (json.load(open(fn))['records'] if Path(fn).exists() else []):
            if r['top'] and r.get('hit_box'): B[r['text']]=r['top']
    if s=='backroom':
        j=json.load(open(R+'/figs/.fly_to/fly_purple_foam_mat/status.json'))['goal']; b=to_splat(np.stack([j['extent']['lo'],j['extent']['hi']])); l,h=b.min(0),b.max(0); cen=to_splat(np.array(j['position']))
        for n,a in (('old point',[.534,-3.099,-.973]),('planned point',j['approach']),('clean flight end',[1.2823,-2.5418,-.9757])): print('mat from',n,'aimed %.2f | level: visible of in-frame %.2f, visible of all %.2f, in frame %.2f'%((share(g,to_splat(np.array(a)),cen,l,h,False)[0],)+share(g,to_splat(np.array(a)),cen,l,h,True)),flush=True)
    for o in O:
        if o['scene']!=s: continue
        c=B[o['text']]; b=to_splat(np.stack([c['box']['lo'],c['box']['hi']])); l,h=b.min(0),b.max(0); cen=to_splat(c['centroid'])
        if np.linalg.norm(cen-o['cen'])>.01: print('box mismatch',s,o['text']); continue
        e=dict(scene=s,text=o['text'],mv=o['mv'])
        for k in ('a','n'):
            if k=='n' and not o['mv']: e['n']=e['a']; continue
            a=np.array(o[k]); e[k]=[share(g,a,cen,l,h,False)[0],*share(g,a,cen,l,h,True)[1:]]
        out.append(e)
    del g; torch.cuda.empty_cache()
json.dump(out,open(AP+'/exact.json','w')); m=[e for e in out if e['mv']]; q=lambda L,k,i,t:sum(e[k][i]<t for e in L)
print(len(out),'goals',len(m),'moved')
for n,L in (('all',out),('moved',m),('not moved',[e for e in out if not e['mv']])):
    print('%-9s n=%d  aimed <50%% visible %d -> %d | in the drone camera <50%% visible %d -> %d, <10%% %d -> %d, <50%% in frame %d -> %d'%(n,len(L),q(L,'a',0,.5),q(L,'n',0,.5),q(L,'a',1,.5),q(L,'n',1,.5),q(L,'a',1,.1),q(L,'n',1,.1),q(L,'a',2,.5),q(L,'n',2,.5)))
