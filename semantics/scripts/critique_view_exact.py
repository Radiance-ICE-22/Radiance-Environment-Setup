"""Is the object really in the drone's image from the approach point? Rendered depth, per pixel (GPU, ~15 s; needs after.json from critique_approach_after.py).
  python critique_view_exact.py <dir>   writes <dir>/view.json
Three points per goal: a = camera side (no search), n = the first search (30 Dec, lines only; from after.json), v = query.find_approach now.
Visible = share of the central half of the box inside the level camera's frame whose first surface along the ray is the box or behind it (3 cm)."""
import sys,json,glob,time,numpy as np,torch; from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics')
from radiance_semantics import evaluate as E
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.store import read_table; from radiance_semantics.cameras import in_workspace, load_pipeline
from radiance_semantics.lift import gaussians_from_model
from radiance_semantics.render import render_features, viewmat_from_c2w
W,H,F=640,360,463.
def share(g,a,cen,l,h,tol=.03):
    b=(cen-a)*np.array([1,1,0.]); b=b/np.linalg.norm(b); a=a+CAMERA_FORWARD*b; r=np.cross(b,[0,0,1.]); u=np.cross(r,b)
    M=np.column_stack([r,u,-b]); c2w=torch.tensor(np.column_stack([M,a]),dtype=torch.float32,device='cuda'); K=torch.tensor([[F,0,W/2],[0,F,H/2],[0,0,1.]],device='cuda')
    z=(-(g.means-c2w[:3,3])@c2w[:3,2])[:,None]
    with torch.no_grad(): d=render_features(g,torch.cat([z,torch.ones_like(z)],1),viewmat_from_c2w(c2w),K,W,H)[0]
    D=(d[...,0]/d[...,1].clamp_min(1e-6)).cpu().numpy()
    q=cen+(np.random.default_rng(0).uniform(-.25,.25,(400,3))*(h-l)); v=q-a; pc=v@M; zz=-pc[:,2]; x=np.floor(W/2+F*pc[:,0]/zz).astype(int); y=np.floor(H/2-F*pc[:,1]/zz).astype(int); fr=(zz>.05)&(x>=0)&(x<W)&(y>=0)&(y<H)
    with np.errstate(divide='ignore',invalid='ignore'): t0=np.minimum((l-a)/v,(h-a)/v).max(1)
    free=np.zeros(len(q),bool); free[fr]=D[y[fr],x[fr]]>=np.clip(t0,0,1)[fr]*zz[fr]-tol
    return float(free.mean()),float(fr.mean())
if __name__=='__main__':
    AP=sys.argv[1]; st=Settings(); out=[]
    for kv in sys.argv[2:]: k,v=kv.split('='); setattr(st,k,float(v))
    for s in ['backroom','flightroom','mid_gate','src_open_fixed']:
        run=find_scene_run(Path(R+'/figs'),s); sc=E.load_scene(run.scene_dir); tb=read_table(run.backend_dir('lift','')); t0=time.time(); sol=solid_grid(tb); tg=time.time()-t0; T=[]
        with in_workspace(run): _,p,_,_=load_pipeline(run); g=gaussians_from_model(p.model); del p
        B={}; S={}
        for fn in glob.glob(f'{run.semantics_dir}/{run.run}/eval/*/L-C.json')+glob.glob(f'{run.semantics_dir}/{run.run}/eval/L-C.json')+[f'{R}/sem_arch_2026-12-24/adopt/{s}/pool4/L-C.json']:
            for r in (json.load(open(fn))['records'] if Path(fn).exists() else []):
                if r['top'] and r.get('hit_box'): B[r['text']]=r['top']; S[r['text']]=Path(fn).parent.name
        for o in json.load(open(AP+'/after.json')):
            if o['scene']!=s: continue
            c=B[o['text']]; b=to_splat(np.stack([c['box']['lo'],c['box']['hi']])); l,h=b.min(0),b.max(0); cen=to_splat(c['centroid']); a=np.array(o['a']); t0=time.time(); v,pv,mv=find_approach(a,cen,(l,h),sc,sol,st); T.append(time.time()-t0)
            P=dict(a=a,n=np.array(o['n']),v=v); e=dict(scene=s,text=o['text'],dev=S[o['text']]=='folded',pred=pv,mv=mv,mn=o['mv'],size=float(np.linalg.norm(h-l)))
            for k,q in P.items(): e[k]=dict(p=q.tolist(),vis=share(g,q,cen,l,h),gap=gap(q,sc,st),dist=float(np.linalg.norm(np.maximum(0,np.maximum(l-q,q-h)))))
            u=np.array([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4),np.zeros(8)]).T*.2; e['near']=float(np.mean([share(g,v+d,cen,l,h)[0]>=.5 for d in u])); out.append(e)
        print(s,len(T),'goals, grid %.1f s %s cells, search ms median %.0f max %.0f'%(tg,'x'.join(map(str,sol.dims)),1e3*np.median(T),1e3*max(T)),flush=True); del g; torch.cuda.empty_cache()
    json.dump(out,open(AP+'/view.json','w'))
    for n,L in (('all',out),('dev',[e for e in out if e['dev']]),('others',[e for e in out if not e['dev']])):
        print(f'{n} ({len(L)} goals)')
        for k,m in (('a','no search'),('n','first search'),('v','now')):
            vis=np.array([e[k]['vis'][0] for e in L]); fr=np.array([e[k]['vis'][1] for e in L]); gp=np.array([e[k]['gap'] for e in L]); d=np.array([e[k]['dist'] for e in L]); M=np.array([np.linalg.norm(np.subtract(e[k]['p'],e['a']['p'])) for e in L]); mm=M[M>1e-6]
            print('  %-12s mostly not in the image %3d, <10%% %3d, mostly out of frame %3d | gap <.15 %2d | distance to the box median %.2f max %.2f | moved %d, median %.2f max %.2f'%(m,(vis<.5).sum(),(vis<.1).sum(),(fr<.5).sum(),(gp<.15).sum(),np.median(d),d.max(),len(mm),np.median(mm) if len(mm) else 0,M.max()))
    N=[e for e in out if e['v']['vis'][0]<.5]; print('still not in the image:',[(e['scene'][:4],e['text'],round(e['pred'],2),round(e['v']['vis'][0],2),round(e['v']['vis'][1],2),round(e['size'],1)) for e in N])
    print('0.2 m off the point (8 directions), still in the image: %.0f %% of cases; goals under half: %d'%(100*np.mean([e['near'] for e in out if e['v']['vis'][0]>=.5]),sum(e['near']<.5 for e in out if e['v']['vis'][0]>=.5)))
