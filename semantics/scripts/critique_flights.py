"""Clearance, timing, hover and heading on every flight of a single-goal Fly to run (CPU, ~10 s).
  python critique_flights.py <run name> <out.json>"""
import sys,glob,json,numpy as np,torch; from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics')
from radiance_semantics import evaluate as E
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.store import read_table
from scipy.spatial.transform import Rotation as Ro
C=sys.argv[1]; st=Settings(); run=find_scene_run(Path(R+'/figs'),'backroom'); t=read_table(run.backend_dir('lift','')); sc=E.load_scene(run.scene_dir); tr=__import__('scipy.spatial',fromlist=['x']).cKDTree(t.geom[(t.geom[:,3]>=.5)&(t.geom[:,4]<.3),:3])
j=json.load(open(R+f'/figs/.fly_to/{C}/status.json'))['goal']; mat=np.array(j['position']); ex=np.stack([j['extent']['lo'],j['extent']['hi']]); b=to_splat(ex); bl,bh=b.min(0),b.max(0)
g=lambda P: np.array([gap(to_splat(p),sc,st) for p in P]); dn=lambda P: tr.query(to_splat(P),k=5)[0][:,-1]-.19
rows=[]; D=R+f'/figs/SousVide/cohorts/{C}/deployment_data/evals/'
for d in sorted(glob.glob(D+'*')):
    for i,x in enumerate(torch.load(d+'/Maverick_cn.pt',map_location='cpu')):
        T,X,W=np.array(x['Tro']),np.array(x['Xro']),np.array(x['tXUd']); P=X[:,:3]
        if i==0 and not rows:
            p=W[:,1:4]; print('desired path: sparse gap min %.3f, dense min %.3f; goal %s'%(g(p).min(),dn(p).min(),W[-1,1:4].round(3)))
        gp,dp=g(P),dn(P); des=np.stack([np.interp(T,W[:,0],W[:,k]) for k in (1,2,3)],1); ta=np.linalg.norm(P-des,axis=1); k=ta.argmax()
        # time lead: path time of nearest desired point minus actual, at the worst moment
        near=np.linalg.norm(P[:,None]-W[None,:,1:4],axis=2).argmin(1); lead=W[near,0]-T
        gl=W[-1,1:4]; last=T>T[-1]-2; e=np.linalg.norm(P[last]-gl,axis=1); q=X[-1,6:10]; f=Ro.from_quat(q).apply([1,0,0]); v=mat-P[-1]
        yaw=np.degrees((np.arctan2(f[1],f[0])-np.arctan2(v[1],v[0])+np.pi)%(2*np.pi)-np.pi)
        ok=ta.max()<1 and np.linalg.norm(P[-1]-gl)<.5
        rows.append(dict(ev=Path(d).name.split('__',1)[1],i=i,ok=ok,ta=ta.max(),t=T[k],lead=lead[k],lead_half=lead[len(T)//3],gap=gp.min(),gap1=gp[T>1].min(),tg=T[gp.argmin()],dense=dp.min(),td=T[dp.argmin()],start_gap=gp[0],end=float(np.linalg.norm(P[-1]-gl)),dz=P[-1,2]-gl[2],end_gap=gp[-1],hold_max=e.max(),yaw=yaw,sees=bool(view_share(to_splat(P[-1]),to_splat(mat),(bl,bh),solid_grid(t))[0]>=.5),devmax=np.linalg.norm(P[:,None]-W[None,:,1:4],axis=2).min(1).max(),pos=P[gp.argmin()].round(2).tolist()))
json.dump(rows,open(sys.argv[2],'w'),default=float)
A=lambda k:np.array([r[k] for r in rows],float); pr=lambda n,a:print('%-22s median %.3f min %.3f max %.3f'%(n,np.median(a),a.min(),a.max()))
print(len(rows),'flights',sum(r['ok'] for r in rows),'ok'); 
for k in ('end','dz','end_gap','hold_max','devmax','gap','gap1','dense','yaw','ta'): pr(k,A(k))
print('end <.5 / .3 / .2:',(A('end')<.5).sum(),(A('end')<.3).sum(),(A('end')<.2).sum(),' min gap <0 / <.15:',(A('gap')<0).sum(),(A('gap')<.15).sum(),' dense <0/<.15:',(A('dense')<0).sum(),(A('dense')<.15).sum(),' object in the image at the end (half or more)',sum(r['sees'] for r in rows))
print('failures:'); [print('  %-28s %d max off-schedule %.2f m at %.2f s, %+.2f s ahead, end %.2f, gap %.2f'%(r['ev'],r['i'],r['ta'],r['t'],r['lead'],r['end'],r['gap'])) for r in rows if not r['ok']]
print('closest flights:'); [print('  %-28s %d gap %.3f at %.2f s %s, start gap %.3f, dense %.3f at %.2f'%(r['ev'],r['i'],r['gap'],r['tg'],r['pos'],r['start_gap'],r['dense'],r['td'])) for r in sorted(rows,key=lambda r:r['gap'])[:6]]
