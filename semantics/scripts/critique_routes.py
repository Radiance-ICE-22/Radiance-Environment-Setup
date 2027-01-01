"""(Run at e83c96e: fly_to.route plans its route since then, see route_clearance.py.) Can Fly to reach the approach points? fly_to.route on every goal of view.json with the real course solver (CPU, 10 processes, ~5 min for the ~100 moved goals; --time runs 3).
  python critique_routes.py <dir>   writes <dir>/routes.json
Points: n = first search (30 Dec), v = query.find_approach now. Way "after": the route is chosen on the course without the 2 s hover, which is
added afterwards (Fly to until 31 Dec); "with": every candidate course is checked with the hover. Both report the clearance of the course that is flown."""
import sys,json,copy,time,numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
R='/home/yutharsan/Radiance'; sys.path[:0]=[R+'/Radiance-Environment-Setup/semantics',R+'/Radiance-Environment-Setup/figs']; ROOT=Path(R+'/figs')
import fly_to as FT
from course_tools import as_float_course, load_cfg
from radiance_semantics import evaluate as E
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import to_course, to_splat, Scene
P=load_cfg(str(ROOT),'pilots',FT.EXPERT); HZ,L2=P['track']['hz'],P['plan']['use_l2_time']; C={}
def fast():
    """FiGS rebuilds the same Legendre derivatives for every sample (0.9 s per course); cached and vectorised here, positions only."""
    from numpy.polynomial import legendre as L; import figs.tsplines.min_time_snap as M; import figs.utilities.polynomial_helper as ph; import figs.utilities.transform_helper as th
    D={(i,j):L.legder(np.eye(16)[j],i) if i else np.eye(16)[j] for i in range(8) for j in range(16)}
    def As(Tsm,dtp,Nco,Ndr=1):
        tau=ph.normalize_time(np.asarray(Tsm,float),0.0,dtp); T=np.array([[(2/dtp)**i*L.legval(tau,D[i,j]) for j in range(Nco)] for i in range(Ndr)]); return [T[:,:,k] for k in range(len(tau))]
    def TsFO(dT,Pn,Ndr,hz):
        E_=np.hstack((0.,np.cumsum(dT))); n=int(np.ceil(E_[-1]*hz))+1; Ts=np.linspace(0,(n-1)/hz,n); FO=np.zeros((n,Pn.shape[1],Ndr)); k=np.clip(np.searchsorted(E_,Ts,side='right')-1,0,len(dT)-1)
        for s in range(len(dT)):
            m=k==s; FO[m,:,0]=L.legval(np.asarray(ph.normalize_time(np.minimum(Ts[m]-E_[s],dT[s]),0.0,dT[s])),Pn[s].T).T
        return Ts,FO
    for mod in {id(m):m for m in (ph,getattr(M,'ph',ph))}.values(): mod.generate_As=As
    th.dTPn_to_TsFO=TsFO
def path(c):
    from figs.tsplines.min_time_snap import MinTimeSnap
    return MinTimeSnap(as_float_course(copy.deepcopy(c))['waypoints'],HZ,None,L2).get_desired_trajectory()[1][:,0:3,0]
def solve(c,tr): return round(float(tr.query(to_splat(path(c)),k=5)[0][:,-1].min()-.19),3)
def held(c): c=copy.deepcopy(c); FT.add_hold(c['waypoints']['keyframes']); return c
def one(j):
    if 'fast' not in C: fast(); C['fast']=1
    e,geo=j; s=e['scene']
    if s not in C: C[s]=E.load_scene(find_scene_run(ROOT,s).scene_dir).kdtree()
    tr,r,n=C[s],dict(scene=s,text=e['text'],mv=e['mv'],mn=e['mn'],dev=e['dev']),0
    for k in ('n','v'):
        if k=='v' and np.allclose(e['v']['p'],e['n']['p']): r['v']=r['n']; continue
        ap=to_course(np.array(e[k]['p'])).round(3).tolist(); face=e.get('cen') or ap; start,_=FT.pick_start('auto',geo,ap); box=geo.get('waypoint_box')
        c1=FT.route(start,ap,face,box,lambda c:solve(c,tr)); c2=FT.route(start,ap,face,box,lambda c:solve(held(c),tr))
        r[k]=dict(checked=c1[3],after=solve(held(c1[0]),tr),**{'with':c2[3]},start=float(tr.query(to_splat(np.array(start[:3])),k=5)[0][-1]-.19),len=c2[1],via='via' in c2[0]['waypoints']['keyframes'])
    return r
if __name__=='__main__':
    t0=time.time(); V=json.load(open(sys.argv[1]+'/view.json')); V=[e for e in V if e['mv']>0 or e['mn']>0] if '--all' not in sys.argv else V
    G={s:FT.scene_geometry(ROOT,s) for s in {e['scene'] for e in V}}; J=[(e,G[e['scene']]) for e in V]
    if '--time' in sys.argv: J=J[:3]
    with ProcessPoolExecutor(10) as ex: O=list(ex.map(one,J,chunksize=1))
    json.dump(O,open(sys.argv[1]+'/routes.json','w')); A=lambda k,f:np.array([o[k][f] for o in O]); print(len(O),'goals %.0f s'%(time.time()-t0))
    for k,m in (('n','first search'),('v','now')):
        for f,w in (('checked','as checked, no hover'),('after','hover added after'),('with','checked with hover')): g=A(k,f); print('%-12s %-22s blocked (< 0) %2d, tight (< 0.15 m) %2d, median %.3f'%(m,w,(g<0).sum(),(g<.15).sum(),np.median(g)))
    print('start itself tight (< 0.15 m): %d'%(A('v','start')<.15).sum())
    print('blocked now, checked with the hover:',[(o['scene'][:5],o['text'],o['n']['with'],o['v']['with']) for o in O if o['v']['with']<0]); print('blocked after the first search:',[(o['scene'][:5],o['text'],o['n']['with'],o['v']['with']) for o in O if o['n']['with']<0])
