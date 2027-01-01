"""Do Fly to's routes clear the scenery? One via point (Fly to until e83c96e) against route_plan.py, on every right goal (1 Jan 2027, SEMANTIC_PIPELINE_CRITIQUE.md; CPU)
  python route_clearance.py run <dir> [i/n]   plans both routes of every goal in <dir>/clearer.pkl (approach_clearance.py goals) and measures them with FiGS's own solver,
                                              hover included; writes <dir>/planned_<i>.pkl (8 processes, ~4 min for all; i/n = part i of n)
  python route_clearance.py report <dir>      the tables (~5 s)
  python route_clearance.py solid <dir>       the same routes against the splat's solid Gaussians, which also cover plain walls (5 cm voxels, ~15 s)
  python route_clearance.py touch <dir>       share of flights that would touch: gap lost by stored default-student flights where the course has < 0.5 m (~20 s)"""
import copy,glob,math,pickle,sys,time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
import numpy as np
R=Path.home()/'Radiance'; REPO=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(REPO/'semantics'),str(REPO/'figs'),str(REPO/'semantics/scripts')]; ROOT=R/'figs'
import fly_to as FT, route_plan as rp, svnet_contact as sc
C={}
def scenes(names):
    """geometry and planner of every scene, with its grids: made once, the worker processes inherit them"""
    G={s:FT.scene_geometry(ROOT,s) for s in names}
    for s in names: C[s]=rp.Planner(sc.scenery(ROOT,s),G[s]['waypoint_box']); C[s].gap_fast(np.zeros((1,3))); C[s].ways(C[s].lo,C[s].hi)
    return G
def old_route(start,ap,cen,wbox,pl):
    """fly_to.route until e83c96e: straight from a gap of 0.15 m, else the best of 60 courses with one via point"""
    def course(V): c,d,_=FT.course_through(start,V,ap,cen); FT.add_hold(c['waypoints']['keyframes']); return c
    dx,dy=ap[0]-start[0],ap[1]-start[1]; n=math.hypot(dx,dy) or 1.; side=(-dy/n,dx/n); V=[[]]
    for f in (.5,1/3,2/3):
        mid=[start[i]+f*(ap[i]-start[i]) for i in range(3)]; V+=[[FT.clamp([mid[0]+o*side[0],mid[1]+o*side[1],z],wbox)] for o in (0.,-.5,.5,-1.,1.) for z in (-.7,-1.,-1.3,-1.6)]
    K=[course(v) for v in V]; g=[float(pl.measure([[k]],pl.anchors([start]),exact=True)[1][0]) for k in K]
    return K[0] if g[0]>=.15 else K[int(np.argmax(g))]
def real(c,pl):
    """the course as Fly to's last check sees it (course_tools.py preview), plus yaw rate and the way out of the waypoint box"""
    from course_tools import as_float_course,load_cfg; from figs.dynamics.external_forces import ExternalForces; from figs.tsplines.min_time_snap import MinTimeSnap; import figs.utilities.transform_helper as th
    f=load_cfg(ROOT,'frames','carl'); T,F=MinTimeSnap(as_float_course(copy.deepcopy(c))['waypoints'],20,None,False).get_desired_trajectory(); U=th.TsFO_to_tXU(T,F,f['mass'],f['motor_thrust_coeff'],ExternalForces(None))
    P,v=F[:,:3,0],np.linalg.norm(F[:,:3,1],axis=1); g=pl.gap(P); k=c['waypoints']['keyframes']; lack=pl._lack(P[None],pl.anchors([[r[0] for r in k[n]['fo'][:3]] for n in ('start','goal')]),True)[0].max()
    return dict(gap=float(g.min()),lack=float(lack),length=float(np.linalg.norm(np.diff(P,axis=0),axis=1).sum()),time=float(T[-1]),vmax=float(v.max()),amax=float(np.linalg.norm(F[:,:3,2],axis=1).max()),yaw=float(np.abs(np.gradient(F[:,3,0],T)).max()),
                thrust=float(-U[:,11].min()),rate=float(np.abs(U[:,12:15]).max()),out=float(np.maximum(pl.lo-P,P-pl.hi).max()),vias=sum(n.startswith('via') for n in k),course=c)
def solid(a):
    import critique_view_exact as cv; from radiance_semantics import query as q; from scipy.ndimage import distance_transform_edt
    s,L=a; grid=q.solid_grid(cv.read_table(cv.find_scene_run(ROOT,s).backend_dir('lift',''))); H=.05; P=[[q.to_splat(rp.smooth_paths([x[k]['course']['waypoints']['keyframes']])[1][0]) for k in ('old','new')] for x in L]; A=np.vstack(sum(P,[])); lo=A.min(0)-1.2; n=np.ceil((A.max(0)+1.2-lo)/H).astype(int)+1
    G=np.stack(np.meshgrid(*[lo[i]+H*np.arange(n[i]) for i in range(3)],indexing='ij'),-1).reshape(-1,3); D=distance_transform_edt(~np.concatenate([grid(g) for g in np.array_split(G,40)]).reshape(n))*H-rp.BODY-H/2; at=lambda p:D[tuple(np.round((p-lo)/H).astype(int).T)]
    return [(s,x['text'],at(o).min(),at(w).min(),at(w[[0,-1]]).min(),x['old']['gap'],x['new']['gap'],q.to_course(w[at(w).argmin()]).round(2).tolist()) for x,(o,w) in zip(L,P)]
def lost(c):
    import json,torch; from scipy.spatial import cKDTree
    tree,out=None,[]
    for k,e in json.load(open(ROOT/f'.svnet_pipeline_state/{c}/evals.json')).items():
        f=ROOT/'SousVide'/e['dir']/'Maverick_cn.pt'
        if not e['method'].startswith('eval_') or e['seed'] not in (0,1) or 'Maverick_cn' not in e['pilots'] or any(x in k for x in ('offset','scale','check')) or not f.exists(): continue
        tree=tree or sc.scenery(ROOT,e['scene']); gap=lambda p:tree.query(p,k=sc.K)[0][:,-1]-sc.BODY
        for tr in torch.load(f,map_location='cpu'):
            F,U=np.asarray(tr['Xro'],float)[:,:3],np.asarray(tr['tXUd'],float); U=(U if U.shape[0]<U.shape[1] else U.T)[1:4].T; g=gap(U)[cKDTree(U).query(F)[1]]; m=g<.5
            if m.any(): out.append((g-gap(F))[m].max())
    return out
def one(a):
    from radiance_semantics.query import to_course; from threadpoolctl import threadpool_limits
    o,geo=a; s=o['scene']; threadpool_limits(1); pl=C[s]; ap,cen=to_course(o['new']).round(3).tolist(),to_course(o['cen']).tolist(); start,_=FT.pick_start('auto',geo,ap); r=dict(scene=s,text=o['text'],dev=o['dev'],ends=[g for _,g in pl.anchors([start,ap])],direct=math.dist(start,ap))
    r['old']=real(old_route(start,ap,cen,geo['waypoint_box'],pl),pl); t=time.time(); c,_,_,V=FT.route(start,ap,cen,geo['waypoint_box'],pl); r['s']=time.time()-t; r['fast']=float(pl.measure([[c]],pl.anchors([start,ap]),exact=True)[1][0]); r['new']=real(c,pl); return r
if __name__=='__main__':
    d=sys.argv[2]; t0=time.time()
    if sys.argv[1]=='run':
        i,n=map(int,(sys.argv[3] if len(sys.argv)>3 else '0/1').split('/')); O=pickle.load(open(d+'/clearer.pkl','rb')); G=scenes(sorted({o['scene'] for o in O}))
        with ProcessPoolExecutor(8) as ex: X=list(ex.map(one,[(o,G[o['scene']]) for o in O][i::n],chunksize=1))
        pickle.dump(X,open(f'{d}/planned_{i}.pkl','wb')); print(len(X),'goals, %.0f s, %.1f s per new route'%(time.time()-t0,np.mean([x['s'] for x in X])))
        sys.exit()
    X=sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob(d+'/planned_*.pkl'))],[])
    if sys.argv[1]=='solid':
        with ProcessPoolExecutor(4) as ex: O=sum(ex.map(solid,[(s,[x for x in X if x['scene']==s]) for s in sorted({x['scene'] for x in X})]),[])
        g=np.array([o[2:5] for o in O]); [print('gap to solid Gaussians, %-10s < 0 %d, 0-.1 %d, .1-.15 %d, .15-.2 %d, .2-.25 %d, >= .25 %d, median %.3f'%(n,*np.histogram(g[:,k],[-9,0,.1,.15,.2,.25,9])[0],np.median(g[:,k]))) for k,n in enumerate(('old','new','ends alone'))]
        print('tightest new routes:'); [print('   %s %s: solid old %.2f new %.2f ends %.2f | sparse old %.2f new %.2f | at %s'%o) for o in sorted(O,key=lambda o:o[3])[:6]]
    elif sys.argv[1]=='touch':
        for n,cs in (('7 cohorts',['fly_cart','fly_purple_foam_mat','fly_purple_foam_mat_view','p6_whiteboard_hold','p6_gate_early','p6_sem_tool_box','p6_sem_whiteboard']),('the 4 flown with the end hover',['fly_cart','fly_purple_foam_mat','fly_purple_foam_mat_view','p6_whiteboard_hold'])):
            with ProcessPoolExecutor(7) as ex: L=np.array(sum(ex.map(lost,cs),[]))
            print('%s, %d flights: share that would touch, mean over the routes: old %.1f %%, new %.1f %%'%(n,len(L),*[100*np.mean([(L>x[k]['gap']).mean() for x in X]) for k in ('old','new')]),'| at a route gap of .15/.2/.25/.3:',[round(100*(L>g).mean(),1) for g in (.15,.2,.25,.3)])
    else:
        print(len(X),'goals; the fast path and the real solver differ in gap by at most %.4f m'%max(abs(x['fast']-x['new']['gap']) for x in X)); A=lambda k,f,L=X:np.array([x[k][f] for x in L])
        B=[-9,0,.15,.2,.25,.295,9]
        for n,L in (('all',X),('dev',[x for x in X if x['dev']]),*[(s,[x for x in X if x['scene']==s]) for s in sorted({x['scene'] for x in X})]):
            print(n,len(L)); [print('   %s: gap < 0 %d, 0-.15 %d, .15-.2 %d, .2-.25 %d, .25-.3 %d, >= .3 %d, median %.3f'%(k,*np.histogram(g,B)[0],np.median(g))) for k,g in (('old',A('old','gap',L)),('new',A('new','gap',L)),('the two ends alone',np.array([min(x['ends']) for x in L])))]
        g=A('new','gap')-A('old','gap'); print('new against old: gap better on %d, same (1 cm) on %d, worse on %d, worst %.3f'%((g>.01).sum(),(abs(g)<=.01).sum(),(g<-.01).sum(),g.min())); print('   worse:',[(x['scene'],x['text'],round(x['old']['gap'],3),round(x['new']['gap'],3),round(x['old']['length'],1),round(x['new']['length'],1)) for x in X if x['new']['gap']<x['old']['gap']-.01])
        print('lack of gap against what the ends allow: old median %.3f, over .05 m %d | new median %.3f, over .05 m %d'%(np.median(A('old','lack')),(A('old','lack')>.05).sum(),np.median(A('new','lack')),(A('new','lack')>.05).sum())); print('via points: old',np.bincount(A('old','vias')),'new',np.bincount(A('new','vias')))
        for f,u in (('length','m'),('time','s'),('vmax','m/s'),('amax','m/s2'),('yaw','rad/s'),('thrust','of 1'),('rate','rad/s of 5'),('out','m out of the box')): print('   %-7s old median %.2f, 95 %% %.2f, most %.2f | new median %.2f, 95 %% %.2f, most %.2f %s'%(f,np.median(A('old',f)),np.percentile(A('old',f),95),A('old',f).max(),np.median(A('new',f)),np.percentile(A('new',f),95),A('new',f).max(),u))
        r=A('new','length')-A('old','length'); print('longer than before by more than 1 m: %d, 3 m: %d, most %.1f m (%s); shorter by more than 1 m: %d'%((r>1).sum(),(r>3).sum(),r.max(),X[int(r.argmax())]['text'],(r<-1).sum())); print('still under .15 m:',[(x['scene'],x['text'],round(x['new']['gap'],3),[round(e,2) for e in x['ends']]) for x in X if x['new']['gap']<.15])
