"""How much clearance does an approach point need, and do all goals get it? (1 Jan 2027, SEMANTIC_PIPELINE_CRITIQUE.md; CPU)
  python approach_clearance.py need            clearance that stored flights lost near their end point (~15 s)
  python approach_clearance.py goals <dir>     query.find_approach now against the points in <dir>/view.json ("v", from critique_view_exact.py at 7327141),
                                               writes <dir>/clearer.pkl (~10 s)
  python approach_clearance.py routes <dir>    fly_to.route to both points of every goal, checked with the end hover (11 processes, ~5 min; at e83c96e, now route_clearance.py)
  python approach_clearance.py ways <dir>      the clearest way there is, of any shape, to both points of every goal: 0.1 m grid in the waypoint box (~25 s)"""
import glob,json,os,pickle,sys,time; from concurrent.futures import ProcessPoolExecutor; from pathlib import Path
import numpy as np
R=Path.home()/'Radiance'; REPO=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(REPO/'semantics'),str(REPO/'figs'),str(REPO/'semantics/scripts')]; ROOT=R/'figs'
SCENES=['backroom','flightroom','mid_gate','src_open_fixed']; BINS=[-9,.15,.2,.25,.3,99]
COHORTS=['fly_cart','fly_purple_foam_mat','fly_purple_foam_mat_view','p6_whiteboard_hold','p6_gate_early','p6_sem_tool_box','p6_sem_whiteboard']     # the old cart course is left out: it crosses the scenery
def flights(c):
    """[gap at the course's end point, smallest gap of the flight from the first time it is within 0.5 m of it] of every stored default-student flight"""
    import torch, svnet_contact as sc
    tree,out=None,[]
    for k,e in json.load(open(ROOT/f'.svnet_pipeline_state/{c}/evals.json')).items():
        f=ROOT/'SousVide'/e['dir']/'Maverick_cn.pt'
        if not e['method'].startswith('eval_') or e['seed'] not in (0,1) or 'Maverick_cn' not in e['pilots'] or any(x in k for x in ('offset','scale','check')) or not f.exists(): continue
        tree=tree or sc.scenery(ROOT,e['scene']); gap=lambda p:tree.query(np.atleast_2d(p),k=sc.K)[0][:,-1]-sc.BODY
        for tr in torch.load(f,map_location='cpu'):
            P=np.asarray(tr['Xro'],float)[:,:3]; X=np.asarray(tr['tXUd'],float); end=X[1:4,-1] if X.shape[0]<X.shape[1] else X[-1,1:4]
            near=np.linalg.norm(P-end,axis=1)<.5; out.append((gap(end)[0],gap(P[np.argmax(near) if near.any() else len(P)-1:]).min()))
    return np.array(out)
def goals(a):
    """every goal of view.json in one scene: the point it had, and find_approach now"""
    import critique_view_exact as cv; from radiance_semantics import query as q
    s,V=a; run=cv.find_scene_run(ROOT,s); sc=cv.E.load_scene(run.scene_dir); sol=q.solid_grid(cv.read_table(run.backend_dir('lift',''))); st=q.Settings(); B,O={},[]
    for fn in glob.glob(f'{run.semantics_dir}/{run.run}/eval/*/L-C.json')+glob.glob(f'{run.semantics_dir}/{run.run}/eval/L-C.json')+[f'{R}/sem_arch_2026-12-24/adopt/{s}/pool4/L-C.json']:
        for r in (json.load(open(fn))['records'] if os.path.exists(fn) else []):
            if r['top'] and r.get('hit_box'): B[r['text']]=r['top']
    for e in V:
        c=B[e['text']]; b=q.to_splat(np.stack([c['box']['lo'],c['box']['hi']])); l,h=b.min(0),b.max(0); cen=q.to_splat(c['centroid']); old=np.array(e['v']['p']); new,v,_=q.find_approach(np.array(e['a']['p']),cen,(l,h),sc,sol,st)
        r=dict(scene=s,text=e['text'],dev=e['dev'],cen=cen,old=old,new=new,c=float(np.linalg.norm(new-old)))
        for k,p in (('old',old),('new',new)): r['g_'+k]=q.gap(p,sc,st); r['v_'+k]=float(q.view_share(p,cen,(l,h),sol)[0]); r['d_'+k]=float(np.linalg.norm(np.maximum(0,np.maximum(l-p,p-h))))
        O.append(r)
    return O
def route(j):
    import critique_routes as cr; from radiance_semantics.query import to_course,to_splat
    o,k,geo=j; s=o['scene']
    if 'fast' not in cr.C: cr.fast(); cr.C['fast']=1
    if s not in cr.C: cr.C[s]=cr.E.load_scene(cr.find_scene_run(ROOT,s).scene_dir).kdtree()
    tr=cr.C[s]; ap=to_course(o[k]).round(3).tolist(); start,_=cr.FT.pick_start('auto',geo,ap); c=cr.FT.route(start,ap,to_course(o['cen']).tolist(),geo.get('waypoint_box'),lambda c:cr.solve(cr.held(c),tr))
    return s,o['text'],k,c[3],c[1],c[4],float(tr.query(to_splat(np.array(start[:3])),k=5)[0][-1]-.19),'via' in c[0]['waypoints']['keyframes']
def ways(a):
    """smallest gap on the clearest way from Fly to's start to each point (widest path on a grid; an upper bound for a smooth course)"""
    import heapq, fly_to as FT; from scipy.spatial import cKDTree; from radiance_semantics import evaluate as E, query as q; from radiance_semantics.paths import find_scene_run
    s,O=a; geo=FT.scene_geometry(ROOT,s); sc=E.load_scene(find_scene_run(ROOT,s).scene_dir); lo,hi=sc.camera_box(q.Settings().margin); n=np.maximum(2,np.ceil((hi-lo)/.1).astype(int)+1)
    X=np.stack(np.meshgrid(*[np.linspace(l,h,k) for l,h,k in zip(lo,hi,n)],indexing='ij'),-1).reshape(-1,3); g=sc.kdtree().query(X,k=5)[0][:,-1]-.19; kd=cKDTree(X); nb=np.stack(np.meshgrid(*[[-1,0,1]]*3),-1).reshape(-1,3); C={}; out=[]
    def widest(s0):
        best=np.full(len(X),-9.); best[s0]=g[s0]; h=[(-g[s0],s0)]; done=np.zeros(len(X),bool)
        while h:
            b,i=heapq.heappop(h)
            if done[i]: continue
            done[i]=True; c=np.array(np.unravel_index(i,n))+nb; c=c[((c>=0)&(c<n)).all(1)]
            for j in (c[:,0]*n[1]+c[:,1])*n[2]+c[:,2]:
                w=min(-b,g[j])
                if w>best[j] and not done[j]: best[j]=w; heapq.heappush(h,(-w,int(j)))
        return best
    for o in O:
        for k in ('old','new'):
            st,_=FT.pick_start('auto',geo,q.to_course(o[k]).round(3).tolist()); s0=int(kd.query(q.to_splat(np.array(st[:3])))[1])
            if s0 not in C: C[s0]=widest(s0)
            out.append((k,min(o['g_'+k],float(C[s0][kd.query(o[k],k=8)[1]].max())),o['c']>1e-6))
    return out
if __name__=='__main__':
    what=sys.argv[1]; t0=time.time()
    if what=='need':
        with ProcessPoolExecutor(7) as ex: A=np.vstack(list(ex.map(flights,COHORTS)))
        loss=A[:,0]-A[:,1]; print(len(A),'flights, clearance lost near the end point: median %.2f, 90 %% %.2f, 95 %% %.2f, 99 %% %.2f, most %.2f m'%(*np.percentile(loss,[50,90,95,99]),loss.max()))
        for g in (.15,.2,.25,.3): print('  an end point with %.2f m would be touched by %.1f %% of them'%(g,100*(loss>g).mean()))
    if what=='goals':
        V=json.load(open(sys.argv[2]+'/view.json'))
        with ProcessPoolExecutor(4) as ex: O=sum(ex.map(goals,[(s,[e for e in V if e['scene']==s]) for s in SCENES]),[])
        pickle.dump(O,open(sys.argv[2]+'/clearer.pkl','wb')); A=lambda L,k:np.array([o[k] for o in L])
        for n,L in (('dev',[o for o in O if o['dev']]),('others',[o for o in O if not o['dev']]),('all',O)):
            C=[o for o in L if o['c']>1e-6]; print(n,len(L),'goals,',len(C),'points changed, by %.2f m (median), %.2f at most'%(np.median(A(C,'c')),A(C,'c').max()) if C else 'no point changed')
            for k in ('old','new'): g,v,d=A(L,'g_'+k),A(L,'v_'+k),A(L,'d_'+k); print('   %s: gap < .15 %d, .15-.2 %d, .2-.25 %d, .25-.3 %d, >= .3 %d | object under half in view %d, .5-.75 %d | distance to it median %.2f, > 1.5 m %d'%(k,*np.histogram(g,BINS)[0],(v<.5).sum(),((v>=.5)&(v<.75)).sum(),np.median(d),(d>1.5).sum()))
        print('less gap or view than before:',[o['text'] for o in O if o['c']>1e-6 and (o['g_new']<o['g_old'] or o['v_new']<min(.5,o['v_old']))]); print('under 0.25 m now:',[(o['scene'],o['text'],round(o['g_new'],3),round(o['v_new'],2)) for o in O if o['g_new']<.25])
    if what=='routes':
        import critique_routes as cr
        O=pickle.load(open(sys.argv[2]+'/clearer.pkl','rb')); G={s:cr.FT.scene_geometry(ROOT,s) for s in SCENES}; J=[(o,'old',G[o['scene']]) for o in O]+[(o,'new',G[o['scene']]) for o in O if o['c']>1e-6]
        with ProcessPoolExecutor(11) as ex: X=list(ex.map(route,J,chunksize=1))
        pickle.dump(X,open(sys.argv[2]+'/clearer_routes.pkl','wb')); g={(x[0],x[1],x[2]):x[3] for x in X}; old=np.array([g[o['scene'],o['text'],'old'] for o in O]); new=np.array([g.get((o['scene'],o['text'],'new'),g[o['scene'],o['text'],'old']) for o in O])
        for k,x in (('old',old),('new',new)): print('%s: smallest gap on the whole route: < 0 %d, 0-.15 %d, .15-.2 %d, .2-.25 %d, >= .25 %d, median %.3f'%(k,*np.histogram(x,[-9,0,.15,.2,.25,99])[0],np.median(x)))
    if what=='ways':
        O=pickle.load(open(sys.argv[2]+'/clearer.pkl','rb'))
        with ProcessPoolExecutor(4) as ex: W=sum(ex.map(ways,[(s,[o for o in O if o['scene']==s]) for s in SCENES]),[])
        for k in ('old','new'): x,c=np.array([w[1] for w in W if w[0]==k]),np.array([w[2] for w in W if w[0]==k]); print('%s: smallest gap on the clearest way: < .15 %d, .15-.25 %d, >= .25 %d | median of the %d changed points %.3f'%(k,*np.histogram(x,[-9,.15,.25,99])[0],c.sum(),np.median(x[c])))
    print('%.0f s'%(time.time()-t0))
