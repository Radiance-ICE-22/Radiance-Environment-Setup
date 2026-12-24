"""src_open_fixed: part of src_open's photos were registered one office bay (~6.7 m) too far along the corridor. Move them back
with the rigid transform measured from the single ArUco marker (corners on the floor), check, and write a new scene."""
import json,numpy as np,os,sys,cv2
from pathlib import Path
W=Path.home()/'Radiance/figs/SousVide/gsplats/workspace'; d=json.load(open(W/'src_open/transforms.json'))
K=np.array([[d['fl_x'],0,d['cx']],[0,d['fl_y'],d['cy']],[0,0,1]]); dist=np.array([d['k1'],d['k2'],d['p1'],d['p2'],d['k3']])
F=sorted(d['frames'],key=lambda f:f['file_path']); st=[Path(f['file_path']).stem for f in F]; M=np.array([f['transform_matrix'] for f in F],float)
C=M[:,:3,3]; g=[0]
for a,b in zip(C,C[1:]):
    dy=(b-a)[1]; g.append(g[-1]+(1 if dy<-4.0 else -1 if dy>4.0 else 0))
g=np.array(g); print('steps around 0189-0204:',[(st[i],g[i],C[i].round(2).tolist()) for i in range(188,205)])
det=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))
cor={}
for i,f in enumerate(F):
    c,ids,_=det.detectMarkers(cv2.imread(str(W/'src_open'/f['file_path']),0))
    for q,k in zip(c,np.array(ids).ravel() if ids is not None else []):
        if k: continue
        p=cv2.undistortPoints(np.asarray(q,float).reshape(-1,1,2),K,dist).reshape(-1,2)
        r=(M[i,:3,:3]@np.c_[p[:,0],-p[:,1],-np.ones(4)].T).T; cor[i]=(C[i]+(-C[i][2]/r[:,2])[:,None]*r)[:,:2]
A=np.median([v for i,v in cor.items() if g[i]==0],0); B=np.median([v for i,v in cor.items() if g[i]==1],0)
print('marker frames per group',sum(g[i]==0 for i in cor),sum(g[i]==1 for i in cor))
a,b=A-A.mean(0),B-B.mean(0); th=np.arctan2((b[:,0]*a[:,1]-b[:,1]*a[:,0]).sum(),(b*a).sum()); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
t=A.mean(0)-R@B.mean(0); print('yaw %.3f deg, shift'%np.degrees(th),t.round(3),'corner residual m',np.abs((R@B.T).T+t-A).max().round(4))
T=np.eye(4); T[:2,:2]=R; T[:2,3]=t
N=M.copy(); N[g==1]=T@M[g==1]; keep=g<2
S=np.linalg.norm(np.diff(N[keep][:,:3,3],axis=0),axis=1); ks=[s for s,k in zip(st,keep) if k]
print('dropped',[s for s,k in zip(st,keep) if not k],'| steps after: median %.2f max %.2f'%(np.median(S),S.max()),'largest',[(ks[i],round(S[i],2)) for i in np.argsort(-S)[:6]])
at=[np.linalg.norm((T@np.r_[v.mean(0),0,1])[:2]-A.mean(0)) if g[i] else np.linalg.norm(v.mean(0)-A.mean(0)) for i,v in cor.items() if g[i]<2]; print('marker spread after: max %.3f m'%max(at))
if len(sys.argv)>1:
    O=W/'src_open_fixed'; O.mkdir(); (O/'rgbs').symlink_to('../src_open/rgbs')
    fr=[]
    for f,n,k in zip(F,N,keep):
        if k: fr.append({**f,'transform_matrix':n.tolist()})
    json.dump({**{k:v for k,v in d.items() if k!='frames'},'frames':fr},open(O/'transforms.json','w'),indent=2)
    import open3d as o3d
    pc=o3d.io.read_point_cloud(str(W/'src_open/sparse_pc.ply')); q=o3d.geometry.PointCloud(pc); q.transform(T)
    # each sparse point may come from either group: start from both hypotheses, training culls the unsupported ones
    o3d.io.write_point_cloud(str(O/'sparse_pc.ply'),pc+q); print('wrote',O,len(fr),'frames',len((pc+q).points),'points')
