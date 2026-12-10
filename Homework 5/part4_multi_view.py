"""HW5 Part 4: incremental calibrated SfM, multi-view triangulation and comparison.
Run in IDE. Requires numpy, opencv-python, scipy, matplotlib.
Uses all available frames for pose estimation and point refinement where registration succeeds.
"""
from pathlib import Path
from datetime import datetime
import csv
import cv2
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
PART2 = None  # Path(r'C:\...\part2_results_...')
PART3 = None  # Path(r'C:\...\part3_results_...') -- MUST correspond to PART2
KEYFRAME_STEP = 10
MIN_PNP = 12
PNP_ERROR = 2.0
MAX_ERROR = 2.0
MIN_ANGLE = 2.0
MIN_VIEWS = 3
MAX_TRI_VIEWS = 25
REFINE_POINTS = True
SEED_PAIR = (653, 713)  # expected Part 3 pair; None accepts any saved pair


def latest(prefix):
    dirs = [p for p in BASE.glob(prefix+'*') if p.is_dir()]
    if not dirs: raise FileNotFoundError(prefix+' folder not found; set path explicitly')
    return max(dirs,key=lambda p:p.stat().st_mtime)


def load_tracks(path):
    frames={}; tracks={}; classes={}
    with open(path,newline='') as f:
        for r in csv.DictReader(f):
            n,i=int(r['frame']),int(r['point_id']); p=np.array([float(r['x_px']),float(r['y_px'])]); o=r.get('feature_class')=='orchid'
            frames.setdefault(n,{})[i]=p; tracks.setdefault(i,{})[n]=p
            a,b=classes.get(i,(0,0)); classes[i]=(a+int(o),b+1)
    return frames,tracks,classes


def project(X,R,t,K):
    q=(np.asarray(X)@R.T+t.reshape(3))@K.T
    with np.errstate(divide='ignore',invalid='ignore'):
        return q[...,:2]/q[...,2,None],q[...,2]


def pose_pnp(obs,points,K,guess=None):
    ids=sorted(obs.keys() & points.keys())
    if len(ids)<MIN_PNP: return None
    X=np.array([points[i] for i in ids]); uv=np.array([obs[i] for i in ids]);
    try:
        ok,r,t,inl=cv2.solvePnPRansac(X,uv,K,None,iterationsCount=200,reprojectionError=PNP_ERROR,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl)<MIN_PNP or len(inl)/len(ids)<.35:return None
        j=inl.ravel(); r,t=cv2.solvePnPRefineLM(X[j],uv[j],K,None,r,t); R=cv2.Rodrigues(r)[0]; pred,z=project(X[j],R,t,K)
        err=np.linalg.norm(pred-uv[j],axis=1); good=(z>0)&(err<=PNP_ERROR)
        if good.sum()<MIN_PNP:return None
        return R,t.ravel(),int(good.sum()),float(np.sqrt(np.mean(err[good]**2)))
    except cv2.error:return None


def triangulate(obs,poses,K,Kinv,refine=False):
    ns=sorted(obs.keys() & poses.keys());
    if len(ns)<2:return None
    # Choose representative views for initialization; evaluate against ALL registered observations.
    def arrays(ns):
        R=np.array([poses[n][0] for n in ns]); t=np.array([poses[n][1] for n in ns]); uv=np.array([obs[n] for n in ns]); C=-np.einsum('nji,nj->ni',R,t); return R,t,uv,C
    R,t,uv,C=arrays(ns)
    ix=np.unique(np.linspace(0,len(ns)-1,min(MAX_TRI_VIEWS,len(ns))).astype(int)); rays=np.einsum('nji,nj->ni',R[ix],np.c_[uv[ix],np.ones(len(ix))]@Kinv.T); rays/=np.linalg.norm(rays,axis=1)[:,None]
    dots=rays@rays.T; np.fill_diagonal(dots,1); a,b=np.unravel_index(np.argmin(dots),dots.shape)
    if np.degrees(np.arccos(np.clip(dots[a,b],-1,1)))<MIN_ANGLE:return None
    j,k=ix[a],ix[b]; P=K@np.c_[R[j],t[j]]; Q=K@np.c_[R[k],t[k]]
    h=cv2.triangulatePoints(P,Q,uv[j].reshape(2,1),uv[k].reshape(2,1)).ravel()
    if abs(h[3])<1e-12:return None
    X=h[:3]/h[3]
    def eval_(X):
        q=(np.einsum('nij,j->ni',R,X)+t)@K.T
        with np.errstate(divide='ignore',invalid='ignore'): e=q[:,:2]/q[:,2,None]-uv
        return e,q[:,2]
    def fit(g):
        p=np.einsum('ij,njk->nik',K,np.concatenate([R[g],t[g,:,None]],axis=2)); u=uv[g]; A=np.stack([u[:,0,None]*p[:,2]-p[:,0],u[:,1,None]*p[:,2]-p[:,1]],axis=1).reshape(-1,4); _,_,vt=np.linalg.svd(A,full_matrices=False); h=vt[-1]; return h[:3]/h[3] if abs(h[3])>1e-12 else None
    for _ in range(2):
        e,z=eval_(X); g=(z>0)&(np.linalg.norm(e,axis=1)<=MAX_ERROR)
        if g.sum()<2 or g.mean()<.5:return None
        Y=fit(g)
        if Y is None:return None
        X=Y
    if refine and REFINE_POINTS:
        X=least_squares(lambda x:eval_(x)[0][g].ravel(),X,loss='soft_l1',f_scale=1.,max_nfev=20).x
    e,z=eval_(X); g=(z>0)&(np.linalg.norm(e,axis=1)<=MAX_ERROR)
    if g.sum()<2 or g.mean()<.5:return None
    v=X-C[g]; v/=np.linalg.norm(v,axis=1)[:,None]; jj=np.unique(np.linspace(0,len(v)-1,min(len(v),MAX_TRI_VIEWS)).astype(int)); angle=float(np.degrees(np.arccos(np.clip((v[jj]@v[jj].T).min(),-1,1))))
    if angle<MIN_ANGLE:return None
    return X,int(g.sum()),len(ns),float(np.sqrt(np.mean(np.sum(e[g]**2,axis=1)))),angle


def write_ply(path,X):
    with open(path,'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n');np.savetxt(f,np.asarray(X).reshape(-1,3))


def main():
    cv2.setRNGSeed(12345); p2=Path(PART2) if PART2 else latest('part2_results_'); p3=Path(PART3) if PART3 else latest('part3_results_')
    out=BASE/('part4_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    frames,tracks,classes=load_tracks(p2/'tracks.csv'); keys=sorted(frames)
    with np.load(p2/'tracking_calibration.npz') as c: K=c['camera_matrix']; assert np.allclose(c['distortion_coefficients'],0),'Expected undistorted coordinates'
    with np.load(p3/'two_view_geometry.npz') as s:
        a,b=map(int,s['frames']); R=s['R']; t=s['t'].ravel(); seed={int(i):x for i,x in zip(s['point_ids'],s['points3d'])}; seed_obj={int(i):bool(o) for i,o in zip(s['point_ids'],s['orchid'])}; scale=float(s['scale']); assert np.allclose(K,s['K']),'Calibration mismatch'
    if SEED_PAIR and (a,b)!=SEED_PAIR:raise ValueError(f'Expected {SEED_PAIR}, got {(a,b)}. Select correct Part 3 folder.')
    if a not in frames or b not in frames or not seed.keys()<=frames[a].keys() or not seed.keys()<=frames[b].keys():raise ValueError('Part 2 and Part 3 tracks do not match')
    for n,rr,tt in [(a,np.eye(3),np.zeros(3)),(b,R,t)]:
        pred,z=project(np.array(list(seed.values())),rr,tt,K); observed=np.array([frames[n][i] for i in seed]);
        if np.median(np.linalg.norm(pred-observed,axis=1))>MAX_ERROR:raise ValueError('Seed projections do not match Part 2; select matching run')
    poses={a:(np.eye(3),np.zeros(3)),b:(R,t)}; points=seed.copy(); Kinv=np.linalg.inv(K); diagnostics={a:('seed',len(seed),0.),b:('seed',len(seed),0.)}
    # Register nearby keyframes first. Retry failed frames after new map points are added.
    kf=sorted(set(keys[::KEYFRAME_STEP]+[keys[-1],a,b])); pending=set(kf)-poses.keys()
    for sweep in range(3):
        added=0
        for n in sorted(pending,key=lambda n:min(abs(n-a),abs(n-b))):
            result=pose_pnp(frames[n],points,K)
            if result is None:continue
            rr,tt,nin,rms=result;poses[n]=(rr,tt); diagnostics[n]=('keyframe',nin,rms);pending.remove(n);added+=1
            for i in frames[n].keys()-points.keys():
                tr=triangulate(tracks[i],poses,K,Kinv)
                if tr:points[i]=tr[0]
        print(f'Keyframe sweep {sweep+1}: {len(poses)}/{len(kf)} poses, {len(points)} points',flush=True)
        if not added:break
    # Keep the seed coordinate system fixed. Re-estimate points using all registered keyframes.
    for i in list(points):
        tr=triangulate(tracks[i],poses,K,Kinv)
        if tr:points[i]=tr[0]
    for n in keys:
        if n in poses:continue
        result=pose_pnp(frames[n],points,K)
        if result:
            rr,tt,nin,rms=result;poses[n]=(rr,tt);diagnostics[n]=('frame',nin,rms)
    print(f'Registered {len(poses)}/{len(keys)} frames. Refining points...',flush=True)
    final={}
    for i,obs in tracks.items():
        tr=triangulate(obs,poses,K,Kinv,True)
        if tr and tr[1]>=MIN_VIEWS:final[i]=tr
    def orchid(i):return classes[i][0]/classes[i][1]>=.8
    with open(out/'reconstructed_points.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['point_id','feature_class','x','y','z','inlier_views','registered_views','rms_px','angle_deg','orchid_fraction']);
        for i,(X,n,m,e,ang) in final.items():w.writerow([i,'orchid' if orchid(i) else 'other',*X,n,m,e,ang,classes[i][0]/classes[i][1]])
    with open(out/'camera_poses.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame','status','pnp_inliers','pnp_rms_px','cx','cy','cz']+[f'R{j}{k}' for j in range(3) for k in range(3)]+['tx','ty','tz']);
        for n in keys:
            if n not in poses:w.writerow([n,'failed']);continue
            rr,tt=poses[n];w.writerow([n,*diagnostics[n],*(-rr.T@tt),*rr.ravel(),*tt])
    shared=sorted(i for i in seed.keys()&final.keys() if seed_obj[i]); diffs=[]; held=[]
    with open(out/'comparison.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['point_id','two_x','two_y','two_z','multi_x','multi_y','multi_z','difference','two_view_rms_on_other_frames_px','multi_view_rms_on_other_frames_px','other_frame_count']);
        for i in shared:
            X=final[i][0]; d=np.linalg.norm(X-seed[i]);diffs.append(d); es=[];em=[]
            for n,p in tracks[i].items():
                if n in poses and n not in (a,b):
                    q,z=project(seed[i],*poses[n],K); u,zz=project(X,*poses[n],K)
                    if z>0 and zz>0 and np.isfinite(q).all() and np.isfinite(u).all():es.append(np.linalg.norm(q-p));em.append(np.linalg.norm(u-p))
            e1=np.sqrt(np.mean(np.square(es))) if es else np.nan;e2=np.sqrt(np.mean(np.square(em))) if em else np.nan;w.writerow([i,*seed[i],*X,d,e1,e2,len(es)])
    allX=np.array([v[0] for v in final.values()]).reshape(-1,3); objX=np.array([v[0] for i,v in final.items() if orchid(i)]).reshape(-1,3)
    write_ply(out/'cloud_all.ply',allX);write_ply(out/'cloud_orchid.ply',objX)
    if len(objX):
        fig,axs=plt.subplots(1,3,figsize=(12,5));
        for ax,(j,k,sgn,title) in zip(axs,[(0,1,-1,'Front'),(2,1,-1,'Side'),(0,2,1,'Top')]):
            ax.scatter(objX[:,j],sgn*objX[:,k],s=5);ax.set_aspect('equal',adjustable='datalim');ax.set_title(title);ax.set_xlabel('XYZ'[j]);ax.set_ylabel(('-' if sgn<0 else '')+'XYZ'[k]);
        fig.tight_layout();fig.savefig(out/'orchid_views.png',dpi=180);plt.close(fig)
    if shared:
        A=np.array([seed[i] for i in shared]); B=np.array([final[i][0] for i in shared]);fig,ax=plt.subplots(figsize=(7,7));ax.scatter(A[:,0],-A[:,1],label='Two-view');ax.scatter(B[:,0],-B[:,1],label='Multi-view');
        for x,y in zip(A,B):ax.plot([x[0],y[0]],[-x[1],-y[1]],color='gray',lw=.5)
        ax.set_aspect('equal');ax.legend();ax.set(xlabel='X',ylabel='-Y',title='Common orchid IDs (seed coordinates)');fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots();ax.plot(keys,[int(n in poses) for n in keys]);ax.set(xlabel='Original frame',ylabel='Registered (1=yes)',ylim=(-.1,1.1));fig.savefig(out/'frame_coverage.png',dpi=150);plt.close(fig)
    rms=np.sqrt(np.average([v[3]**2 for v in final.values()],weights=[v[1] for v in final.values()])) if final else np.nan
    report=f'Part 2: {p2}\nPart 3: {p3}\nSeed: {a}, {b}\nScale: {scale} (same as Part 3)\nFrames registered: {len(poses)}/{len(keys)}\nAll multi-view points: {len(final)}\nEstimated orchid points: {len(objX)}\nCommon seed orchid IDs: {len(shared)}\nRMS accepted reprojection error: {rms:.6g} px\nRMS 3D change on common orchid IDs: {np.sqrt(np.mean(np.square(diffs))) if diffs else np.nan:.6g}\nNo global bundle adjustment or loop closure. Failed frames excluded; reappearing IDs not merged. Comparison on other frames uses estimated poses and is not independent ground truth.\n'
    (out/'summary.txt').write_text(report);print(report)

if __name__=='__main__':main()
