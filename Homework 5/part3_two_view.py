"""HW5 Part 3: calibrated two-view SfM. Run directly in IDE."""
from pathlib import Path
from datetime import datetime
import csv
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
# Set these to the files from ONE Part 2 run. None selects newest results folder.
RESULTS=None  # e.g. BASE / 'part2_results_20261209_...'
TRACKS=None
CALIBRATION=None
TRACKED_VIDEO=None # optional Part 2 annotated video (frame 0 = first processed frame)
FRAME_PAIR=(1013,1043) # e.g. (533, 683); None = automatic
PAIR_STRIDE=60
GAPS=(30,60,90,120,150,210,300)
MIN_SHARED=40
MIN_OBJECT=20
RANSAC_PX=1.0
MAX_REPROJECTION=2.0
MIN_ANGLE=2.0
BASELINE_MM=None # measured camera-center distance for selected pair, if known
SCALE_IDS=None # alternatively (point_id1, point_id2, measured_distance_mm)


def load_tracks(path):
    frames={}
    with open(path,newline='') as f:
        for r in csv.DictReader(f):
            frames.setdefault(int(r['frame']),{})[int(r['point_id'])]=(float(r['x_px']),float(r['y_px']),r.get('feature_class','unknown'))
    return frames


def evaluate(a,b,frames,K):
    ids=np.array(sorted(frames[a].keys() & frames[b].keys()),dtype=int)
    if len(ids)<MIN_SHARED:return None
    x=np.array([frames[a][i][:2] for i in ids]); y=np.array([frames[b][i][:2] for i in ids])
    obj=np.array([frames[a][i][2]=='orchid' and frames[b][i][2]=='orchid' for i in ids])
    if obj.sum()<MIN_OBJECT:return None
    E,m=cv2.findEssentialMat(x,y,K,method=cv2.RANSAC,prob=.999,threshold=RANSAC_PX,maxIters=2000)
    if E is None or m is None:return None
    best=None
    for e in E.reshape(-1,3,3):
        _,R,t,pose=cv2.recoverPose(e,x,y,K,mask=m.copy())
        P1=K@np.c_[np.eye(3),np.zeros(3)]; P2=K@np.c_[R,t]
        H=cv2.triangulatePoints(P1,P2,x.T,y.T).T
        with np.errstate(divide='ignore',invalid='ignore'):
            X=H[:,:3]/H[:,3,None]; X2=X@R.T+t.ravel()
            q1=X@K.T; q2=X2@K.T
            err1=np.linalg.norm(q1[:,:2]/q1[:,2,None]-x,axis=1)
            err2=np.linalg.norm(q2[:,:2]/q2[:,2,None]-y,axis=1)
            C=-R.T@t.ravel(); ray2=X-C
            cos=np.sum(X*ray2,axis=1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(ray2,axis=1))
            angle=np.degrees(np.arccos(np.clip(cos,-1,1)))
        good=(pose.ravel()!=0)&np.isfinite(X).all(1)&(X[:,2]>0)&(X2[:,2]>0)&(err1<=MAX_REPROJECTION)&(err2<=MAX_REPROJECTION)&(angle>=MIN_ANGLE)
        og=good&obj
        if og.sum()<MIN_OBJECT:continue
        med=float(np.median(angle[og])); rms=float(np.sqrt(np.mean(np.r_[err1[good],err2[good]]**2)))
        # Reward object count, spatial coverage, inlier fraction and useful parallax; penalize error.
        area=[]
        for p in (x[og],y[og]):
            area.append(cv2.contourArea(cv2.convexHull(p.astype(np.float32))))
        coverage=min(area); score=float(og.sum()*np.sqrt(min(med,20)/5)*(good.sum()/len(ids))*np.sqrt(max(coverage,1)/10000)/(1+rms))
        d=dict(a=a,b=b,ids=ids,x=x,y=y,obj=obj,X=X,R=R,t=t,E=e,good=good,angle=angle,err1=err1,err2=err2,shared=len(ids),shared_object=int(obj.sum()),ransac_inliers=int(np.count_nonzero(m)),valid=int(good.sum()),valid_object=int(og.sum()),median_angle=med,rms=rms,coverage=coverage,score=score)
        if best is None or score>best['score']:best=d
    return best


def run(tracks,cal,out):
    frames=load_tracks(tracks); keys=sorted(frames)
    with np.load(cal) as c:
        K=c['camera_matrix']; dist=c['distortion_coefficients']; size=tuple(map(int,c['image_size']))
    if not np.allclose(dist,0):raise ValueError('Expected Part 2 undistorted coordinates and zero distortion calibration.')
    pairs=[FRAME_PAIR] if FRAME_PAIR else [(a,a+g) for a in keys[::PAIR_STRIDE] for g in GAPS if a+g in frames]
    best=None; rows=[]; cv2.setRNGSeed(12345)
    fields=['a','b','shared','shared_object','ransac_inliers','valid','valid_object','median_angle','rms','coverage','score']
    for a,b in pairs:
        if a not in frames or b not in frames:continue
        try:d=evaluate(a,b,frames,K)
        except cv2.error:continue
        if d is None:continue
        rows.append({k:d[k] for k in fields})
        if best is None or d['score']>best['score']:best=d
    with open(out/'pair_diagnostics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(sorted(rows,key=lambda r:r['score'],reverse=True))
    if best is None:raise RuntimeError('No suitable pair. Inspect tracks or relax MIN_OBJECT / MIN_ANGLE.')
    d=best; g=d['good']; o=d['obj']; X=d['X']; scale=1.; units='baseline units'
    if BASELINE_MM is not None:
        scale=float(BASELINE_MM); units='mm'
    elif SCALE_IDS is not None:
        i,j,L=SCALE_IDS; idx={int(v):k for k,v in enumerate(d['ids']) if g[k]}
        scale=float(L)/np.linalg.norm(X[idx[i]]-X[idx[j]]);units='mm'
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid scale')
    X=X*scale; t=d['t']*scale; C=-d['R'].T@t.ravel()
    with open(out/'reconstructed_points.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['point_id','feature_class','x','y','z','x1_px','y1_px','x2_px','y2_px','error1_px','error2_px','angle_deg','units'])
        for k in np.flatnonzero(g):w.writerow([d['ids'][k],'orchid' if o[k] else 'other',*X[k],*d['x'][k],*d['y'][k],d['err1'][k],d['err2'][k],d['angle'][k],units])
    np.savez(out/'two_view_geometry.npz',K=K,R=d['R'],t=t,E=d['E'],P1=K@np.c_[np.eye(3),np.zeros(3)],P2=K@np.c_[d['R'],t],frames=[d['a'],d['b']],point_ids=d['ids'][g],points3d=X[g],orchid=o[g],scale=scale)
    for name,mask in [('orchid',g&o),('all',g)]:
        pts=X[mask]; colors=np.where(o[mask],'green','steelblue')
        fig=plt.figure(figsize=(8,7)); ax=fig.add_subplot(projection='3d'); ax.scatter(*pts.T,c=colors,s=12); ax.scatter(*np.array([[0,0,0],C]).T,c='red',marker='^',label='Camera centers');ax.legend(); ax.set(xlabel=f'X ({units})',ylabel=f'Y ({units})',zlabel=f'Z ({units})',title=f'{name}: frames {d["a"]}, {d["b"]}'); ax.set_box_aspect(np.maximum(np.ptp(np.vstack([pts,[0,0,0],C]),axis=0),1e-6));fig.tight_layout();fig.savefig(out/f'cloud_{name}.png',dpi=180);plt.close(fig)
        with open(out/f'cloud_{name}.ply','w') as f:
            f.write(f'ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n');np.savetxt(f,pts)
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].hist(d['angle'][g&o],bins=20);ax[0].set(xlabel='Triangulation angle (deg)',ylabel='Count');ax[1].hist(np.r_[d['err1'][g],d['err2'][g]],bins=25);ax[1].set(xlabel='Reprojection error (px)',ylabel='Count');fig.tight_layout();fig.savefig(out/'geometry_diagnostics.png',dpi=180);plt.close(fig)
    # Coordinates refer to undistorted original frames. For original video, obtain remapping from original calibration if needed; do not overlay on distorted images.
    fig,axs=plt.subplots(1,2,figsize=(12,5)); cap=cv2.VideoCapture(str(TRACKED_VIDEO)) if TRACKED_VIDEO else None
    for ax,p,n in zip(axs,[d['x'],d['y']],[d['a'],d['b']]):
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES,keys.index(n));ok,img=cap.read()
            if ok:ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
        ax.scatter(*p[~g].T,s=10,c='red',label='Rejected');ax.scatter(*p[g&~o].T,s=12,c='blue',label='Other');ax.scatter(*p[g&o].T,s=12,c='green',label='Orchid')
        for k in np.flatnonzero(g&o)[::max(1,int((g&o).sum()/15))]:ax.text(*p[k],str(d['ids'][k]),fontsize=6)
        ax.set(xlim=(0,size[0]),ylim=(size[1],0),title=f'Original frame {n}',aspect='equal');ax.legend(fontsize=7)
    if cap is not None:cap.release()
    fig.tight_layout();fig.savefig(out/'selected_correspondences.png',dpi=180);plt.close(fig)
    report='\n'.join(f'{k}: {d[k]}' for k in fields)+f'\nUnits: {units}\nScale: {scale}\nCamera center 2: {C}\nEvaluated pairs: {len(pairs)}\nQualified pairs: {len(rows)}\nObject classification is estimated by Part 2.\n'
    (out/'summary.txt').write_text(report);print(report);return d

if __name__=='__main__':
    folder=Path(RESULTS) if RESULTS else max(BASE.glob('part2_results_*'),key=lambda p:p.stat().st_mtime,default=BASE)
    tracks=Path(TRACKS) if TRACKS else folder/'tracks.csv';cal=Path(CALIBRATION) if CALIBRATION else folder/'tracking_calibration.npz'
    if TRACKED_VIDEO is None and (folder/'tracked.mp4').exists():TRACKED_VIDEO=folder/'tracked.mp4'
    out=BASE/('part3_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir()
    run(tracks,cal,out)
