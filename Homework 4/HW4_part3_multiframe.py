"""HW4 Part 3: multi-frame marker mapping and fixed-map camera tracking.
Run in an IDE. Requires numpy, opencv-contrib-python, matplotlib.
Map coordinates are anchored to one marker; output motion uses initial camera axes.
"""
from pathlib import Path
import csv
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt

INPUT_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\Arducam1_24in_linearmotion_5insqs_slow.avi')
CALIBRATION_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\camera_calibration.npz')
OUTPUT_DIR = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\HW4_Part3_results_MCS')
DICTIONARY = 'DICT_4X4_50'
MARKER_SIZE_MM = 50.8
CALIBRATION_SIZE = None  # (width, height); override only if known
FRAME_STEP = 1  # keep 1 for every frame
MAX_RMS_PX = 3.0  # final pose quality flag, not a deletion threshold
MAP_MAX_RMS_PX = 3.0  # only reliable poses contribute to mapping
MAP_OBSERVATIONS = 15  # independent frames needed before accepting a new marker
MAP_MIN_INLIERS = 10  # minimum retained samples after robust filtering
MAP_SAMPLE_INTERVAL = 1  # minimum original frame spacing between samples
REPORT_EVERY = 100
MIN_NEW_MARKER_SIDE_PX = 20
SHOW_PLOTS = True
SPACING_ALIGNMENT_TOL_MM = 25.4  # max perpendicular center offset for row/column neighbors


def load_calibration():
    with np.load(CALIBRATION_PATH) as d:
        def get(*keys):
            for k in keys:
                if k in d: return np.asarray(d[k], dtype=float)
            raise KeyError(f'Missing {keys}; found {d.files}')
        K = get('camera_matrix','K','mtx').reshape(3,3)
        D = get('distortion_coefficients','dist_coeffs','dist_coeff','distortion','dist').reshape(-1,1)
        size = CALIBRATION_SIZE
        if size is None:
            for key in ('image_size','calibration_size'):
                if key in d and d[key].size == 2:
                    size = tuple(map(int,d[key].ravel())); break
    return K,D,size


def frames():
    ext = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}
    if INPUT_PATH.is_dir():
        paths = sorted((p for p in INPUT_PATH.iterdir() if p.suffix.lower() in ext), key=lambda p: [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)',p.name)])
        for i,p in enumerate(paths):
            if i % FRAME_STEP: continue
            im = cv2.imread(str(p))
            yield i, np.nan, im
    else:
        cap = cv2.VideoCapture(str(INPUT_PATH))
        if not cap.isOpened(): raise RuntimeError(f'Cannot open {INPUT_PATH}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            i=0
            while True:
                ok,im=cap.read()
                if not ok: break
                if i % FRAME_STEP == 0: yield i,i/fps if fps>0 else np.nan,im
                i+=1
        finally: cap.release()


def rms(obj,img,r,t,K,D):
    p,_=cv2.projectPoints(obj,r,t,K,D)
    return float(np.sqrt(np.mean(np.sum((p.reshape(-1,2)-img.reshape(-1,2))**2,axis=1))))


def pose(obj,img,K,D,previous):
    # All map points are coplanar; IPPE supplies both candidate solutions.
    out=cv2.solvePnPGeneric(obj,img,K,D,flags=cv2.SOLVEPNP_IPPE)
    candidates=[]
    for r,t in zip(out[1],out[2]):
        R=cv2.Rodrigues(r)[0]
        if not np.isfinite(r).all() or not np.isfinite(t).all(): continue
        if np.min((obj@R.T+t.ravel())[:,2])<=0: continue
        err=rms(obj,img,r,t,K,D)
        C=-R.T@t.ravel()
        # Prefer reprojection fit; use continuity to resolve near ties.
        cost=err
        if previous is not None:
            Rp,tp=previous
            Q=cv2.Rodrigues(Rp)[0]
            Cp=-Q.T@tp.ravel()
            angle=np.linalg.norm(cv2.Rodrigues(R@Q.T)[0])
            cost += 0.002*np.linalg.norm(C-Cp)+0.5*angle
        candidates.append((cost,r,t))
    if not candidates: return None
    _,r,t=min(candidates,key=lambda a:a[0])
    r,t=cv2.solvePnPRefineLM(obj,img,K,D,r,t)
    R=cv2.Rodrigues(r)[0]
    if not np.isfinite(r).all() or not np.isfinite(t).all() or np.min((obj@R.T+t.ravel())[:,2])<=0: return None
    return r,t,rms(obj,img,r,t,K,D)


def on_plane(corners,r,t,normal,origin,K,D):
    R=cv2.Rodrigues(r)[0]; C=-R.T@t.ravel()
    uv=cv2.undistortPoints(corners.reshape(-1,1,2),K,D).reshape(-1,2)
    rays=np.column_stack((uv,np.ones(4)))@R
    den=rays@normal
    if np.any(np.abs(den)<1e-8): return None
    scale=((origin-C)@normal)/den
    if np.any(scale<=0): return None
    return C+scale[:,None]*rays


def square_on_plane(p,normal):
    # Fit a known-size square to back-projected corners, preserving decoded order.
    center=p.mean(axis=0)
    x=(p[1]-p[0]+p[2]-p[3])/2
    y=(p[0]-p[3]+p[1]-p[2])/2
    if np.linalg.norm(x)<1e-8 or np.linalg.norm(y)<1e-8: return None
    x=x/np.linalg.norm(x)
    y=y-x*(y@x)
    if np.linalg.norm(y)<1e-8: return None
    y=y/np.linalg.norm(y)
    h=MARKER_SIZE_MM/2
    return center+np.array([-h,h,h,-h])[:,None]*x+np.array([h,h,-h,-h])[:,None]*y


def robust_square(samples, normal):
    # Each sample has canonical corner order; do not average marker IDs or poses.
    arr = np.asarray(samples, float)
    median = np.median(arr, axis=0)
    deviation = np.sqrt(np.mean(np.sum((arr-median)**2, axis=2), axis=1))
    m = np.median(deviation)
    mad = np.median(np.abs(deviation-m))
    keep = deviation <= m + max(0.5, 3*1.4826*mad)
    if np.count_nonzero(keep) < MAP_MIN_INLIERS:
        return None, int(np.count_nonzero(keep)), np.nan
    average = arr[keep].mean(axis=0)
    square = square_on_plane(average, normal)
    spread = float(np.sqrt(np.mean(np.sum((arr[keep]-average)**2, axis=2))))
    return square, int(np.count_nonzero(keep)), spread


def measure_marker_spacing(marker_map):
    """Measure adjacent center distances in anchor-marker XY axes (not all-pair average)."""
    centers = {k: np.mean(v, axis=0) for k, v in marker_map.items()}
    pairs = {}
    for k, c in centers.items():
        for axis, name in ((0, 'map_X'), (1, 'map_Y')):
            other = 1-axis
            candidates = []
            for j, q in centers.items():
                d = q-c
                if j != k and d[axis] > 0 and abs(d[other]) <= SPACING_ALIGNMENT_TOL_MM and d[axis] > abs(d[other]):
                    candidates.append((d[axis], j))
            if candidates:
                _, j = min(candidates)
                d = centers[j]-c
                pairs[(name,k,j)] = (float(np.linalg.norm(d)), float(d[axis]), float(abs(d[other])))
    with (OUTPUT_DIR/'marker_spacing.csv').open('w', newline='') as f:
        w=csv.writer(f)
        w.writerow(['direction','marker_id_1','marker_id_2','center_distance_mm','center_distance_in','axial_spacing_mm','perpendicular_offset_mm','nominal_edge_gap_mm'])
        for (name,k,j),(dist,axial,offset) in sorted(pairs.items()):
            w.writerow([name,k,j,dist,dist/25.4,axial,offset,axial-MARKER_SIZE_MM])
    with (OUTPUT_DIR/'marker_spacing_summary.csv').open('w', newline='') as f:
        w=csv.writer(f)
        w.writerow(['direction','pairs','mean_center_mm','mean_center_in','sample_sd_mm','min_mm','max_mm','mean_nominal_edge_gap_mm'])
        for name in ('map_X','map_Y','combined'):
            vals=[v for key,v in pairs.items() if name=='combined' or key[0]==name]
            if not vals:
                w.writerow([name,0,*([np.nan]*6)]); continue
            ds=np.array([v[0] for v in vals]); gaps=np.array([v[1]-MARKER_SIZE_MM for v in vals])
            w.writerow([name,len(ds),ds.mean(),ds.mean()/25.4,ds.std(ddof=1) if len(ds)>1 else np.nan,ds.min(),ds.max(),gaps.mean()])
            print(f'{name}: {len(ds)} adjacent pairs; mean center spacing {ds.mean():.3f} mm ({ds.mean()/25.4:.3f} in)')
    fig,ax=plt.subplots(figsize=(9,5))
    for k,c in centers.items():
        p=marker_map[k]; closed=np.vstack([p,p[0]])
        ax.plot(closed[:,0],closed[:,1],color='gray'); ax.text(c[0],c[1],str(k),ha='center',va='center')
    for (name,k,j),(dist,_,_) in pairs.items():
        a,b=centers[k],centers[j]; mid=(a+b)/2
        ax.plot([a[0],b[0]],[a[1],b[1]],'--',color='tab:blue' if name=='map_X' else 'tab:orange',alpha=.7)
        ax.annotate(f'{dist/25.4:.2f} in',mid[:2],xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Map X (mm)',ylabel='Map Y (mm)',title='Mapped marker centers and estimated adjacent spacing'); ax.set_aspect('equal'); ax.grid(True); fig.tight_layout(); fig.savefig(OUTPUT_DIR/'marker_spacing.png',dpi=200)


def main():
    if not 1 <= MAP_MIN_INLIERS <= MAP_OBSERVATIONS or MAP_SAMPLE_INTERVAL < 1 or FRAME_STEP < 1:
        raise ValueError('Invalid mapping observation settings or frame step')
    K,D,size=load_calibration()
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    params=cv2.aruco.DetectorParameters(); params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,DICTIONARY)),params)
    h=MARKER_SIZE_MM/2
    local=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],float)
    observations=[]
    # Detect once, cache only the small arrays of corner coordinates.
    for i,ts,im in frames():
        obs={}
        if im is not None:
            wh=im.shape[1],im.shape[0]
            if size is not None and tuple(size)!=wh: raise ValueError(f'Image {wh} differs from calibration {size}')
            corners,ids,_=detector.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            if ids is not None: obs={int(k):c.reshape(4,2).astype(float) for k,c in zip(ids.ravel(),corners)}
        observations.append((i,ts,obs))
        if i%REPORT_EVERY==0: print(f'Detection frame {i}: {len(obs)} markers')
    if not any(obs for _,_,obs in observations): raise RuntimeError('No markers detected')
    # Map lies in anchor-marker XY plane. Its scale is the known marker size.
    normal=np.array([0.,0.,1.]); origin=np.zeros(3)
    marker_map={}; pending={}; last_sample={}; diagnostics={}; previous=None
    for i,ts,obs in observations:
        if not marker_map and obs:
            anchor=max(obs,key=lambda k:abs(cv2.contourArea(obs[k].astype(np.float32))))
            if np.min(np.linalg.norm(np.roll(obs[anchor],-1,axis=0)-obs[anchor],axis=1))<MIN_NEW_MARKER_SIDE_PX: continue
            result=pose(local,obs[anchor],K,D,None)
            if result is None or result[2]>MAP_MAX_RMS_PX: continue
            marker_map[anchor]=local.copy(); diagnostics[anchor]=(i,0,0,0.,'anchor')
        common=sorted(set(obs)&set(marker_map))
        if not common: continue
        obj=np.concatenate([marker_map[k] for k in common]); img=np.concatenate([obs[k] for k in common])
        result=pose(obj,img,K,D,previous)
        if result is None or result[2]>MAP_MAX_RMS_PX: continue
        r,t,err=result; previous=(r,t)
        # Unconfirmed markers NEVER contribute to the pose that maps them.
        for k,pix in obs.items():
            if k in marker_map or i-last_sample.get(k,-MAP_SAMPLE_INTERVAL)<MAP_SAMPLE_INTERVAL: continue
            if np.min(np.linalg.norm(np.roll(pix,-1,axis=0)-pix,axis=1))<MIN_NEW_MARKER_SIDE_PX: continue
            p=on_plane(pix,r,t,normal,origin,K,D)
            if p is None: continue
            square=square_on_plane(p,normal)
            if square is None or rms(square,pix,r,t,K,D)>MAP_MAX_RMS_PX: continue
            samples=pending.setdefault(k,[]); samples.append(p); last_sample[k]=i
            if len(samples)>=MAP_OBSERVATIONS:
                final,n,spread=robust_square(samples,normal)
                if final is not None:
                    marker_map[k]=final; diagnostics[k]=(i,len(samples),n,spread,'confirmed'); del pending[k]
                    print(f'Mapped marker {k} at frame {i}: {n} retained observations; spread {spread:.3f} mm')
                else: del samples[0]  # sliding window if too many outliers
        if i%REPORT_EVERY==0: print(f'Mapping frame {i}: confirmed={len(marker_map)}, pending={len(pending)}')
    if not marker_map: raise RuntimeError('No reliable anchor found')
    with (OUTPUT_DIR/'mapping_diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['marker_id','confirmation_frame','samples','retained_samples','corner_spread_mm','status'])
        for k,v in sorted(diagnostics.items()): w.writerow([k,*v])
        for k,v in sorted(pending.items()): w.writerow([k,'',len(v),'','','unconfirmed'])
    # Second pass: all frames use the same completed, fixed marker map.
    previous=None; records=[]; first=None
    for i,ts,obs in observations:
        common=sorted(set(obs)&set(marker_map))
        row=[i,ts,len(obs),len(common),len(marker_map),'untracked']+[np.nan]*8
        if common:
            obj=np.concatenate([marker_map[k] for k in common]); img=np.concatenate([obs[k] for k in common])
            result=pose(obj,img,K,D,previous)
            if result is not None:
                r,t,err=result
                row[13]=err
                if first is None and err<=MAX_RMS_PX:
                    R=cv2.Rodrigues(r)[0]; first=(-R.T@t.ravel(),R.copy())
                if first is not None:
                    R=cv2.Rodrigues(r)[0]; C=-R.T@t.ravel(); C0,R0=first
                    delta=R0@(C-C0); rot=np.degrees(cv2.Rodrigues(R0@R.T)[0].ravel())
                    row[5]='ok' if err<=MAX_RMS_PX else 'high_reprojection_error'
                    row[6:]=[*delta,np.linalg.norm(delta),*rot,err]
                    if err<=MAX_RMS_PX: previous=(r,t)
                else: row[5]='high_reprojection_error'
        records.append(row)
        if i%REPORT_EVERY==0: print(f'Final pose frame {i}: {row[5]}, used={len(common)}')
    header=['frame','time_s','visible_markers','known_markers_used','mapped_markers','status','dx_mm','dy_mm','dz_mm','distance_mm','rotation_vector_x_deg','rotation_vector_y_deg','rotation_vector_z_deg','reprojection_rms_px']
    with (OUTPUT_DIR/'camera_motion.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(records)
    with (OUTPUT_DIR/'marker_map.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['marker_id','corner','x_mm','y_mm','z_mm'])
        for k,p in sorted(marker_map.items()):
            for j,q in enumerate(p): w.writerow([k,j,*q])
    measure_marker_spacing(marker_map)
    if not records or first is None: raise RuntimeError('No accepted poses. Check marker dictionary, calibration and input.')
    a=np.array([[*row[:5],*row[6:]] for row in records],float)
    x=a[:,1] if np.isfinite(a[:,1]).all() else a[:,0]; label='Time (s)' if np.isfinite(a[:,1]).all() else 'Frame'
    for name,cols,labels,ylabel in [('translation',[5,6,7],['X','Y','Z'],'Displacement (mm)'),('distance',[8],['Net displacement'],'Distance (mm)'),('rotation',[9,10,11],['X','Y','Z'],'Rotation-vector component (deg)'),('reprojection',[12],['RMS'],'Error (pixels)'),('markers',[2,3,4],['Visible','Used','Mapped'],'Marker count')]:
        fig,ax=plt.subplots(figsize=(9,4.5))
        for c,l in zip(cols,labels): ax.plot(x,a[:,c],label=l)
        if name=='reprojection': ax.axhline(MAX_RMS_PX,linestyle='--',label='Quality threshold')
        if name in ('translation','distance','rotation'):
            flagged=np.array([row[5]=='high_reprojection_error' for row in records])
            for c in cols: ax.scatter(x[flagged],a[flagged,c],s=8,marker='x',color='gray')
        ax.set(xlabel=label,ylabel=ylabel); ax.grid(True); ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT_DIR/f'{name}.png',dpi=200)
    fig=plt.figure(); ax=fig.add_subplot(projection='3d'); ax.plot(a[:,5],a[:,6],a[:,7]); ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)'); fig.tight_layout(); fig.savefig(OUTPUT_DIR/'trajectory_3d.png',dpi=200)
    valid=a[np.array([row[5]=='ok' for row in records])]; print(f'Accepted frames: {len(valid)}/{len(a)}; mapped markers: {len(marker_map)}'); print(f'Last accepted X: {valid[-1,5]:.2f} mm ({valid[-1,5]/25.4:.3f} in); last accepted displacement: {valid[-1,8]:.2f} mm; last accepted frame: {int(valid[-1,0])}'); estimated=a[np.isfinite(a[:,8])]; print(f'Last estimated X (may be flagged): {estimated[-1,5]:.2f} mm ({estimated[-1,5]/25.4:.3f} in)')
    if SHOW_PLOTS: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
