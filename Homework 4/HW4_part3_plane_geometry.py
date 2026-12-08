"""HW4 Part 3: multi-frame marker mapping and fixed-map camera tracking.
Run in an IDE. Requires numpy, opencv-contrib-python, matplotlib, scipy.
Map coordinates are anchored to one marker; output motion uses initial camera axes.
"""
from pathlib import Path
import csv
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

INPUT_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\Arducam1_24in_linearmotion_5insqs_slow.avi')
CALIBRATION_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\camera_calibration.npz')
OUTPUT_DIR = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\HW4_Part3_results_enforced')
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
INITIAL_WINDOW = 60  # processed frames searched for a seed view
INITIAL_VIEWS = 15  # maximum seed calibration views
INITIAL_MIN_MARKERS = 3
INITIAL_VIEW_INTERVAL = 3
SQUARE_FIT_MAX_RMS_PX = 3.0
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


def local_square():
    h=MARKER_SIZE_MM/2
    return np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],float)


def square_params(p):
    # Least-squares planar rotation, with canonical decoded corner ordering.
    q=local_square()[:,:2]
    c=p[:,:2].mean(axis=0)
    U,_,Vt=np.linalg.svd(q.T@(p[:,:2]-c))
    F=np.eye(2); F[-1,-1]=np.linalg.det(U@Vt)
    A=U@F@Vt
    return np.array([*c,np.arctan2(A[0,1],A[0,0])])


def exact_square(params):
    x,y,a=params; c=np.cos(a); s=np.sin(a)
    q=local_square(); q[:,:2]=q[:,:2]@np.array([[c,s],[-s,c]])+[x,y]
    return q  # z identically zero; width fixed; no shear or scaling


def square_on_plane(p,normal):
    if not np.isfinite(p).all(): return None
    return exact_square(square_params(p))


def good_pixels(p):
    return np.min(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1))>=MIN_NEW_MARKER_SIDE_PX


def initialize_map(observations,K,D):
    # Bootstrap from the first window, selecting a well-populated view.
    eligible=[(i,{k:p for k,p in obs.items() if good_pixels(p)}) for i,_,obs in observations[:INITIAL_WINDOW]]
    eligible=[(i,o) for i,o in eligible if len(o)>=INITIAL_MIN_MARKERS]
    if not eligible: raise RuntimeError('Not enough initial markers; increase INITIAL_WINDOW or lower INITIAL_MIN_MARKERS.')
    seed_i,seed=max(eligible,key=lambda v:(len(v[1]),sum(abs(cv2.contourArea(p.astype(np.float32))) for p in v[1].values())))
    local=local_square(); estimates={}
    for k,p in seed.items():
        res=pose(local,p,K,D,None)
        if res is not None and res[2]<=MAP_MAX_RMS_PX: estimates[k]=res
    if len(estimates)<INITIAL_MIN_MARKERS: raise RuntimeError('Too few reliable seed poses')
    anchor=max(estimates,key=lambda k:abs(cv2.contourArea(seed[k].astype(np.float32))))
    # Independent square poses provide an initial common plane in camera coordinates.
    normals=np.array([cv2.Rodrigues(r)[0][:,2] for r,t,e in estimates.values()])
    centers=np.array([t.ravel() for r,t,e in estimates.values()])
    ref=cv2.Rodrigues(estimates[anchor][0])[0][:,2]
    normals[normals@ref<0]*=-1
    n=np.median(normals,axis=0); n/=np.linalg.norm(n)
    # Fit plane slope and distance using all known square edges, not just anchor normal.
    # A ray q intersects n.x=d at q*d/(q.n). Optimize metric edge/diagonal lengths.
    rays={k:np.column_stack((cv2.undistortPoints(seed[k].reshape(-1,1,2),K,D).reshape(-1,2),np.ones(4))) for k in estimates}
    pairs=[(0,1),(1,2),(2,3),(3,0),(0,2),(1,3)]
    target=MARKER_SIZE_MM*np.array([1,1,1,1,np.sqrt(2),np.sqrt(2)])
    # Plane z = a*x+b*y+c, positive c near optical axis.
    start=np.array([-n[0]/n[2],-n[1]/n[2],np.median(centers@n)/n[2]])
    def intersect(q,v):
        den=q[:,2]-v[0]*q[:,0]-v[1]*q[:,1]
        den=np.where(abs(den)<1e-8,1e-8,den)
        return q*(v[2]/den)[:,None]
    def plane_res(v):
        out=[]
        for q in rays.values():
            p=intersect(q,v); out.extend(np.linalg.norm(p[[a for a,b in pairs]]-p[[b for a,b in pairs]],axis=1)-target)
            out.extend(np.minimum(p[:,2],0))
        return np.asarray(out)
    fit=least_squares(plane_res,start,loss='soft_l1',f_scale=1.,max_nfev=200)
    raw={k:intersect(q,fit.x) for k,q in rays.items()}
    if not fit.success or any(np.min(p[:,2])<=0 for p in raw.values()): raise RuntimeError('Initial common plane fit failed')
    # Anchor fixes map origin and axes; plane is explicitly z=0 thereafter.
    p=raw[anchor]; origin=p.mean(axis=0); n=np.array([-fit.x[0],-fit.x[1],1.]); n/=np.linalg.norm(n)
    if n@ref<0: n=-n
    x=p[1]-p[0]+p[2]-p[3]; x-=n*(x@n); x/=np.linalg.norm(x); y=np.cross(n,x)
    basis=np.column_stack((x,y,n))
    marker_map={k:exact_square(square_params((p-origin)@basis)) for k,p in raw.items()}
    marker_map[anchor]=local.copy()
    # Refine the seed map and poses jointly over a small initial window only.
    views=[]
    for i,_,obs in observations[:INITIAL_WINDOW]:
        common=sorted(set(marker_map)&set(obs)); common=[k for k in common if good_pixels(obs[k])]
        if len(common)<INITIAL_MIN_MARKERS or (views and i-views[-1][0]<INITIAL_VIEW_INTERVAL): continue
        res=pose(np.concatenate([marker_map[k] for k in common]),np.concatenate([obs[k] for k in common]),K,D,None)
        if res is not None and res[2]<=max(10.,MAP_MAX_RMS_PX): views.append((i,common,obs,res))
        if len(views)>=INITIAL_VIEWS: break
    if not views: raise RuntimeError('No usable initial multi-marker views')
    keys=sorted(set(marker_map)-{anchor}); indices={k:3*j for j,k in enumerate(keys)}; base=3*len(keys)
    x0=np.concatenate([*(square_params(marker_map[k]) for k in keys),*(np.r_[v[3][0].ravel(),v[3][1].ravel()] for v in views)])
    def residual(v):
        result=[]
        for j,(_,common,obs,_) in enumerate(views):
            rt=v[base+6*j:base+6*j+6]
            for k in common:
                p=local if k==anchor else exact_square(v[indices[k]:indices[k]+3]); uv,_=cv2.projectPoints(p,rt[:3],rt[3:],K,D)
                result.extend((uv.reshape(4,2)-obs[k]).ravel())
        return np.array(result)
    sparsity=lil_matrix((sum(8*len(v[1]) for v in views),len(x0)),dtype=int); row=0
    for j,(_,common,_,_) in enumerate(views):
        for k in common:
            sparsity[row:row+8,base+6*j:base+6*j+6]=1
            if k!=anchor: sparsity[row:row+8,indices[k]:indices[k]+3]=1
            row+=8
    opt=least_squares(residual,x0,jac_sparsity=sparsity.tocsr(),loss='soft_l1',f_scale=1.,x_scale='jac',max_nfev=300)
    # Keep an improved finite fit even if evaluation cap is reached; report status.
    before=np.sqrt(np.mean(residual(x0)**2)*2); after=np.sqrt(np.mean(residual(opt.x)**2)*2)
    valid=np.isfinite(opt.x).all() and after<=before
    if valid:
        for k in keys: marker_map[k]=exact_square(opt.x[indices[k]:indices[k]+3])
    with (OUTPUT_DIR/'initial_plane_diagnostics.txt').open('w') as f:
        f.write(f'Seed frame: {seed_i}\nAnchor ID: {anchor}\nSeed markers: {len(marker_map)}\nInitial views: {len(views)}\nPlane edge/diagonal RMS (mm): {np.sqrt(np.mean(plane_res(fit.x)**2)):.6f}\nSeed pixel RMS before: {before:.6f}\nSeed pixel RMS after: {after:.6f}\nRefinement retained: {valid}\nOptimizer: {opt.message}\n')
    print(f'Initial plane: {len(marker_map)} markers, {len(views)} views; seed RMS {before:.3f} -> {after:.3f} px; retained={valid}')
    return marker_map,seed_i


def refine_new_square(initial, samples,K,D):
    # Fit ONE stationary square directly to all accepted image observations.
    def residual(v):
        p=exact_square(v); out=[]
        for pix,r,t in samples:
            uv,_=cv2.projectPoints(p,r,t,K,D); out.extend((uv.reshape(4,2)-pix).ravel())
        return np.asarray(out)
    x0=square_params(initial)
    result=least_squares(residual,x0,loss='soft_l1',f_scale=1.,max_nfev=100)
    err=float(np.sqrt(2*np.mean(residual(result.x)**2)))
    if not result.success or not np.isfinite(err) or err>SQUARE_FIT_MAX_RMS_PX: return None,err
    return exact_square(result.x),err


def robust_square(samples, normal):
    # Each sample has canonical corner order; do not average marker IDs or poses.
    arr = np.asarray(samples, float)
    median = np.median(arr, axis=0)
    deviation = np.sqrt(np.mean(np.sum((arr-median)**2, axis=2), axis=1))
    m = np.median(deviation)
    mad = np.median(np.abs(deviation-m))
    keep = deviation <= m + max(0.5, 3*1.4826*mad)
    if np.count_nonzero(keep) < MAP_MIN_INLIERS:
        return None, int(np.count_nonzero(keep)), np.nan, keep
    average = arr[keep].mean(axis=0)
    square = square_on_plane(average, normal)
    spread = float(np.sqrt(np.mean(np.sum((arr[keep]-average)**2, axis=2))))
    return square, int(np.count_nonzero(keep)), spread, keep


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
    marker_map,seed_i=initialize_map(observations,K,D)
    pending={}; last_sample={}; previous=None
    diagnostics={k:(seed_i,0,0,0.,'seed_multi_marker') for k in marker_map}
    for i,ts,obs in observations:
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
            samples=pending.setdefault(k,[]); samples.append((p,pix.copy(),r.copy(),t.copy())); last_sample[k]=i
            if len(samples)>=MAP_OBSERVATIONS:
                final,n,spread,keep=robust_square([v[0] for v in samples],normal)
                if final is not None:
                    final,fit_error=refine_new_square(final,[v[1:] for v,ok in zip(samples,keep) if ok],K,D)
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
