"""HW4 Part 3: camera trajectory from overlapping coplanar ArUco markers.
Run in an IDE. Requires numpy, opencv-contrib-python, matplotlib.
World coordinates are the initial camera coordinates (x right, y down, z forward).
"""
from pathlib import Path
import csv
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt

INPUT_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\Arducam1_24inlinear_5insqs_fast.avi')
CALIBRATION_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\camera_calibration.npz')
OUTPUT_DIR = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4')
DICTIONARY = 'DICT_4X4_50'
MARKER_SIZE_MM = 50.8
CALIBRATION_SIZE = None  # (width, height); override only if known
FRAME_STEP = 1  # keep 1 for every frame
MAX_RMS_PX = 10.0
MIN_NEW_MARKER_SIDE_PX = 20
SHOW_PLOTS = True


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


def main():
    K,D,size=load_calibration()
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    params=cv2.aruco.DetectorParameters(); params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,DICTIONARY)),params)
    h=MARKER_SIZE_MM/2
    local=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],float)
    marker_map={}; previous=None; records=[]; first=None; normal=origin=None
    for i,ts,im in frames():
        row=[i,ts,0,0,0,'untracked']+[np.nan]*8
        if im is None: records.append(row); continue
        wh=im.shape[1],im.shape[0]
        if size is not None and tuple(size)!=wh: raise ValueError(f'Image {wh} differs from calibration {size}')
        corners,ids,_=detector.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        obs={} if ids is None else {int(k):c.reshape(4,2).astype(float) for k,c in zip(ids.ravel(),corners)}
        row[2]=len(obs)
        if not marker_map and obs:
            # Choose largest visible marker for plane initialization.
            anchor=max(obs,key=lambda k:abs(cv2.contourArea(obs[k].astype(np.float32))))
            ok,r,t=cv2.solvePnP(local,obs[anchor],K,D,flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok and t[2,0]>0 and rms(local,obs[anchor],r,t,K,D)<=MAX_RMS_PX:
                R=cv2.Rodrigues(r)[0]; origin=t.ravel(); normal=R[:,2]
                marker_map[anchor]=local@R.T+origin
                previous=(np.zeros((3,1)),np.zeros((3,1)))
        common=sorted(set(obs)&set(marker_map))
        row[3]=len(common)
        if common:
            obj=np.concatenate([marker_map[k] for k in common]); img=np.concatenate([obs[k] for k in common])
            result=pose(obj,img,K,D,previous)
            if result is not None:
                r,t,err=result
                if err<=MAX_RMS_PX:
                    R=cv2.Rodrigues(r)[0]; C=-R.T@t.ravel()
                    if first is None: first=(C.copy(),R.copy())
                    C0,R0=first
                    delta=R0@(C-C0)
                    relative=R0@R.T
                    # Rotation vector of camera orientation relative to initial camera, degrees.
                    rot=np.degrees(cv2.Rodrigues(relative)[0].ravel())
                    previous=(r,t)
                    row[5]='ok'; row[6:]=[*delta,np.linalg.norm(delta),*rot,err]
                    # Extend fixed planar map only from accepted camera poses.
                    for k,pix in obs.items():
                        if k in marker_map: continue
                        if np.min(np.linalg.norm(np.roll(pix,-1,axis=0)-pix,axis=1))<MIN_NEW_MARKER_SIDE_PX: continue
                        p=on_plane(pix,r,t,normal,origin,K,D)
                        if p is None: continue
                        square=square_on_plane(p,normal)
                        if square is not None and rms(square,pix,r,t,K,D)<=MAX_RMS_PX:
                            marker_map[k]=square
                else: row[5]='high_reprojection_error'
        row[4]=len(marker_map); records.append(row)
        if i%100==0: print(f'Frame {i}: {row[5]}, visible={row[2]}, mapped={row[4]}')
    header=['frame','time_s','visible_markers','known_markers_used','mapped_markers','status','dx_mm','dy_mm','dz_mm','distance_mm','rotation_vector_x_deg','rotation_vector_y_deg','rotation_vector_z_deg','reprojection_rms_px']
    with (OUTPUT_DIR/'camera_motion.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(records)
    with (OUTPUT_DIR/'marker_map.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['marker_id','corner','x_mm','y_mm','z_mm'])
        for k,p in sorted(marker_map.items()):
            for j,q in enumerate(p): w.writerow([k,j,*q])
    if not records or first is None: raise RuntimeError('No accepted poses. Check marker dictionary, calibration and input.')
    a=np.array([[*row[:5],*row[6:]] for row in records],float)
    x=a[:,1] if np.isfinite(a[:,1]).all() else a[:,0]; label='Time (s)' if np.isfinite(a[:,1]).all() else 'Frame'
    for name,cols,labels,ylabel in [('translation',[5,6,7],['X','Y','Z'],'Displacement (mm)'),('distance',[8],['Net displacement'],'Distance (mm)'),('rotation',[9,10,11],['X','Y','Z'],'Rotation-vector component (deg)'),('reprojection',[12],['RMS'],'Error (pixels)'),('markers',[2,3,4],['Visible','Used','Mapped'],'Marker count')]:
        fig,ax=plt.subplots(figsize=(9,4.5))
        for c,l in zip(cols,labels): ax.plot(x,a[:,c],label=l)
        ax.set(xlabel=label,ylabel=ylabel); ax.grid(True); ax.legend(); fig.tight_layout(); fig.savefig(OUTPUT_DIR/f'{name}.png',dpi=200)
    fig=plt.figure(); ax=fig.add_subplot(projection='3d'); ax.plot(a[:,5],a[:,6],a[:,7]); ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)'); fig.tight_layout(); fig.savefig(OUTPUT_DIR/'trajectory_3d.png',dpi=200)
    valid=a[np.isfinite(a[:,8])]; print(f'Accepted frames: {len(valid)}/{len(a)}; mapped markers: {len(marker_map)}'); print(f'Last valid displacement: {valid[-1,8]:.2f} mm; maximum: {np.max(valid[:,8]):.2f} mm; last valid frame: {int(valid[-1,0])}')
    if SHOW_PLOTS: plt.show()
    else: plt.close('all')

if __name__=='__main__': main()
