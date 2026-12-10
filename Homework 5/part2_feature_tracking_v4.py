"""ME 566 HW5 Part 2: persistent feature tracks, run from an IDE."""
from pathlib import Path
import csv
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np

# EDIT THESE SETTINGS
VIDEO = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 5\ME566 HW5 data\Arducam1_orchid_360.avi')
CALIBRATION = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 5\camera_calibration.npz')  # set to None to skip undistortion
# Each run creates a new folder beside this script, independent of IDE working directory.
BASE = Path(__file__).resolve().parent
OUTPUT = None
START_FRAME = 53  # None = interactive selection; integer = original zero-based frame
FRAME_STEP = 1
END_FRAME = 4173  # inclusive; None = end of video
MAX_POINTS = 300
BACKGROUND_POINTS = 100  # remaining 200 reserved for orchid
USE_CLAHE = False
MIN_ANALYSIS_LENGTH = 5
MIN_DISTANCE = 12
QUALITY = 0.01
FB_LIMIT = 1.0  # pixels
REDETECT_EVERY = 15  # processed frames
SHOW_PREVIEW = True
# Outline orchid regions with polygons whenever prompted. Labels are manual estimates.
ROI_REFRESH = 0  # optional periodic manual correction; 0 = never prompt automatically
AUTO_BOUNDING = True
MASK_MIN_INLIERS = 8
MASK_MIN_INLIER_RATIO = 0.55
MASK_RANSAC_PX = 3.0
MASK_MAX_SHIFT = 100.0  # per processed frame, pixels
MASK_MAX_FAILURES = 5  # suspend orchid replenishment after this many unreliable updates
SHOW_MASK_OUTLINE = True
LK = dict(winSize=(21,21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,30,0.01))


def select_start(cap, fps):
    """Browse original video frames before initializing any feature tracks."""
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if START_FRAME is not None:
        index = int(START_FRAME)
        if index < 0 or (total > 0 and index >= total):
            raise ValueError('START_FRAME is outside the video')
    else:
        if total < 1:
            raise RuntimeError('Video frame count unavailable; set START_FRAME manually')
        window = 'Choose start frame | Enter accept | A/D step | Q cancel'
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.createTrackbar('Frame', window, 0, max(1, total-1), lambda _: None)
        last = -1
        valid = False
        try:
            while True:
                index = min(total-1, cv2.getTrackbarPos('Frame', window))
                if index != last:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                    valid, im = cap.read()
                    if valid:
                        h,w = im.shape[:2]
                        scale = min(1,1200/w,800/h)
                        view = cv2.resize(im,None,fx=scale,fy=scale)
                        cv2.putText(view, f'Frame {index} | {index/fps:.2f} s', (12,30),
                                    cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
                        cv2.imshow(window,view)
                    last = index
                key = cv2.waitKey(30) & 255
                if key in (13,10) and valid: break
                if key in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                    raise RuntimeError('Start frame selection cancelled')
                if key in (ord('a'),ord('d')):
                    cv2.setTrackbarPos('Frame',window,max(0,min(total-1,index+(-1 if key==ord('a') else 1))))
        finally:
            cv2.destroyAllWindows()
    cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok, frame = cap.read()
    if not ok: raise RuntimeError(f'Cannot read starting frame {index}')
    return index, frame


def new_output():
    stem = 'part2_results_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for i in range(10000):
        path = BASE / (stem if i == 0 else f'{stem}_{i}')
        try:
            path.mkdir(); return path
        except FileExistsError:
            pass
    raise RuntimeError('Cannot allocate results folder')


def plots(output, rows, counts, fps):
    if not rows: return
    a = np.asarray(rows, dtype=float)
    t = a[:,0]/fps
    def save(name, ylabel):
        plt.xlabel('Original video time (s)'); plt.ylabel(ylabel)
        plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(output/name,dpi=180); plt.close()
    plt.figure(); plt.plot(t,a[:,1],label='Retained before replenishment',alpha=.65); plt.plot(t,a[:,2]+a[:,3],label='Total active after replenishment'); plt.plot(t,a[:,2],label='Orchid (estimated)'); plt.plot(t,a[:,3],label='Background / other'); plt.legend(); save('feature_retention.png','Features')
    plt.figure(); plt.plot(t,a[:,4]); save('tracking_error.png','Median forward-backward error (px)')
    lengths=np.array(list(counts.values()))
    if len(lengths):
        plt.figure(); plt.hist(lengths,bins=50); plt.yscale('log'); plt.xlabel('Track observations'); plt.ylabel('Number of tracks'); plt.tight_layout(); plt.savefig(output/'track_lifespan.png',dpi=180); plt.close()


def propagate_mask(reference, transform, mask, old_xy, new_xy):
    """Fit robust frame-to-frame similarity motion using points inside the old mask.
    Warp the original mask with the accumulated transform, avoiding repeated resampling.
    Returns unchanged state on unreliable motion; this is a 2-D approximation.
    """
    h,w=mask.shape
    old_xy=np.asarray(old_xy,dtype=np.float32).reshape(-1,2)
    new_xy=np.asarray(new_xy,dtype=np.float32).reshape(-1,2)
    if len(old_xy)<MASK_MIN_INLIERS: return mask,transform,0,False
    xy=np.rint(old_xy).astype(int)
    xy[:,0]=np.clip(xy[:,0],0,w-1); xy[:,1]=np.clip(xy[:,1],0,h-1)
    inside=mask[xy[:,1],xy[:,0]]>0
    a,b=old_xy[inside],new_xy[inside]
    if len(a)<MASK_MIN_INLIERS: return mask,transform,0,False
    m,inliers=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,
        ransacReprojThreshold=MASK_RANSAC_PX,maxIters=1000,confidence=.99,refineIters=10)
    if m is None or inliers is None or not np.isfinite(m).all(): return mask,transform,0,False
    good=inliers.ravel().astype(bool); n=int(good.sum())
    scale=float(np.hypot(m[0,0],m[1,0]))
    # Reject fits dominated by a tiny local cluster or implausible frame motion.
    span=np.ptp(a[good],axis=0) if n else np.zeros(2)
    shift=np.linalg.norm(np.mean(b[good]-a[good],axis=0)) if n else np.inf
    if n<MASK_MIN_INLIERS or n/len(a)<MASK_MIN_INLIER_RATIO or min(span)<12 or not .85<=scale<=1.18 or shift>MASK_MAX_SHIFT:
        return mask,transform,n,False
    updated=np.vstack((m,[0,0,1]))@transform
    result=cv2.warpAffine(reference,updated[:2],(w,h),flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    if cv2.countNonZero(result)<100: return mask,transform,n,False
    return result,updated,n,True


def main():
    global OUTPUT
    if not 0 <= BACKGROUND_POINTS <= MAX_POINTS: raise ValueError("Invalid feature quota")
    if FRAME_STEP < 1: raise ValueError("FRAME_STEP must be positive")
    cap = cv2.VideoCapture(str(VIDEO if VIDEO.is_absolute() else BASE/VIDEO))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {VIDEO}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    start_index, frame = select_start(cap, fps)
    if END_FRAME is not None and END_FRAME < start_index:
        cap.release(); raise ValueError('END_FRAME precedes starting frame')
    h,w = frame.shape[:2]
    OUTPUT = new_output()
    print(f'Results: {OUTPUT}')
    maps = None
    if CALIBRATION is not None:
        with np.load(CALIBRATION if CALIBRATION.is_absolute() else BASE/CALIBRATION) as d:
            K = d['camera_matrix']; dist = d['distortion_coefficients']
            if 'image_size' in d and tuple(np.asarray(d['image_size']).ravel()) != (w,h):
                raise ValueError('Calibration image_size differs from video; verify calibration before processing')
        maps = cv2.initUndistortRectifyMap(K,dist,None,K,(w,h),cv2.CV_16SC2)
        np.savez(OUTPUT/'tracking_calibration.npz',camera_matrix=K,distortion_coefficients=np.zeros_like(dist),image_size=[w,h])
    def rectify(im): return cv2.remap(im,*maps,cv2.INTER_LINEAR) if maps is not None else im
    def choose(im):
        # Union of user-drawn polygons; use separate polygons for flowers, stems, pot.
        scale = min(1, 1200/w, 800/h)
        preview = cv2.resize(im,None,fx=scale,fy=scale)
        ph,pw=preview.shape[:2]
        mask=np.zeros((ph,pw),np.uint8); vertices=[]
        window='Orchid mask: click vertices | N finish polygon | Enter accept | R reset | Esc cancel'
        cv2.namedWindow(window,cv2.WINDOW_AUTOSIZE)
        def mouse(event,x,y,flags,param):
            if event==cv2.EVENT_LBUTTONDOWN: vertices.append((x,y))
            elif event==cv2.EVENT_RBUTTONDOWN and vertices: vertices.pop()
        cv2.setMouseCallback(window,mouse)
        def commit():
            if len(vertices)>=3: cv2.fillPoly(mask,[np.asarray(vertices,np.int32)],255); vertices.clear()
        try:
            while True:
                view=preview.copy(); view[mask>0]=(view[mask>0]*.55+np.array([0,115,0])).astype(np.uint8)
                if vertices: cv2.polylines(view,[np.asarray(vertices,np.int32)],False,(0,255,255),2)
                cv2.imshow(window,view); key=cv2.waitKey(30)&255
                if key==ord('n'): commit()
                elif key==ord('r'): mask[:]=0; vertices.clear()
                elif key in (10,13):
                    commit()
                    if mask.any(): break
                elif key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1: raise RuntimeError('Mask selection cancelled')
        finally: cv2.destroyWindow(window)
        return cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    frame=rectify(frame); mask=choose(frame)
    reference=mask.copy(); transform=np.eye(3); mask_failures=0; manual_pending=False
    prev=None; pts=np.empty((0,1,2),np.float32); ids=np.empty(0,np.int64)
    next_id=0; histories={}; counts={}; labels={}; rows=[]; index=start_index; processed=0
    clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)) if USE_CLAHE else None
    cv2.imwrite(str(OUTPUT/f"mask_{index:06d}.png"),mask)
    writer=cv2.VideoWriter(str(OUTPUT/'tracked.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/FRAME_STEP,(w,h))
    if not writer.isOpened(): raise RuntimeError('Cannot create output video')
    try:
        with open(OUTPUT/'tracks.csv','w',newline='') as f, open(OUTPUT/'frame_summary.csv','w',newline='') as g, open(OUTPUT/'mask_diagnostics.csv','w',newline='') as mf:
            diagnostic=csv.writer(mf); diagnostic.writerow(['frame','mask_status','motion_inliers','consecutive_failures','mask_area_px'])
            out=csv.writer(f); summary=csv.writer(g)
            out.writerow(['frame','time_s','point_id','x_px','y_px','fb_error_px','new_point','feature_class'])
            summary.writerow(['frame','tracked','new','lost','median_fb_error_px','orchid_active','background_active'])
            while True:
                gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                if clahe is not None: gray=clahe.apply(gray)
                old_count=len(ids); errors=np.empty(0); tracked=0
                motion_old=np.empty((0,2)); motion_new=np.empty((0,2))
                if prev is not None and len(pts):
                    nxt,s1,_=cv2.calcOpticalFlowPyrLK(prev,gray,pts,None,**LK)
                    if nxt is not None and s1 is not None:
                        valid=(s1.ravel()==1)&np.isfinite(nxt.reshape(-1,2)).all(axis=1)
                        p0=pts[valid]; p1=nxt[valid]; ids=ids[valid]
                        if len(p1):
                            back,s2,_=cv2.calcOpticalFlowPyrLK(gray,prev,p1,None,**LK)
                            if back is not None and s2 is not None:
                                err=np.linalg.norm((back-p0).reshape(-1,2),axis=1)
                                xy=p1.reshape(-1,2)
                                keep=(s2.ravel()==1)&(err<=FB_LIMIT)&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
                                pts=p1[keep]; ids=ids[keep]; errors=err[keep]
                                object_keep=np.array([labels[int(pid)]=="orchid" for pid in ids],dtype=bool)
                                motion_old=p0[keep][object_keep]; motion_new=pts[object_keep]
                            else: pts=pts[:0]; ids=ids[:0]
                        else: pts=pts[:0]; ids=ids[:0]
                    else: pts=pts[:0]; ids=ids[:0]
                status='initial' if not processed else 'fixed'; inliers=0
                if manual_pending or (processed and ROI_REFRESH and processed%ROI_REFRESH==0):
                    mask=choose(frame); reference=mask.copy(); transform=np.eye(3)
                    mask_failures=0; manual_pending=False; status='manual'
                    cv2.imwrite(str(OUTPUT/f"mask_{index:06d}.png"),mask)
                elif processed and AUTO_BOUNDING:
                    mask,transform,inliers,ok_mask=propagate_mask(reference,transform,mask,motion_old,motion_new)
                    if ok_mask: mask_failures=0; status='auto'
                    else: mask_failures+=1; status='held'
                diagnostic.writerow([index,status,inliers,mask_failures,cv2.countNonZero(mask)])
                tracked=len(ids)
                # Labels are assigned at detection and persist for the lifetime of an ID.
                # Moving mask is used for new points; existing ID labels remain unchanged.
                if processed%REDETECT_EVERY==0 or tracked<MAX_POINTS//3:
                    for label,quota,region in [('orchid',MAX_POINTS-BACKGROUND_POINTS,mask),('background',BACKGROUND_POINTS,cv2.bitwise_not(mask))]:
                        if AUTO_BOUNDING and mask_failures>=MASK_MAX_FAILURES: continue  # both quotas depend on the mask
                        n=quota-sum(labels[int(pid)]==label for pid in ids)
                        if n<=0: continue
                        available=region.copy()
                        for x,y in pts.reshape(-1,2): cv2.circle(available,(round(float(x)),round(float(y))),MIN_DISTANCE,0,-1)
                        new=cv2.goodFeaturesToTrack(gray,maxCorners=n,qualityLevel=QUALITY,minDistance=MIN_DISTANCE,mask=available,blockSize=7)
                        if new is not None:
                            new_ids=np.arange(next_id,next_id+len(new))
                            labels.update({int(pid):label for pid in new_ids})
                            pts=np.concatenate((pts,new)); ids=np.concatenate((ids,new_ids)); next_id+=len(new)
                vis=frame.copy()
                if SHOW_MASK_OUTLINE:
                    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis,contours,-1,(0,255,255),1)
                cv2.putText(vis,f"Mask: {status} | inliers {inliers} | M correct",(15,90),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                for i,(pid,xy) in enumerate(zip(ids,pts.reshape(-1,2))):
                    pid=int(pid); x,y=map(float,xy); new=i>=tracked
                    out.writerow([index,index/fps,pid,x,y,'' if new else float(errors[i]),int(new),labels[pid]])
                    counts[pid]=counts.get(pid,0)+1
                    trail=histories.setdefault(pid,[]); trail.append((round(x),round(y))); del trail[:-20]
                    color=(0,220,0) if labels[pid]=="orchid" else (255,180,0)
                    if len(trail)>1: cv2.polylines(vis,[np.array(trail,np.int32)],False,color,2)
                    cv2.circle(vis,trail[-1],4,color,-1); cv2.putText(vis,str(pid),(trail[-1][0]+5,trail[-1][1]-5),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                orchid=sum(labels[int(pid)]=='orchid' for pid in ids); background=len(ids)-orchid
                med=float(np.median(errors)) if len(errors) else float('nan')
                summary.writerow([index,tracked,len(ids)-tracked,old_count-tracked,med if len(errors) else '',orchid,background])
                rows.append([index,tracked,orchid,background,med])
                cv2.putText(vis,f'Frame {index} | active {len(ids)} | retained {tracked}',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
                cv2.putText(vis,f'Green: orchid {orchid} | Blue: background {background}',(15,60),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                writer.write(vis)
                if processed==0 or processed%90==0:
                    cv2.imwrite(str(OUTPUT/f'frame_{index:06d}.jpg'),vis)
                    cv2.imwrite(str(OUTPUT/f'mask_{index:06d}.png'),mask)
                if SHOW_PREVIEW:
                    scale=min(1,1200/w,800/h); cv2.imshow('Part 2 tracking (M correct mask | Q stop)',cv2.resize(vis,None,fx=scale,fy=scale))
                    key=cv2.waitKey(1)&255
                    if key==ord('q'): break
                    if key==ord('m'): manual_pending=True
                if END_FRAME is not None and index+FRAME_STEP>END_FRAME: break
                prev=gray; processed+=1
                for _ in range(FRAME_STEP):
                    ok,frame=cap.read(); index+=1
                    if not ok: break
                if not ok: break
                frame=rectify(frame)
        with open(OUTPUT/'track_lengths.csv','w',newline='') as f:
            c=csv.writer(f); c.writerow(['point_id','observations','feature_class','meets_minimum_length']); c.writerows((pid,n,labels[pid],int(n>=MIN_ANALYSIS_LENGTH)) for pid,n in sorted(counts.items()))
        plots(OUTPUT,rows,counts,fps)
    finally:
        cap.release(); writer.release(); cv2.destroyAllWindows()
    print(f'Results: {OUTPUT.resolve()}')

if __name__=='__main__': main()
