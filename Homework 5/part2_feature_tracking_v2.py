"""ME 566 HW5 Part 2: persistent feature tracks, run from an IDE."""
from pathlib import Path
import csv
import cv2
import numpy as np

# EDIT THESE SETTINGS
VIDEO = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 5\ME566 HW5 data\Arducam1_cherry_360.avi')
CALIBRATION = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 5\camera_calibration.npz')  # set to None to skip undistortion
OUTPUT = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 5')
START_FRAME = None  # None = interactive selection; integer = original zero-based frame
FRAME_STEP = 1
MAX_POINTS = 150
MIN_DISTANCE = 12
QUALITY = 0.01
FB_LIMIT = 1.0  # pixels
REDETECT_EVERY = 15  # processed frames
SHOW_PREVIEW = True
# Draw a rectangle around the orchid whenever prompted. The region is
# fixed between manual refreshes; keep framing consistent.
ROI_REFRESH = 90  # processed frames; 0 disables manual refresh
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


def main():
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {VIDEO}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    start_index, frame = select_start(cap, fps)
    h,w = frame.shape[:2]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    maps = None
    if CALIBRATION is not None:
        with np.load(CALIBRATION) as d:
            K = d['camera_matrix']; dist = d['distortion_coefficients']
        maps = cv2.initUndistortRectifyMap(K,dist,None,K,(w,h),cv2.CV_16SC2)
        np.savez(OUTPUT/'tracking_calibration.npz',camera_matrix=K,distortion_coefficients=np.zeros_like(dist),image_size=[w,h])
    def rectify(im): return cv2.remap(im,*maps,cv2.INTER_LINEAR) if maps is not None else im
    def choose(im):
        # Rectangle is deliberately editable; keep it tight around the object.
        scale = min(1, 1200/w, 800/h)
        preview = cv2.resize(im,None,fx=scale,fy=scale)
        x,y,rw,rh = cv2.selectROI('Select orchid (Enter to accept)',preview,False,False)
        cv2.destroyWindow('Select orchid (Enter to accept)')
        if rw==0 or rh==0: raise RuntimeError('ROI selection cancelled')
        mask=np.zeros((h,w),np.uint8)
        cv2.rectangle(mask,(round(x/scale),round(y/scale)),(round((x+rw)/scale),round((y+rh)/scale)),255,-1)
        return mask
    frame=rectify(frame); mask=choose(frame)
    prev=None; pts=np.empty((0,1,2),np.float32); ids=np.empty(0,np.int64)
    next_id=0; histories={}; counts={}; index=start_index; processed=0
    writer=cv2.VideoWriter(str(OUTPUT/'tracked.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/FRAME_STEP,(w,h))
    if not writer.isOpened(): raise RuntimeError('Cannot create output video')
    try:
        with open(OUTPUT/'tracks.csv','w',newline='') as f, open(OUTPUT/'frame_summary.csv','w',newline='') as g:
            out=csv.writer(f); summary=csv.writer(g)
            out.writerow(['frame','time_s','point_id','x_px','y_px','fb_error_px','new_point'])
            summary.writerow(['frame','tracked','new','lost','median_fb_error_px'])
            while True:
                gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                old_count=len(ids); errors=np.empty(0); tracked=0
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
                            else: pts=pts[:0]; ids=ids[:0]
                        else: pts=pts[:0]; ids=ids[:0]
                    else: pts=pts[:0]; ids=ids[:0]
                if processed and ROI_REFRESH and processed%ROI_REFRESH==0:
                    mask=choose(frame)
                tracked=len(ids)
                # Restrict new detections to the manually chosen region; existing
                # tracks may move outside it. No automatic object segmentation.
                if processed%REDETECT_EVERY==0 or tracked<MAX_POINTS//3:
                    available=mask.copy()
                    for x,y in pts.reshape(-1,2): cv2.circle(available,(round(float(x)),round(float(y))),MIN_DISTANCE,0,-1)
                    n=MAX_POINTS-tracked
                    if n>0:
                        new=cv2.goodFeaturesToTrack(gray,maxCorners=n,qualityLevel=QUALITY,minDistance=MIN_DISTANCE,mask=available,blockSize=7)
                        if new is not None:
                            pts=np.concatenate((pts,new)); ids=np.concatenate((ids,np.arange(next_id,next_id+len(new)))); next_id+=len(new)
                vis=frame.copy()
                for i,(pid,xy) in enumerate(zip(ids,pts.reshape(-1,2))):
                    pid=int(pid); x,y=map(float,xy); new=i>=tracked
                    out.writerow([index,index/fps,pid,x,y,'' if new else float(errors[i]),int(new)])
                    counts[pid]=counts.get(pid,0)+1
                    trail=histories.setdefault(pid,[]); trail.append((round(x),round(y))); del trail[:-20]
                    color=(int(70+pid*53%186),int(70+pid*97%186),int(70+pid*131%186))
                    if len(trail)>1: cv2.polylines(vis,[np.array(trail,np.int32)],False,color,2)
                    cv2.circle(vis,trail[-1],4,color,-1); cv2.putText(vis,str(pid),(trail[-1][0]+5,trail[-1][1]-5),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                summary.writerow([index,tracked,len(ids)-tracked,old_count-tracked,float(np.median(errors)) if len(errors) else ''])
                cv2.putText(vis,f'Frame {index} | active {len(ids)} | retained {tracked}',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
                writer.write(vis)
                if processed==0 or processed%90==0: cv2.imwrite(str(OUTPUT/f'frame_{index:06d}.jpg'),vis)
                if SHOW_PREVIEW:
                    scale=min(1,1200/w,800/h); cv2.imshow('Part 2 tracking (Q to stop)',cv2.resize(vis,None,fx=scale,fy=scale))
                    if cv2.waitKey(1)&255==ord('q'): break
                prev=gray; processed+=1
                for _ in range(FRAME_STEP):
                    ok,frame=cap.read(); index+=1
                    if not ok: break
                if not ok: break
                frame=rectify(frame)
        with open(OUTPUT/'track_lengths.csv','w',newline='') as f:
            c=csv.writer(f); c.writerow(['point_id','observations']); c.writerows(sorted(counts.items()))
    finally:
        cap.release(); writer.release(); cv2.destroyAllWindows()
    print(f'Results: {OUTPUT.resolve()}')

if __name__=='__main__': main()
