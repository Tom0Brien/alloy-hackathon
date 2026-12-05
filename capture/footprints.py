"""Measure tabletop footprints where instance silhouettes agree across calibrated views."""
import base64
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
from threading import Lock

import cv2
import numpy as np



_MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _model():
    from ultralytics import YOLO
    cache = Path.home() / ".cache" / "alloy-capture"
    cache.mkdir(parents=True, exist_ok=True)
    try:
        return YOLO(str(cache / "yolo11s-seg.pt"))
    except (OSError, RuntimeError) as exc:
        raise ValueError("Could not load the local silhouette model. Check the weights download and retry.") from exc


def _vertical_column(reg):
    # With square pixels, the board's equal-length perpendicular axes constrain focal length.
    H = np.linalg.inv(reg.inverse)
    w, h = reg.size
    principal = np.array([w/2, h/2])
    ab = H[:2,:2] - principal[:,None]*H[2,:2]
    a, b = ab.T
    u, v = H[2,:2]
    equations = np.array([2*u*v, u*u-v*v])
    rhs = np.array([-2*(a@b), b@b-a@a])
    denom = equations@equations
    if denom < 1e-20:
        return None
    f2 = (equations@rhs)/denom
    if not (.25*max(w,h))**2 < f2 < (3*max(w,h))**2:
        return None
    f = math.sqrt(f2)
    K = np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
    axes = np.linalg.solve(K,H[:,:2])
    length = np.linalg.norm(axes,axis=0).mean()
    center_ray = reg.inverse @ [*reg.center, 1]
    sign = np.sign(center_ray[2])
    return sign * K @ np.cross(axes[:,0], axes[:,1]) / length


def _slice(masks, mapped, z):
    votes = np.zeros((mapped.size[1]+1,mapped.size[0]+1),np.uint8)
    for mask, reg, vertical in masks:
        H = np.linalg.inv(reg.inverse)
        if z and vertical is not None:
            H[:,2] += z*vertical
        target_to_source = H @ mapped.inverse
        votes += cv2.warpPerspective(mask, target_to_source, votes.shape[::-1],
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    # A single viewpoint can mistake the upright screen for the keyboard footprint.
    return (votes >= max(2, math.ceil(2*len(masks)/3))).astype(np.uint8)


def _component(binary, clip):
    if clip is not None:
        binary = binary & clip
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if not contours or cv2.contourArea(contours[0]) < 25:
        return None
    if len(contours)>1 and cv2.contourArea(contours[1]) > .55*cv2.contourArea(contours[0]):
        return None
    return contours[0]


def _refine_laptop(masks, mapped, item, center, hinge):
    """Align the known base and lid dimensions with silhouettes in the original cameras."""
    w, d = item["width"]/2, item["depth"]/2
    height = item["screen_length"]
    angle = math.radians(item["opening_degrees"])
    thickness = item["base_thickness"]
    rear = d-height*math.cos(angle)
    z = thickness+height*math.sin(angle)
    vertices = np.array([[-w,-d,thickness],[w,-d,thickness],[w,d,thickness],[-w,d,thickness],
                         [-w,rear,z],[w,rear,z]])
    cameras = []
    for mask, reg, vertical in masks:
        if vertical is None:
            continue
        H = np.linalg.inv(reg.inverse)
        P = np.column_stack((H[:,:2],vertical,H[:,2]))
        factor = 280 / max(mask.shape)
        small = cv2.resize(mask,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
        P[:2] *= factor
        _, labels, stats, _ = cv2.connectedComponentsWithStats(small)
        cameras.append((P,labels,stats[1:,cv2.CC_STAT_AREA]))
    if len(cameras) < 2:
        return None

    def agreement(x, y, yaw):
        c,s = math.cos(yaw), math.sin(yaw)
        points = np.column_stack((vertices[:,0]*c-vertices[:,1]*s+x,
                                  vertices[:,0]*s+vertices[:,1]*c+y,
                                  vertices[:,2],np.ones(len(vertices))))
        scores = []
        for P, labels, areas in cameras:
            projected = points @ P.T
            if np.min(abs(projected[:,2])) < 1e-6:
                return 0
            xy = np.rint(projected[:,:2]/projected[:,2,None]).astype(np.int32)
            predicted = np.zeros(labels.shape,np.uint8)
            for face in ([0,1,2,3],[3,2,5,4]):
                cv2.fillConvexPoly(predicted,xy[face],1)
            area = predicted.sum()
            if area < 20:
                continue
            intersection = np.bincount(labels[predicted!=0],minlength=len(areas)+1)[1:]
            scores.append(np.max(intersection / (areas+area-intersection),initial=0.))
        return np.mean(scores) if len(scores)>=2 else 0

    xy = (mapped.inverse @ [*center,1])[:2]
    direction = mapped.inverse[:2,:2] @ (hinge-center)
    yaw = math.atan2(direction[1],direction[0])-math.pi/2
    # The long side alone leaves a 180-degree ambiguity. Test both hinge sides
    # (and the cross axis if an occluder truncated the base) in the original images.
    orientations = [(*xy,yaw+math.radians(a)) for a in range(0,360,30)]
    best = max(orientations,key=lambda pose:agreement(*pose))
    score = agreement(*best)
    if score < .35:
        return None
    for step, degrees in ((2.,8.),(.75,3.)):
        start = best
        for dx in (-step,0,step):
            for dy in (-step,0,step):
                for rotation in (-2,-1,0,1,2):
                    pose = (start[0]+dx,start[1]+dy,start[2]+math.radians(degrees*rotation))
                    fit = agreement(*pose)
                    if fit > score:
                        best,score = pose,fit
    x,y,yaw = best
    projected = np.linalg.solve(mapped.inverse,[[x,x-d*math.sin(yaw)],
                                                [y,y+d*math.cos(yaw)],[1.,1.]])
    return projected[:2].T


def mask_pose(masks, mapped, kind, item, clip):
    if len(masks) < 2:
        return None
    base = _component(_slice(masks, mapped, min(1., item.get("height",2)/2)), clip)
    if base is None:
        return None
    rect = cv2.minAreaRect(base)
    scale = abs(mapped.inverse[0,0])
    long_side, short_side = np.sort(rect[1])[::-1]*scale
    expected = np.sort([item["width"],item["depth"]])[::-1]
    if np.any(np.array([long_side,short_side]) < .40*expected) or np.any(
            np.array([long_side,short_side]) > 1.75*expected):
        return None
    center = np.array(rect[0])
    corners = cv2.boxPoints(rect)
    edges = np.roll(corners,-1,axis=0)-corners
    width_vec = edges[np.argmax(np.linalg.norm(edges,axis=1))]
    width_vec /= np.linalg.norm(width_vec)
    axis = None
    if kind == "laptop":
        calibrated = [m for m in masks if m[2] is not None]
        if len(calibrated) < 2:
            return None
        # At this height only the display remains. Its side of the base identifies the hinge.
        high = _component(_slice(calibrated, mapped, .5*item["screen_length"]), clip)
        normal = np.array([-width_vec[1],width_vec[0]])
        if high is not None and (np.array(cv2.minAreaRect(high)[0])-center)@normal < 0:
            normal = -normal
        pose = _refine_laptop(calibrated,mapped,item,center,center+normal*short_side/(2*scale))
        if pose is None:
            return None
        center,axis = pose
    elif kind == "mouse":
        # The scene transform expresses yaw along local width even for a narrow,
        # deep mouse. Match the observed long edge to the longer model dimension.
        if item["depth"] > item["width"]:
            width_vec = np.array([-width_vec[1],width_vec[0]])
        axis = center + width_vec*item["width"]/(2*scale)
    def landmark(point):
        return dict(u=float(point[0]*1000/mapped.size[0]),v=float(point[1]*1000/mapped.size[1]))
    return landmark(center), landmark(axis) if axis is not None else None


def _bottle_contact(polygon, reg, radius):
    # The bottom contour is on the front half of an upright bottle's base.
    y = polygon[:,1]
    low = y.max()-.06*np.ptp(y)
    bottom = polygon[y>=low].mean(axis=0)
    def project(pixel):
        u,v = pixel*1000/reg.size
        return reg.project(dict(u=u,v=v))
    contact = project(bottom)
    above = project(bottom-[0, min(.2*np.ptp(y),15)])
    if contact is None or above is None:
        return None
    delta = above-contact
    return contact + .65*radius*delta/max(1e-6,np.linalg.norm(delta))


def _consistent_contact(samples, rim, diameter):
    # Neighboring desks can contain more bottles. Require support on this tabletop
    # from distinct frames and decline ambiguous tracks.
    points = [(i,p) for i,p in samples if rim is None or np.linalg.norm(p-rim[:2]) <= rim[2]]
    groups = []
    for _,anchor in points:
        by_frame = {}
        for i,p in points:
            if np.linalg.norm(anchor-p) < max(3.,diameter*.75):
                if i not in by_frame or np.linalg.norm(anchor-p) < np.linalg.norm(anchor-by_frame[i]):
                    by_frame[i] = p
        if len(by_frame)>=2:
            groups.append((len(by_frame),np.median(list(by_frame.values()),axis=0)))
    if not groups:
        return None
    n,center = max(groups,key=lambda group:group[0])
    if any(k==n and np.linalg.norm(p-center)>diameter for k,p in groups):
        return None
    return center


def measure_footprints(images, frames, maps, draft, rim):
    if len(frames) < 2:
        return []
    targets = [(item, "laptop") for item in draft["laptops"]]
    for item in draft["objects"]:
        if item["tabletop_item"] and item["rests_on_table"]:
            for kind in ("mouse", "bottle"):
                if kind in item["name"].lower():
                    targets.append((item,kind))
    counts = Counter(kind for _,kind in targets)
    targets = [(item,kind) for item,kind in targets if counts[kind] == 1]
    if not targets:
        return []
    by_class = {kind: [] for _,kind in targets}
    bottle = next((item for item,kind in targets if kind == "bottle"), None)
    contacts = []
    with _MODEL_LOCK:
        model = _model()
        ids = [i for i,name in model.names.items() if name in by_class]
        for i,reg in frames.items():
            encoded = base64.b64decode(images[i-1].split(",",1)[1])
            raw = cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            result = model.predict(raw,imgsz=960,classes=ids,device="cpu",conf=.17,verbose=False)[0]
            if result.masks is None:
                continue
            silhouettes = {}
            for label,polygon in zip(result.boxes.cls.tolist(),result.masks.xy):
                if len(polygon) < 3:
                    continue
                kind = model.names[int(label)]
                if kind == "bottle":
                    point = _bottle_contact(polygon,reg,bottle["width"]/2)
                    if point is not None:
                        contacts.append((i,point))
                if kind not in silhouettes:
                    silhouettes[kind] = np.zeros(raw.shape[:2],np.uint8)
                cv2.fillPoly(silhouettes[kind],[polygon.astype(np.int32)],1)
            for kind,mask in silhouettes.items():
                by_class[kind].append((mask,reg,_vertical_column(reg)))
    i = next(iter(frames))
    mapped = maps[i]
    clip = None
    if rim is not None:
        center = np.linalg.solve(mapped.inverse,[*rim[:2],1])[:2]
        clip = np.zeros((mapped.size[1]+1,mapped.size[0]+1),np.uint8)
        cv2.circle(clip,tuple(np.rint(center).astype(int)),int(rim[2]/abs(mapped.inverse[0,0])+2),1,-1)
    measured = []
    for item,kind in targets:
        pose = mask_pose(by_class[kind],mapped,kind,item,clip)
        if kind == "bottle":
            contact = _consistent_contact(contacts,rim,item["width"])
            if contact is not None:
                pixel = np.linalg.solve(mapped.inverse,[*contact,1])[:2]
                u,v = pixel*1000/mapped.size
                pose = (dict(u=float(u),v=float(v)),None)
        if pose is not None:
            name = item["name"]
            measured.append(name)
            draft["object_landmarks"] = [m for m in draft["object_landmarks"] if m["name"] != name]
            draft["object_landmarks"].append(dict(name=name, frame=i, foot=pose[0], axis=pose[1]))
    return measured
