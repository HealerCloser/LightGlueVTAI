
import argparse, os, sys
import cv2
import numpy as np

def read_image_any(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] > 3:
            img = img[:, :, :3].copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype == np.uint16:
        img = (np.clip(img, 0, 65535) / 257.0).astype(np.uint8)
    return img

def resize_max(img, max_size):
    h, w = img.shape[:2]
    if max(h,w) <= 0 or max_size <= 0: 
        return img, 1.0
    m = max(h,w)
    if m <= max_size: 
        return img, 1.0
    scale = max_size / float(m)
    new_w, new_h = int(round(w*scale)), int(round(h*scale))
    return cv2.resize(img, (new_w,new_h), interpolation=cv2.INTER_AREA), scale

def enhance(img, to_gray=False, clahe=False):
    out = img.copy()
    if to_gray:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l,a,b = cv2.split(lab)
        c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l2 = c.apply(l)
        lab2 = cv2.merge([l2,a,b])
        out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    return out

def sift_flann(img0, img1, nfeatures=10000, ratio=0.85, verbose=False):
    g0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, 'SIFT_create'):
        sift = cv2.SIFT_create(nfeatures=nfeatures)
    else:
        sift = cv2.xfeatures2d.SIFT_create(nfeatures=nfeatures)
    k0, d0 = sift.detectAndCompute(g0, None)
    k1, d1 = sift.detectAndCompute(g1, None)
    if verbose:
        print(f"SIFT: kpts0={len(k0)} kpts1={len(k1)}")
    if d0 is None or d1 is None or len(k0)==0 or len(k1)==0:
        return np.zeros((0,2), np.float32), np.zeros((0,2), np.float32)
    index_params = dict(algorithm=1, trees=8)
    search_params = dict(checks=128)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(d0, d1, k=2)
    good = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good.append(m)
    if verbose:
        print(f"Good matches after ratio test: {len(good)} (ratio={ratio})")
    pts0 = np.array([k0[m.queryIdx].pt for m in good], np.float32)
    pts1 = np.array([k1[m.trainIdx].pt for m in good], np.float32)
    return pts0, pts1

def draw_matches(img0, img1, pts0, pts1, inlier_mask=None, max_draw=500):
    idx = np.arange(len(pts0))
    if len(idx) > max_draw:
        idx = np.random.choice(idx, size=max_draw, replace=False)
    kp0 = [cv2.KeyPoint(float(pts0[i,0]), float(pts0[i,1]), 1) for i in idx]
    kp1 = [cv2.KeyPoint(float(pts1[i,0]), float(pts1[i,1]), 1) for i in idx]
    matches = [cv2.DMatch(_queryIdx=i, _trainIdx=i, _distance=0) for i in range(len(idx))]
    mask = None
    if inlier_mask is not None and len(inlier_mask)==len(pts0):
        mask = inlier_mask.astype(int)[idx].tolist()
    return cv2.drawMatches(img0, kp0, img1, kp1, matches, None,
                           matchColor=(0,255,0),
                           singlePointColor=(255,0,0),
                           matchesMask=mask,
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone", required=True)
    ap.add_argument("--sat", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sat-max", type=int, default=2200)
    ap.add_argument("--drone-max", type=int, default=1400)
    ap.add_argument("--ransac-reproj", type=float, default=6.0)
    ap.add_argument("--sift-nfeatures", type=int, default=12000)
    ap.add_argument("--sift-ratio", type=float, default=0.85)
    ap.add_argument("--grayscale", action="store_true")
    ap.add_argument("--clahe", action="store_true")
    ap.add_argument("--no-resize", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    img0 = read_image_any(args.drone)
    img1 = read_image_any(args.sat)
    if args.verbose:
        print(f"Loaded drone: {img0.shape} {img0.dtype}, sat: {img1.shape} {img1.dtype}")

    img0 = enhance(img0, to_gray=args.grayscale, clahe=args.clahe)
    img1 = enhance(img1, to_gray=args.grayscale, clahe=args.clahe)

    s0 = s1 = 1.0
    if not args.no-resize:
        img0, s0 = resize_max(img0, args.drone-max if False else args.drone_max)
        img1, s1 = resize_max(img1, args.sat-max if False else args.sat_max)
    if args.verbose:
        print(f"Scale factors: drone={s0:.3f}, sat={s1:.3f}")

    # SIFT-only for robustness here
    pts0, pts1 = sift_flann(img0, img1, nfeatures=args.sift_nfeatures, ratio=args.sift_ratio, verbose=args.verbose)
    if len(pts0) < 8:
        print("Not enough tentative matches:", len(pts0))
        sys.exit(2)

    H, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, args.ransac_reproj)
    if H is None or mask is None:
        print("Homography failed.")
        sys.exit(3)
    inliers = int(mask.ravel().sum())
    print(f"Inliers: {inliers}/{len(pts0)}")

    match_img = draw_matches(img0, img1, pts0, pts1, inlier_mask=mask.ravel())
    cv2.putText(match_img, f"inliers={inliers}/{len(pts0)}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imwrite(os.path.join(args.outdir, "matches.jpg"), match_img)

    h0, w0 = img0.shape[:2]
    corners = np.array([[0,0],[w0,0],[w0,h0],[0,h0]], np.float32).reshape(-1,1,2)
    poly = cv2.perspectiveTransform(corners, H).reshape(-1,2)
    if not args.no-resize and s1 != 1.0:
        poly = poly / s1

    sat_orig = read_image_any(args.sat)  # draw on original-size sat
    cv2.polylines(sat_orig, [poly.astype(int)], True, (0,255,0), 4)
    cv2.putText(sat_orig, "Projected drone FOV", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imwrite(os.path.join(args.outdir, "sat_with_drone_polygon.jpg"), sat_orig)

if __name__ == "__main__":
    main()
