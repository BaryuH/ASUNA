"""Bieu dien tu the bang khung xuong (MediaPipe Pose) cho tim anh yoga tuong tu.

Chay tu thu muc goc repo (CPU la du, khoang 1 giay/anh):
    pip install mediapipe
    python processing/encode_pose.py            # tao data/embeddings/pose.npz
    python processing/encode_pose.py --vis      # them anh ve khung xuong vao results/vis/pose/

Cach lam:
1. MediaPipe Pose Landmarker (ban heavy) tim toi da 4 nguoi, moi nguoi 33 diem moc.
   Neu khong thay ai, chay lai voi nguong tin cay thap hon (0.2).
2. Chon mot nguoi: nguoi thay ro nhieu khop than nhat (12 khop: vai, khuyu, co tay, hong, goi,
   co chan; visibility > 0.5), hoa thi chon nguoi duoi dai nhat (duong cheo khung bao lon nhat).
   Cung quy tac voi buoc tach nguoi trong notebook phan tich.
3. Vector tu the = 17 vector don vi 2 chieu (34 so):
   - 9 huong doan xuong so voi phuong thang dung cua anh: than (giua hong -> giua vai),
     canh tay tren, cang tay, dui, ong chan (trai va phai);
   - 8 goc khop (cos, sin): khuyu tay, vai, hong, goi (trai va phai).
   Vi moi phan la vector don vi, cosine cua hai vector tu the = trung binh do khop cua 17 phan.
   Huong doan xuong phan biet nam sap / dung / chong tay; goc khop phan biet goi gap / thang,
   tay giang / gio cao - dung nhung cho PE-Core hay nham.
4. Ban lat trai-phai (`embeddings_flip`): lat anh theo chieu ngang va doi khop trai <-> phai.
   Do tuong tu = max(cos(q, d), cos(q_lat, d)), nen doi ben trai/phai van la cung tu the
   (dung tieu chi trong ground_truth).

Dau ra data/embeddings/pose.npz: `embeddings`, `embeddings_flip` (N x 34), `paths` (cung dinh dang
voi cac file khac), `found` (co tim thay nguoi khong), `landmarks` (N x 33 x 4: x, y theo ti le anh,
z, visibility), `n_people`, `image_size` (rong, cao).
"""

import argparse
import csv
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")

# Chi so diem moc MediaPipe (33 diem).
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28
BODY = [L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN]
# Cap trai/phai cua 33 diem moc, dung khi lat anh.
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21,
          24, 23, 26, 25, 28, 27, 30, 29, 32, 31]
SEGMENTS = [  # (ten, diem dau, diem cuoi); "mid_hip"/"mid_sh" la trung diem hai ben
    ("than", "mid_hip", "mid_sh"),
    ("canh_tay_tren_T", L_SH, L_EL), ("canh_tay_tren_P", R_SH, R_EL),
    ("cang_tay_T", L_EL, L_WR), ("cang_tay_P", R_EL, R_WR),
    ("dui_T", L_HIP, L_KN), ("dui_P", R_HIP, R_KN),
    ("ong_chan_T", L_KN, L_AN), ("ong_chan_P", R_KN, R_AN),
]
ANGLES = [  # (ten, a, dinh, b): goc tai "dinh" giua hai doan dinh->a va dinh->b
    ("khuyu_T", L_SH, L_EL, L_WR), ("khuyu_P", R_SH, R_EL, R_WR),
    ("vai_T", L_HIP, L_SH, L_EL), ("vai_P", R_HIP, R_SH, R_EL),
    ("hong_T", L_SH, L_HIP, L_KN), ("hong_P", R_SH, R_HIP, R_KN),
    ("goi_T", L_HIP, L_KN, L_AN), ("goi_P", R_HIP, R_KN, R_AN),
]
FEATURE_NAMES = [f"huong_{s[0]}" for s in SEGMENTS] + [f"goc_{a[0]}" for a in ANGLES]
EDGES = [(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP), (L_SH, L_EL), (L_EL, L_WR),
         (R_SH, R_EL), (R_EL, R_WR), (L_HIP, L_KN), (L_KN, L_AN), (R_HIP, R_KN), (R_KN, R_AN)]


def ensure_model(path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Tai model MediaPipe ve {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class PoseDetector:
    def __init__(self, model_path, num_poses=4):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.landmarkers = []
        for conf in (0.5, 0.2):  # lan 2 chi dung khi lan 1 khong thay ai
            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE, num_poses=num_poses,
                min_pose_detection_confidence=conf, min_pose_presence_confidence=conf)
            self.landmarkers.append(vision.PoseLandmarker.create_from_options(options))

    def __call__(self, rgb):
        """rgb: mang uint8 HxWx3. Tra ve list cac nguoi, moi nguoi la mang 33 x 4 (x, y, z, vis)."""
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        for landmarker in self.landmarkers:
            people = landmarker.detect(image).pose_landmarks
            if people:
                return [np.array([[p.x, p.y, p.z, p.visibility] for p in person]) for person in people]
        return []

    def close(self):
        for landmarker in self.landmarkers:
            landmarker.close()


def choose_person(people, width, height, vis_threshold=0.5):
    """Nhieu khop than thay ro nhat; hoa thi duoi dai nhat (duong cheo khung bao)."""
    def key(lm):
        visible = int((lm[BODY, 3] > vis_threshold).sum())
        xy = lm[BODY, :2] * [width, height]
        extent = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
        return visible, extent
    return max(range(len(people)), key=lambda i: key(people[i]))


def _point(xy, ref):
    if ref == "mid_hip":
        return (xy[L_HIP] + xy[R_HIP]) / 2
    if ref == "mid_sh":
        return (xy[L_SH] + xy[R_SH]) / 2
    return xy[ref]


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros(2)


def pose_vector(landmarks, width, height, mirror=False):
    """34 so: 9 huong doan xuong + 8 goc khop, moi phan la vector don vi 2 chieu."""
    xy = landmarks[:, :2] * [width, height]
    xy[:, 1] = -xy[:, 1]  # truc y huong len tren
    if mirror:
        xy = xy[MIRROR] * [-1, 1]
    parts = [_unit(_point(xy, b) - _point(xy, a)) for _, a, b in SEGMENTS]
    for _, a, vertex, b in ANGLES:
        u, v = _unit(xy[a] - xy[vertex]), _unit(xy[b] - xy[vertex])
        theta = np.arccos(np.clip(u @ v, -1.0, 1.0))
        parts.append(np.array([np.cos(theta), np.sin(theta)]))
    return np.concatenate(parts)


def joint_angles_deg(landmarks, width, height):
    """Goc khop (do) de hien thi trong demo / bao cao."""
    vec = pose_vector(landmarks, width, height)
    out = {}
    for k, (name, *_ ) in enumerate(ANGLES):
        c, s = vec[18 + 2 * k: 20 + 2 * k]
        out[name] = float(np.degrees(np.arctan2(s, c)))
    return out


def pose_similarity(query_vec, query_flip, db_matrix, db_found=None):
    """max(cos(q, d), cos(q_lat, d)); anh khong tim thay nguoi nhan diem -1."""
    def cos(q, d):
        dn = np.linalg.norm(d, axis=1)
        out = d @ q / np.maximum(dn * np.linalg.norm(q), 1e-12)
        return np.where(dn > 0, out, -1.0)
    if not np.any(query_vec):
        return np.full(len(db_matrix), -1.0)
    sims = np.maximum(cos(query_vec, db_matrix), cos(query_flip, db_matrix))
    if db_found is not None:
        sims = np.where(db_found, sims, -1.0)
    return sims


def draw_skeleton(image, landmarks, angles=None, color=(255, 60, 60)):
    """Ve khung xuong len anh PIL (tra ve anh moi)."""
    image = image.convert("RGB").copy()
    w, h = image.size
    draw = ImageDraw.Draw(image)
    lw = max(2, round(min(w, h) / 160))
    xy = landmarks[:, :2] * [w, h]
    for a, b in EDGES:
        draw.line([tuple(xy[a]), tuple(xy[b])], fill=color, width=lw)
    for i in BODY:
        r = lw * 1.6
        fill = (255, 230, 0) if landmarks[i, 3] > 0.5 else (150, 150, 150)
        draw.ellipse([xy[i][0] - r, xy[i][1] - r, xy[i][0] + r, xy[i][1] + r], fill=fill, outline="black")
    if angles:
        for name, joint in (("goi_T", L_KN), ("goi_P", R_KN), ("khuyu_T", L_EL), ("khuyu_P", R_EL)):
            x, y = xy[joint]
            draw.text((x + 2 * lw, y - 2 * lw), f"{angles[name]:.0f}°", fill="white",
                      stroke_width=2, stroke_fill="black")
    return image


def main():
    parser = argparse.ArgumentParser(description="Encode yoga images as skeleton pose vectors (MediaPipe)")
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "raw_images")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "embeddings" / "pose.npz")
    parser.add_argument("--model", type=Path, default=ROOT / "data" / "models" / "pose_landmarker_heavy.task")
    parser.add_argument("--vis", action="store_true", help="ve khung xuong vao results/vis/pose/")
    parser.add_argument("--vis-dir", type=Path, default=ROOT / "results" / "vis" / "pose")
    args = parser.parse_args()

    paths = sorted(p for p in args.input.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        parser.error(f"khong tim thay anh trong {args.input}")
    detector = PoseDetector(ensure_model(args.model))
    if args.vis:
        args.vis_dir.mkdir(parents=True, exist_ok=True)

    emb, emb_flip, found, all_lm, n_people, sizes, log = [], [], [], [], [], [], []
    for i, path in enumerate(paths, 1):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        people = detector(np.asarray(im))
        rel = path.relative_to(args.input).as_posix()
        if people:
            k = choose_person(people, w, h)
            lm = people[k]
            emb.append(pose_vector(lm, w, h))
            emb_flip.append(pose_vector(lm, w, h, mirror=True))
            visible = int((lm[BODY, 3] > 0.5).sum())
        else:
            lm = np.zeros((33, 4))
            emb.append(np.zeros(34))
            emb_flip.append(np.zeros(34))
            visible = 0
        found.append(bool(people))
        all_lm.append(lm)
        n_people.append(len(people))
        sizes.append((w, h))
        angles = joint_angles_deg(lm, w, h) if people else {}
        log.append({"path": rel, "n_people": len(people), "khop_than_thay_ro": visible,
                    **{k: round(v) for k, v in angles.items()}})
        if args.vis and people:
            draw_skeleton(im, lm, angles).save(args.vis_dir / f"{path.stem}.jpg", quality=88)
        print(f"[{i}/{len(paths)}] {rel}: {len(people)} nguoi, {visible}/12 khop than ro")
    detector.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, embeddings=np.array(emb, dtype=np.float32),
             embeddings_flip=np.array(emb_flip, dtype=np.float32),
             paths=np.array([p.relative_to(args.input).as_posix() for p in paths]),
             found=np.array(found), landmarks=np.array(all_lm, dtype=np.float32),
             n_people=np.array(n_people), image_size=np.array(sizes),
             feature_names=np.array(FEATURE_NAMES))
    log_path = args.output.with_name("pose_log.csv")
    with open(log_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "n_people", "khop_than_thay_ro"] + [a[0] for a in ANGLES])
        w.writeheader()
        w.writerows(log)
    print(f"Da luu {len(paths)} vector tu the vao {args.output} (khong thay nguoi: {len(paths) - sum(found)})")
    print(f"Nhat ky goc khop: {log_path}")


if __name__ == "__main__":
    main()
