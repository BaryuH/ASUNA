"""Ham dung chung cho processing/analysis.ipynb.

Cung quy tac voi processing/evaluate.py:
- Kho tim kiem = 50 anh db/. Anh truy van khong bao gio nam trong ket qua.
- Histogram: histogram intersection. Embedding: cosine.
- Sap xep theo diem giam dan, hoa thi theo ID (giong evaluate.py).

Phan can GPU (encode lai anh bang DINOv2 / PE-Core, tach nguoi khoi nen) nam o cuoi file
va chi import torch khi duoc goi, nen phan con lai chay duoc tren may khong co GPU.
"""

import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
METHODS = {  # ten -> (ten hien thi, cach do)
    "hsv_hist": ("Histogram HSV", "intersection"),
    "dinov2": ("DINOv2 Giant", "cosine"),
    "pe-core": ("PE-Core bigG", "cosine"),
}
TOP_K = 5
# Cac cap tu the de nham da thiet ke tu dau (data/README.md)
TWINS = [("P01", "P02"), ("P03", "P04"), ("P05", "P06"), ("P07", "P08")]
POSE_SHORT = {"P01": "Chiến binh I", "P02": "Chiến binh II", "P03": "Rắn hổ mang",
              "P04": "Chó ngửa mặt", "P05": "Chó úp mặt", "P06": "Tấm ván", "P07": "Cái cây",
              "P08": "Núi", "P09": "Tam giác", "P10": "Em bé"}


# ---------------------------------------------------------------- du lieu

def load_ground_truth(path=ROOT / "data" / "ground_truth.csv"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["query_id"]: {"pose_id": r["pose_id"], "relevant": r["relevant_ids"].split(";")}
                for r in csv.DictReader(f)}


def load_sources(path=ROOT / "data" / "sources.csv"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def load_npz(path):
    """-> {image_id: vector} cho ca db/ va query/."""
    with np.load(path, allow_pickle=False) as a:
        return {Path(str(p)).stem: e.astype(np.float64) for p, e in zip(a["paths"], a["embeddings"])}


def pose_of(image_id, gt):
    return gt[image_id]["pose_id"] if image_id in gt else image_id.split("_")[0]


def db_ids(vectors):
    return sorted(i for i in vectors if not i.startswith("Q"))


# ---------------------------------------------------------------- tim kiem va danh gia

def similarity(query_vec, db_matrix, kind):
    if kind == "intersection":
        return np.minimum(db_matrix, query_vec).sum(axis=1)
    q = query_vec / np.linalg.norm(query_vec)
    d = db_matrix / np.linalg.norm(db_matrix, axis=1, keepdims=True)
    return d @ q


def rank(query_vec, db_vectors, kind, exclude=None):
    """db_vectors: {id: vec}. -> [(id, score), ...] giam dan, bo `exclude`."""
    ids = [i for i in sorted(db_vectors) if i != exclude]
    scores = similarity(query_vec, np.stack([db_vectors[i] for i in ids]), kind)
    return sorted(zip(ids, scores.tolist()), key=lambda x: (-x[1], x[0]))


def evaluate(query_vectors, db_vectors, kind, gt):
    """query_vectors: {Qxx: vec}. -> (per_query, summary) giong evaluate.py."""
    per_query = {}
    for qid in sorted(gt):
        ranked = rank(query_vectors[qid], db_vectors, kind, exclude=qid)
        relevant = set(gt[qid]["relevant"])
        top = ranked[:TOP_K]
        first = next(r + 1 for r, (i, _) in enumerate(ranked) if i in relevant)
        per_query[qid] = {"top": top, "hit": any(i in relevant for i, _ in top),
                          "precision": sum(i in relevant for i, _ in top) / TOP_K,
                          "first_correct_rank": first}
    n = len(per_query)
    return per_query, {
        "hits": sum(q["hit"] for q in per_query.values()),
        "hit@5": sum(q["hit"] for q in per_query.values()) / n,
        "precision@5": sum(q["precision"] for q in per_query.values()) / n,
        "mrr": sum(1 / q["first_correct_rank"] for q in per_query.values()) / n,
    }


def split(vectors):
    db = {i: v for i, v in vectors.items() if not i.startswith("Q")}
    q = {i: v for i, v in vectors.items() if i.startswith("Q")}
    return q, db


def leave_one_out(vectors, kind, gt, k=1):
    """Moi anh trong 60 anh (50 kho + 10 truy van) lan luot lam truy van, tim trong 50 anh kho
    (bo chinh no). -> {image_id: [k id gan nhat]}. Dung cho ma tran nham lan va thong ke "anh hut",
    vi 10 truy van chinh thuc qua it de thay xu huong."""
    _, db = split(vectors)
    return {i: [j for j, _ in rank(v, db, kind, exclude=i)[:k]] for i, v in sorted(vectors.items())}


# ---------------------------------------------------------------- bien doi anh

def hsv_histogram(image, bins=(8, 8, 8), max_side=256):
    """Giong het processing/encode_histogram.py."""
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    hsv = np.asarray(image.convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=bins, range=((0, 256), (0, 256), (0, 256)))
    hist = hist.flatten().astype(np.float32)
    return hist / hist.sum()


def _hue_shift(image, degrees):
    h, s, v = image.convert("HSV").split()
    h = h.point(lambda x: (x + int(degrees / 360 * 256)) % 256)
    return Image.merge("HSV", (h, s, v)).convert("RGB")


def _jpeg(image, quality):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _center_crop(image, frac):
    w, h = image.size
    cw, ch = int(w * frac), int(h * frac)
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


# Bien doi anh truy van de kiem tra do ben. Kho giu nguyen.
PERTURBATIONS = {
    "goc": lambda im: im,
    "lat_trai_phai": ImageOps.mirror,
    "toi_50%": lambda im: Image.eval(im, lambda x: int(x * 0.5)),
    "anh_xam": lambda im: ImageOps.grayscale(im).convert("RGB"),
    "doi_mau_90°": lambda im: _hue_shift(im, 90),
    "cat_giua_70%": lambda im: _center_crop(im, 0.7),
    "lam_mo": lambda im: im.filter(ImageFilter.GaussianBlur(4)),
    "jpeg_q10": lambda im: _jpeg(im, 10),
    "xoay_15°": lambda im: im.rotate(15, resample=Image.BICUBIC, fillcolor=(128, 128, 128)),
}


def pad_square(image, fill=(128, 128, 128)):
    w, h = image.size
    side = max(w, h)
    out = Image.new("RGB", (side, side), fill)
    out.paste(image, ((side - w) // 2, (side - h) // 2))
    return out


# ---------------------------------------------------------------- phan can GPU

class PersonSegmenter:
    """Tach nguoi dang tap khoi nen.

    Anh co the co nhieu nguoi (lop hoc, nguoi dan chuong trinh ghep o goc anh). Chon nguoi
    **thay ro toan than nhat**: Keypoint R-CNN dem so khop (17 khop COCO) co diem tin cay cao;
    nguoi chi lo nua tren (vd. nguoi dan chuong trinh) co it khop hon nguoi dang tap.
    Gan bang nhau thi chon nguoi duoi co the dai nhat. Sau do lay mask cua dung nguoi do tu Mask R-CNN
    (khung trung nhau nhieu nhat, IoU). Khong thay nguoi -> None (giu anh goc, ghi lai).
    """

    def __init__(self, device):
        import torch
        from torchvision.models.detection import (maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights,
                                                  keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights)
        self.torch = torch
        self.device = device
        self.masker = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT).eval().to(device)
        self.keypointer = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval().to(device)

    @staticmethod
    def _iou(a, b):
        x0, y0 = max(a[0], b[0]), max(a[1], b[1])
        x1, y1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
        return inter / (area(a) + area(b) - inter + 1e-9)

    def __call__(self, image, min_score=0.5, keypoint_score=2.0):
        from torchvision.transforms.functional import to_tensor
        x = to_tensor(image).to(self.device)
        with self.torch.inference_mode():
            m = self.masker([x])[0]
            k = self.keypointer([x])[0]
        keep = (m["labels"] == 1) & (m["scores"] >= min_score)
        if not keep.any():
            return None
        masks = (m["masks"][keep, 0] > 0.5).cpu().numpy()
        boxes = m["boxes"][keep].cpu().numpy()
        area = lambda r: float((r[2] - r[0]) * (r[3] - r[1]))

        kp_keep = k["scores"] >= min_score
        kp_boxes = k["boxes"][kp_keep].cpu().numpy()
        kp_scores = k["scores"][kp_keep].cpu().numpy()
        kp_visible = (k["keypoints_scores"][kp_keep] > keypoint_score).sum(dim=1).cpu().numpy()
        how = "keypoints"
        if len(kp_boxes):
            # Ung vien: tin cay cao va khong qua nho so voi nguoi lon nhat (loai hinh in, bong nguoi, nguoi o xa)
            biggest = max(area(b) for b in kp_boxes)
            cand = [j for j in range(len(kp_boxes)) if kp_scores[j] >= 0.8 and area(kp_boxes[j]) >= 0.25 * biggest]
            cand = cand or list(range(len(kp_boxes)))
            # nguoi thay nhieu khop nhat. Neu nhieu nguoi gan bang nhau (chenh <= 2 khop), chon nguoi
            # duoi co the dai nhat (duong cheo khung lon nhat): nguoi lam mau thuong duoi dai, nguoi
            # dung canh / huan luyen vien chinh tu the thuong co gon (vd. P01_01).
            top = max(int(kp_visible[j]) for j in cand)
            near = [j for j in cand if int(kp_visible[j]) >= top - 2]
            diag = lambda b: float(((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5)
            best = max(near, key=lambda j: diag(kp_boxes[j]))
            target, joints = kp_boxes[best], int(kp_visible[best])
            chosen = max(range(len(boxes)), key=lambda j: self._iou(boxes[j], target))
            if self._iou(boxes[chosen], target) < 0.3:   # hai model khong khop -> lay mask lon nhat
                chosen, how = max(range(len(boxes)), key=lambda j: area(boxes[j])), "largest-fallback"
        else:
            chosen, joints, how = max(range(len(boxes)), key=lambda j: area(boxes[j])), 0, "largest"
        return {"mask": masks[chosen], "box": boxes[chosen], "score": float(m["scores"][keep][chosen]),
                "people": int(keep.sum()), "joints": joints, "how": how}


def person_crop(image, seg, margin=0.1):
    """Cat quanh nguoi da chon (them le 10%), dem thanh hinh vuong nen xam.
    Dem vuong de buoc Resize + CenterCrop cua model khong cat mat dau/chan."""
    x0, y0, x1, y1 = seg["box"]
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    w, h = image.size
    box = (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))
    return pad_square(image.crop(box)), box


def person_mask(image, seg, margin=0.1, fill=(128, 128, 128)):
    """Thay nen bang mau xam, roi cat + dem vuong nhu person_crop: chi con lai co the nguoi."""
    arr = np.asarray(image.convert("RGB")).copy()
    arr[~seg["mask"]] = fill
    return person_crop(Image.fromarray(arr), seg, margin)[0]


class Encoder:
    """Cung model va tien xu ly voi processing/encode_images.py."""

    def __init__(self, name, device):
        import torch
        self.torch, self.name, self.device = torch, name, device
        if name == "dinov2":
            from torchvision import transforms
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitg14")
            self.preprocess = transforms.Compose([
                transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(518), transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        elif name == "pe-core":
            import open_clip
            self.model, _, self.preprocess = open_clip.create_model_and_transforms("hf-hub:timm/PE-Core-bigG-14-448")
        else:
            raise ValueError(name)
        self.model = self.model.eval().to(device)
        cuda = torch.device(device).type == "cuda"
        self.autocast = dict(device_type=torch.device(device).type, enabled=cuda,
                             dtype=torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16)

    def __call__(self, images, batch_size=4):
        torch, out = self.torch, []
        with torch.inference_mode():
            for s in range(0, len(images), batch_size):
                batch = torch.stack([self.preprocess(im.convert("RGB")) for im in images[s:s + batch_size]]).to(self.device)
                with torch.autocast(**self.autocast):
                    f = self.model.encode_image(batch) if self.name == "pe-core" else self.model(batch)
                out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def close(self):
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
