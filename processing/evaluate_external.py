"""Kiem tra tren anh ngoai: Pose, PE-Core va PE-Core + Pose voi anh tu hai bo du lieu yoga tren Kaggle.

Hai bo du lieu (khong ghi giay phep, nen chi dung de do, KHONG dua anh vao repo hay file nop):
- niharika41298/yoga-poses-dataset  (DATASET/TEST/<lop>/...)
- tr1gg3rtrash/yoga-posture-dataset (<ten tu the tieng Phan>/...)
Chi lay cac lop trung voi 10 tu the trong kho (bang LOP_TRONG_KHO), tong 894 anh.

Cac buoc:
1. Gom anh ngoai vao mot thu muc (lien ket, khong chep):
       python processing/evaluate_external.py link --niharika <.../DATASET/TEST> --tr1gg3r <...> --out data/external
2. Khung xuong (CPU, khoang 1 phut):
       python processing/encode_pose.py --input data/external --output data/embeddings/external/pose.npz
3. PE-Core (GPU; nhom chay tren Kaggle, notebook asuna-pose-external) cho anh ngoai VA 60 anh kho, cung mot lan chay:
       python processing/encode_images.py --model pe-core --input data/external --output data/embeddings/external/pe-core.npz
       python processing/encode_images.py --model pe-core --output data/embeddings/external/pe-core_kho.npz
4. Danh gia:
       python processing/evaluate_external.py eval

Luat danh gia (chot truoc khi xem ket qua):
- Kho tim kiem: 50 anh db/. Moi anh ngoai la mot truy van, dung neu cung tu the.
- Khu trung theo md5 file (giu ban dau tien theo thu tu ten) -> 814 anh; bao them so tren ca 894 anh.
- Pose khong thay nguoi trong anh truy van: Pose tinh la sai (hang dung dau tien = 50);
  PE-Core + Pose dung thu hang cua PE-Core (khong co khung xuong de gop).
- Gop bang RRF k = 60, giong evaluate_pose.py.
Dau ra: results/external/summary.csv, by_class.csv, twins.csv, results.md (chi so lieu, khong co anh).
"""

import argparse
import collections
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_pose import pose_similarity  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RRF_K = 60
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
LOP_TRONG_KHO = {
    ("niharika", "downdog"): "P05", ("niharika", "plank"): "P06", ("niharika", "tree"): "P07",
    ("niharika", "warrior2"): "P02",
    ("tr1gg3r", "Virabhadrasana One"): "P01", ("tr1gg3r", "Virabhadrasana Two"): "P02",
    ("tr1gg3r", "Urdhva Mukha Svsnssana"): "P04", ("tr1gg3r", "Adho Mukha Svanasana"): "P05",
    ("tr1gg3r", "Phalakasana"): "P06", ("tr1gg3r", "Vrksasana"): "P07",
    ("tr1gg3r", "Trikonasana"): "P09", ("tr1gg3r", "Balasana"): "P10",
}
TWINS = {"P01": "P02", "P02": "P01", "P03": "P04", "P04": "P03", "P05": "P06", "P06": "P05", "P07": "P08", "P08": "P07"}
NAMES = {"pose": "Pose (MediaPipe)", "pe-core": "PE-Core bigG", "pe-core+pose": "PE-Core + Pose (RRF)"}


def link(args):
    roots = {"niharika": args.niharika, "tr1gg3r": args.tr1gg3r}
    n = 0
    for (src, cls), _ in sorted(LOP_TRONG_KHO.items()):
        for f in sorted((roots[src] / cls).iterdir()):
            if f.suffix.lower() in EXTS:
                dst = args.out / src / cls / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    os.symlink(f.resolve(), dst)
                n += 1
    print(f"Da lien ket {n} anh vao {args.out}")


def load(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def evaluate(args):
    meta = {}
    for f in sorted(p for p in args.external.rglob("*") if p.suffix.lower() in EXTS):
        rel = f.relative_to(args.external).as_posix()
        src, cls = rel.split("/")[:2]
        meta[rel] = {"src": src, "cls": cls, "pose": LOP_TRONG_KHO[(src, cls)],
                     "md5": hashlib.md5(f.read_bytes()).hexdigest()}
    seen, keep = set(), set()
    for key in sorted(meta):
        if meta[key]["md5"] not in seen:
            seen.add(meta[key]["md5"])
            keep.add(key)

    kp = load(args.kho_pose)
    db = [i for i, p in enumerate(kp["paths"]) if str(p).startswith("db/")]
    db_ids = [Path(str(kp["paths"][i])).stem for i in db]
    db_pose, db_found = kp["embeddings"][db].astype(np.float64), kp["found"][db]
    ep = load(args.ext_dir / "pose.npz")
    pidx = {str(p): i for i, p in enumerate(ep["paths"])}
    pe_ext, pe_kho = load(args.ext_dir / "pe-core.npz"), load(args.ext_dir / "pe-core_kho.npz")
    kidx = {Path(str(p)).stem: j for j, p in enumerate(pe_kho["paths"])}
    pe_db = pe_kho["embeddings"][[kidx[d] for d in db_ids]].astype(np.float64)
    pe_db /= np.linalg.norm(pe_db, axis=1, keepdims=True)
    eidx = {str(p): j for j, p in enumerate(pe_ext["paths"])}
    missing = set(meta) - set(pidx) - set(eidx)
    if set(meta) - set(pidx) or set(meta) - set(eidx):
        raise SystemExit(f"thieu vector cho {len(missing)} anh, vi du {sorted(missing)[:3]}")

    order = lambda s: sorted(range(len(db_ids)), key=lambda k: (-s[k], db_ids[k]))  # noqa: E731

    def ranks(key):
        i = pidx[key]
        v = pe_ext["embeddings"][eidx[key]].astype(np.float64)
        pe_r = order(pe_db @ (v / np.linalg.norm(v)))
        if not ep["found"][i]:
            return {"pose": None, "pe-core": pe_r, "pe-core+pose": pe_r}
        pose_r = order(pose_similarity(ep["embeddings"][i].astype(np.float64),
                                       ep["embeddings_flip"][i].astype(np.float64), db_pose, db_found))
        total = collections.defaultdict(float)
        for r in (pe_r, pose_r):
            for pos, k in enumerate(r, 1):
                total[k] += 1 / (RRF_K + pos)
        return {"pose": pose_r, "pe-core": pe_r, "pe-core+pose": sorted(total, key=lambda k: (-total[k], db_ids[k]))}

    def score(rank, truth):
        if rank is None:
            return {"top1": 0, "hit5": 0, "p5": 0.0, "rr": 1 / 50, "pred": "khong_thay_nguoi"}
        poses = [db_ids[k][:3] for k in rank]
        return {"top1": int(poses[0] == truth), "hit5": int(truth in poses[:5]),
                "p5": poses[:5].count(truth) / 5, "rr": 1 / (poses.index(truth) + 1), "pred": poses[0]}

    per = [(k, meta[k], {m: score(r, meta[k]["pose"]) for m, r in ranks(k).items()}) for k in sorted(meta)]

    def summ(items):
        n = len(items)
        return {m: {x: sum(r[m][x] for _, _, r in items) / n for x in ("top1", "hit5", "p5", "rr")} | {"n": n}
                for m in NAMES}

    groups = {"814 ảnh (khử trùng)": [p for p in per if p[0] in keep], "894 ảnh (tất cả)": per,
              "niharika (khử trùng)": [p for p in per if p[0] in keep and p[1]["src"] == "niharika"],
              "tr1gg3r (khử trùng)": [p for p in per if p[0] in keep and p[1]["src"] == "tr1gg3r"]}
    summary = {g: summ(v) for g, v in groups.items()}
    classes = collections.defaultdict(list)
    for p in per:
        if p[0] in keep:
            classes[(p[1]["src"], p[1]["cls"], p[1]["pose"])].append(p)
    no_person = sum(r["pose"]["pred"] == "khong_thay_nguoi" for _, _, r in per)

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nhom", "phuong_phap", "so_anh", "top1", "hit5", "p5", "mrr"])
        for g, s in summary.items():
            for m, v in s.items():
                w.writerow([g, m, v["n"], f"{v['top1']:.3f}", f"{v['hit5']:.3f}", f"{v['p5']:.3f}", f"{v['rr']:.3f}"])
    with open(out / "by_class.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nguon", "lop", "tu_the", "so_anh"] + [f"{m}_top1" for m in NAMES] + [f"{m}_sang_song_sinh" for m in NAMES]
                   + [f"{m}_doan_nhieu_nhat" for m in NAMES])
        for (src, cls, pid), items in sorted(classes.items()):
            s = summ(items)
            twin = [sum(r[m]["pred"] == TWINS.get(pid) for _, _, r in items) / len(items) for m in NAMES]
            common = [collections.Counter(r[m]["pred"] for _, _, r in items).most_common(3) for m in NAMES]
            w.writerow([src, cls, pid, len(items)] + [f"{s[m]['top1']:.3f}" for m in NAMES] + [f"{t:.3f}" for t in twin]
                       + [" ".join(f"{p}:{c}" for p, c in cm) for cm in common])

    lines = ["# Kiểm tra trên ảnh ngoài: Pose, PE-Core và PE-Core + Pose", "",
             "Truy vấn: ảnh từ hai bộ dữ liệu yoga trên Kaggle (niharika41298/yoga-poses-dataset, tr1gg3rtrash/yoga-posture-dataset), "
             "chỉ các lớp trùng với 10 tư thế trong kho. Hai bộ không ghi giấy phép nên repo chỉ lưu số liệu, không lưu ảnh. "
             "Kho tìm kiếm: 50 ảnh `db/`. Khử trùng theo md5 file. "
             f"Pose không tìm thấy người ở {no_person}/{len(per)} ảnh (tính là sai; khi gộp thì dùng thứ hạng PE-Core).", "",
             "| Nhóm | Phương pháp | Số ảnh | Top-1 đúng | Hit@5 | P@5 | MRR |", "|---|---|---|---|---|---|---|"]
    for g, s in summary.items():
        for m, v in s.items():
            lines.append(f"| {g} | {NAMES[m]} | {v['n']} | {v['top1']:.1%} | {v['hit5']:.1%} | {v['p5']:.2f} | {v['rr']:.3f} |")
    lines += ["", "## Top-1 đúng theo lớp (814 ảnh khử trùng)", "",
              "| Nguồn / lớp | Tư thế | Số ảnh | " + " | ".join(NAMES.values()) + " | Top-1 rơi vào tư thế song sinh (PE-Core → Pose) |",
              "|---|---|---|" + "---|" * len(NAMES) + "---|"]
    for (src, cls, pid), items in sorted(classes.items()):
        s = summ(items)
        tw = {m: sum(r[m]["pred"] == TWINS.get(pid) for _, _, r in items) / len(items) for m in NAMES}
        twin_txt = f"{tw['pe-core']:.0%} → {tw['pose']:.0%}" if pid in TWINS else "–"
        lines.append(f"| {src} / {cls} | {pid} | {len(items)} | " + " | ".join(f"{s[m]['top1']:.0%}" for m in NAMES) + f" | {twin_txt} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines[6:6 + 3 * len(groups)]:
        print(line)
    print(f"Da ghi ket qua vao {out}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate pose / PE-Core / fusion on external Kaggle yoga images")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("link")
    p.add_argument("--niharika", type=Path, required=True)
    p.add_argument("--tr1gg3r", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "external")
    p = sub.add_parser("eval")
    p.add_argument("--external", type=Path, default=ROOT / "data" / "external")
    p.add_argument("--ext-dir", type=Path, default=ROOT / "data" / "embeddings" / "external")
    p.add_argument("--kho-pose", type=Path, default=ROOT / "data" / "embeddings" / "pose.npz")
    p.add_argument("--output", type=Path, default=ROOT / "results" / "external")
    args = parser.parse_args()
    link(args) if args.cmd == "link" else evaluate(args)


if __name__ == "__main__":
    main()
