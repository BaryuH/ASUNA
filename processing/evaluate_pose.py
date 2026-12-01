"""Danh gia tim kiem theo khung xuong (pose) va ket hop pose voi PE-Core / DINOv2.

Chay tu thu muc goc repo, sau khi da co data/embeddings/pose.npz (processing/encode_pose.py):
    python processing/evaluate_pose.py
    python processing/evaluate_pose.py --vis     # them anh so sanh co ve khung xuong

Cac phuong phap (cung luat voi evaluate.py: kho 50 anh db/, loai chinh anh truy van, top-5):
- pose            : do tuong tu khung xuong, max(cos(q, d), cos(q_lat, d)) (bat bien trai/phai).
- pe-core, dinov2 : cosine embedding, nhu evaluate.py (de doi chieu).
- X+pose          : gop thu hang bang Reciprocal Rank Fusion (RRF), diem = 1/(60 + hang_X) + 1/(60 + hang_pose).
                    k = 60 la gia tri chuan trong tai lieu, chon truoc khi chay, khong chinh theo dap an.
- pe-core (chi nguoi), pe-core (chi nguoi)+pose : dung embedding anh da bo phong nen trong notebook phan tich
                    (data/embeddings/analysis/analysis_embeddings.npz), neu co file nay.

Ngoai 10 truy van chinh thuc, script con chay "leave-one-out" tren ca 60 anh (moi anh lan luot lam truy van,
tim trong 50 anh kho tru chinh no, dung neu cung tu the; giong notebook phan tich) de co nhieu mau hon, va dem cac cap nham song sinh.

Dau ra trong results/pose/: summary.csv, top5_<phuong_phap>.csv, loo.csv, confusion_pairs.csv, results.md.
Voi --vis: results/vis/pose_compare/Qxx.jpg (co anh nguoi, khong dua len GitHub).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_pose import draw_skeleton, pose_similarity  # noqa: E402
from evaluate import image_id, load_font, load_ground_truth  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOP_K = 5
RRF_K = 60
TWINS = [("P01", "P02"), ("P02", "P01"), ("P03", "P04"), ("P04", "P03"), ("P05", "P06"), ("P06", "P05"),
         ("P07", "P08"), ("P08", "P07")]
NAMES = {
    "pose": "Pose (MediaPipe)",
    "dinov2": "DINOv2 Giant",
    "pe-core": "PE-Core bigG",
    "dinov2+pose": "DINOv2 + Pose (RRF)",
    "pe-core+pose": "PE-Core + Pose (RRF)",
    "pe-core-person": "PE-Core (chỉ người)",
    "pe-core-person+pose": "PE-Core (chỉ người) + Pose (RRF)",
}


def pose_of(iid):
    return iid[:3] if iid.startswith("P") else None


class Scorer:
    """Ma tran diem tuong tu giua moi cap anh (theo ID) cho mot phuong phap."""

    def __init__(self, ids, sim):
        self.ids = ids
        self.index = {i: k for k, i in enumerate(ids)}
        self.sim = sim

    def scores(self, qid, cand):
        return np.array([self.sim[self.index[qid], self.index[c]] for c in cand])


def cosine_scorer(ids, vecs):
    v = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return Scorer(ids, v @ v.T)


def pose_scorer(path):
    with np.load(path, allow_pickle=False) as a:
        emb, flip, found = a["embeddings"].astype(np.float64), a["embeddings_flip"].astype(np.float64), a["found"]
        ids = [image_id(str(p)) for p in a["paths"]]
        landmarks = a["landmarks"]
    sim = np.stack([pose_similarity(emb[i], flip[i], emb, found) for i in range(len(ids))])
    return Scorer(ids, sim), dict(zip(ids, landmarks))


def npz_scorer(path):
    with np.load(path, allow_pickle=False) as a:
        return cosine_scorer([image_id(str(p)) for p in a["paths"]], a["embeddings"].astype(np.float64))


def person_scorer(path, method="pe-core"):
    with np.load(path, allow_pickle=False) as a:
        keys = [k for k in a.files if k.startswith(f"chi_nguoi|{method}|")]
        if not keys:
            return None
        ids = [k.split("|")[2] for k in keys]
        return cosine_scorer(ids, np.stack([a[k] for k in keys]).astype(np.float64))


def ranking(scorer, qid, cand):
    s = scorer.scores(qid, cand)
    order = sorted(range(len(cand)), key=lambda k: (-s[k], cand[k]))
    return [cand[k] for k in order], {cand[k]: float(s[k]) for k in order}


def rrf_ranking(scorers, qid, cand):
    total = {c: 0.0 for c in cand}
    for sc in scorers:
        ranked, _ = ranking(sc, qid, cand)
        for r, c in enumerate(ranked, 1):
            total[c] += 1.0 / (RRF_K + r)
    ranked = sorted(cand, key=lambda c: (-total[c], c))
    return ranked, total


def make_rankers(scorers):
    """Moi phuong phap -> ham (qid, cand) -> (danh sach xep hang, diem)."""
    rankers = {}
    for name, sc in scorers.items():
        rankers[name] = (lambda s: lambda q, c: ranking(s, q, c))(sc)
    for base in ("dinov2", "pe-core", "pe-core-person"):
        if base in scorers:
            rankers[f"{base}+pose"] = (lambda b: lambda q, c: rrf_ranking([scorers[b], scorers["pose"]], q, c))(base)
    order = [m for m in NAMES if m in rankers]
    return {m: rankers[m] for m in order}


def evaluate_queries(ranker, gt, db_ids):
    per_query = {}
    for qid in sorted(gt):
        cand = [i for i in db_ids if i != qid]
        ranked, score = ranker(qid, cand)
        relevant = set(gt[qid]["relevant"])
        top = [{"rank": r + 1, "image_id": i, "score": score[i], "correct": i in relevant}
               for r, i in enumerate(ranked[:TOP_K])]
        first = next(r + 1 for r, i in enumerate(ranked) if i in relevant)
        per_query[qid] = {"top": top, "hit": any(t["correct"] for t in top),
                          "precision": sum(t["correct"] for t in top) / TOP_K, "first": first}
    n = len(per_query)
    summary = {"hits": sum(q["hit"] for q in per_query.values()),
               "precision@5": sum(q["precision"] for q in per_query.values()) / n,
               "mrr": sum(1 / q["first"] for q in per_query.values()) / n}
    return per_query, summary


def leave_one_out(ranker, all_ids, db_ids):
    """60 anh (50 kho + 10 truy van) lan luot lam truy van, tim trong 50 anh kho (bo chinh no).
    Cung cach voi leave_one_out trong analysis_utils.py cua notebook phan tich."""
    rows = []
    for qid in all_ids:
        cand = [i for i in db_ids if i != qid]
        ranked, _ = ranker(qid, cand)
        rows.append({"id": qid, "top1": ranked[0], "top5": ranked[:5]})
    return rows


def query_pose(qid, gt):
    return gt[qid]["pose_id"] if qid in gt else pose_of(qid)


def loo_stats(rows, gt):
    p = lambda i: query_pose(i, gt)  # noqa: E731
    top1 = sum(p(r["top1"]) == p(r["id"]) for r in rows) / len(rows)
    hit5 = sum(any(p(t) == p(r["id"]) for t in r["top5"]) for r in rows) / len(rows)
    twins = {}
    for a, b in TWINS:
        src = [r for r in rows if p(r["id"]) == a]
        twins[f"{a}->{b}"] = sum(p(r["top1"]) == b for r in src) / len(src)
    return top1, hit5, twins


def write_outputs(out, gt, results, loo):
    out.mkdir(parents=True, exist_ok=True)
    for m, (pq, _) in results.items():
        with open(out / f"top5_{m}.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["query_id", "pose_id", "rank", "image_id", "score", "correct"])
            for qid, q in pq.items():
                for t in q["top"]:
                    w.writerow([qid, gt[qid]["pose_id"], t["rank"], t["image_id"], f"{t['score']:.4f}", int(t["correct"])])
    with open(out / "summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "hits", "hit@5", "precision@5", "mrr", "loo_top1", "loo_hit@5"])
        for m, (_, s) in results.items():
            t1, h5, _ = loo[m]
            w.writerow([m, f"{s['hits']}/10", f"{s['hits'] / 10:.2f}", f"{s['precision@5']:.2f}", f"{s['mrr']:.3f}",
                        f"{t1:.3f}", f"{h5:.3f}"])
    pairs = list(next(iter(loo.values()))[2])
    with open(out / "confusion_pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method"] + pairs)
        for m, (_, _, tw) in loo.items():
            w.writerow([m] + [f"{tw[k]:.2f}" for k in pairs])

    lines = ["# Tìm kiếm theo khung xương (pose) và kết hợp với embedding", "",
             "Kho: 50 ảnh `db/`, loại chính ảnh truy vấn, top-5 (cùng luật với `results/results.md`). "
             "Kết hợp bằng Reciprocal Rank Fusion, k = 60 (chọn trước khi chạy).", "",
             "## 10 truy vấn chính thức", "",
             "| Phương pháp | Hit@5 | Precision@5 | MRR | 1-NN đúng (60 ảnh) | Hit@5 (60 ảnh) |", "|---|---|---|---|---|---|"]
    for m, (_, s) in results.items():
        t1, h5, _ = loo[m]
        lines.append(f"| {NAMES[m]} | {s['hits']}/10 | {s['precision@5']:.2f} | {s['mrr']:.3f} | {t1:.0%} | {h5:.0%} |")
    lines += ["", "Cột \"60 ảnh\": mỗi ảnh (50 kho + 10 truy vấn) lần lượt làm truy vấn, tìm trong 50 ảnh kho (bỏ chính nó), giống notebook phân tích.", "",
              "## Tỉ lệ ảnh giống nhất rơi vào tư thế song sinh (60 ảnh)", "",
              "| Phương pháp | " + " | ".join(pairs) + " |", "|---" * (len(pairs) + 1) + "|"]
    for m, (_, _, tw) in loo.items():
        lines.append(f"| {NAMES[m]} | " + " | ".join(f"{tw[k]:.0%}" for k in pairs) + " |")
    lines += ["", "## Hạng của ảnh đúng đầu tiên, từng truy vấn", "",
              "| Truy vấn | Tư thế | " + " | ".join(NAMES[m] for m in results) + " |", "|---" * (len(results) + 2) + "|"]
    for qid in sorted(gt):
        cells = [str(results[m][0][qid]["first"]) for m in results]
        lines.append(f"| {qid} | {gt[qid]['pose_name']} | " + " | ".join(cells) + " |")
    lines += ["", "## Top-5 từng truy vấn", "",
              "| Truy vấn | " + " | ".join(NAMES[m] for m in results) + " |", "|---" * (len(results) + 1) + "|"]
    for qid in sorted(gt):
        cells = []
        for m in results:
            q = results[m][0][qid]
            cells.append(("HIT" if q["hit"] else "**MISS**") + ": " +
                         ", ".join(f"{t['image_id']}{'✓' if t['correct'] else '✗'}" for t in q["top"]))
        lines.append(f"| {qid} | " + " | ".join(cells) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_visuals(out_dir, image_root, gt, results, landmarks, methods, thumb=170):
    from PIL import Image, ImageDraw, ImageOps

    out_dir.mkdir(parents=True, exist_ok=True)
    pad, label_w = 8, 170
    font = load_font(13)

    def tile(iid, color=None):
        folder = "query" if iid.startswith("Q") else "db"
        with Image.open(image_root / folder / f"{iid}.jpg") as im:
            im = draw_skeleton(ImageOps.exif_transpose(im), landmarks[iid])
        im = ImageOps.fit(im, (thumb, thumb))
        if color:
            im = ImageOps.expand(im.crop((4, 4, thumb - 4, thumb - 4)), border=4, fill=color)
        return im

    for qid in sorted(gt):
        canvas = Image.new("RGB", (label_w + thumb + pad * 3 + (thumb + pad) * TOP_K,
                                   pad + len(methods) * (thumb + 24 + pad)), "white")
        draw = ImageDraw.Draw(canvas)
        canvas.paste(tile(qid, (40, 90, 200)), (label_w, pad + 18))
        draw.text((label_w, pad + 2), f"{qid} (truy van)", font=font, fill="black")
        for r, m in enumerate(methods):
            y = pad + r * (thumb + 24 + pad)
            q = results[m][0][qid]
            ty = y + (70 if r == 0 else 30)  # hang dau: chua cho anh truy van
            draw.text((4, ty), NAMES[m], font=font, fill="black")
            draw.text((4, ty + 18), f"anh dung dau: hang {q['first']}", font=font, fill="black")
            for k, t in enumerate(q["top"]):
                x = label_w + thumb + pad * 3 + k * (thumb + pad)
                canvas.paste(tile(t["image_id"], (0, 170, 0) if t["correct"] else (220, 0, 0)), (x, y + 18))
                draw.text((x, y + 2), f"#{k + 1} {t['image_id']}", font=font, fill="black")
        canvas.save(out_dir / f"{qid}.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser(description="Evaluate skeleton pose retrieval and fusion with embeddings")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "data" / "embeddings")
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "data" / "ground_truth.csv")
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "raw_images")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "pose")
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--vis-dir", type=Path, default=ROOT / "results" / "vis" / "pose_compare")
    args = parser.parse_args()

    gt = load_ground_truth(args.ground_truth)
    pose_sc, landmarks = pose_scorer(args.embeddings / "pose.npz")
    scorers = {"pose": pose_sc}
    for m in ("dinov2", "pe-core"):
        if (args.embeddings / f"{m}.npz").is_file():
            scorers[m] = npz_scorer(args.embeddings / f"{m}.npz")
    person_npz = args.embeddings / "analysis" / "analysis_embeddings.npz"
    if person_npz.is_file():
        sc = person_scorer(person_npz)
        if sc is not None:
            scorers["pe-core-person"] = sc
    rankers = make_rankers(scorers)

    db_ids = sorted(i for i in pose_sc.ids if i.startswith("P"))
    all_ids = sorted(pose_sc.ids)
    results = {m: evaluate_queries(r, gt, db_ids) for m, r in rankers.items()}
    loo = {m: loo_stats(leave_one_out(r, all_ids, db_ids), gt) for m, r in rankers.items()}
    write_outputs(args.output, gt, results, loo)
    if args.vis:
        shown = [m for m in ("pe-core", "pose", "pe-core+pose") if m in results]
        write_visuals(args.vis_dir, args.images, gt, results, landmarks, shown)

    print(f"{'Phuong phap':<34}{'Hit@5':>7}{'P@5':>7}{'MRR':>7}{'LOO 1-NN':>10}{'LOO Hit@5':>11}")
    for m, (pq, s) in results.items():
        t1, h5, _ = loo[m]
        print(f"{NAMES[m]:<34}{s['hits']:>4}/10{s['precision@5']:>7.2f}{s['mrr']:>7.3f}{t1:>10.0%}{h5:>11.0%}")
    print(f"Da ghi ket qua vao {args.output}")


if __name__ == "__main__":
    main()
