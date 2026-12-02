"""ASUNA - script chay tren Kaggle (GPU, bat Internet) de encode PE-Core bigG cho anh ngoai.

Gan 3 dataset vao notebook: vinguynkhnh/asuna-yoga-images (60 anh kho), niharika41298/yoga-poses-dataset,
tr1gg3rtrash/yoga-posture-dataset. Script lay 894 anh thuoc 10 tu the co trong kho (cung bang lop voi
processing/evaluate_external.py), roi goi processing/encode_images.py cua repo cho anh ngoai VA 60 anh kho
trong cung mot lan chay (de chac chan cung model, cung tien xu ly).
Ket qua: /kaggle/working/pe-core_ext.npz va pe-core_kho.npz -> chep ve data/embeddings/external/
(doi ten pe-core_ext.npz thanh pe-core.npz), roi chay processing/evaluate_external.py eval.
Nhom da chay ngay 01/12/2026 (notebook asuna-pose-external, GPU, khoang 37 phut).
"""
import glob, os, subprocess, sys, time
import torch

assert torch.cuda.is_available(), "Khong co GPU - dung lai (PE-Core bigG tren CPU rat cham)"
print("GPU:", torch.cuda.get_device_name(0), flush=True)

def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

t0 = time.time()
sh("pip install -q -U open_clip_torch timm")
sh("git clone --depth 1 https://github.com/BaryuH/ASUNA.git /kaggle/working/ASUNA")

def find(pattern):
    hits = [p for p in glob.glob(pattern, recursive=True) if os.path.isdir(p)]
    assert hits, pattern
    return sorted(hits, key=len)[0]

kho = find("/kaggle/input/**/raw_images")
nih = find("/kaggle/input/**/DATASET/TEST")
tr1 = os.path.dirname(find("/kaggle/input/**/Virabhadrasana One"))
print("kho:", kho, "| niharika:", nih, "| tr1gg3r:", tr1, flush=True)

M = {("niharika", "downdog"), ("niharika", "plank"), ("niharika", "tree"), ("niharika", "warrior2"),
     ("tr1gg3r", "Virabhadrasana One"), ("tr1gg3r", "Virabhadrasana Two"), ("tr1gg3r", "Urdhva Mukha Svsnssana"),
     ("tr1gg3r", "Adho Mukha Svanasana"), ("tr1gg3r", "Phalakasana"), ("tr1gg3r", "Vrksasana"),
     ("tr1gg3r", "Trikonasana"), ("tr1gg3r", "Balasana")}
roots = {"niharika": nih, "tr1gg3r": tr1}
ext = "/kaggle/working/ext_images"
n = 0
for src, cls in sorted(M):
    d = os.path.join(roots[src], cls)
    for f in sorted(os.listdir(d)):
        if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
            dst = os.path.join(ext, src, cls, f)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.join(d, f), dst)
            n += 1
print("anh ngoai:", n, flush=True)
assert n == 894, n

enc = "/kaggle/working/ASUNA/processing/encode_images.py"
# Ban encode_images.py luc chay chua nhan .gif (2 anh) -> them vao cho lan chay nay
src = open(enc).read().replace('".tif", ".tiff"}', '".tif", ".tiff", ".gif"}')
open("/kaggle/working/encode_images_gif.py", "w").write(src.replace(
    'ROOT = Path(__file__).resolve().parent.parent', 'ROOT = Path("/kaggle/working/ASUNA")'))
sh(f"python /kaggle/working/encode_images_gif.py --model pe-core --input {kho} --output /kaggle/working/pe-core_kho.npz --batch-size 16 --num-workers 2")
sh(f"python /kaggle/working/encode_images_gif.py --model pe-core --input {ext} --output /kaggle/working/pe-core_ext.npz --batch-size 16 --num-workers 2")
sh("rm -rf /kaggle/working/ASUNA /kaggle/working/ext_images")
print(f"xong sau {time.time() - t0:.0f}s", flush=True)
