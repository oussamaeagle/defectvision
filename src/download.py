"""Téléchargement de MVTec AD, catégorie par catégorie.

Les liens officiels par catégorie (mydrive.ch) renvoient 404 depuis que le site
de MVTec impose un formulaire. On utilise donc un miroir Hugging Face qui expose
les fichiers un par un (même découpage train/test et mêmes effectifs que
l'archive officielle, vérifiés ci-dessous), à une révision figée.

Le jeu est reconstruit dans l'arborescence officielle :
    data/mvtec/<cat>/train/good/*.png
    data/mvtec/<cat>/test/<defaut>/*.png
    data/mvtec/<cat>/ground_truth/<defaut>/*_mask.png

Licence MVTec AD : CC BY-NC-SA 4.0 (usage non commercial). Ne pas versionner data/.

Usage : python src/download.py [screw metal_nut ...]
"""
from __future__ import annotations

import csv
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CATEGORIES, DATA_DIR  # noqa: E402

REPO = "TheoM55/mvtec_anomaly_detection"
REVISION = "6363bbd8dc8376644074d5a5bc0e62611d59a0c6"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"

# Effectifs officiels (Bergmann et al., 2019) : (train good, test total)
EXPECTED = {
    "screw": (320, 160), "metal_nut": (220, 115), "grid": (264, 78),
    "carpet": (280, 117), "bottle": (209, 83), "cable": (224, 150),
}


def _get(url: str, dest: Path, retries: int = 4) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "defectvision-downloader"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as exc:  # réseau instable : on réessaie
            if attempt == retries - 1:
                raise RuntimeError(f"échec {url}: {exc}") from exc
            time.sleep(2 * (attempt + 1))


def read_metadata() -> list[dict]:
    meta = DATA_DIR / "metadata.csv"
    _get(f"{BASE}/metadata.csv", meta)
    return list(csv.DictReader(io.StringIO(meta.read_text(encoding="utf-8"))))


def download_category(cat: str, rows: list[dict], workers: int = 8) -> None:
    rows = [r for r in rows if r["object"] == cat]
    jobs = []
    for r in rows:
        # r["path"] = "test/screw/thread_top/002.png" -> data/mvtec/screw/test/thread_top/002.png
        split, _, defect, name = r["path"].split("/")
        jobs.append((f"{BASE}/images/{r['path']}", DATA_DIR / cat / split / defect / name))
        if r["mask_path"]:
            mname = r["mask_path"].split("/")[-1]
            jobs.append((f"{BASE}/masks/{r['mask_path']}", DATA_DIR / cat / "ground_truth" / defect / mname))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _get(*j), jobs))
    n_train = len(list((DATA_DIR / cat / "train").rglob("*.png")))
    n_test = len(list((DATA_DIR / cat / "test").rglob("*.png")))
    exp = EXPECTED.get(cat)
    status = "OK" if exp is None or exp == (n_train, n_test) else f"ATTENDU {exp}"
    print(f"{cat}: train={n_train} test={n_test} -> {status}")


def main(cats: list[str]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_metadata()
    for cat in cats:
        download_category(cat, rows)


if __name__ == "__main__":
    main(sys.argv[1:] or CATEGORIES)
