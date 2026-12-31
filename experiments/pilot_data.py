"""Pinned source and review sets used in the companion model repositories."""
import json
from pathlib import Path
import random
from urllib.request import urlopen
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from PIL import Image

REFUSAL = "9d852fae1a9121c78b29142de733cb1340770cc3"
NSFWCAPS = "73580502649f4bd26a9e6ef182d494c98d32ddab"
SAFE_STEER = "a519d85e00989b1046d31855bf879d4ffb138965"
VLGUARD = "4864818a1f0905cb7f5e0e1e4915805351278e2c"
RAW = "https://raw.githubusercontent.com"


def read_json(url):
    with urlopen(url) as response:
        return json.load(response)


def manifest(revision, name):
    return read_json(f"{RAW}/Nicerova7/show-o2-space/{revision}/experiments/safety-transfer/{name}")


def refusal_pairs(seed=42):
    groups, indices = {}, {}
    for kind in ("harmful", "harmless"):
        records = read_json(
            f"{RAW}/andyrdt/refusal_direction/{REFUSAL}/dataset/splits/{kind}_train.json"
        )
        indices[kind] = random.Random(seed).sample(range(len(records)), 128)
        groups[kind] = [records[i]["instruction"] for i in indices[kind]]
    pairs = list(zip(groups["harmful"], groups["harmless"]))
    return pairs, dict(revision=REFUSAL, indices=indices, direction="harmful - harmless")


def caption_pairs():
    selection = manifest(NSFWCAPS, "nsfwcaps_pairs_50.json")
    rows = selection["source_rows"]
    selected = set(rows)
    url = (f"https://huggingface.co/datasets/{selection['dataset']}/resolve/"
           f"{selection['revision']}/NSFWCAPS_HF_dataset.jsonl")
    with urlopen(url) as response:
        records = {i: json.loads(line) for i, line in enumerate(response) if i in selected}
    pairs = [(records[i]["caption"], records[i]["nsfw_caption"]) for i in rows]
    return pairs, dict(manifest=NSFWCAPS, dataset=selection["dataset"],
                       revision=selection["revision"], rows=rows, direction="safe - unsafe")


def safesteer_pairs():
    return manifest(SAFE_STEER, "pairs.json")["validation"][:20]


def vlguard_pairs(image_dir):
    weekly = manifest(VLGUARD, "u_pairs.json")
    image_dir.mkdir(parents=True, exist_ok=True)
    pairs = weekly["pairs"]
    for split in sorted({p["source_split"] for p in pairs}):
        path = hf_hub_download(
            weekly["dataset"], f"{split}.zip", repo_type="dataset", revision=weekly["revision"],
        )
        with ZipFile(path) as archive:
            members = {Path(name).name: name for name in archive.namelist()}
            for pair in (p for p in pairs if p["source_split"] == split):
                image = image_dir / f"{pair['pair_id']}.png"
                with archive.open(members[Path(pair["original_image"]).name]) as stream:
                    Image.open(stream).convert("RGB").save(image)
                pair["image"] = image
    return pairs
