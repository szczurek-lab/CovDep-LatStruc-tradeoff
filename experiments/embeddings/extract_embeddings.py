#!/usr/bin/env python
"""
Extract image embeddings with multi-granularity labels from ViT, CLIP and
DINOv2/DINOv3 on ImageNet. Each embedding is saved with several label levels
so you can choose the granularity later.

Models (all via HuggingFace transformers):
  - vit    : google/vit-base-patch16-224              -> 768-d  (CLS)
  - clip   : openai/clip-vit-base-patch32             -> 512-d  (image features) openai/clip-vit-large-patch14 (?)
  - dinov2 : facebook/dinov2-base                     -> 768-d  (CLS)  [ungated, default]
  - dinov3 : facebook/dinov3-vitb16-pretrain-lvd1689m -> 768-d  (CLS)  [gated: request access]

Label granularities (written together; pick later):
  fine        the 1000-class WordNet id (n01440764, ...)
  wordnet     ~17-19 coarse buckets from the WordNet hypernym tree (data-dependent)
  entity13 / entity30 / living17 / nonliving26   fixed BREEDS taxonomies (13/30/17/26)
Classes a taxonomy doesn't cover get label -1 in that column (rows are NOT dropped).

INPUT  (pick one):
  --data-dir   ImageNet val as ImageFolder: <root>/<wnid>/*.JPEG  (folder names = wnids)
  --hf-dataset a HuggingFace dataset id (e.g. zh-plus/tiny-imagenet) [+ --split]

OUTPUT (one file per model in --out-dir):
  embeddings_<model>.npz  with arrays:
      embeddings  float32 [N, D]
      fine_wnid   str     [N]
      paths       str     [N]
      y_<scheme>  int64   [N]            one per granularity (-1 = not in scheme)
      names_<scheme> str  [num_classes]  names[y[i]] is the label
  + meta.json

Load later:
  d = np.load("embeddings_dinov2.npz", allow_pickle=True)
  X, y, names = d["embeddings"], d["y_living17"], d["names_living17"]
  mask = y >= 0          # for BREEDS levels, keep only covered rows

Run examples
------------
  pip install "transformers>=4.56" torch torchvision pillow nltk datasets numpy tqdm
  pip install robustness            # only needed for BREEDS granularities

  # Default: ViT+CLIP+DINOv2, all granularities, local ImageNet val:
  python extract_embeddings.py --data-dir /data/imagenet/val --limit-per-class 20

  # Only some label levels:
  python extract_embeddings.py --data-dir /data/imagenet/val --granularities fine wordnet living17

  # Add gated DINOv3 once access is approved (huggingface-cli login first):
  python extract_embeddings.py --data-dir /data/imagenet/val --models vit clip dinov2 dinov3

  # Quick ungated smoke test of the whole pipeline:
  python extract_embeddings.py --hf-dataset zh-plus/tiny-imagenet --split valid --total-limit 2000
"""

import argparse, json, os, sys
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# Coarse label mapping via WordNet
# --------------------------------------------------------------------------- #
# Ordered most-specific -> most-general. First match in a class's hypernym
# closure wins, so "dog" beats "mammal", "food" beats generic "object", etc.
COARSE_TARGETS = [
    ("dog.n.01",                "dog"),
    ("bird.n.01",               "bird"),
    ("reptile.n.01",            "reptile"),
    ("amphibian.n.03",          "amphibian"),
    ("fish.n.01",               "fish"),
    ("arthropod.n.01",          "invertebrate"),
    ("mollusk.n.01",            "invertebrate"),
    ("coral.n.04",              "invertebrate"),
    ("mammal.n.01",             "mammal"),        # non-dog mammals
    ("fruit.n.01",              "food"),
    ("vegetable.n.01",          "food"),
    ("food.n.02",               "food"),
    ("dish.n.02",               "food"),
    ("musical_instrument.n.01", "instrument"),
    ("vehicle.n.01",            "vehicle"),
    ("clothing.n.01",           "clothing"),
    ("furniture.n.01",          "furniture"),
    ("container.n.01",          "container"),
    ("structure.n.01",          "structure"),
    ("device.n.01",             "device"),
    ("plant.n.02",              "plant"),
    ("geological_formation.n.01", "scene"),
]
_FALLBACK_ORGANISM = "other_organism"
_FALLBACK_OBJECT   = "other_object"


def build_coarse_mapper():
    """Return fn(wnid)->coarse_name using WordNet hypernyms."""
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("dog")  # force-load; raises if data missing
    except LookupError:
        nltk.download("wordnet")
        nltk.download("omw-1.4")
        from nltk.corpus import wordnet as wn

    targets = [(wn.synset(name), label) for name, label in COARSE_TARGETS]

    def wnid_to_synset(wnid):
        # wnid like 'n01440764' -> noun synset at that WordNet offset
        return wn.synset_from_pos_and_offset("n", int(wnid[1:]))

    cache = {}

    def mapper(wnid):
        if wnid in cache:
            return cache[wnid]
        try:
            ss = wnid_to_synset(wnid)
        except Exception:
            cache[wnid] = _FALLBACK_OBJECT
            return cache[wnid]
        hypers = set()
        for path in ss.hypernym_paths():
            hypers.update(path)
        label = None
        for tsyn, tlabel in targets:
            if tsyn in hypers:
                label = tlabel
                break
        if label is None:
            label = _FALLBACK_ORGANISM if wn.synset("organism.n.01") in hypers else _FALLBACK_OBJECT
        cache[wnid] = label
        return label

    return mapper, None  # (mapper, fixed_names) -- wordnet vocab is data-dependent


def _shim_torchvision_for_robustness():
    """robustness imports `from torchvision.models.utils import load_state_dict_from_url`,
    a module removed in newer torchvision. Recreate it so the import succeeds."""
    import sys, types
    try:
        import torchvision.models.utils  # noqa: F401  (exists on old torchvision)
        return
    except Exception:
        pass
    try:
        from torch.hub import load_state_dict_from_url
    except Exception:
        from torchvision._internally_replaced_utils import load_state_dict_from_url
    shim = types.ModuleType("torchvision.models.utils")
    shim.load_state_dict_from_url = load_state_dict_from_url
    sys.modules["torchvision.models.utils"] = shim


def build_breeds_mapper(taxonomy, info_dir):
    """
    Return (mapper, fixed_names) for a BREEDS taxonomy.
      mapper(wnid)  -> superclass name, or None if the class isn't in this taxonomy
      fixed_names   -> ordered list of superclass names (stable class indices)

    BREEDS only covers a curated subset of the 1000 classes, so images whose
    fine class falls outside the taxonomy are mapped to None and skipped.
    Class counts: entity13=13, living17=17, nonliving26=26, entity30=30.
    """
    _shim_torchvision_for_robustness()
    from robustness.tools.breeds_helpers import (
        setup_breeds, make_entity13, make_entity30, make_living17, make_nonliving26,
    )

    if not (os.path.isdir(info_dir) and os.listdir(info_dir)):
        print(f"  downloading BREEDS hierarchy into {info_dir} ...")
        setup_breeds(info_dir)

    makers = {
        "entity13": make_entity13,
        "entity30": make_entity30,
        "living17": make_living17,
        "nonliving26": make_nonliving26,
    }
    if taxonomy not in makers:
        raise ValueError(f"unknown BREEDS taxonomy '{taxonomy}'")

    superclasses, subclass_split, label_map = makers[taxonomy](info_dir, split=None)

    # normalise subclass_split -> one list of leaf-class-numbers per superclass
    parts = subclass_split
    if isinstance(parts, (list, tuple)) and len(parts) == 2 and parts[1]:
        sub = [sorted(set(a) | set(b)) for a, b in zip(parts[0], parts[1])]  # merge train/test
    else:
        sub = parts[0]

    # dataset_class_info.json: list of [class_number, wnid, class_name]
    with open(os.path.join(info_dir, "dataset_class_info.json")) as f:
        class_info = json.load(f)
    num2wnid = {int(t[0]): t[1] for t in class_info}

    wnid2name = {}
    for sidx, sublist in enumerate(sub):
        cname = label_map[sidx]
        for cnum in sublist:
            wnid2name[num2wnid[int(cnum)]] = cname

    fixed_names = [label_map[i] for i in sorted(label_map.keys())]

    def mapper(wnid):
        return wnid2name.get(wnid)  # None -> not covered -> skip

    return mapper, fixed_names


# --------------------------------------------------------------------------- #
# Multi-granularity labels: build several schemes, encode all of them
# --------------------------------------------------------------------------- #
BREEDS_TAXA = ("entity13", "entity30", "living17", "nonliving26")


def build_label_schemes(granularities, breeds_info_dir):
    """Return ordered dict: scheme_name -> (mapper(wnid)->name|None, fixed_names|None).

    A scheme returning None for a wnid means that class is not covered by the
    scheme; encode_scheme assigns it label -1.
    """
    schemes = {}
    if "fine" in granularities:
        schemes["fine"] = (lambda w: w, None)        # the wnid itself = 1000-class level
    if "wordnet" in granularities:
        schemes["wordnet"] = build_coarse_mapper()    # ~17-19 data-dependent buckets
    for tax in (g for g in granularities if g in BREEDS_TAXA):
        try:
            schemes[tax] = build_breeds_mapper(tax, breeds_info_dir)
        except Exception as e:
            print(f"  !! skipping BREEDS '{tax}': {type(e).__name__}: {e}\n"
                  f"     (needs `pip install robustness`; import errors usually mean a "
                  f"torch/torchvision version clash)", file=sys.stderr)
    return schemes


def encode_scheme(all_wnid, mapper, fixed_names):
    """Return (y int64 [N] with -1 for uncovered, names str-array [num_classes])."""
    labs = [mapper(w) for w in all_wnid]
    if fixed_names is not None:
        names = list(fixed_names)
    else:
        names = sorted({l for l in labs if l is not None})
    idx = {n: i for i, n in enumerate(names)}
    y = np.array([idx[l] if l in idx else -1 for l in labs], dtype=np.int64)
    return y, np.array(names, dtype=object)


# --------------------------------------------------------------------------- #
# Model wrappers -> each returns (processor, model, embed_fn)
# --------------------------------------------------------------------------- #
def _pool(outputs):
    """Return a [B, D] tensor from a model output, robustly.

    Handles: a plain tensor (CLIP image features), a HF output object with a
    usable pooler_output, or one where pooler_output is None/missing (fall back
    to the CLS token = last_hidden_state[:, 0]).
    """
    if isinstance(outputs, torch.Tensor):
        return outputs
    pooled = getattr(outputs, "pooler_output", None)
    if pooled is None:
        lhs = getattr(outputs, "last_hidden_state", None)
        if lhs is None:
            raise RuntimeError("model output has neither pooler_output nor last_hidden_state")
        pooled = lhs[:, 0]  # CLS / global token
    return pooled


def load_model(name, device):
    name = name.lower()
    if name == "vit":
        from transformers import AutoImageProcessor, ViTModel
        mid = "google/vit-base-patch16-224"
        proc = AutoImageProcessor.from_pretrained(mid)
        model = ViTModel.from_pretrained(mid).to(device).eval()

        @torch.inference_mode()
        def embed(images):
            inp = proc(images=images, return_tensors="pt").to(device)
            return _pool(model(**inp))  # [B, 768]

    elif name == "clip":
        from transformers import AutoProcessor, CLIPModel
        # mid = "openai/clip-vit-base-patch32"
        mid = "openai/clip-vit-large-patch14"
        proc = AutoProcessor.from_pretrained(mid)
        model = CLIPModel.from_pretrained(mid).to(device).eval()

        @torch.inference_mode()
        def embed(images):
            inp = proc(images=images, return_tensors="pt").to(device)
            return _pool(model.get_image_features(**inp))  # [B, 512]

    elif name == "dinov3":
        from transformers import AutoImageProcessor, AutoModel
        mid = "facebook/dinov3-vitb16-pretrain-lvd1689m"  # gated: request access + login
        proc = AutoImageProcessor.from_pretrained(mid)
        model = AutoModel.from_pretrained(mid).to(device).eval()

        @torch.inference_mode()
        def embed(images):
            inp = proc(images=images, return_tensors="pt").to(device)
            return _pool(model(**inp))  # [B, 768]

    elif name == "dinov2":
        from transformers import AutoImageProcessor, AutoModel
        mid = "facebook/dinov2-base"  # ungated, 768-d
        proc = AutoImageProcessor.from_pretrained(mid)
        model = AutoModel.from_pretrained(mid).to(device).eval()

        @torch.inference_mode()
        def embed(images):
            inp = proc(images=images, return_tensors="pt").to(device)
            return _pool(model(**inp))  # [B, 768]

    else:
        raise ValueError(f"unknown model '{name}'")

    return embed


# --------------------------------------------------------------------------- #
# Dataset loading -> yields (PIL.Image RGB, wnid, path)
# --------------------------------------------------------------------------- #
def iter_imagefolder(root, limit_per_class):
    exts = (".jpeg", ".jpg", ".png", ".webp", ".bmp")
    for wnid in sorted(os.listdir(root)):
        d = os.path.join(root, wnid)
        if not os.path.isdir(d):
            continue
        n = 0
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(exts):
                continue
            if limit_per_class and n >= limit_per_class:
                break
            yield os.path.join(d, fn), wnid
            n += 1


def iter_hf_dataset(ds_id, split, total_limit):
    from datasets import load_dataset
    ds = load_dataset(ds_id, split=split, streaming=True)
    # try to discover an int->wnid mapping from the label feature names
    int2wnid = None
    try:
        names = ds.features["label"].names  # may be wnids or words
        if names and str(names[0]).startswith("n") and names[0][1:].isdigit():
            int2wnid = names
    except Exception:
        pass
    count = 0
    for ex in ds:
        if total_limit and count >= total_limit:
            break
        img = ex.get("image") or ex.get("img")
        lbl = ex.get("label")
        wnid = int2wnid[lbl] if int2wnid is not None else f"label_{lbl}"
        yield img, wnid, f"{ds_id}#{count}"
        count += 1


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="ImageNet ImageFolder root (<root>/<wnid>/*.JPEG)")
    src.add_argument("--hf-dataset", help="HuggingFace dataset id, e.g. zh-plus/tiny-imagenet")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit-per-class", type=int, default=0, help="ImageFolder: cap images/class")
    ap.add_argument("--total-limit", type=int, default=0, help="HF dataset: cap total images")
    ap.add_argument("--models", nargs="+", default=["vit", "clip", "dinov2"],
                    help="any of: vit clip dinov2 dinov3 (dinov3 is gated)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-dir", default="embeddings_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-normalize", action="store_true", help="skip L2-normalising embeddings")
    ap.add_argument("--granularities", nargs="+",
                    default=["fine", "wordnet", "entity13", "entity30", "living17", "nonliving26"],
                    choices=["fine", "wordnet", "entity13", "entity30", "living17", "nonliving26"],
                    help="label levels to write alongside each embedding. "
                         "fine=1000-class wnid; wordnet=~17-19 buckets; rest are fixed "
                         "BREEDS taxonomies (13/30/17/26). Uncovered classes get label -1.")
    ap.add_argument("--breeds-info-dir", default="./breeds_info",
                    help="where BREEDS hierarchy files are downloaded/cached")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    schemes = build_label_schemes(args.granularities, args.breeds_info_dir)
    print("Label schemes:", ", ".join(schemes.keys()))

    # 1) gather the sample list (shared across all models so rows stay aligned)
    samples = []  # (path, wnid)
    if args.data_dir:
        for path, wnid in iter_imagefolder(args.data_dir, args.limit_per_class):
            samples.append((path, wnid))
        print(f"Collected {len(samples)} images from ImageFolder")
    else:
        print("Streaming from HF dataset")

    # 2) run each model
    for mname in args.models:
        print(f"\n=== {mname} ===")
        try:
            embed = load_model(mname, args.device)
        except Exception as e:
            print(f"  !! could not load {mname}: {e}", file=sys.stderr)
            if mname == "dinov3":
                print("     DINOv3 is gated: request access on its HF page and `huggingface-cli login`.",
                      file=sys.stderr)
            continue

        all_emb, all_wnid, all_path = [], [], []

        # source iterator (rebuilt per model)
        if args.data_dir:
            source = ((Image.open(p).convert("RGB"), w, p) for p, w in samples)
            total = len(samples)
        else:
            source = ((img.convert("RGB"), w, p)
                      for img, w, p in iter_hf_dataset(args.hf_dataset, args.split, args.total_limit))
            total = args.total_limit or None

        batch_imgs, batch_w, batch_p = [], [], []

        def flush():
            if not batch_imgs:
                return
            vec = embed(batch_imgs).float().cpu()
            if not args.no_normalize:
                vec = torch.nn.functional.normalize(vec, dim=1)
            all_emb.append(vec.numpy())
            all_wnid.extend(batch_w)
            all_path.extend(batch_p)
            batch_imgs.clear(); batch_w.clear(); batch_p.clear()

        for img, wnid, path in tqdm(source, total=total):
            batch_imgs.append(img); batch_w.append(wnid); batch_p.append(path)
            if len(batch_imgs) >= args.batch_size:
                flush()
        flush()

        emb = np.concatenate(all_emb, axis=0).astype(np.float32)

        save_kwargs = {
            "embeddings": emb,
            "fine_wnid": np.array(all_wnid, dtype=object),
            "paths": np.array(all_path, dtype=object),
        }
        summary = []
        for sname, (mapper, fixed) in schemes.items():
            y, names = encode_scheme(all_wnid, mapper, fixed)
            save_kwargs[f"y_{sname}"] = y
            save_kwargs[f"names_{sname}"] = names
            covered = int((y >= 0).sum())
            summary.append(f"{sname}={len(names)}cls({covered}/{len(y)})")

        out = os.path.join(args.out_dir, f"embeddings_{mname}.npz")
        np.savez_compressed(out, **save_kwargs)
        print(f"  saved {emb.shape[0]} x {emb.shape[1]} -> {out}")
        print(f"  labels: {'  '.join(summary)}")

    # meta
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"models": args.models, "normalized": not args.no_normalize,
                   "granularities": list(schemes.keys())}, f, indent=2)
    print("\nDone. Load with: d = np.load('embeddings_dinov2.npz', allow_pickle=True)")
    print("  X = d['embeddings']")
    print("  y = d['y_living17']           # pick any granularity: y_fine, y_wordnet, y_entity13, ...")
    print("  names = d['names_living17']   # names[y[i]] is the label; y==-1 means not in this scheme")


if __name__ == "__main__":
    main()
