"""Cluster the remaining photos by CLIP embedding and build a cluster-level review page (largest first).

Theory of purpose: per-image classification (receipt/screenshot) proved unreliable; Simson prefers to judge
groups of similar images at once (keep all, delete all, move to ~/Documents, or decide per image).
Theory of operation: a k-nearest-neighbour graph (K neighbours, cosine >= START) is built on MPS from
embeddings.sqlite3 (existing files only, never inside .photoslibrary). Its connected components are split
recursively at rising thresholds (STEPS) while a component is larger than MAX_SIZE or loose (some member has
cosine < COHESION to its centroid), which prevents chaining. Clusters of size >= 2 are ranked by size. The
page shows the first --top clusters, with a lightbox for full-size viewing (use serve_review.py so every browser can show the originals) that never leaves the page, so marks
are never lost. Within each shown cluster, resolution_dupes.py finds lower-resolution copies. Marks persist in localStorage, and "Copy JSON" emits only cluster choices and per-image
exceptions, stamped with a run id (a hash of clusters.csv). apply_review.py uses clusters.csv to act on the marks. Read-only on photos.
"""

import argparse
import csv
import hashlib
import html
import os
import sqlite3
from multiprocessing import Pool
from pathlib import Path
from string import Template

import numpy as np
import torch

from PIL import Image, ImageFile, ImageOps
from pillow_heif import register_heif_opener

from resolution_dupes import find_lower_res

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
K, START, STEPS, MAX_SIZE, COHESION = 20, 0.90, (0.92, 0.94, 0.96, 0.98), 300, 0.82
REVIEW_UI = Path(__file__).resolve().parent / "review_ui"


def knn_graph(M, k=K, start=START, block=4096):
    """Symmetric neighbor lists from exact K-nearest-neighbor search over unit row vectors M."""
    n = M.shape[0]
    nbr = [[] for _ in range(n)]
    for s in range(0, n, block):
        v, i = torch.topk(M[s:s + block] @ M.T, min(k + 1, n), dim=1)  # + 1 because each image finds itself
        v, i = v.cpu().numpy(), i.cpu().numpy()
        for r in range(v.shape[0]):
            a = s + r
            for b, x in zip(i[r], v[r]):
                if b != a and x >= start:
                    nbr[a].append((int(b), float(x)))
                    nbr[int(b)].append((a, float(x)))
    return nbr


def components(nodes, nbr, thr):
    """Connected components of the subgraph on nodes with edges >= thr."""
    nodes = set(nodes)
    seen, out = set(), []
    for n in nodes:
        if n in seen:
            continue
        stack, comp = [n], []
        seen.add(n)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y, s in nbr[x]:
                if s >= thr and y in nodes and y not in seen:
                    seen.add(y)
                    stack.append(y)
        out.append(comp)
    return out


def split(comp, nbr, E, level):
    c = E[comp].mean(0)
    c /= np.linalg.norm(c)
    loose = (E[comp] @ c).min() < COHESION
    if len(comp) <= 1 or (len(comp) <= MAX_SIZE and not loose) or level >= len(STEPS):
        return [comp]
    out = []
    for sub in components(comp, nbr, STEPS[level]):
        out += split(sub, nbr, E, level + 1)
    return out


def iid(path):
    return hashlib.sha1(path.encode()).hexdigest()[:12]


def thumb(path, tdir):
    """Write a 360 px JPEG thumbnail, keyed on path, size and modification time."""
    stat = os.stat(path)
    name = hashlib.sha1(f"{path}|{stat.st_size}|{stat.st_mtime_ns}|360".encode()).hexdigest()[:16] + ".jpg"
    dest = os.path.join(tdir, name)
    if not os.path.exists(dest):
        try:
            register_heif_opener()
            img = Image.open(path)
            img.draft("RGB", (720, 720))
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((360, 360))
            img.save(dest, quality=75)
        except Exception:
            return ""
    return "thumbs/" + name


def _thumb(args):
    return args[0], thumb(*args)


def render_group(k, members, paths, dims, embeddings, lower, thumbs, root):
    """Render one group with enough metadata to preview the same actions as apply_review."""
    center = embeddings[members].mean(0)
    center /= np.linalg.norm(center)
    cohesion = float((embeddings[members] @ center).mean())
    keepers = {lower[x] for x in members if x in lower}
    copies = sum(x in lower for x in members)
    figures = []
    for x in members:
        path = paths[x]
        photo_id = iid(path)
        name = html.escape(os.path.basename(path))
        relative = html.escape(path.removeprefix(root))
        thumb_src = thumbs.get(path)
        preview = (f'<img loading="lazy" src="{thumb_src}" alt="">'
                   if thumb_src else '<span class="missing">Preview unavailable</span>')
        kind, badge = ("smaller", "Smaller copy") if x in lower else (
            ("larger", "Larger version") if x in keepers else ("", ""))
        label = f'<span class="badge">{badge}</span>' if badge else ""
        keeper = iid(paths[lower[x]]) if x in lower else ""
        figures.append(f"""
<figure class="photo {kind}" data-id="{photo_id}" data-keeper="{keeper}" data-path="{relative}"
        data-full="{html.escape(Path(path).as_uri())}" data-dims="{html.escape(dims[path])}">
  <button type="button" class="zoom" aria-label="Zoom {relative}">{preview}{label}</button>
  <figcaption>{name}</figcaption>
  <span class="photo-state" hidden></span>
  <label class="override" hidden>Decision for {name}
    <select data-action="photo">
      <option value="">Use group decision</option><option value="keep">Keep</option>
      <option value="delete">Mark for removal</option><option value="move">Mark for move</option>
    </select>
  </label>
</figure>""")
    description = (f"These {len(members)} photos look alike. " +
                   ("One is a verified smaller copy." if copies == 1 else
                    f"{copies} are verified smaller copies." if copies else "No copies were verified."))
    suggestion = (f'<button class="primary" data-action="suggest">Review {copies} suggested '
                  f'{"removal" if copies == 1 else "removals"}</button>' if copies else
                  '<button class="primary" data-action="individual">Choose individual photos</button>')
    return f"""
<section class="group" id="group-{k}" data-group="{k}" data-copies="{copies}" {"hidden" if k != 1 else ""}>
  <h2 class="group-title" tabindex="-1">Group {k}</h2>
  <p class="description">{description}</p>
  <div class="photos">{"".join(figures)}</div>
  <p class="zoom-hint">Select a photo to zoom.</p>
  <details class="group-details">
    <summary>Group details</summary>
    <p class="score">Cohesion score <strong>{cohesion:.3f}</strong></p>
    <p>Shows how closely the photos fit the same visual group.<br>Duplicate copies are checked separately.</p>
    <details class="advanced">
      <summary>Advanced group options</summary>
      <label>Group decision
        <select data-action="group">
          <option value="keep">Keep all</option>
          {'<option value="dedupe">Mark smaller copies for removal</option>' if copies else ''}
          <option value="delete">Mark all for removal</option>
          <option value="move">Mark all for move to Documents</option>
          <option value="each">Choose individual photos</option>
        </select>
      </label>
      <button data-action="individual">Show or hide individual choices</button>
    </details>
  </details>
  <div class="decisions">
    <p>Your photos stay unchanged while you review.</p>
    <div class="actions">
      {suggestion}
      <button class="secondary" data-action="keep">Keep all {len(members)}</button>
      <button class="quiet" data-action="skip">Skip for now</button>
    </div>
  </div>
</section>"""


def render_page(groups, run_id, shown, total, copies):
    """Inline the review UI so the generated HTML can still be opened directly."""
    template = Template((REVIEW_UI / "page.html").read_text(encoding="utf-8"))
    return template.substitute(
        styles=(REVIEW_UI / "review.css").read_text(encoding="utf-8"),
        script=(REVIEW_UI / "review.js").read_text(encoding="utf-8"),
        run_id=run_id, groups=groups, shown=shown, total=total, copies=copies,
        empty="" if shown else '<p class="description">No photo groups to review.</p>',
    )


def build(root, db_path, out, top_n=500):
    """Cluster the embedded images under root and write clusters.csv and cluster_review.html to out."""
    PHOTOS = os.path.join(os.path.abspath(os.path.expanduser(root)), "")
    tdir = os.path.join(out, "thumbs")
    os.makedirs(tdir, exist_ok=True)
    db = sqlite3.connect(db_path)
    rows = [(p, e, w, h) for p, e, w, h in db.execute("SELECT path, emb, width, height FROM images WHERE emb IS NOT NULL")
            if p.startswith(PHOTOS) and os.path.exists(p) and ".photoslibrary/" not in p]
    paths = [r[0] for r in rows]
    dims = {r[0]: f"{r[2]}×{r[3]}" for r in rows}
    E = np.stack([np.frombuffer(r[1], np.float32) for r in rows]) if rows else np.empty((0, 0), np.float32)
    n = len(paths)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    M = torch.from_numpy(E).to(dev)
    nbr = knn_graph(M)
    clusters = []
    for comp in components(range(n), nbr, START):
        clusters += split(comp, nbr, E, 0)
    clusters = sorted((c for c in clusters if len(c) >= 2), key=len, reverse=True)
    print(f"{n:,} images; {len(clusters):,} clusters of 2+ covering {sum(map(len, clusters)):,} images; "
          f"largest {[len(c) for c in clusters[:10]]}", flush=True)

    pixels = [(r[2] or 0) * (r[3] or 0) for r in rows]
    lower = find_lower_res(clusters[:top_n], paths, E, pixels, os.path.join(out, "same_image_cache.json"))
    print(f"{len(lower):,} lower-resolution duplicates in the top {top_n} clusters", flush=True)
    with open(os.path.join(out, "clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "id", "path", "lower_res_of"])
        for k, c in enumerate(clusters, 1):
            for x in c:
                w.writerow([k, iid(paths[x]), paths[x], iid(paths[lower[x]]) if x in lower else ""])

    with open(os.path.join(out, "clusters.csv"), "rb") as f:
        run_id = hashlib.sha256(f.read()).hexdigest()[:12]  # ties review marks to this exact clustering
    top = clusters[:top_n]
    with Pool(12) as pool:
        thumbs = dict(pool.map(_thumb, [(paths[x], tdir) for c in top for x in c], chunksize=16))

    body = "".join(
        render_group(k, sorted(c, key=paths.__getitem__), paths, dims, E, lower, thumbs, PHOTOS)
        for k, c in enumerate(top, 1)
    )
    page = render_page(body, run_id, len(top), len(clusters), len(lower))
    with open(os.path.join(out, "cluster_review.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", os.path.join(out, "cluster_review.html"))
    return run_id


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="~/Photos", help="only cluster images under this directory")
    ap.add_argument("--db", default="out/embeddings.sqlite3")
    ap.add_argument("--out", default="out/clusters")
    ap.add_argument("--top", type=int, default=500)
    args = ap.parse_args()
    build(args.root, args.db, args.out, args.top)


if __name__ == "__main__":
    main()
