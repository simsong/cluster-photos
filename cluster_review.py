"""Cluster the remaining photos by CLIP embedding and build a cluster-level review page (largest first).

Theory of purpose: per-image classification (receipt/screenshot) proved unreliable; Simson prefers to judge
groups of similar images at once (keep all, delete all, keep the best copy, move to ~/Documents, or decide per
image).
Theory of operation: byte-identical files (same sha256) are grouped first, and only one of each group, the one
with the shortest path, takes part in similarity clustering; the rest are attached to its cluster as identical
copies, or form a cluster of their own. A k-nearest-neighbour graph (K neighbours, cosine >= START) is built on
the GPU when PyTorch is available (otherwise with numpy) from embeddings.sqlite3 (existing files only, never
inside .photoslibrary, one model only). Its connected components are split recursively at rising thresholds
(STEPS) while a component is larger than MAX_SIZE or loose (some member has cosine < COHESION to its centroid),
which prevents chaining. Clusters are then split wherever consecutive capture times are more than TIME_GAP hours
apart; photos with no capture time join the piece holding their most similar photo. Clusters of size >= 2 are
ranked by size. The page shows the first --top clusters, with a lightbox for full-size viewing (use
serve_review.py so every browser can show the originals) that never leaves the page, so marks are never lost.
Within each shown cluster, resolution_dupes.py finds lower-resolution copies and same-size re-saves, and every
copy (identical, lower-res or re-saved) points to the one copy to keep. Marks persist in localStorage, and "Copy
JSON" emits only cluster choices and per-image exceptions, stamped with a run id (a hash of clusters.csv).
apply_review.py uses clusters.csv to act on the marks. Read-only on photos.
"""

import argparse
import collections
import contextlib
import csv
import dataclasses
import hashlib
import html
import os
import sqlite3
from multiprocessing import Pool
from pathlib import Path
from string import Template

import numpy as np
from PIL import Image, ImageOps

from photo_io import parse_time, register_heif
from resolution_dupes import find_copies


@dataclasses.dataclass
class Settings:
    """Clustering parameters. The defaults were set by inspecting one archive of about 120,000 photos."""

    k: int = 20                      # neighbours kept per photo
    start: float = 0.90              # minimum cosine for a link
    steps: tuple = (0.92, 0.94, 0.96, 0.98)  # thresholds for re-splitting large or loose components
    max_size: int = 300              # components larger than this are re-split
    cohesion: float = 0.82           # components with a member below this cosine to the centroid are re-split
    time_gap: float = 24.0           # hours between capture times that splits a cluster; 0 disables
    workers: int = 12                # processes for thumbnails and resolution checks


DEFAULTS = Settings()
K, START, STEPS, MAX_SIZE, COHESION = DEFAULTS.k, DEFAULTS.start, DEFAULTS.steps, DEFAULTS.max_size, DEFAULTS.cohesion


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


REVIEW_UI = Path(__file__).resolve().parent / "review_ui"


def knn_graph(M, k=K, start=START, block=4096):
    """Symmetric neighbor lists from exact K-nearest-neighbor search over unit row vectors M (numpy or torch)."""
    torch = _torch()
    if torch is not None:
        if not isinstance(M, torch.Tensor):
            dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            M = torch.from_numpy(np.ascontiguousarray(M, np.float32)).to(dev)

        def top(S, kk):
            v, i = torch.topk(S, kk, dim=1)
            return v.cpu().numpy(), i.cpu().numpy()
    else:
        M = np.asarray(M, np.float32)

        def top(S, kk):
            i = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            return np.take_along_axis(S, i, 1), i
    n = M.shape[0]
    nbr = [[] for _ in range(n)]
    for s in range(0, n, block):
        v, i = top(M[s:s + block] @ M.T, min(k + 1, n))  # + 1 because each image finds itself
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


def split(comp, nbr, E, level, settings=DEFAULTS):
    c = E[comp].mean(0)
    c /= np.linalg.norm(c)
    loose = (E[comp] @ c).min() < settings.cohesion
    if len(comp) <= 1 or (len(comp) <= settings.max_size and not loose) or level >= len(settings.steps):
        return [comp]
    out = []
    for sub in components(comp, nbr, settings.steps[level]):
        out += split(sub, nbr, E, level + 1, settings)
    return out


def split_by_time(comp, taken, E, gap_hours):
    """Split a cluster wherever consecutive capture times are more than gap_hours apart.

    taken[i] is a datetime or None. Photos without a time join the piece holding their most similar photo.
    """
    timed = sorted((x for x in comp if taken[x] is not None), key=lambda x: taken[x])
    if not gap_hours or len(timed) < 2:
        return [comp]
    pieces, cur = [], [timed[0]]
    for a, b in zip(timed, timed[1:]):
        if (taken[b] - taken[a]).total_seconds() > gap_hours * 3600:
            pieces.append(cur)
            cur = []
        cur.append(b)
    pieces.append(cur)
    if len(pieces) == 1:
        return [comp]
    home = {x: p for p, piece in enumerate(pieces) for x in piece}
    for x in comp:
        if taken[x] is None:
            pieces[home[max(timed, key=lambda y: float(E[x] @ E[y]))]].append(x)
    return pieces


def identical_groups(paths, shas):
    """Map each duplicate index to its keeper (shortest path, then alphabetical) among files with equal sha256."""
    by_sha = collections.defaultdict(list)
    for i, h in enumerate(shas):
        if h:
            by_sha[h].append(i)
    dup = {}
    for g in by_sha.values():
        if len(g) > 1:
            keeper = min(g, key=lambda i: (len(paths[i]), paths[i]))
            dup.update({i: keeper for i in g if i != keeper})
    return dup


def cluster(E, paths, shas, taken, settings=DEFAULTS):
    """Return (clusters, identical) where clusters are lists of indices (size >= 2, largest first) and identical
    maps each byte-identical duplicate to its keeper. Duplicates are clustered through their keeper."""
    identical = identical_groups(paths, shas)
    reps = np.array([i for i in range(len(paths)) if i not in identical], dtype=np.int64)
    nbr = knn_graph(E[reps], settings.k, settings.start)
    Er, tr = E[reps], [taken[i] for i in reps]
    out = []
    for comp in components(range(len(reps)), nbr, settings.start):
        for c in split(comp, nbr, Er, 0, settings):
            out += split_by_time(c, tr, Er, settings.time_gap)
    members = {int(reps[x]): [int(reps[x])] for c in out for x in c}
    for d, keeper in identical.items():
        members[keeper].append(d)
    clusters = [sum((members[int(reps[x])] for x in c), []) for c in out]
    return sorted((c for c in clusters if len(c) >= 2), key=len, reverse=True), identical


def iid(path):
    return hashlib.sha1(path.encode()).hexdigest()[:12]


def thumb(path, tdir):
    """Write a 360 px JPEG thumbnail, keyed on path, size and modification time."""
    stat = os.stat(path)
    name = hashlib.sha1(f"{path}|{stat.st_size}|{stat.st_mtime_ns}|360".encode()).hexdigest()[:16] + ".jpg"
    dest = os.path.join(tdir, name)
    if not os.path.exists(dest):
        try:
            register_heif()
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


def load(root, db_path, model=None):
    """Read the embedded images under root: (paths, E, rows); refuse a database that mixes models."""
    prefix = os.path.join(os.path.abspath(os.path.expanduser(root)), "")
    with contextlib.closing(sqlite3.connect(db_path)) as db:
        rows = [r for r in db.execute("SELECT path, emb, width, height, size, sha256, taken, model FROM images "
                                      "WHERE emb IS NOT NULL")
                if r[0].startswith(prefix) and os.path.exists(r[0]) and ".photoslibrary/" not in r[0]]
    models = collections.Counter(r[7] for r in rows)
    if len(models) > 1 or (model and models and set(models) != {model}):
        found = ", ".join(f"{m} ({n:,} photos)" for m, n in models.most_common())
        raise SystemExit(f"{prefix} holds embeddings from {found}; vectors from different models cannot be compared. "
                         f"Run embed_photos.py --model ... over {prefix} with one model first.")
    if not rows:
        raise SystemExit(f"no embedded photos under {prefix}; run embed_photos.py first")
    E = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
    return [r[0] for r in rows], E, rows


BADGES = {"identical": "Identical copy", "lower-res": "Smaller copy", "re-save": "Re-saved copy, smaller file"}


def render_group(k, members, paths, dims, embeddings, copy_of, thumbs, root, kinds=None, span="", identical=False):
    """Render one group with enough metadata to preview the same actions as apply_review.

    copy_of maps a copy's index to its keeper's; kinds maps a copy's index to "identical", "lower-res" or "re-save"
    (lower-res when not given). span is the capture-date text for the group, and identical marks a group made only
    of byte-identical files.
    """
    kinds = kinds or {}
    center = embeddings[members].mean(0)
    center /= np.linalg.norm(center)
    cohesion = float((embeddings[members] @ center).mean())
    keepers = {copy_of[x] for x in members if x in copy_of}
    lower_res_keepers = {copy_of[x] for x in members if x in copy_of and kinds.get(x, "lower-res") == "lower-res"}
    copies = sum(x in copy_of for x in members)
    figures = []
    for x in members:
        path = paths[x]
        photo_id = iid(path)
        name = html.escape(os.path.basename(path))
        relative = html.escape(path.removeprefix(root))
        thumb_src = thumbs.get(path)
        preview = (f'<img loading="lazy" src="{thumb_src}" alt="">'
                   if thumb_src else '<span class="missing">Preview unavailable</span>')
        if x in copy_of:
            kind, badge = "smaller", BADGES[kinds.get(x, "lower-res")]
        elif x in keepers:
            kind, badge = "larger", "Larger version" if x in lower_res_keepers else "Best copy"
        else:
            kind, badge = "", ""
        label = f'<span class="badge">{badge}</span>' if badge else ""
        keeper = iid(paths[copy_of[x]]) if x in copy_of else ""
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
    if identical:
        description = f"These {len(members)} files are identical."
    else:
        description = (f"These {len(members)} photos look alike. " +
                       ("One is a verified copy of a better file." if copies == 1 else
                        f"{copies} are verified copies of better files." if copies else "No copies were verified."))
    description += html.escape(span)
    suggestion = (f'<button class="primary" data-action="suggest">Review {copies} suggested '
                  f'{"removal" if copies == 1 else "removals"}</button>' if copies else
                  '<button class="primary" data-action="individual">Choose individual photos</button>')
    return f"""
<section class="group{" identical" if identical else ""}" id="group-{k}" data-group="{k}" data-copies="{copies}" {"hidden" if k != 1 else ""}>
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
          {'<option value="dedupe">Keep best copy (mark copies for removal)</option>' if copies else ''}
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



def build(root, db_path, out, top_n=500, settings=DEFAULTS, model=None):
    """Cluster the embedded images under root and write clusters.csv and cluster_review.html to out."""
    PHOTOS = os.path.join(os.path.abspath(os.path.expanduser(root)), "")
    tdir = os.path.join(out, "thumbs")
    os.makedirs(tdir, exist_ok=True)
    paths, E, rows = load(root, db_path, model)
    n = len(paths)
    dims = {r[0]: f"{r[2]}×{r[3]}" for r in rows}
    taken = [parse_time(r[6]) for r in rows]
    clusters, identical = cluster(E, paths, [r[5] for r in rows], taken, settings)
    print(f"{n:,} images ({len(identical):,} byte-identical duplicates); {len(clusters):,} clusters of 2+ covering "
          f"{sum(map(len, clusters)):,} images; largest {[len(c) for c in clusters[:10]]}", flush=True)

    top = clusters[:top_n]
    pixels = [(r[2] or 0) * (r[3] or 0) for r in rows]
    nbytes = [r[4] for r in rows]
    found = find_copies([[x for x in c if x not in identical] for c in top], paths, E, pixels, nbytes,
                        os.path.join(out, "same_image_cache.json"), settings.workers)
    final = lambda x: found.get(x, x)
    copy_of = {x: final(k) for x, k in identical.items()} | found
    kind = {x: "identical" for x in identical} | {x: "lower-res" if pixels[found[x]] != pixels[x] else "re-save"
                                                   for x in found}
    print(f"{len(identical):,} identical, {sum(v == 'lower-res' for v in kind.values()):,} lower-resolution and "
          f"{sum(v == 're-save' for v in kind.values()):,} re-saved copies", flush=True)
    with open(os.path.join(out, "clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "id", "path", "copy_of", "copy_kind"])
        for k, c in enumerate(clusters, 1):
            for x in c:
                w.writerow([k, iid(paths[x]), paths[x], iid(paths[copy_of[x]]) if x in copy_of else "", kind.get(x, "")])

    with open(os.path.join(out, "clusters.csv"), "rb") as f:
        run_id = hashlib.sha256(f.read()).hexdigest()[:12]  # ties review marks to this exact clustering
    with Pool(settings.workers) as pool:
        thumbs = dict(pool.map(_thumb, [(paths[x], tdir) for c in top for x in c], chunksize=16))
    n_copies = sum(x in copy_of for c in top for x in c)

    def span(c):
        t = sorted(taken[x] for x in c if taken[x])
        if not t:
            return ""
        a, b = t[0].strftime("%Y-%m-%d"), t[-1].strftime("%Y-%m-%d")
        return f" Taken {a}" + (f" to {b}" if b != a else "") + "."

    body = "".join(
        render_group(k, sorted(c, key=paths.__getitem__), paths, dims, E, copy_of, thumbs, PHOTOS, kind, span(c),
                     len({rows[x][5] for x in c}) == 1 and rows[c[0]][5] is not None)
        for k, c in enumerate(top, 1)
    )
    page = render_page(body, run_id, len(top), len(clusters), n_copies)
    with open(os.path.join(out, "cluster_review.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", os.path.join(out, "cluster_review.html"))
    return run_id


def add_cluster_args(ap):
    """Clustering options shared by cluster_review.py and photo_clusters.py; returns a function making Settings."""
    d = DEFAULTS
    g = ap.add_argument_group("clustering")
    g.add_argument("--k", type=int, default=d.k, help=f"neighbours kept per photo (default {d.k})")
    g.add_argument("--start", type=float, default=d.start, help=f"minimum cosine for a link (default {d.start})")
    g.add_argument("--steps", default=",".join(map(str, d.steps)),
                   help=f"comma-separated thresholds for re-splitting (default {','.join(map(str, d.steps))})")
    g.add_argument("--max-size", type=int, default=d.max_size, help=f"re-split larger components (default {d.max_size})")
    g.add_argument("--cohesion", type=float, default=d.cohesion,
                   help=f"re-split components with a member below this cosine to the centroid (default {d.cohesion})")
    g.add_argument("--time-gap", type=float, default=d.time_gap,
                   help=f"split clusters at capture-time gaps over this many hours; 0 disables (default {d.time_gap:g})")
    g.add_argument("--cluster-workers", type=int, default=d.workers,
                   help=f"processes for thumbnails and resolution checks (default {d.workers})")
    return lambda a: Settings(a.k, a.start, tuple(float(x) for x in a.steps.split(",") if x.strip()), a.max_size,
                              a.cohesion, a.time_gap, a.cluster_workers)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="~/Photos", help="only cluster images under this directory")
    ap.add_argument("--db", default="out/embeddings.sqlite3")
    ap.add_argument("--out", default="out/clusters")
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--model", help="refuse unless every photo was embedded with this model id, e.g. ViT-B-32/laion2b_s34b_b79k")
    settings = add_cluster_args(ap)
    args = ap.parse_args()
    build(args.root, args.db, args.out, args.top, settings(args), args.model)


if __name__ == "__main__":
    main()
