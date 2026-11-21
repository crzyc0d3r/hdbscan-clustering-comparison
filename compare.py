"""Compare hard centroid assignments with density clusters on synthetic data."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


def make_data(seed=7):
    """Two curved groups, four compact groups, and uniformly scattered noise."""
    rng = np.random.default_rng(seed)
    moons, moon_labels = make_moons(n_samples=320, noise=0.045, random_state=seed)
    moons *= 2
    blobs, blob_labels = make_blobs(
        n_samples=[70, 100, 140, 180],
        centers=[[-5, -4], [-5, 4], [5, -4], [7, 5]],
        cluster_std=[0.12, 0.3, 0.6, 0.85], random_state=seed,
    )
    noise = rng.uniform([-8, -7], [10, 8], (60, 2))
    return np.vstack((moons, blobs, noise)), np.concatenate(
        (moon_labels, blob_labels + 2, np.full(len(noise), -1))
    )


def fit_models(data):
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2 or len(data) < 12:
        raise ValueError("data must contain at least 12 two-dimensional points")
    if not np.isfinite(data).all():
        raise ValueError("all coordinates must be finite")
    with threadpool_limits(limits=1):
        return {
            "KMeans": KMeans(n_clusters=6, random_state=7, n_init=10).fit(data).labels_,
            "HDBSCAN": HDBSCAN(min_cluster_size=12).fit(data).labels_,
        }


def summarize(labels, truth):
    labels, truth = np.asarray(labels), np.asarray(truth)
    if labels.ndim != 1 or labels.shape != truth.shape or len(labels) == 0:
        raise ValueError("labels and truth must be nonempty matching vectors")
    return {
        "clusters": len(set(labels.tolist()) - {-1}),
        "noise_points": int(np.sum(labels == -1)),
        "assigned_fraction": float(np.mean(labels != -1)),
        "adjusted_rand_index_including_noise": float(adjusted_rand_score(truth, labels)),
    }


def scatter(data, labels, title):
    palette = ["#187c80", "#ba5a31", "#7545a0", "#bb881a", "#286ec2", "#bf3b68"]
    low, high = data.min(axis=0), data.max(axis=0)
    scaled = (data - low) / np.maximum(high - low, 1e-10)
    circles = []
    for (x, y), label in zip(scaled, labels):
        color = "#777" if label == -1 else palette[int(label) % len(palette)]
        circles.append(f'<circle cx="{25+x*450:.2f}" cy="{325-y*300:.2f}" r="2.5" fill="{color}"/>')
    return f'<svg role="img" aria-label="{title}" viewBox="0 0 500 350"><rect width="500" height="350" fill="#f8fafc"/>{"".join(circles)}</svg>'


def render(seed=7):
    data, truth = make_data(seed)
    fitted = fit_models(data)
    results = {name: summarize(labels, truth) for name, labels in fitted.items()}
    cards = []
    for name, labels in fitted.items():
        stats = results[name]
        cards.append(f'<section><h2>{name}</h2>{scatter(data, labels, name)}'
                     f'<p>{stats["clusters"]} clusters · {stats["noise_points"]} noise points · '
                     f'ARI {stats["adjusted_rand_index_including_noise"]:.3f}</p></section>')
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>HDBSCAN clustering comparison</title><style>'
            'body{font:17px system-ui;max-width:1150px;margin:40px auto;padding:0 20px;color:#182c3c}'
            '.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px}'
            'section{border:1px solid #ccd7df;border-radius:12px;padding:20px}svg{width:100%}'
            'a{color:#096c9c}p{line-height:1.6}</style><h1>Centroids and density clusters</h1>'
            f'<p>Seed {seed}; {len(data)} synthetic points, six source groups, and 60 injected noise points. '
            'KMeans forces six clusters. HDBSCAN uses min_cluster_size=12 and may find a different count. '
            'Gray points are predicted noise.</p><div class="grid">'+''.join(cards)+
            '</div><p>Adjusted Rand Index (ARI) compares the known synthetic labels with the fitted labels, '
            'including the injected noise as one label. Noise can overlap genuine groups. '
            'This is a single illustrative dataset, not a general ranking of algorithms. '
            '<a href="/results.json">Download numeric results</a></p></html>')
    return html.encode(), json.dumps(results, indent=2, allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, pages, **kwargs):
        self.pages = pages
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        page = self.pages.get(self.path)
        if page is None:
            self.send_error(404)
            return
        content_type, body = page
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8884)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be between 0 and 2**32-1")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    html, result = render(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "index.html").write_bytes(html)
    (args.output / "results.json").write_bytes(result)
    print(result.decode(), flush=True)
    if args.serve:
        pages = {"/": ("text/html; charset=utf-8", html),
                 "/results.json": ("application/json", result)}
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, pages=pages))
        print(f"Preview: http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
