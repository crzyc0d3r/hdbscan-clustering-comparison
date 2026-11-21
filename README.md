# HDBSCAN clustering comparison

Compare KMeans' hard assignment of every point with HDBSCAN's density clusters and noise detection. A reproducible synthetic dataset combines two curved groups, four blobs with different spreads, and uniform noise. It makes the different assumptions visible without downloading data.

The example uses the actual scikit-learn estimators: `KMeans(n_clusters=6)` and `HDBSCAN(min_cluster_size=12)`. KMeans additionally fixes its seed and restart count for reproducibility. HDBSCAN chooses its cluster count from density; six generated groups do not guarantee six fitted clusters. This reproduces the public fit examples on independently generated data. The original dataset and a from-scratch HDBSCAN derivation are not included.

## Code map

| File | Responsibility |
| --- | --- |
| `compare.py` | Generates synthetic points, fits both estimators, computes cluster/noise counts and ARI, draws SVG plots, writes HTML/JSON, and optionally serves those two outputs on loopback. |
| `test_compare.py` | Tests estimator behavior on independently specified fixtures, input rejection, determinism, numeric output, and HTTP route isolation. |
| `requirements.txt` | Pins the numerical libraries used by both entry points. |
| `.gitignore` | Excludes generated output, environments, and interpreter caches. |

```mermaid
flowchart LR
    D[Synthetic points and known labels] --> K[KMeans: six centroids]
    D --> H[HDBSCAN: density and noise]
    K --> M[Counts and adjusted Rand index]
    H --> M
    M --> R[HTML with SVG and JSON]
    R --> P[Optional loopback preview]
```

## Run

Python 3.11 or newer:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -B compare.py --serve
```

Open <http://127.0.0.1:8884/>. On Linux/macOS, substitute `.venv/bin/python`. Omit `--serve` to write only `artifacts/index.html` and `artifacts/results.json`. Use `--seed 42` to try another reproducible dataset or `--output PATH` to choose the output directory.

```powershell
python -B -m unittest -v
```

ARI includes the injected noise as one ground-truth label, and noisy samples may overlap real groups. Cluster IDs have no meaning across estimators. The figure and scores illustrate this dataset only; they do not establish which algorithm is best on other data. The HTTP server serves only the generated page and numeric results and binds to `127.0.0.1`.

## Upstream

- [scikit-learn source](https://github.com/scikit-learn/scikit-learn)
- [HDBSCAN API and parameter semantics](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)
- [KMeans API](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
