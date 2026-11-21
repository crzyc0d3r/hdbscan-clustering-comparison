import json
from functools import partial
from http.server import ThreadingHTTPServer
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from compare import Handler, fit_models, make_data, render, summarize


class ComparisonTests(unittest.TestCase):
    def test_separated_blobs_and_isolated_noise(self):
        rng = np.random.default_rng(3)
        points = np.vstack([rng.normal((x, y), .03, (30, 2))
                            for x, y in [(0, 0), (0, 5), (5, 0), (5, 5), (10, 0), (10, 5)]]
                          + [np.array([[100, 100]])])
        fitted = fit_models(points)
        self.assertEqual(len(set(fitted["KMeans"])), 6)
        self.assertTrue(np.all(fitted["KMeans"] >= 0))
        self.assertEqual(fitted["HDBSCAN"][-1], -1)
        self.assertEqual(len(set(fitted["HDBSCAN"]) - {-1}), 6)

    def test_identical_points_do_not_crash_density_model(self):
        # KMeans can only find one distinct group despite its requested six.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = fit_models(np.zeros((20, 2)))["HDBSCAN"]
        self.assertTrue(np.all(labels == -1))

    def test_invalid_coordinates(self):
        for points in [[], np.zeros((11, 2)), np.zeros((20, 3)), np.full((20, 2), np.nan), np.full((20, 2), np.inf)]:
            with self.subTest(shape=np.shape(points)), self.assertRaises(ValueError):
                fit_models(points)

    def test_permuted_ids_have_identical_score(self):
        result = summarize([9, 9, 4, 4, -1], [0, 0, 1, 1, -1])
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["noise_points"], 1)
        self.assertEqual(result["adjusted_rand_index_including_noise"], 1.0)
        self.assertEqual(result["assigned_fraction"], .8)

    def test_invalid_label_vectors(self):
        for labels, truth in [([], []), ([0], [0, 1]), ([[0]], [[0]])]:
            with self.assertRaises(ValueError):
                summarize(labels, truth)

    def test_reproducible_dataset(self):
        x, y = make_data(7)
        xx, yy = make_data(7)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(y, yy)
        self.assertEqual(x.shape, (870, 2))
        self.assertEqual(set(y), {-1, 0, 1, 2, 3, 4, 5})

    def test_rendered_outputs_and_route_isolation(self):
        html, result = render()
        self.assertEqual(html.count(b'<svg '), 2)
        metrics = json.loads(result)
        self.assertEqual(metrics["KMeans"]["noise_points"], 0)
        self.assertGreater(metrics["HDBSCAN"]["noise_points"], 0)
        for value in metrics.values():
            self.assertTrue(-1 <= value["adjusted_rand_index_including_noise"] <= 1)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, pages={"/": ("text/html", html), "/results.json": ("application/json", result)}))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            self.assertEqual(urlopen(base + "/").read(), html)
            self.assertEqual(json.loads(urlopen(base + "/results.json").read()), metrics)
            for path in ["/../compare.py", "/.env", "/unknown"]:
                with self.assertRaises(HTTPError) as caught:
                    urlopen(base + path)
                self.assertEqual(caught.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


if __name__ == "__main__":
    unittest.main()
