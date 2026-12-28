"""Regression checks for the generated review page and its photo metadata."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cluster_review import iid, render_group, render_page


class ReviewPage(unittest.TestCase):
    def test_group_escapes_paths_and_identifies_the_verified_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = str(Path(directory)) + "/"
            keeper = root + 'large & "bright".jpg'
            copy = root + "small #1.jpg"
            group = render_group(
                1, [0, 1], [keeper, copy], {keeper: "800×600", copy: "400×300"},
                np.array([[1, 0], [1, 0]], dtype=np.float32),
                {1: 0}, {keeper: "thumbs/000.jpg"}, root,
            )
        self.assertIn('data-path="large &amp; &quot;bright&quot;.jpg"', group)
        self.assertIn("small%20%231.jpg", group)
        self.assertIn(f'data-keeper="{iid(keeper)}"', group)
        self.assertIn("Larger version", group)
        self.assertIn("Smaller copy", group)
        self.assertIn("Preview unavailable", group)
        self.assertIn("Review 1 suggested removal", group)
        self.assertIn("<strong>1.000</strong>", group)

    def test_group_labels_each_kind_of_copy_and_identical_files(self):
        root = "/photos/"
        paths = [root + "a.jpg", root + "b.jpg", root + "c.jpg"]
        dims = dict.fromkeys(paths, "800×600")
        group = render_group(2, [0, 1, 2], paths, dims, np.ones((3, 2), dtype=np.float32),
                             {1: 0, 2: 0}, {}, root, {1: "identical", 2: "re-save"}, " Taken 2024-06-01.")
        self.assertIn("Identical copy", group)
        self.assertIn("Re-saved copy, smaller file", group)
        self.assertIn("Best copy", group)
        self.assertNotIn("Larger version", group)
        self.assertIn("2 are verified copies of better files. Taken 2024-06-01.", group)
        same = render_group(3, [0, 1], paths, dims, np.ones((3, 2), dtype=np.float32), {1: 0}, {}, root,
                            {1: "identical"}, identical=True)
        self.assertIn("These 2 files are identical.", same)

    def test_empty_page_includes_its_styles_and_script(self):
        page = render_page("", "a1b2c3d4e5f6", 0, 0, 0)
        self.assertIn('data-run="a1b2c3d4e5f6"', page)
        self.assertIn("No photo groups to review.", page)
        self.assertIn("<style>", page)
        self.assertIn("<script>", page)
        self.assertNotIn("<script src=", page)
