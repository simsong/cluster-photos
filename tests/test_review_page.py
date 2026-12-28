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

    def test_empty_page_includes_its_styles_and_script(self):
        page = render_page("", "a1b2c3d4e5f6", 0, 0, 0)
        self.assertIn('data-run="a1b2c3d4e5f6"', page)
        self.assertIn("No photo groups to review.", page)
        self.assertIn("<style>", page)
        self.assertIn("<script>", page)
        self.assertNotIn("<script src=", page)
