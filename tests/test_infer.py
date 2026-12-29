"""Command line address handling when replaying a benchmark query."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import geoexperts_infer
from geoexperts.inference import GeoExperts


class InferenceCliTests(unittest.TestCase):
    def test_benchmark_replay_preserves_empty_fields_and_noise(self):
        regional = Mock()
        regional.geocode.return_value = ("IAR-01", '{"latitude":1,"longitude":2}')
        model = GeoExperts(regional, Mock())
        address = "Country, City,, Grand  Hotel"
        for flags, expected in (
            ([], "Country, City, Grand  Hotel"),
            (["--preserve-address"], address),
        ):
            with (
                self.subTest(flags=flags),
                patch.object(geoexperts_infer, "build_predictor", return_value=model),
                patch("sys.argv", ["infer", "--address", address, *flags]),
                redirect_stdout(StringIO()),
            ):
                regional.reset_mock()
                geoexperts_infer.main()
                regional.geocode.assert_called_once_with(expected)

    def test_preserve_requires_address(self):
        with (
            patch("sys.argv", ["infer", "--text", "query", "--preserve-address"]),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            geoexperts_infer.main()
        self.assertEqual(error.exception.code, 2)
