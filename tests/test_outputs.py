"""Regression tests for the public SU and RG parsers."""

import json
import unittest
from unittest.mock import Mock

from geoexperts.inference import GeoExperts
from geoexperts.outputs import parse_rg, parse_su, su_fields


def su_response(address, clue="Identify the country"):
    return json.dumps({"reasoning": [clue, "Check the destination"], "resolved_location": address})


class AddressTests(unittest.TestCase):
    def test_administrative_levels_can_share_a_name(self):
        for address in (
            "Thailand, Krabi, Krabi, Krabi, 167/2 Machart Road, The Greenery Hotel",
            "India, Gurugram, Gurugram, Sector 24, Gurugram, Haryana, Ambience Mall, Gurugram",
        ):
            with self.subTest(address=address):
                self.assertEqual(parse_su(su_response(address)), address)

    def test_repetition_loops_are_rejected(self):
        for address in (
            "Country, City, CITY, city, City, Feature",
            "A, B, A, B, A, B, A, B, A, B",
        ):
            with self.subTest(address=address), self.assertRaisesRegex(ValueError, "repeated"):
                parse_su(su_response(address))

    def test_plus_codes_survive_in_address_and_reasoning(self):
        for code in ("V26G+Q93", "MGG9+Q98", "v26g+q93"):
            address = f"Country, City, {code}, Feature"
            with self.subTest(code=code):
                self.assertEqual(parse_su(su_response(address, f"Check {code}")), address)

    def test_plus_code_does_not_hide_other_metadata(self):
        for clue in ("Q93", "BAD+Q93", "V26G+Q93 and Q98", "MGG9+Q98 osm:way:123"):
            with self.subTest(clue=clue), self.assertRaisesRegex(ValueError, "hidden metadata"):
                parse_su(su_response("Country, City, Street, Feature", clue))

    def test_inference_accepts_partial_addresses_and_drops_empty_fields(self):
        examples = (
            ("Seoul", "Seoul"),
            ("South Korea, Seoul, Embassy of Peru", "South Korea, Seoul, Embassy of Peru"),
            (" , New Zealand, , Whanganui,, Club House, ", "New Zealand, Whanganui, Club House"),
            ("中国， ，天津，，南开大学，", "中国，天津，南开大学"),
        )
        for address, expected in examples:
            with self.subTest(address=address):
                self.assertEqual(parse_su(su_response(address)), expected)

    def test_raw_length_is_checked_before_removing_empty_fields(self):
        address = "Country, City, Feature".ljust(256, "x")
        self.assertEqual(parse_su(su_response(address)), address)
        for invalid in (address + "x", address + ","):
            with self.subTest(address=invalid), self.assertRaisesRegex(ValueError, "256"):
                parse_su(su_response(invalid))

    def test_su_rejects_duplicate_keys_before_routing(self):
        regional, semantic = Mock(), Mock()
        model = GeoExperts(regional, semantic)
        for extra in ('"resolved_location":"Paris"', '"reasoning":["one","two"]'):
            raw = '{"reasoning":["one","two"],"resolved_location":"Seoul",' + extra + '}'
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Duplicate"):
                semantic.generate.return_value = raw
                model.predict("query", natural_language=True)
        regional.geocode.assert_not_called()

    def test_su_rejects_coordinate_pairs_before_routing(self):
        regional, semantic = Mock(), Mock()
        model = GeoExperts(regional, semantic)
        for address in (
            "25.0, 121.5", "25，121", "(-25.3, +121.5)", "[25, 121.5]",
            "25.0° N, 121.5° E", "25.0 121.5", "lat:25.0; lng:121.5", ", 25.0,, 121.5,",
        ):
            with self.subTest(address=address):
                semantic.generate.return_value = su_response(address)
                result = model.predict("query", natural_language=True, continue_on_error=True)
                self.assertFalse(result["valid_coordinate"])
                self.assertIn("coordinate pair", result["error"])
        regional.geocode.assert_not_called()

    def test_su_keeps_short_addresses_with_numbers(self):
        for address in ("7-Eleven", "25, Main Street", "V26G+Q93", "Route 66, Mile 25"):
            with self.subTest(address=address):
                self.assertEqual(parse_su(su_response(address)), address)

    def test_grpo_format_still_requires_four_nonempty_fields(self):
        complete = "Country, City, Street, Feature"
        self.assertEqual(su_fields(json.loads(su_response(complete)))[1], complete)
        for address in ("Country, City, Feature", "Country, City, , Street, Feature"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                su_fields(json.loads(su_response(address)))

    def test_router_receives_the_cleaned_address(self):
        regional, semantic = Mock(), Mock()
        regional.geocode.return_value = ("IAR-01", '{"latitude":1,"longitude":2}')
        model = GeoExperts(regional, semantic)
        address = "United States, , New York,, Central Park"
        expected = "United States, New York, Central Park"
        semantic.generate.return_value = su_response(address)
        result = model.predict("Find the park", natural_language=True)
        self.assertEqual(result["resolved_location"], expected)
        regional.geocode.assert_called_once_with(expected)
        regional.reset_mock()
        model.predict(address)
        regional.geocode.assert_called_once_with(expected)

    def test_preformatted_benchmark_noise_reaches_router_unchanged(self):
        regional = Mock()
        regional.geocode.return_value = ("IAR-01", '{"latitude":1,"longitude":2}')
        query = "Country, City, Street,, Grand  Hotel"
        GeoExperts(regional, Mock()).predict(query, preserve_address=True)
        regional.geocode.assert_called_once_with(query)

    def test_unusable_outputs_never_reach_router(self):
        regional, semantic = Mock(), Mock()
        model = GeoExperts(regional, semantic)
        for raw in (
            "not JSON",
            '{"resolved_location":"Seoul"}',
            su_response(" ,  ,\t，,"),
            su_response(", , latitude 1, longitude 2"),
            su_response("x" * 256 + ","),
            su_response("City, , Q42, Feature"),
        ):
            with self.subTest(raw=raw):
                semantic.generate.return_value = raw
                result = model.predict("query", natural_language=True, continue_on_error=True)
                self.assertFalse(result["valid_coordinate"])
                regional.geocode.assert_not_called()


class CoordinateTests(unittest.TestCase):
    def test_coordinate_object_allows_surrounding_whitespace(self):
        self.assertEqual(parse_rg(' \n{"latitude":0,"longitude":-180}\t'), (0, -180))

    def test_only_one_unambiguous_object_qualifies_as_strict_json(self):
        obj = '{"latitude":1,"longitude":2}'
        regional = Mock()
        predictor = GeoExperts(regional, Mock())
        for raw in (
            f"answer: {obj}",
            f"{obj} extra",
            f"{obj}\n{obj}",
            f"{obj}{obj}",
            '{"latitude":1,"latitude":3,"longitude":2}',
            '{"latitude":1,"longitude":2,"longitude":2}',
            '{"latitude":1,"longitude":2,"confidence":1}',
            '{"latitude":false,"longitude":2}',
            '{"latitude":91,"longitude":2}',
            '{"latitude":NaN,"longitude":2}',
        ):
            with self.subTest(raw=raw):
                regional.geocode.return_value = ("IAR-01", raw)
                prediction = predictor.predict("Example")
                self.assertFalse(prediction["valid_coordinate"])
                self.assertEqual(prediction["parse_mode"], "failed")
                self.assertIsNone(prediction["latitude"])
                self.assertIsNone(prediction["longitude"])
