import unittest
from unittest.mock import patch

from app import app
from utils.weather import WeatherUnavailable


def forecast_payload(precipitation=None):
    return {
        "timezone": "Asia/Kolkata",
        "daily": {
            "time": [f"2026-12-{day:02d}" for day in range(4, 11)],
            "temperature_2m_min": [18.0] * 7,
            "temperature_2m_max": [31.0] * 7,
            "precipitation_sum": [0, 1.5, 0, 3, 0, 0, 1] if precipitation is None else precipitation,
            "precipitation_probability_max": [40] * 7,
            "wind_gusts_10m_max": [25.0] * 7,
            "et0_fao_evapotranspiration": [4.19] * 7,
        },
    }


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    @patch("utils.weather._request")
    def test_search_lists_each_matching_location(self, get_data):
        get_data.return_value = {"results": [
            {"name": "Nashik", "admin1": "Maharashtra", "country": "India",
             "latitude": 19.99727, "longitude": 73.79096},
            {"name": "Nashik", "admin1": "Another region", "country": "India",
             "latitude": 20.63, "longitude": 73.24},
        ]}
        response = self.client.get("/weather", query_string={"q": "Nashik"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Nashik, Maharashtra, India", response.data)
        self.assertIn(b"Nashik, Another region, India", response.data)
        self.assertIn(b"lat=19.9973", response.data)
        self.assertEqual(get_data.call_args.kwargs["name"], "Nashik")

    @patch("utils.weather._request", return_value={})
    def test_empty_search_can_recover(self, _):
        response = self.client.get("/weather?q=Nowhere")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No locations matched", response.data)

    @patch("utils.weather._request", return_value=forecast_payload())
    def test_forecast_renders_local_dates_and_complete_total(self, get_data):
        response = self.client.get("/weather?lat=19.99727&lon=73.79096")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.count(b"<time "), 7)
        self.assertIn(b"Asia/Kolkata", response.data)
        self.assertIn(b"5.5 mm", response.data)
        self.assertIn(b"4.19", response.data)
        self.assertEqual(get_data.call_args.kwargs["forecast_days"], 7)
        self.assertEqual(get_data.call_args.kwargs["latitude"], 19.9973)

    @patch("utils.weather._request", return_value=forecast_payload([0, None, 0, 3, 0, 0, 1]))
    def test_missing_precipitation_does_not_become_zero(self, _):
        response = self.client.get("/weather?lat=19.99&lon=73.79")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Unavailable because at least one day is missing", response.data)

    @patch("utils.weather._request", return_value=forecast_payload([0, 1]))
    def test_incomplete_provider_arrays_show_a_service_error(self, _):
        response = self.client.get("/weather?lat=19.99&lon=73.79")
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"temporarily unavailable", response.data)

    @patch("utils.weather._request", side_effect=WeatherUnavailable)
    def test_provider_outage_keeps_the_search_available(self, _):
        response = self.client.get("/weather?q=Nashik")
        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Find a place", response.data)

    @patch("utils.weather._request")
    def test_invalid_inputs_never_call_the_provider(self, get_data):
        for query in ("lat=99&lon=73.79", "lat=nan&lon=73.79", "lat=19.99", "q=x"):
            with self.subTest(query=query):
                self.assertEqual(self.client.get(f"/weather?{query}").status_code, 400)
        get_data.assert_not_called()
