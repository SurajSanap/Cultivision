import io
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app import app, pest_input

ROOT = Path(__file__).resolve().parents[1]
CROP_SAMPLE = {
    "nitrogen": 90, "phosphorous": 42, "potassium": 43, "temperature": 20.88,
    "humidity": 82, "ph": 6.5, "rainfall": 202.94,
}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_main_pages_render(self):
        for path in ("/", "/CropRecommendation.html", "/FertilizerRecommendation.html",
                     "/PesticideRecommendation.html", "/chatbot.html"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_main_navigation_lists_all_tools_and_marks_current_page(self):
        page = self.client.get("/CropRecommendation.html").text
        self.assertIn('href="#page-content"', page)
        self.assertIn('href="/CropRecommendation.html" aria-current="page"', page)
        for path in ("/weather", "/field-guide", "/FertilizerRecommendation.html", "/PesticideRecommendation.html"):
            self.assertIn(f'href="{path}"', page)

    def test_branded_shell_and_weather_search(self):
        home = self.client.get("/").text
        self.assertIn('action="/weather"', home)
        self.assertIn('name="q"', home)
        self.assertIn('aria-controls="preferences"', home)
        self.assertIn('value="harvest"', home)
        self.assertIn('id="sound-effects" type="checkbox">', home)
        for asset in ("img/cultivision-mark.png", "img/cultivision-fields-small.webp", "css/cultivision.css", "js/preferences.js"):
            with self.subTest(asset=asset), self.client.get(f"/static/{asset}") as response:
                self.assertEqual(response.status_code, 200)

    def test_field_guide_preserves_old_link_and_connects_tools(self):
        guide = self.client.get("/field-guide")
        self.assertEqual(guide.status_code, 200)
        self.assertEqual(self.client.get("/chatbot.html").data, guide.data)
        for path in (b"/CropRecommendation.html", b"/FertilizerRecommendation.html",
                     b"/PesticideRecommendation.html", b"soilhealth.dac.gov.in"):
            self.assertIn(path, guide.data)

    def test_crop_model_predicts_from_dataset_row(self):
        response = self.client.post("/crop_prediction", data=CROP_SAMPLE)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"img/crop/rice.jpg", response.data)
        self.assertEqual(response.data.count(b"class=\"field-guide-card crop-option\""), 3)
        self.assertIn(b"Middle 50% of values in 100 rice records", response.data)
        self.assertIn(b"How the model ranked your shortlist", response.data)
        self.assertIn(b"328 of 330 held-out records", response.data)
        self.assertNotIn(b"Some entries fall outside the dataset", response.data)

    def test_crop_flags_unseen_conditions(self):
        response = self.client.post("/crop_prediction", data=dict(CROP_SAMPLE, rainfall=400))
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Some entries fall outside the dataset", response.data)
        self.assertIn(b"400 entered", response.data)
        self.assertNotIn(b"How the model ranked your shortlist", response.data)

    def test_fertilizer_form_can_select_crop_from_shortlist(self):
        response = self.client.get("/FertilizerRecommendation.html?crop=rice")
        self.assertIn(b'<option value="rice" selected>', response.data)

    def test_crop_rejects_nonfinite_input(self):
        response = self.client.post("/crop_prediction", data={
            "nitrogen": 90, "phosphorous": 42, "potassium": 43, "temperature": "nan",
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Temperature", response.data)
        self.assertIn(b'id="nitrogen" name="nitrogen"', response.data)
        self.assertIn(b'value="90"', response.data)
        self.assertIn(b'data-set-number="temperature"', response.data)

    def test_fertilizer_matches_decimal_references(self):
        response = self.client.post("/fertilizer-predict", data={
            "cropname": "cotton", "nitrogen": "115.7", "phosphorous": "30.9", "potassium": 7,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data.count(b"up to the mark"), 3)
        self.assertEqual(response.data.count(b"Your reading"), 3)
        self.assertEqual(response.data.count(b"Crop reference"), 3)

    def test_invalid_fertilizer_crop_is_explained(self):
        response = self.client.post("/fertilizer-predict", data={"cropname": "unknown"})
        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Choose a crop", response.data)

    def test_pest_inputs_match_training_scale_and_preserve_aspect_ratio(self):
        image = io.BytesIO()
        Image.new("RGB", (8, 4), (255, 0, 32)).save(image, "PNG")
        image.seek(0)
        pixels = pest_input(image)
        self.assertEqual(pixels.shape, (1, 160, 160, 3))
        self.assertEqual(str(pixels.dtype), "float32")
        self.assertEqual(pixels[0, 80, 80].tolist(), [255, 0, 32])
        self.assertEqual(pixels[0, 0, 0].tolist(), [128, 128, 128])

    def test_pest_model_accepts_a_dataset_photo(self):
        sample = sorted((ROOT / "Data/test/aphids").glob("*.jpg"))[0]
        with sample.open("rb") as image:
            response = self.client.post("/predict", data={"image": (image, sample.name)})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Possible matches", response.data)
        self.assertIn(b"Confirm before treating the crop", response.data)
        self.assertIn(b"13 of 32", response.data)
        self.assertIn(b"21 of 32", response.data)
        rankings = response.data.split(b'<ol class="pest-matches">', 1)[1].split(b"</ol>", 1)[0]
        self.assertEqual(rankings.count(b"<li>"), 3)
        self.assertNotIn(b"Recommended Products", response.data)

    def test_pest_rejects_invalid_and_oversized_uploads(self):
        invalid = self.client.post("/predict", data={"image": (io.BytesIO(b"invalid image"), "test.jpg")})
        self.assertEqual(invalid.status_code, 400)
        with patch.dict(app.config, MAX_CONTENT_LENGTH=1024):
            oversized = self.client.post("/predict", data={"image": (io.BytesIO(b"x" * 1024), "large.jpg")})
        self.assertEqual(oversized.status_code, 413)
