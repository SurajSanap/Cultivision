import csv
import json
import math
import pickle
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path
from threading import Lock

# Import the inference runtime before scikit-learn initializes its OpenMP DLL on Windows.
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from utils.crop_evidence import assess_crops
from utils.fertilizer import fertilizer_dict
from utils.pest_images import PEST_NAMES, transfer_pixels
from utils.weather import WeatherUnavailable, coordinates, fetch_forecast, find_places, precipitation_total

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ROOT = Path(__file__).resolve().parent
PEST_FORMATS = ("GIF", "JPEG", "PNG")
MAX_IMAGE_PIXELS = 25_000_000
PEST_INFERENCE_LOCK = Lock()


@cache
def pest_inference():
    model = Interpreter(model_path=str(ROOT / "pest_transfer.tflite"), num_threads=1)
    model.allocate_tensors()
    return model.get_signature_runner()


@cache
def pest_benchmark():
    with (ROOT / "Data/pest_model_benchmark.json").open(encoding="utf-8") as report:
        return json.load(report)


@cache
def crop_model():
    with (ROOT / "Crop_Recommendation.pkl").open("rb") as model_file:
        return pickle.load(model_file)


@cache
def crop_benchmark():
    with (ROOT / "Data/crop_model_benchmark.json").open(encoding="utf-8") as report:
        return json.load(report)


@cache
def nutrient_references():
    with (ROOT / "Data/Crop_NPK.csv").open(encoding="utf-8", newline="") as data_file:
        return {
            row["Crop"]: tuple(Decimal(row[nutrient]) for nutrient in "NPK")
            for row in csv.DictReader(data_file)
        }


def form_number(field, label, convert=float, minimum=0, maximum=None):
    try:
        value = convert(request.form.get(field, ""))
        if not math.isfinite(value):
            raise ValueError
    except (ValueError, OverflowError, InvalidOperation):
        raise ValueError(f"Enter a valid number for {label}.") from None
    if value < minimum or (maximum is not None and value > maximum):
        if maximum is None:
            raise ValueError(f"{label} must be at least {minimum}.")
        raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    return value


def error(message, status):
    return render_template("error.html", message=message), status


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_):
    return error("Choose an image smaller than 16 MB and try again.", 413)


def pest_input(stream):
    with Image.open(stream, formats=PEST_FORMATS) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise Image.DecompressionBombError
        return transfer_pixels(image)[None, ...]


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if not file or not file.filename:
        return error("Choose an image to identify a pest.", 400)
    try:
        image = pest_input(file.stream)
    except Image.DecompressionBombError:
        return error("Choose an image with at most 25 megapixels.", 400)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return error("Choose a readable PNG, JPEG or GIF image.", 400)

    try:
        with PEST_INFERENCE_LOCK:
            scores = pest_inference()(pest_photo=image)["output_0"][0]
        ranked = sorted(zip(PEST_NAMES, scores, strict=True), key=lambda item: -item[1])
    except Exception:
        app.logger.exception("Pest model could not make a prediction")
        return error("Pest identification is temporarily unavailable.", 503)
    return render_template(
        "pest-result.html", candidates=[name.capitalize() for name, _ in ranked[:3]],
        benchmark=pest_benchmark(),
    )


@app.post("/fertilizer-predict")
def fertilizer_recommend():
    crop_name = request.form.get("cropname", "")
    reference = nutrient_references().get(crop_name)
    if reference is None:
        return fertilizer_form("Choose a crop from the fertilizer form.", 400)
    try:
        measured = (
            form_number("nitrogen", "nitrogen", Decimal),
            form_number("phosphorous", "phosphorus", Decimal),
            form_number("potassium", "potassium", Decimal),
        )
    except ValueError as exc:
        return fertilizer_form(str(exc), 400)

    results = []
    for (nutrient, label), target, actual in zip(
        (("N", "Nitrogen"), ("P", "Phosphorus"), ("K", "Potassium")), reference, measured, strict=True,
    ):
        delta = target - actual
        status = "High" if delta < 0 else "low" if delta > 0 else "No"
        scale = max(target, actual, Decimal("1"))
        results.append({
            "label": label, "symbol": nutrient, "difference": abs(delta),
            "measured": actual, "reference": target,
            "measured_percent": float(actual / scale * 100),
            "reference_percent": float(target / scale * 100),
            "guidance": fertilizer_dict[nutrient + status],
        })
    return render_template("Fertilizer-Result.html", results=results, crop_name=crop_name)


@app.post("/crop_prediction")
def crop_prediction():
    try:
        features = {
            "N": form_number("nitrogen", "nitrogen", int),
            "P": form_number("phosphorous", "phosphorus", int),
            "K": form_number("potassium", "potassium", int),
            "temperature": form_number("temperature", "Temperature", minimum=-273.15),
            "humidity": form_number("humidity", "Relative humidity", maximum=100),
            "ph": form_number("ph", "Soil pH", maximum=14),
            "rainfall": form_number("rainfall", "Rainfall"),
        }
    except ValueError as exc:
        return render_template("CropRecommendation.html", values=request.form, form_error=str(exc)), 400
    try:
        candidates, outside_dataset = assess_crops(crop_model(), features)
    except Exception:
        app.logger.exception("Crop model could not make a prediction")
        return error("Crop recommendation is temporarily unavailable.", 503)
    return render_template(
        "crop-result.html", candidates=candidates, outside_dataset=outside_dataset,
        benchmark=crop_benchmark(),
    )


@app.get("/index.html")
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/CropRecommendation.html")
def crop():
    return render_template("CropRecommendation.html", values={})


@app.get("/FertilizerRecommendation.html")
def fertilizer():
    return fertilizer_form()


def fertilizer_form(form_error=None, status=200):
    submitted = request.form if form_error else {}
    selected_crop = submitted.get("cropname") if form_error else request.args.get("crop")
    return render_template(
        "FertilizerRecommendation.html", crops=nutrient_references(),
        selected_crop=selected_crop, values=submitted, form_error=form_error,
    ), status


@app.get("/PesticideRecommendation.html")
def pesticide():
    return render_template("PesticideRecommendation.html", benchmark=pest_benchmark())


@app.get("/chatbot.html")
@app.get("/field-guide")
def chatbot():
    return render_template("chatbot.html")


@app.get("/weather")
def weather():
    query = request.args.get("q", "").strip()
    worldwide = request.args.get("scope") == "world"
    try:
        if "lat" in request.args or "lon" in request.args:
            latitude, longitude = coordinates(request.args.get("lat"), request.args.get("lon"))
            place = request.args.get("place", "").strip()[:120] or f"{latitude:.4f}, {longitude:.4f}"
            days, timezone = fetch_forecast(latitude, longitude)
            rain_peak = max((day.precipitation for day in days if day.precipitation is not None), default=0)
            return render_template(
                "weather.html", place=place, days=days, timezone=timezone,
                precipitation=precipitation_total(days), rain_peak=rain_peak, worldwide=worldwide,
            )
        if query:
            if not 2 <= len(query) <= 80:
                raise ValueError("Enter a place name or postal code with 2 to 80 characters.")
            return render_template(
                "weather.html", query=query, places=find_places(query, worldwide=worldwide),
                worldwide=worldwide,
            )
    except ValueError as exc:
        return render_template("weather.html", query=query[:80], message=str(exc), worldwide=worldwide), 400
    except WeatherUnavailable as exc:
        app.logger.warning("Weather request failed: %s", exc)
        return render_template(
            "weather.html", query=query, worldwide=worldwide,
            message="The forecast service is temporarily unavailable. Try again later.",
        ), 503
    return render_template("weather.html", worldwide=worldwide)


@app.get("/api/places")
def place_suggestions():
    query = request.args.get("q", "").strip()
    worldwide = request.args.get("scope") == "world"
    if len(query) < 2:
        return jsonify([])
    if len(query) > 80:
        return jsonify(error="Use a place name or postal code with up to 80 characters."), 400
    try:
        places = find_places(query, worldwide=worldwide)
    except WeatherUnavailable:
        return jsonify(error="Live suggestions are temporarily unavailable."), 503
    return jsonify([
        {
            "label": match.label,
            "url": url_for("weather", lat=match.latitude, lon=match.longitude, place=match.label,
                           scope="world" if worldwide else None),
        }
        for match in places
    ])


if __name__ == "__main__":
    app.run()
