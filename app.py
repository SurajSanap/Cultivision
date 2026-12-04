import csv
import math
import pickle
import sys
from decimal import Decimal, InvalidOperation
from functools import cache
from importlib import import_module
from pathlib import Path

from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from utils.crop_evidence import assess_crops
from utils.fertilizer import fertilizer_dict
from utils.weather import WeatherUnavailable, coordinates, fetch_forecast, find_places, precipitation_total

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ROOT = Path(__file__).resolve().parent
PEST_NAMES = (
    "aphids", "armyworm", "beetle", "bollworm", "earthworm",
    "grasshopper", "mites", "mosquito", "sawfly", "stem borer",
)
PEST_FORMATS = ("GIF", "JPEG", "PNG")
MAX_IMAGE_PIXELS = 25_000_000


@cache
def pest_model():
    from keras.models import load_model

    return load_model(ROOT / "best_model.keras", compile=False)


@cache
def crop_model():
    if sys.platform == "win32":
        # TensorFlow must initialize before scikit-learn loads its OpenMP DLL.
        import_module("tensorflow")
    with (ROOT / "Crop_Recommendation.pkl").open("rb") as model_file:
        return pickle.load(model_file)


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
    import numpy as np

    with Image.open(stream, formats=PEST_FORMATS) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise Image.DecompressionBombError
        # Match the training generator's RGB inputs and pixel scaling.
        resized = ImageOps.exif_transpose(image).convert("RGB").resize(
            (64, 64), Image.Resampling.NEAREST
        )
    return np.asarray(resized, dtype=np.float32)[None, ...] / 255.0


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
        scores = pest_model()(image, training=False)
        ranked = sorted(zip(PEST_NAMES, scores[0].numpy(), strict=True), key=lambda item: -item[1])
    except Exception:
        app.logger.exception("Pest model could not make a prediction")
        return error("Pest identification is temporarily unavailable.", 503)
    return render_template("pest-result.html", candidates=[name.capitalize() for name, _ in ranked[:3]])


@app.post("/fertilizer-predict")
def fertilizer_recommend():
    crop_name = request.form.get("cropname", "")
    reference = nutrient_references().get(crop_name)
    if reference is None:
        return error("Choose a crop from the fertilizer form.", 400)
    try:
        measured = (
            form_number("nitrogen", "nitrogen", Decimal),
            form_number("phosphorous", "phosphorus", Decimal),
            form_number("potassium", "potassium", Decimal),
        )
    except ValueError as exc:
        return error(str(exc), 400)

    results = []
    for nutrient, target, actual in zip("NPK", reference, measured):
        delta = target - actual
        status = "High" if delta < 0 else "low" if delta > 0 else "No"
        results.append((fertilizer_dict[nutrient + status], abs(delta)))
    (recommendation1, diff_n), (recommendation2, diff_p), (recommendation3, diff_k) = results
    return render_template(
        "Fertilizer-Result.html",
        recommendation1=recommendation1,
        recommendation2=recommendation2,
        recommendation3=recommendation3,
        diff_n=diff_n,
        diff_p=diff_p,
        diff_k=diff_k,
    )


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
        return error(str(exc), 400)
    try:
        candidates, outside_dataset = assess_crops(crop_model(), features)
    except Exception:
        app.logger.exception("Crop model could not make a prediction")
        return error("Crop recommendation is temporarily unavailable.", 503)
    return render_template("crop-result.html", candidates=candidates, outside_dataset=outside_dataset)


@app.get("/")
@app.get("/index.html")
def index():
    return render_template("index.html")


@app.get("/CropRecommendation.html")
def crop():
    return render_template("CropRecommendation.html")


@app.get("/FertilizerRecommendation.html")
def fertilizer():
    return render_template(
        "FertilizerRecommendation.html", crops=nutrient_references(),
        selected_crop=request.args.get("crop"),
    )


@app.get("/PesticideRecommendation.html")
def pesticide():
    return render_template("PesticideRecommendation.html")


@app.get("/chatbot.html")
@app.get("/field-guide")
def chatbot():
    return render_template("chatbot.html")


@app.get("/weather")
def weather():
    query = request.args.get("q", "").strip()
    try:
        if "lat" in request.args or "lon" in request.args:
            latitude, longitude = coordinates(request.args.get("lat"), request.args.get("lon"))
            place = request.args.get("place", "").strip()[:120] or f"{latitude:.4f}, {longitude:.4f}"
            days, timezone = fetch_forecast(latitude, longitude)
            return render_template(
                "weather.html", place=place, days=days, timezone=timezone,
                precipitation=precipitation_total(days),
            )
        if query:
            if not 2 <= len(query) <= 80:
                raise ValueError("Enter a place name or postal code with 2 to 80 characters.")
            return render_template("weather.html", query=query, places=find_places(query))
    except ValueError as exc:
        return render_template("weather.html", query=query[:80], message=str(exc)), 400
    except WeatherUnavailable as exc:
        app.logger.warning("Weather request failed: %s", exc)
        return render_template(
            "weather.html", query=query, message="The forecast service is temporarily unavailable. Try again later.",
        ), 503
    return render_template("weather.html")


if __name__ == "__main__":
    app.run()
