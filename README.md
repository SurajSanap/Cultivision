# CultiVision

[Open the live app on Cloudflare](https://cultivision.chivalrous-canary-951.workers.dev/)

## Problem Definition
* Farmers face challenges in choosing the right crop based on soil characteristics, leading to reduced productivity and soil degradation.
* Lack of awareness about soil requirements, organic fertilizers, and standard fertilizers contributes to imbalanced fertilization and nutrient management issues.
* Annual crop losses of Rs. 50,000 crore occur due to pests in India.
  
![Screen Recording 2024-11-23 193838](https://github.com/user-attachments/assets/328fff0d-4ad5-4dd3-b8c5-c1a44fe2fae4)



## Objective
* Implement precision agriculture to guide farmers in crop selection and increase productivity.
* Compare growing conditions with the crop dataset using a verified crop model.
* Recommend fertilizers based on N, P, K values and crop types.
* Suggest possible pest matches from photos and guide growers through verification.

## Methodology
### Crop Recommendation
1. Train Gaussian Naive Bayes on the historical training rows.
2. Evaluate against the same held-out rows used by the previous voting model.
3. Compare a grower's field values with observed crop ranges.

### Fertilizer Recommendation
1. Acquire Dataset
    1. NPK values for different crops
    2. Sources: The Fertilizer Association of India, Indian Institute of Water Management, etc.
2. Input Values
3. Determine Difference between Desired & Actual
    1. High
    2. Low
    3. Optimal
4. Dictionary-based Suggestions from Verified Sources.

## Pest photo identification
The current checkpoint uses ImageNet EfficientNetV2B0 features and a logistic
classification head. It groups exact copies, filename variants, and visually
similar photos before the internal split. Training also included 126 publicly
licensed iNaturalist photos from 2020–2024.

On 32 separately sampled 2025 Indian photos covering six groups, the current
model matched 13 first and 21 in its top three. The legacy model matched 5 first
and 10 in its top three on the same photos. The benchmark is small and coverage
varies by group. Treat the photo tool as a shortlist to verify with field
observations and local agricultural advice.

See `Data/pest_model_benchmark.json` for the comparison and
`Data/pest_training_observations.json` and `Data/pest_field_observations.json`
for photo attribution and licenses from [iNaturalist](https://www.inaturalist.org/).
The legacy archive audit reports 389 exact training copies among 500
validation files when run with `python scripts/audit_pest_data.py`.

Reproduce training and the separate field evaluation from the repository root.

```sh
python -m pip install -r requirements-training.txt
python -m scripts.fetch_pest_observations work/pest-training --manifest Data/pest_training_observations.json
python -m scripts.train_pest_transfer --backbone EfficientNetV2B0 --extra-manifest work/pest-training/manifest.json --output work/pest-retrained.keras
python -m scripts.fetch_pest_observations work/pest-test --manifest Data/pest_field_observations.json
python -m scripts.evaluate_pest_transfer --manifest work/pest-test/manifest.json --candidate pest_transfer.keras
python -m scripts.export_pest_model pest_transfer.keras pest_transfer.tflite
```

## Conclusion
The solution aims to enhance farmer productivity, reduce soil degradation, and provide informed advice on fertilizers and crop selection. It addresses the critical issue of pest control, benefitting both farmers and the environment.

## How to Run Locally?

Use Python 3.12 and run these commands from the repository directory.

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` on macOS or Linux. Then install and start the app.

```sh
python -m pip install -r requirements.txt
python -m flask --app app run
```

Open http://127.0.0.1:5000. The crop and pest models load on their first use.
Use `python -m unittest discover -s tests` to verify the application.

## Hosting

The Cloudflare Worker in `deploy/cloudflare/worker.mjs` serves the public URL.
It forwards Flask requests to the Render service. The Flask app runs pest
inference with the LiteRT export of the training checkpoint. The Worker also
requests seven-day forecasts from Open-Meteo for the deployed Flask app.

Deploy the Worker with `npx wrangler deploy` after Cloudflare sign-in. Set
`APP_ORIGIN` in `wrangler.jsonc` if you use a different Flask host. For other
deployments, set `CULTIVISION_FORECAST_URL` on the Flask host if you want it to
use the Worker forecast route. Verify the Worker locally with
`node --test deploy/cloudflare/worker.test.mjs`.

Use **Preferences** to choose System, Light, Dark, or Harvest appearance,
reduce motion, or enable short sound effects. The app saves these choices in
the current browser. Sound is off by default.

Field Weather uses [Open-Meteo](https://open-meteo.com/) for forecasts and place
search. The default public API is for non-commercial use and follows the
[Open-Meteo terms](https://open-meteo.com/en/terms). The application sends the
searched place name or selected coordinates to Open-Meteo.

Place suggestions default to Indian towns and PIN codes. Field Weather can ask
the browser for location once per tab. If permission is granted, the app sends
coordinates rounded to three decimal places when requesting the forecast.
Search and manual coordinate entry are available from the same page.
Indian PIN codes use a bundled district index derived from the
[GeoNames India postal export](https://download.geonames.org/export/zip/), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A PIN gives a district
area forecast. Use coordinates for a more local forecast. To refresh the index,
download `IN.zip` from GeoNames and run `python scripts/build_india_postal_index.py IN.zip`.
Example values on crop and soil forms are editable and intended for trying
the tool. Enter your own measurements for a field decision.

Use **Print or save result** to keep a copy of a crop shortlist, soil
comparison, pest photo result, or forecast. The browser can save the print view as a PDF.

The crop shortlist ranks options with the shipped model and compares the
entered values with the middle half of observed values for each candidate in
`Data/crop_recommendation.csv`. Inputs beyond the full observed dataset range
are flagged on the result page. The comparison is based on 2,200 records
covering 22 crops. The source CSV leaves the rainfall period and nutrient
measurement units unspecified.

The shipped crop model is trained with Gaussian Naive Bayes. It selected the
correct label for 328 of 330 rows in the original holdout, compared with 324
for the previous voting ensemble. This benchmark measures the bundled dataset.
Use `python crop_model.py` to reproduce training and the metrics in
`Data/crop_model_benchmark.json`.
