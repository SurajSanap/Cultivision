# CultiVision

## Problem Definition
* Farmers face challenges in choosing the right crop based on soil characteristics, leading to reduced productivity and soil degradation.
* Lack of awareness about soil requirements, organic fertilizers, and standard fertilizers contributes to imbalanced fertilization and nutrient management issues.
* Annual crop losses of Rs. 50,000 crore occur due to pests in India.
  
![Screen Recording 2024-11-23 193838](https://github.com/user-attachments/assets/328fff0d-4ad5-4dd3-b8c5-c1a44fe2fae4)



## Objective
* Implement precision agriculture to guide farmers in crop selection and increase productivity.
* Propose an ensemble model using SVM, Random Forest, Naive Bayes, and kNN for accurate crop recommendation.
* Recommend fertilizers based on N, P, K values and crop types.
* Suggest possible pest matches from photos and guide growers through verification.

## Methodology
### Crop Recommendation
1. Acquire Dataset
2. Input Values
3. Train ML Model & Create .pkl file
    1. Ensemble Technique with Majority Voting
        1. SVM
        2. Random Forest
        3. Naive Bayes
        4. kNN
4. Crop Recommendation
    1. Load .pkl model file for crop recommendation.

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
1. Acquire Data
    1. Image Scraping from Google Images
    2. Provide Pest Labels
2. Data Cleaning & Augmentation
    1. Remove Unnecessary Content
    2. Augment Dataset for Variability
3. DL Model Creation
4. Display ranked matches and verification steps.

Run `python scripts/audit_pest_data.py` to check for exact image copies. The
bundled data has 3,001 training files and 500 validation files. Of the
validation files, 389 have byte-identical training counterparts. Training also
used the validation split to select the checkpoint. Field accuracy still needs
an independently labeled set of field observations. The audit detects exact
copies by SHA-256 and omits visual near-duplicates.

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
comparison, or forecast. The browser can save the print view as a PDF.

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

The optional pest training script uses `matplotlib` for its training plots.
