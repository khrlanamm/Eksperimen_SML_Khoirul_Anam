# Eksperimen SML: crop recommendation data

Exploratory data analysis and automated preprocessing of the Crop Recommendation dataset: 2,200 rows of soil nutrients (N, P, K), temperature, humidity, pH, and rainfall, labeled with one of 22 crops.

Built for the Building Machine Learning Systems class at Dicoding. The preprocessed output feeds the model training pipeline in [Workflow-CI](https://github.com/khrlanamm/Workflow-CI).

## Contents

```
dataset_raw/Crop_recommendation.csv          raw data
preprocessing/Eksperimen_Khoirul Anam.ipynb  dataset introduction, EDA, and preprocessing steps
preprocessing/automate_Khoirul Anam.py       the same preprocessing as a script
preprocessing/dataset_preprocessing/         X_processed.csv and y_processed.csv
.github/workflows/preprocessing_automate.yml runs the script on every push to main
```

## Preprocessing

1. Rename the nutrient columns to `N`, `P`, and `K`.
2. Scale the seven numeric features with `StandardScaler`.
3. Encode the crop label with `LabelEncoder`.
4. Save features and labels as separate CSV files.

## Run locally

```sh
pip install -r requirements.txt
python "preprocessing/automate_Khoirul Anam.py"
```

## License

Code is released under the [MIT License](LICENSE). The Crop Recommendation dataset in `dataset_raw/` is third-party data and keeps its original terms.
