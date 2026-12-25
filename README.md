# House Price Prediction

A house-price prediction project using a linear regression model trained on the
Housing Prices dataset. The dataset contains 545 records and features for area,
bedrooms, bathrooms, stories, parking, furnishing, and amenities. `mainroad`
and `prefarea` provide location-related indicators.

## Dataset

The dataset is available from Kaggle:
[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset).
The project reads `dataset/Housing.csv`.

## Setup

From the project root, create and activate a virtual environment, then install
the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Run the interactive training and prediction program:

```powershell
python src/train_model.py
```

Or open `notebooks/analysis.ipynb` in VS Code with the Jupyter extension and
run all cells from top to bottom.

The model encodes categorical columns, adds a total-rooms feature, uses a
reproducible 80/20 train/test split, fits ordinary least squares with NumPy,
and reports MAE, RMSE, and R-squared. In a local run, test R-squared was about
0.61; this is a baseline result, not a guarantee of prediction accuracy.
