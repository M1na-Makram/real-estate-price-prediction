"""Central configuration, feature definitions, units, and validation bounds."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "ames_housing.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
LOGS_DIR = BASE_DIR / "logs"
PREDICTIONS_LOG_PATH = LOGS_DIR / "predictions.jsonl"
FEEDBACK_LOG_PATH = LOGS_DIR / "feedback.jsonl"
MLRUNS_DIR = BASE_DIR / "mlruns"
MLFLOW_DB_PATH = BASE_DIR / "mlflow.db"

TARGET_COL = "SalePrice"
CURRENCY = "USD"
AREA_UNIT = "sq ft"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Structured feature subset mapped directly to the project specification:
# location, area, number of rooms, property type, age, and amenities.
NUMERIC_FEATURES = [
    "GrLivArea",      # Above grade (ground) living area (sq ft)
    "LotArea",        # Lot size (sq ft)
    "TotalBsmtSF",    # Total basement area (sq ft)
    "BedroomAbvGr",   # Bedrooms above grade
    "FullBath",       # Full bathrooms above grade
    "TotRmsAbvGrd",   # Total rooms above grade (excluding bathrooms)
    "YearBuilt",      # Original construction year
    "YearRemodAdd",   # Remodel year (same as YearBuilt if never remodeled)
    "OverallQual",    # Overall material and finish quality (1-10)
    "GarageCars",     # Garage capacity in number of cars
    "Fireplaces",     # Number of fireplaces
]

CATEGORICAL_FEATURES = [
    "Neighborhood",   # Physical location within Ames, Iowa (25 neighborhoods)
    "BldgType",       # Type of dwelling (1Fam, 2fmCon, Duplex, TwnhsE, Twnhs)
    "HouseStyle",     # Style of dwelling (1Story, 2Story, 1.5Fin, etc.)
    "CentralAir",     # Central air conditioning amenity (Y / N)
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_BOUNDS = {
    "GrLivArea": (200, 10000),
    "LotArea": (500, 250000),
    "TotalBsmtSF": (0, 7000),
    "BedroomAbvGr": (0, 12),
    "FullBath": (0, 6),
    "TotRmsAbvGrd": (1, 20),
    "YearBuilt": (1850, 2026),
    "YearRemodAdd": (1950, 2026),
    "OverallQual": (1, 10),
    "GarageCars": (0, 6),
    "Fireplaces": (0, 5),
}

NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "NAmes": "North Ames",
    "NPkVill": "Northpark Villa",
    "NWAmes": "Northwest Ames",
    "NoRidge": "Northridge",
    "NridgHt": "Northridge Heights",
    "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State Univ.",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "Timber": "Timberland",
    "Veenker": "Veenker",
}

BLDG_TYPE_LABELS = {
    "1Fam": "Single-family detached",
    "2fmCon": "Two-family conversion",
    "Duplex": "Duplex",
    "TwnhsE": "Townhouse End Unit",
    "Twnhs": "Townhouse Inside Unit",
}

HOUSE_STYLE_LABELS = {
    "1Story": "One story",
    "1.5Fin": "One and one-half story (finished)",
    "1.5Unf": "One and one-half story (unfinished)",
    "2Story": "Two story",
    "2.5Fin": "Two and one-half story (finished)",
    "2.5Unf": "Two and one-half story (unfinished)",
    "SFoyer": "Split Foyer",
    "SLvl": "Split Level",
}

CENTRAL_AIR_OPTIONS = ["Y", "N"]
