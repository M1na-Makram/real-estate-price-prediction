"""Pydantic request and response schemas for the Real Estate Price API."""

from typing import Literal
from pydantic import BaseModel, Field, model_validator

NeighborhoodType = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr",
    "CollgCr", "Crawfor", "Edwards", "Gilbert", "IDOTRR",
    "MeadowV", "Mitchel", "NAmes", "NPkVill", "NWAmes",
    "NoRidge", "NridgHt", "OldTown", "SWISU", "Sawyer",
    "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]

BldgTypeLiteral = Literal["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"]

HouseStyleLiteral = Literal[
    "1Story", "1.5Fin", "1.5Unf", "2Story", "2.5Fin", "2.5Unf", "SFoyer", "SLvl"
]


class PropertyFeatures(BaseModel):
    Neighborhood: NeighborhoodType = Field(..., description="Ames neighborhood code")
    BldgType: BldgTypeLiteral = Field(..., description="Dwelling type")
    HouseStyle: HouseStyleLiteral = Field(..., description="Dwelling style")
    GrLivArea: float = Field(..., ge=200, le=10000, description="Above-grade living area in sq ft")
    LotArea: float = Field(..., ge=500, le=250000, description="Lot size in sq ft")
    TotalBsmtSF: float = Field(..., ge=0, le=7000, description="Total basement area in sq ft")
    BedroomAbvGr: int = Field(..., ge=0, le=12, description="Bedrooms above grade")
    FullBath: int = Field(..., ge=0, le=6, description="Full bathrooms above grade")
    TotRmsAbvGrd: int = Field(..., ge=1, le=20, description="Total rooms above grade (excluding bathrooms)")
    YearBuilt: int = Field(..., ge=1850, le=2026, description="Original construction year")
    YearRemodAdd: int = Field(..., ge=1950, le=2026, description="Remodel year (same as YearBuilt if unremodeled)")
    OverallQual: int = Field(..., ge=1, le=10, description="Overall material and finish quality (1-10)")
    GarageCars: int = Field(..., ge=0, le=6, description="Garage capacity in number of cars")
    Fireplaces: int = Field(..., ge=0, le=5, description="Number of fireplaces")
    CentralAir: Literal["Y", "N"] = Field(..., description="Central air conditioning (Y or N)")

    @model_validator(mode="after")
    def check_logical_consistency(self):
        if self.YearRemodAdd < max(self.YearBuilt, 1950):
            raise ValueError("YearRemodAdd cannot be earlier than YearBuilt (or 1950).")
        if self.TotRmsAbvGrd < self.BedroomAbvGr:
            raise ValueError("TotRmsAbvGrd must be at least equal to BedroomAbvGr.")
        return self


class PredictionInterval(BaseModel):
    low: float
    high: float
    confidence: float = 0.80
    method: str


class PredictionResponse(BaseModel):
    estimated_price: float
    currency: str = "USD"
    area_unit: str = "sq ft"
    price_per_sqft_estimate: float
    neighborhood_avg_ppsf_train: float | None = None
    prediction_interval: PredictionInterval
    model_name: str
    model_version: str
    latency_ms: float
    disclaimer: str


class FeedbackRequest(BaseModel):
    actual_price_usd: float = Field(..., ge=10000, le=5000000)
    predicted_price_usd: float = Field(..., ge=10000, le=5000000)
    Neighborhood: NeighborhoodType | None = None
    BldgType: BldgTypeLiteral | None = None
