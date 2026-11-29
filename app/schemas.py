from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    rainfall_mm: float = Field(..., ge=0)
    fertilizer_kg: float = Field(..., ge=10)
    sowing_delay_days: int = Field(..., ge=0)
    irrigation_count: int = Field(..., ge=0)
    soil_ph: float = Field(..., ge=0, le=14)
    farm_acres: float = Field(..., gt=0, le=20)
    seed_variety: str = Field(..., min_length=1)
    tehsil: str = Field(..., min_length=1)


class PredictionResponse(BaseModel):
    prediction: float