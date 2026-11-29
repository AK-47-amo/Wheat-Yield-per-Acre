
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint_valid():
    payload = {
        "rainfall_mm": 650.0,
        "fertilizer_kg": 75.0,
        "sowing_delay_days": 12,
        "irrigation_count": 4,
        "soil_ph": 7.2,
        "farm_acres": 8.5,
        "seed_variety": "PBW-343",
        "tehsil": "Tehsil North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], float)


def test_predict_rule1_farm_acres_above_20_rejected():
    payload = {
        "rainfall_mm": 650.0,
        "fertilizer_kg": 75.0,
        "sowing_delay_days": 12,
        "irrigation_count": 4,
        "soil_ph": 7.2,
        "farm_acres": 25.0,
        "seed_variety": "PBW-343",
        "tehsil": "Tehsil North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rule2_fertilizer_below_10_rejected():
    payload = {
        "rainfall_mm": 650.0,
        "fertilizer_kg": 5.0,
        "sowing_delay_days": 12,
        "irrigation_count": 4,
        "soil_ph": 7.2,
        "farm_acres": 8.5,
        "seed_variety": "PBW-343",
        "tehsil": "Tehsil North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("rainfall_mm", -10),
        ("sowing_delay_days", -1),
        ("irrigation_count", -1),
        ("soil_ph", -1),
        ("soil_ph", 15),
        ("farm_acres", 0),
        ("seed_variety", ""),
        ("tehsil", ""),
    ],
)
def test_predict_invalid_inputs_rejected(field, value):
    payload = {
        "rainfall_mm": 650.0,
        "fertilizer_kg": 75.0,
        "sowing_delay_days": 12,
        "irrigation_count": 4,
        "soil_ph": 7.2,
        "farm_acres": 8.5,
        "seed_variety": "PBW-343",
        "tehsil": "Tehsil North",
    }
    payload[field] = value
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
