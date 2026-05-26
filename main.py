  GNU nano 7.2                                                               main.py                                                                         
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import pandas as pd
import logging
from sklearn.preprocessing import OrdinalEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Car Price Prediction API")

# Загрузка моделей
try:
    with open("models/cars.joblib", "rb") as f:
        model = pickle.load(f)
    with open("models/power.joblib", "rb") as f:
        predict2price = pickle.load(f)
    logger.info("Модели успешно загружены")
except Exception as e:
    logger.error(f"Ошибка загрузки моделей: {e}")
    model = None
    predict2price = None


def clear_data(df):
    cat_columns = ['Make', 'Model', 'Style', 'Fuel_type', 'Transmission']
    ordinal = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    encoded = ordinal.fit_transform(df[cat_columns])
    df[cat_columns] = pd.DataFrame(encoded, columns=cat_columns)
    return df


def featurize(dframe):
    df = dframe.copy()
    df['Distance_by_year'] = df['Distance'] / (2022 - df['Year']).replace(0, 1)
    df['age'] = 2024 - df['Year']
    
    # Более безопасная обработка
    if 'Style' in df.columns and 'Engine_capacity' in df.columns:
        mean_cap = df.groupby('Style')['Engine_capacity'].transform('mean')
        df['eng_cap_diff'] = (df['Engine_capacity'] - mean_cap).abs()
        max_cap = df.groupby('Style')['Engine_capacity'].transform('max')
        df['eng_cap_diff_max'] = (df['Engine_capacity'] - max_cap).abs()
    else:
        df['eng_cap_diff'] = 0
        df['eng_cap_diff_max'] = 0
    return df


class CarFeatures(BaseModel):
    make: str
    model: str
    year: int
    style: str
    distance: float
    engine_capacity: float
    fuel_type: str
    transmission: str


@app.post("/predict")
async def predict(car: CarFeatures):
    if model is None or predict2price is None:
        raise HTTPException(status_code=503, detail="Модели не загружены")

    try:
        data = {
            "Make": [car.make],
            "Model": [car.model],
            "Year": [car.year],
            "Style": [car.style],
            "Distance": [car.distance],
            "Engine_capacity": [car.engine_capacity],
            "Fuel_type": [car.fuel_type],
            "Transmission": [car.transmission]
        }

        df = pd.DataFrame(data)
        df = clear_data(df)
        df = featurize(df)

        # Главное исправление здесь:
        raw_prediction = model.predict(df)[0]
        price_array = predict2price.inverse_transform([[raw_prediction]])
        final_price = price_array[0][0]

        return {
            "predicted_price": round(float(final_price), 2),
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Ошибка предсказания: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ошибка при предсказании: {str(e)}")
