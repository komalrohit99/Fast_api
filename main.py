
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

model  = joblib.load("model/iris_model.pkl")

#ASGI Application 
app =FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#api endpoint
@app.get("/")
async def root():
    return {"message": "Welcome to the Iris Prediction API!"}

species = ["setosa","versicolor","virginica"]
class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.post("/predict")
async def predict(data:IrisData):
    features = np.array([[
    data.sepal_length, 
    data.sepal_width, 
    data.petal_length, 
    data.petal_width
    ]])
    
    prediction = model.predict(features)
    probabilities = model.predict_proba(features)
    
    return{
        "predicted_species": species[prediction[0]],
        "probabilities": {
            species[i]: prob for i, prob in enumerate(probabilities[0])
        }
    }


