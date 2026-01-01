from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import numpy as np
import os

app = FastAPI()

# Allow React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "model_ann.h5"
session_state = {"model_initialized": False, "layer_count": 0}

# ----------------------- Helper Function -----------------------
def create_and_compile_model(input_features):
    """Creates a minimal compiled ANN model"""
    model = Sequential()
    model.add(tf.keras.Input(shape=(input_features,), name="input"))
    model.add(Dense(8, activation="relu", name="dense_0"))
    model.add(Dropout(0.2, name="dropout_0"))
    model.add(Dense(1, activation="sigmoid", name="output"))  # single output

    # ✅ COMPILE here to avoid "No training config found"
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ----------------------- Initialize Model -----------------------
@app.post("/initialize_model/")
async def initialize_model(num_feature: int = Form(...)):
    try:
        model = create_and_compile_model(num_feature)
        model.save(MODEL_PATH)
        session_state["model_initialized"] = True
        session_state["layer_count"] = 1
        return {"message": "Model initialized and compiled successfully"}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


# ----------------------- Add Layer -----------------------
@app.post("/add_layer/")
async def add_layer(units: int = Form(...), activation: str = Form(...)):
    try:
        if not os.path.exists(MODEL_PATH):
            return JSONResponse(content={"error": "Model not initialized yet"}, status_code=400)

        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        model_layers = [l for l in model.layers]

        new_model = Sequential()
        for layer in model_layers[:-1]:  # copy except final output layer
            new_model.add(layer)

        layer_name = f"dense_{session_state['layer_count']}"
        new_model.add(Dense(units, activation=activation, name=layer_name))
        new_model.add(Dropout(0.2, name=f"dropout_{session_state['layer_count']}"))
        new_model.add(Dense(1, activation="sigmoid", name="output"))

        new_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        new_model.save(MODEL_PATH)
        session_state["layer_count"] += 1

        return {"message": f"Layer {layer_name} added successfully"}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


# ----------------------- Clear Model -----------------------
@app.post("/clear_model/")
async def clear_model(num_feature: int = Form(...)):
    try:
        model = create_and_compile_model(num_feature)
        model.save(MODEL_PATH)
        session_state["layer_count"] = 1
        session_state["model_initialized"] = True
        return {"message": "Model cleared and reset successfully"}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


# ----------------------- Train Model -----------------------
@app.post("/train_model/")
async def train_model():
    try:
        if not os.path.exists(MODEL_PATH):
            return JSONResponse(content={"error": "Model not found"}, status_code=400)

        model = tf.keras.models.load_model(MODEL_PATH)

        # Dummy data for testing
        X_train = np.random.rand(100, model.input_shape[1])
        y_train = np.random.randint(0, 2, 100)

        history = model.fit(X_train, y_train, epochs=5, batch_size=8, verbose=1)
        model.save(MODEL_PATH)

        return {"message": "Training completed successfully", "final_accuracy": float(history.history['accuracy'][-1])}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
