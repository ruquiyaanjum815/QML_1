from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os

app = FastAPI()
from fastapi.staticfiles import StaticFiles

#app.mount("/", StaticFiles(directory="../frontend/build/static", html=True), name="frontend")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
session_state = {}

class ConfigModel(BaseModel):
    num_feature: int
    optioncircuit: str
    quantumcircuit: str

@app.post("/configure/")
def configure_model(config: ConfigModel):
    session_state["num_feature"] = config.num_feature
    session_state["optioncircuit"] = config.optioncircuit
    session_state["quantumcircuit"] = config.quantumcircuit
    session_state["layer_count"] = 0
    return {"message": "Configuration saved", "session_state": session_state}

class LayerConfig(BaseModel):
    num_feature: int
    optioncircuit: str
    selectlayers: str
    hiddennode: int | None = None
    activ: str | None = None
    dropout: float | None = None

@app.post("/configure_ann/")
def configure_ann(config: LayerConfig):
    global session_state

    if config.optioncircuit == "ANN":
        if "ann_model" not in session_state:
            ann = tf.keras.models.Sequential()
            ann.add(tf.keras.Input(shape=(config.num_feature,)))
            session_state["ann_model"] = ann
            session_state["layer_count"] = 0

        ann = session_state["ann_model"]

        if config.selectlayers == "dense":
            layer = tf.keras.layers.Dense(
                units=int(config.hiddennode),
                activation=config.activ or "relu",
                name="dense_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "dropout":
            layer = tf.keras.layers.Dropout(
                rate=float(config.dropout or 0.2),
                name="dropout_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "input":
            layer = tf.keras.layers.InputLayer(
                input_shape=(config.num_feature,),
                name="input_" + str(session_state["layer_count"]),
            )
        else:
            return {"error": "Invalid layer type"}

        ann.add(layer)
        session_state["layer_count"] += 1
        session_state["ann_model"] = ann

        summary_lines = []
        ann.summary(print_fn=lambda x: summary_lines.append(x))

        return {"message": f"Layer {config.selectlayers} added successfully",
                "session_state": session_state,
                "model_summary": summary_lines}
    return {"error": "Currently only ANN option is implemented"}

@app.post("/clear_model/")
def clear_model(num_feature: int):
    global session_state
    ann = tf.keras.models.Sequential()
    ann.add(tf.keras.Input(shape=(num_feature,)))
    session_state["ann_model"] = ann
    session_state["layer_count"] = 0
    return {"message": "Model cleared", "session_state": session_state}

class CNNLayerConfig(BaseModel):
    num_feature: int
    optioncircuit: str
    selectlayers: str
    numfilter: int | None = None
    k_size: int | None = None
    activ: str | None = None
    max_pool_size: int | None = None
    hiddennode: int | None = None
    dropout: float | None = None

@app.post("/configure_cnn/")
def configure_cnn(config: CNNLayerConfig):
    global session_state

    if config.optioncircuit == "CNN":
        if "cnn_model" not in session_state:
            cnn = tf.keras.models.Sequential()
            cnn.add(tf.keras.Input(shape=(config.num_feature, 1)))
            session_state["cnn_model"] = cnn
            session_state["layer_count"] = 0

        cnn = session_state["cnn_model"]

        if config.selectlayers == "conv":
            layer = tf.keras.layers.Conv1D(
                filters=config.numfilter or 16,
                kernel_size=config.k_size or 2,
                activation=config.activ or "relu",
                name="conv_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "Max_pooling":
            layer = tf.keras.layers.MaxPooling1D(
                pool_size=config.max_pool_size or 2,
                name="pooling_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "dense":
            layer = tf.keras.layers.Dense(
                units=int(config.hiddennode or 16),
                activation=config.activ or "relu",
                name="dense_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "dropout":
            layer = tf.keras.layers.Dropout(
                rate=float(config.dropout or 0.2),
                name="dropout_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "flatten":
            layer = tf.keras.layers.Flatten(
                name="flatten_" + str(session_state["layer_count"])
            )
        else:
            return {"error": "Invalid layer type"}

        cnn.add(layer)
        session_state["layer_count"] += 1
        session_state["cnn_model"] = cnn

        summary_lines = []
        cnn.summary(print_fn=lambda x: summary_lines.append(x))

        return {"message": f"Layer {config.selectlayers} added successfully",
                "session_state": session_state,
                "model_summary": summary_lines}
    return {"error": "Currently only CNN option is implemented"}

@app.post("/clear_cnn/")
def clear_cnn(num_feature: int):
    global session_state
    cnn = tf.keras.models.Sequential()
    cnn.add(tf.keras.Input(shape=(num_feature, 1)))
    session_state["cnn_model"] = cnn
    session_state["layer_count"] = 0
    return {"message": "CNN model cleared", "session_state": session_state}

class LSTMLayerConfig(BaseModel):
    num_feature: int
    optioncircuit: str
    selectlayers: str
    numnode: int | None = None
    r_sequence: bool | None = False
    activ: str | None = "relu"
    hiddennode: int | None = None
    dropout: float | None = 0.2

@app.post("/configure_lstm/")
def configure_lstm(config: LSTMLayerConfig):
    global session_state

    if config.optioncircuit == "LSTM":
        if "lstm_model" not in session_state:
            lstm = tf.keras.models.Sequential()
            lstm.add(tf.keras.Input(shape=(config.num_feature, 1)))
            session_state["lstm_model"] = lstm
            session_state["layer_count"] = 0

        lstm = session_state["lstm_model"]

        if config.selectlayers == "lstm":
            layer = tf.keras.layers.LSTM(
                units=config.numnode or 10,
                return_sequences=config.r_sequence,
                activation=config.activ or "relu",
                name="lstm_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "dense":
            layer = tf.keras.layers.Dense(
                units=int(config.hiddennode or 16),
                activation=config.activ or "relu",
                name="dense_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "dropout":
            layer = tf.keras.layers.Dropout(
                rate=float(config.dropout or 0.2),
                name="dropout_" + str(session_state["layer_count"]),
            )
        elif config.selectlayers == "flatten":
            layer = tf.keras.layers.Flatten(
                name="flatten_" + str(session_state["layer_count"])
            )
        else:
            return {"error": "Invalid layer type"}

        lstm.add(layer)
        session_state["layer_count"] += 1
        session_state["lstm_model"] = lstm

        summary_lines = []
        lstm.summary(print_fn=lambda x: summary_lines.append(x))

        return {"message": f"Layer {config.selectlayers} added successfully",
                "session_state": session_state,
                "model_summary": summary_lines}
    return {"error": "Currently only LSTM option is implemented"}

@app.post("/clear_lstm/")
def clear_lstm(num_feature: int):
    global session_state
    lstm = tf.keras.models.Sequential()
    lstm.add(tf.keras.Input(shape=(num_feature, 1)))
    session_state["lstm_model"] = lstm
    session_state["layer_count"] = 0
    return {"message": "LSTM model cleared", "session_state": session_state}

##@app.post("/train_model/")
##async def train_model(
##    uploaded_file: UploadFile = File(...),
##    optioncircuit: str = Form(...),
##    quantumcircuit: str = Form(...),
##    testpercentage: float = Form(...),
##    epochnum: int = Form(...),
##    batchnum: int = Form(...),
##    n_layers: int = Form(None),
##    n_qubits: int = Form(None),
##    t_qubits: int = Form(None),
##    gate: str = Form(None),
##):
##    global session_state
##
##    # Read CSV file
##    data = pd.read_csv(uploaded_file.file)
##    data = data.interpolate(method='ffill', limit_direction='forward', axis=0)
##
##    # Split features and labels
##    y = data.iloc[:, -1]
##    numberclass = len(np.unique(y))
##    y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
##    X = data.iloc[:, :-1]
##
##    # Standardize data
##    scaler = StandardScaler()
##    X_train, X_test, y_train, y_test = train_test_split(
##        X, y, test_size=testpercentage, random_state=42
##    )
##
##    if optioncircuit != "ANN":
##        X_train = X_train.values.reshape((X_train.shape[0], X_train.shape[1], 1))
##        X_test = X_test.values.reshape((X_test.shape[0], X_test.shape[1], 1))
##    else:
##        X_train = X_train.values
##        X_test = X_test.values
##
##    opt = tf.keras.optimizers.SGD(learning_rate=0.001)
##
##    if optioncircuit == "ANN":
##        model = session_state.get("ann_model")
##    elif optioncircuit == "CNN":
##        model = session_state.get("cnn_model")
##    elif optioncircuit == "LSTM":
##        model = session_state.get("lstm_model")
##    else:
##        return {"error": "Invalid optioncircuit"}
##
##    if model is None:
##        return {"error": f"{optioncircuit} model not initialized"}
##
##    # Quantum layer selection
##    if quantumcircuit == "Basic Entangling":
##        from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
##        layer = basic_entangling_layer(n_layers, n_qubits)
##    elif quantumcircuit == "TTN":
##        from quantum_circuits.TTN_layer import TTN_layer
##        layer = TTN_layer(t_qubits, gate)
##    elif quantumcircuit == "MPS":
##        from quantum_circuits.MPS_layer import MPS_layer
##        layer = MPS_layer(t_qubits, gate)
##    elif quantumcircuit == "user_defined":
##        from PIL import Image
##        import genai
##        uploaded_file2 = None
##        api_key = os.getenv("GOOGLE_API_KEY")
##        if not api_key:
##            raise RuntimeError("GOOGLE_API_KEY is not set!")
##        genai.configure(api_key=api_key)
##        model2 = genai.GenerativeModel("gemini-1.5-flash")
##        prompt = (
##            "Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."
##            "Requirements:"
##            "- Add an AngleEmbedding(new version of pennylane, do not specify) that takes classical inputs."
##            "- Implement the provided circuit structure using trainable parameters."
##            "- Add measurement: return expval(PauliZ) for each qubit."
##            "- Define the correct weight_shapes dictionary."
##            "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."
##            "- Output only the complete code for the quantum layer, nothing else."
##            "complete code should be a part of a function called user_crkt which return qlayer"
##            " Only output valid Python code without any markdown formatting or backticks."
##        )
##        response = model2.generate_content([prompt, uploaded_file2])
##        clean_code = response.text.strip()
##        if clean_code.startswith("```"):
##            clean_code = clean_code.split("```")[1]
##            if clean_code.strip().startswith("python"):
##                clean_code = clean_code.strip()[6:]
##        with open(r"quantum_circuits/user_crkt.py", 'w') as f:
##            f.write(clean_code)
##        from quantum_circuits.user_crkt import user_crkt
##        layer = user_crkt(n_qubits)
##    else:
##        return {"error": "Invalid quantumcircuit"}
##
##    clayer = tf.keras.layers.Dense(
##        units=int(numberclass),
##        activation='softmax',
##        name='dense_' + str(session_state.get('layer_count', 0))
##    )
##
##    model.add(layer)
##    model.add(clayer)
##
##    model.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
##    model.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum)
##
##    results = model.evaluate(X_test, y_test)
##    y_pred = model.predict(X_test)
##    y_pred_pool = np.argmax(y_pred, axis=1)
##    y_test_pool = np.argmax(y_test, axis=1)
##
##    cm = confusion_matrix(y_test_pool, y_pred_pool)
##    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
##    disp.plot(cmap=plt.cm.Blues)
##    plt.title('Confusion Matrix')
##    plt.savefig("xyz.png")
##    plt.close()
##
##    return JSONResponse({"loss_accuracy": results.tolist(),
##                         "confusion_matrix_image": "xyz.png"})

@app.post("/train_model/")
async def train_model(
    uploaded_file: UploadFile = File(...),
    optioncircuit: str = Form(...),
    quantumcircuit: str = Form(...),
    testpercentage: float = Form(...),
    epochnum: int = Form(...),
    batchnum: int = Form(...),
    n_layers: int = Form(None),
    n_qubits: int = Form(None),
    t_qubits: int = Form(None),
    gate: str = Form(None),
    uploaded_file2: UploadFile = File(None)  # 👈 added for user_defined circuit image upload
):
    global session_state

    # Read CSV file
    data = pd.read_csv(uploaded_file.file)
    data = data.interpolate(method='ffill', limit_direction='forward', axis=0)

    # Split features and labels
    y = data.iloc[:, -1]
    numberclass = len(np.unique(y))
    y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
    X = data.iloc[:, :-1]

    # Standardize data
    scaler = StandardScaler()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=testpercentage, random_state=42
    )

    if optioncircuit != "ANN":
        X_train = X_train.values.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.values.reshape((X_test.shape[0], X_test.shape[1], 1))
    else:
        X_train = X_train.values
        X_test = X_test.values

    opt = tf.keras.optimizers.SGD(learning_rate=0.001)

    if optioncircuit == "ANN":
        model = session_state.get("ann_model")
    elif optioncircuit == "CNN":
        model = session_state.get("cnn_model")
    elif optioncircuit == "LSTM":
        model = session_state.get("lstm_model")
    else:
        return {"error": "Invalid optioncircuit"}

    if model is None:
        return {"error": f"{optioncircuit} model not initialized"}

    # Quantum layer selection
    if quantumcircuit == "Basic Entangling":
        from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
        layer = basic_entangling_layer(n_layers, n_qubits)
    elif quantumcircuit == "TTN":
        from quantum_circuits.TTN_layer import TTN_layer
        layer = TTN_layer(t_qubits, gate)
    elif quantumcircuit == "MPS":
        from quantum_circuits.MPS_layer import MPS_layer
        layer = MPS_layer(t_qubits, gate)
    elif quantumcircuit == "user_defined":
        from PIL import Image
        import genai

        # 👇 Added: Handle uploaded quantum circuit image
        if uploaded_file2 is None:
            return {"error": "Please upload an image for user_defined quantum circuit"}

        contents = await uploaded_file2.read()
        image_crkt = Image.open(io.BytesIO(contents))
        image_crkt.save("user_defined_crkt.png")  # optional: save it
        print(f"✅ Image saved as user_defined_crkt.png with size {image_crkt.size}")

        # Original Gemini API logic (unchanged)
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not set!")
        genai.configure(api_key=api_key)
        model2 = genai.GenerativeModel("gemini-1.5-flash")
        prompt = (
            "Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."
            "Requirements:"
            "- Add an AngleEmbedding(new version of pennylane, do not specify) that takes classical inputs."
            "- Implement the provided circuit structure using trainable parameters."
            "- Add measurement: return expval(PauliZ) for each qubit."
            "- Define the correct weight_shapes dictionary."
            "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."
            "- Output only the complete code for the quantum layer, nothing else."
            "complete code should be a part of a function called user_crkt which return qlayer"
            " Only output valid Python code without any markdown formatting or backticks."
        )
        response = model2.generate_content([prompt, uploaded_file2.filename])
        clean_code = response.text.strip()
        if clean_code.startswith("```"):
            clean_code = clean_code.split("```")[1]
            if clean_code.strip().startswith("python"):
                clean_code = clean_code.strip()[6:]
        with open(r"quantum_circuits/user_crkt.py", 'w') as f:
            f.write(clean_code)
        from quantum_circuits.user_crkt import user_crkt
        layer = user_crkt(n_qubits)
    else:
        return {"error": "Invalid quantumcircuit"}

    clayer = tf.keras.layers.Dense(
        units=int(numberclass),
        activation='softmax',
        name='dense_' + str(session_state.get('layer_count', 0))
    )

    model.add(layer)
    model.add(clayer)

    model.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum)

    results = model.evaluate(X_test, y_test)
    y_pred = model.predict(X_test)
    y_pred_pool = np.argmax(y_pred, axis=1)
    y_test_pool = np.argmax(y_test, axis=1)

    cm = confusion_matrix(y_test_pool, y_pred_pool)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.savefig("xyz.png")
    plt.close()

    return JSONResponse({
        "loss_accuracy": results.tolist(),
        "confusion_matrix_image": "xyz.png"
    })

