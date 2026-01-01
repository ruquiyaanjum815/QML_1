# from fastapi import FastAPI, Form
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import JSONResponse
# import tensorflow as tf
# from fastapi import FastAPI, UploadFile, File, Form
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import JSONResponse
# from pydantic import BaseModel
# from tensorflow.keras.models import Sequential

# import pandas as pd
# import numpy as np
# import tensorflow as tf
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# import matplotlib.pyplot as plt
# import os
# app = FastAPI(title="User Defined Hybrid Quantum Models")

# # Allow frontend (React) to connect
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # For local React testing
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# MODEL_MAP = {
#     "ANN": "ann.h5",
#     "CNN": "cnn.h5",
#     "LSTM": "lstm.h5"
# }
# MODEL_PATH = "ann.h5"
# session_state = {
#     "layer_count": 0,
#     "model_initialized": False,
#     "selected_nn": None,
#     "selected_qn": None,
# }

# #session_state = {"model_initialized": False, "layer_count": 0}

# # ----------------------- Helper Function -----------------------
# def create_and_compile_model(input_features):
#     """Creates a minimal compiled ANN model"""
#     model = Sequential()
#     model.add(tf.keras.Input(shape=(input_features,), name="input"))
#     model.add(Dense(8, activation="relu", name="dense_0"))
#     model.add(Dropout(0.2, name="dropout_0"))
#     model.add(Dense(1, activation="sigmoid", name="output"))  # single output

#     # ✅ COMPILE here to avoid "No training config found"
#     model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
#     return model

# @app.post("/initialize_model/")
# async def initialize_model(
#     num_feature: int = Form(...),
#     neural_network: str = Form(...),
#     quantum_network: str = Form(...),
# ):
#     """
#     Initialize model based on selected classical and quantum network types.
#     Currently supports ANN classical network.
#     """
#     try:
#         session_state["selected_nn"] = neural_network
#         session_state["selected_qn"] = quantum_network

#         if neural_network == "ANN":
#             ann = tf.keras.models.Sequential()
#             ann.add(tf.keras.Input(shape=(num_feature,), name='input_' + str(session_state["layer_count"])))
#             ann.save(MODEL_PATH)
#             session_state["model_initialized"] = True
#             session_state["layer_count"] = 0
#             return {
#                 "message": f"ANN model initialized successfully with {num_feature} features.",
#                 "neural_network": neural_network,
#                 "quantum_network": quantum_network,
#             }
#         else:
#             return {
#                 "message": f"{neural_network} selected — model setup not yet implemented."
#             }

#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)


# @app.post("/add_layer/")
# async def add_layer(
#     selectlayers: str = Form(...),
#     hiddennode: int = Form(0),
#     activ: str = Form("relu"),
#     dropout: float = Form(0.2),
# ):
#     """Add layer (Dense/Dropout) to the existing ANN model."""
#     try:
#         ann = tf.keras.models.load_model(MODEL_PATH)

#         if selectlayers == "dense":
#             layer = tf.keras.layers.Dense(
#                 units=int(hiddennode),
#                 activation=activ,
#                 name="dense_" + str(session_state["layer_count"]),
#             )
#         elif selectlayers == "dropout":
#             layer = tf.keras.layers.Dropout(
#                 rate=dropout,
#                 name="dropout_" + str(session_state["layer_count"]),
#             )
#         else:
#             return JSONResponse(content={"error": "Invalid layer type"}, status_code=400)

#         ann.add(layer)
#         session_state["layer_count"] += 1
#         ann.save(MODEL_PATH)

#         summary_lines = []
#         ann.summary(print_fn=lambda x: summary_lines.append(x))
#         return {"message": "Layer added successfully", "summary": "\n".join(summary_lines)}

#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)



# @app.post("/clear_model/")
# async def clear_model(num_feature: int = Form(...)):
#     """Reset model and clear all layers."""
#     try:
#         if num_feature <= 0:
#             return JSONResponse(content={"error": "num_feature must be > 0"}, status_code=400)

#         # Create minimal ANN model
#         ann = tf.keras.models.Sequential()
#         ann.add(tf.keras.Input(shape=(num_feature,), name="input_layer"))
#         ann.add(tf.keras.layers.Dense(8, activation="relu", name="dense_0"))
#         ann.add(tf.keras.layers.Dropout(0.2, name="dropout_0"))

#         # Compile immediately (critical step)
#         ann.compile(optimizer="adam", loss="mse", metrics=["mae"])

#         # Save and reset state
#         ann.save(MODEL_PATH)
#         session_state["layer_count"] = 0
#         session_state["model_initialized"] = True

#         return {"message": "Model cleared successfully and reset to default"}

#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)


# @app.post("/train_model/")
# async def train_model(
#     csv_file: UploadFile = File(...),
#     quantum_image: UploadFile = File(None),
#     neuralNetwork: str = Form(...),
#     quantumNetwork: str = Form(...),
#     n_layers: int = Form(None),
#     n_qubits: int = Form(None),
#     t_qubits: int = Form(None),
#     gate: str = Form(None),
#     epochnum: int = Form(...),
#     batchnum: int = Form(...),
#     testpercentage: float = Form(...)
# ):
#     try:
#         if not os.path.exists(MODEL_PATH):
#             return JSONResponse(content={"error": "Model not found"}, status_code=400)

#         model = tf.keras.models.load_model(MODEL_PATH)

#         # Dummy data for testing
#         X_train = np.random.rand(100, model.input_shape[1])
#         y_train = np.random.randint(0, 2, 100)

#         history = model.fit(X_train, y_train, epochs=5, batch_size=8, verbose=1)
#         model.save(MODEL_PATH)

#         return {"message": "Training completed successfully", "final_accuracy": float(history.history['accuracy'][-1])}
#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)


# ##    try:
# ##        # --- Load CSV ---
# ##        data = pd.read_csv(csv_file.file)
# ##        data.ffill(axis=0, inplace=True)
# ##        y = data.iloc[:, -1]
# ##        numberclass = len(np.unique(y))
# ##        y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
# ##        X = data.iloc[:, :-1]
# ##
# ##        # --- Standardize ---
# ##        scaler = StandardScaler()
# ##        X_train, X_test, y_train, y_test = train_test_split(
# ##            X, y, test_size=testpercentage, random_state=42
# ##        )
# ##        X_train = scaler.fit_transform(X_train)
# ##        X_test = scaler.transform(X_test)
# ##
# ##        if neuralNetwork != "ANN":
# ##            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
# ##            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
# ##
# ##        # --- Load classical model ---
# ####        ann_loaded = tf.keras.models.load_model(MODEL_MAP[neuralNetwork])
# ####        model_seq = Sequential()
# ####        for layer in ann_loaded.layers:
# ####            model_seq.add(layer)
# ##        model_seq = tf.keras.models.load_model(MODEL_MAP[neuralNetwork])
# ##
# ##        opt = tf.keras.optimizers.SGD(learning_rate=0.001)
# ##
# ##        # --- Quantum layer ---
# ##        if quantumNetwork == "Basic Entangling":
# ##            from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
# ##            qlayer = basic_entangling_layer(n_layers, n_qubits)
# ##
# ##        elif quantumNetwork == "TTN":
# ##            from quantum_circuits.TTN_layer import TTN_layer
# ##            qlayer = TTN_layer(t_qubits, gate)
# ##
# ##        elif quantumNetwork == "MPS":
# ##            from quantum_circuits.MPS_layer import MPS_layer
# ##            qlayer = MPS_layer(t_qubits, gate)
# ##
# ##        elif quantumNetwork == "user_defined":
# ##            if quantum_image is None:
# ##                return JSONResponse(
# ##                    content={"error": "Quantum image is required for user_defined"},
# ##                    status_code=400
# ##                )
# ##
# ##            api_key = os.getenv("GOOGLE_API_KEY")
# ##            if not api_key:
# ##                return JSONResponse(
# ##                    content={"error": "GOOGLE_API_KEY not set"}, status_code=500
# ##                )
# ##
# ##            genai.configure(api_key=api_key)
# ##            model2 = genai.GenerativeModel("gemini-1.5-flash")
# ##            image_crkt = Image.open(quantum_image.file)
# ##
# ##            prompt = (
# ##                "Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."
# ##                "Requirements:"
# ##                "- Add an AngleEmbedding(new version of pennylane, do not specify) that takes classical inputs."
# ##                "- Implement the provided circuit structure using trainable parameters."
# ##                "- Add measurement: return expval(PauliZ) for each qubit."
# ##                "- Define the correct weight_shapes dictionary."
# ##                "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."
# ##                "- Output only the complete code for the quantum layer, nothing else."
# ##                "complete code should be a part of a function called user_crkt which returns qlayer"
# ##                " Only output valid Python code without any markdown formatting or backticks."
# ##            )
# ##
# ##            response = model2.generate_content([prompt, image_crkt])
# ##            clean_code = response.text
# ##            if clean_code.startswith("```"):
# ##                clean_code = clean_code.split("```")[1]
# ##                if clean_code.strip().startswith("python"):
# ##                    clean_code = clean_code.strip()[6:]
# ##                clean_code = clean_code.strip()
# ##
# ##            with open("quantum_circuits/user_crkt.py", "w") as f:
# ##                f.write(clean_code)
# ##
# ##            try:
# ##                from quantum_circuits.user_crkt import user_crkt
# ##                qlayer = user_crkt(n_qubits)
# ##            except Exception as e:
# ##                return JSONResponse(
# ##                    content={"error": f"Quantum layer generation failed: {str(e)}"},
# ##                    status_code=500
# ##                )
# ##
# ##        # --- Add quantum + final layer ---
# ##        model_seq.add(qlayer)
# ##        clayer = tf.keras.layers.Dense(units=int(numberclass), activation="softmax", name="clayer_final")
# ##        model_seq.add(clayer)
# ##
# ##        # --- Compile & train ---
# ##        model_seq.compile(opt, loss="categorical_crossentropy", metrics=["accuracy"])
# ##        model_seq.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum)
# ##
# ##        # --- Evaluate ---
# ##        results = model_seq.evaluate(X_test, y_test)
# ##        y_pred = model_seq.predict(X_test)
# ##        y_pred_pool = np.argmax(y_pred, axis=1)
# ##        y_test_pool = np.argmax(y_test, axis=1)
# ##
# ##        cm = confusion_matrix(y_test_pool, y_pred_pool)
# ##        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
# ##        disp.plot(cmap=plt.cm.Blues)
# ##        plt.title("Confusion Matrix")
# ##        plt.savefig("xyz.png")
# ##        plt.close()
# ##
# ##        return {"loss_accuracy": results, "confusion_matrix_path": "xyz.png"}
# ##
# ##    except Exception as e:
# ##        return JSONResponse(content={"error": str(e)}, status_code=500)





    
#     ##@app.post("/clear_model/")
# ##async def clear_model(num_feature: int = Form(...)):
# ##    """Reset model and clear all layers."""
# ##    try:
# ##        ann = tf.keras.models.Sequential()
# ##        ann.add(tf.keras.Input(shape=(num_feature,)))
# ##        ann.save(MODEL_PATH)
# ##
# ##        session_state["layer_count"] = 0
# ##        session_state["model_initialized"] = True
# ##
# ##        return {"message": "Model cleared successfully"}
# ##
# ##    except Exception as e:
# ##        return JSONResponse(content={"error": str(e)}, status_code=500)
# ##
import React, { useState, useRef } from "react";
import axios from "axios";
import "./App.css";

function App() {
const fileInputRef = useRef(null);
const [activeTab, setActiveTab] = useState("design");
const [numFeature, setNumFeature] = useState(4);
const [neuralNetwork, setNeuralNetwork] = useState("ANN");
const [quantumNetwork, setQuantumNetwork] = useState("Basic Entangling");
const [selectLayer, setSelectLayer] = useState("dense");
const [hiddenNode, setHiddenNode] = useState(8);
const [activation, setActivation] = useState("relu");
const [dropout, setDropout] = useState(0.2);
const [numFilter, setNumFilter] = useState(16);
const [kSize, setKsize] = useState(3);
const [maxPoolsize, setMaxpoolsize] = useState(2);
const [numNode, setNumnode] = useState(10);
const [rSequence, setRsequence] = useState("False");
const [summary, setSummary] = useState("");
const [csvFile, setCsvFile] = useState(null);
const [quantumImage, setQuantumImage] = useState(null);
const [nLayers, setNLayers] = useState(2);
const [nQubits, setNQubits] = useState("");
const [tQubits, setTQubits] = useState("");
const [gate, setGate] = useState("");
const [epochNum, setEpochNum] = useState(5);
const [batchNum, setBatchNum] = useState(32);
const [testPercentage, setTestPercentage] = useState(0.2);
const [lossAcc, setLossAcc] = useState(null);
const [cmPath, setCmPath] = useState("");
const [loading, setLoading] = useState(false);
const [trainingHistory, setTrainingHistory] = useState([]);
const [circuitPreview, setCircuitPreview] = useState(null);
const [modelLayers, setModelLayers] = useState([]);
const [trainingProgress, setTrainingProgress] = useState(0);
const [modelInitialized, setModelInitialized] = useState(false);
const [circuitPlot, setCircuitPlot] = useState(null);
const [plotLoading, setPlotLoading] = useState(false);
const [trainingResults, setTrainingResults] = useState(null);
const [errors, setErrors] = useState({});

const backendURL = "http://127.0.0.1:8000";

// Enhanced Error Handler with SIMPLE MESSAGES
const handleError = (error, context) => {
console.error(`Error in ${context}:`, error);

let errorMessage = "An unexpected error occurred";

if (error.response) {
// Convert technical backend errors to simple user-friendly messages
const backendError = error.response.data?.message || error.response.data?.error || '';

if (backendError.includes('incompatible with the layer') || backendError.includes('expected min_ndim')) {
errorMessage = "Layer configuration error: Please check your layer types and order. CNN layers need proper input dimensions.";
} else if (backendError.includes('conv') && backendError.includes('ndim')) {
errorMessage = "CNN Layer Error: Convolutional layers require proper input shape. Add a Flatten layer before Dense layers.";
} else if (backendError.includes('shape') || backendError.includes('dimension')) {
errorMessage = "Model Architecture Error: Layer dimensions don't match. Please review your layer configuration.";
} else if (backendError.includes('quantum') || backendError.includes('circuit')) {
errorMessage = "Quantum Circuit Error: Please check your quantum parameters and try again.";
} else if (backendError.includes('csv') || backendError.includes('data')) {
errorMessage = "Data Error: Please check your CSV file format and content.";
} else {
errorMessage = backendError || `Server error: ${error.response.status}`;
}
} else if (error.request) {
errorMessage = "Network error: Unable to connect to server. Please check if the backend is running.";
} else {
errorMessage = error.message || "An unexpected error occurred";
}

// Make error message more user-friendly
errorMessage = errorMessage.replace(/layer ".*?"/g, 'model layer');
errorMessage = errorMessage.replace(/expected min_ndim=.*?found ndim=.*?Full shape received:.*/g, 'layer dimension mismatch');
errorMessage = errorMessage.replace(/incompatible with the layer/g, 'configuration issue');

setErrors(prev => ({
...prev,
[context]: errorMessage
}));

showNotification(`Error: ${errorMessage}`, "error");

return errorMessage;
};

// Clear specific error
const clearError = (context) => {
setErrors(prev => {
const newErrors = { ...prev };
delete newErrors[context];
return newErrors;
});
};

// Validation functions
const validateModelInitialization = () => {
const newErrors = {};

if (!numFeature || numFeature < 1) {
newErrors.numFeature = "Number of features must be at least 1";
}

if (!neuralNetwork) {
newErrors.neuralNetwork = "Neural network type is required";
}

if (!quantumNetwork) {
newErrors.quantumNetwork = "Quantum network type is required";
}

setErrors(newErrors);
return Object.keys(newErrors).length === 0;
};

const validateLayerAddition = () => {
if (!modelInitialized) {
showNotification("Please initialize model first", "warning");
return false;
}

const newErrors = {};

if (selectLayer === "dense" && (!hiddenNode || hiddenNode < 1)) {
newErrors.hiddenNode = "Number of neurons must be at least 1";
}

if (selectLayer === "conv" && (!numFilter || numFilter < 1)) {
newErrors.numFilter = "Number of filters must be at least 1";
}

if (selectLayer === "conv" && (!kSize || kSize < 1)) {
newErrors.kSize = "Kernel size must be at least 1";
}

if (selectLayer === "lstm" && (!numNode || numNode < 1)) {
newErrors.numNode = "Number of nodes must be at least 1";
}

if (selectLayer === "dropout" && (dropout < 0 || dropout > 1)) {
newErrors.dropout = "Dropout rate must be between 0 and 1";
}

setErrors(newErrors);
return Object.keys(newErrors).length === 0;
};

// COMPREHENSIVE Quantum Circuit Plot Generation Validation
const validateCircuitPlotGeneration = () => {
if (!modelInitialized) {
showNotification("Please initialize model first", "warning");
return false;
}

const newErrors = {};

if (quantumNetwork === "Basic Entangling") {
if (!nLayers || nLayers < 1) {
newErrors.nLayers = "Number of layers must be at least 1 for Basic Entangling";
}
if (!nQubits || nQubits < 1) {
newErrors.nQubits = "Number of qubits must be at least 1 for Basic Entangling";
}
if (!gate) {
newErrors.gate = "Gate type is required for Basic Entangling";
}
}

else if (quantumNetwork === "Strong Entangling") {
if (!nLayers || nLayers < 1) {
newErrors.nLayers = "Number of layers must be at least 1 for Strong Entangling";
}
if (!nQubits || nQubits < 1) {
newErrors.nQubits = "Number of qubits must be at least 1 for Strong Entangling";
}
}

else if (quantumNetwork === "TTN") {
if (!tQubits || tQubits < 1) {
newErrors.tQubits = "Target qubits must be at least 1 for TTN";
}
if (!gate) {
newErrors.gate = "Gate type is required for TTN";
}
}

else if (quantumNetwork === "MPS") {
if (!tQubits || tQubits < 1) {
newErrors.tQubits = "Target qubits must be at least 1 for MPS";
}
if (!gate) {
newErrors.gate = "Gate type is required for MPS";
}
}

else if (quantumNetwork === "user_defined") {
if (!nQubits || nQubits < 1) {
newErrors.nQubits = "Number of qubits must be specified for custom circuits";
}
if (!quantumImage) {
newErrors.quantumImage = "Custom circuit design is required for user-defined circuits";
}
}

setErrors(newErrors);
return Object.keys(newErrors).length === 0;
};

// COMPREHENSIVE Training Validation
const validateTraining = () => {
const newErrors = {};

if (!modelInitialized) {
showNotification("Please initialize model first", "warning");
return false;
}

if (!csvFile) {
newErrors.csvFile = "Training dataset is required";
}

if (!epochNum || epochNum < 1) {
newErrors.epochNum = "Number of epochs must be at least 1";
}

if (!batchNum || batchNum < 1) {
newErrors.batchNum = "Batch size must be at least 1";
}

if (!testPercentage || testPercentage < 0.1 || testPercentage > 0.5) {
newErrors.testPercentage = "Test split ratio must be between 0.1 and 0.5";
}

// Quantum-specific training validation
if (quantumNetwork === "Basic Entangling") {
if (!nLayers || nLayers < 1) {
newErrors.nLayers = "Number of layers required for Basic Entangling training";
}
if (!nQubits || nQubits < 1) {
newErrors.nQubits = "Number of qubits required for Basic Entangling training";
}
if (!gate) {
newErrors.gate = "Gate type required for Basic Entangling training";
}
}

else if (quantumNetwork === "Strong Entangling") {
if (!nLayers || nLayers < 1) {
newErrors.nLayers = "Number of layers required for Strong Entangling training";
}
if (!nQubits || nQubits < 1) {
newErrors.nQubits = "Number of qubits required for Strong Entangling training";
}
}

else if (quantumNetwork === "TTN") {
if (!tQubits || tQubits < 1) {
newErrors.tQubits = "Target qubits required for TTN training";
}
if (!gate) {
newErrors.gate = "Gate type required for TTN training";
}
}

else if (quantumNetwork === "MPS") {
if (!tQubits || tQubits < 1) {
newErrors.tQubits = "Target qubits required for MPS training";
}
if (!gate) {
newErrors.gate = "Gate type required for MPS training";
}
}

else if (quantumNetwork === "user_defined") {
if (!nQubits || nQubits < 1) {
newErrors.nQubits = "Number of qubits required for custom circuit training";
}
if (!quantumImage) {
newErrors.quantumImage = "Custom circuit design required for training";
}
}

setErrors(newErrors);
return Object.keys(newErrors).length === 0;
};

// Initialize model
const initializeModel = async () => {
try {
clearError("initializeModel");

if (!validateModelInitialization()) {
return false;
}

setLoading(true);
const formData = new FormData();
formData.append("num_feature", numFeature);
formData.append("neural_network", neuralNetwork);
formData.append("quantum_network", quantumNetwork);

const res = await axios.post(`${backendURL}/initialize_model/`, formData, {
timeout: 30000,
});

const message = res.data.message;
setModelInitialized(true);
showNotification(message || "Model initialized successfully!", "success");
return true;
} catch (error) {
handleError(error, "initializeModel");
return false;
} finally {
setLoading(false);
}
};

// Add layer
const addLayer = async () => {
try {
clearError("addLayer");

if (!validateLayerAddition()) {
return;
}

if (!modelInitialized) {
const initialized = await initializeModel();
if (!initialized) {
return;
}
}

setLoading(true);
const formData = new FormData();
formData.append("neural_network", neuralNetwork);
formData.append("selectlayers", selectLayer);
formData.append("hiddennode", hiddenNode);
formData.append("activ", activation);
formData.append("dropout", dropout);
formData.append("numberfilter", numFilter);
formData.append("k_size", kSize);
formData.append("max_pool_size", maxPoolsize);
formData.append("numnode", numNode);
formData.append("r_sequence", rSequence);

const res = await axios.post(`${backendURL}/add_layer/`, formData, {
timeout: 30000,
});

setSummary(res.data.summary || res.data.message);

const newLayer = {
type: selectLayer,
config: {
hiddenNode,
activation,
dropout,
numFilter,
kSize,
maxPoolsize,
numNode,
rSequence
}
};
setModelLayers([...modelLayers, newLayer]);

showNotification("Layer added successfully!", "success");
} catch (error) {
handleError(error, "addLayer");
} finally {
setLoading(false);
}
};

// Generate Circuit Plot
const generateCircuitPlot = async () => {
try {
clearError("generateCircuitPlot");

if (!modelInitialized) {
showNotification("Please initialize model first", "warning");
return;
}

if (quantumNetwork === "Basic Entangling" && (!nLayers || !nQubits || !gate)) {
showNotification("Please provide Number of Layers, Number of Qubits, and Gate Type for Basic Entangling", "warning");
return;
}

if (quantumNetwork === "Strong Entangling" && (!nLayers || !nQubits)) {
showNotification("Please provide Number of Layers and Number of Qubits for Strong Entangling", "warning");
return;
}

if (quantumNetwork === "TTN" && (!tQubits || !gate)) {
showNotification("Please provide Target Qubits and Gate Type for TTN", "warning");
return;
}

if (quantumNetwork === "MPS" && (!tQubits || !gate)) {
showNotification("Please provide Target Qubits and Gate Type for MPS", "warning");
return;
}

if (quantumNetwork === "user_defined" && (!nQubits || !quantumImage)) {
showNotification("Please provide Number of Qubits and upload Custom Circuit Design for User Defined circuit", "warning");
return;
}

if (!validateCircuitPlotGeneration()) {
return;
}

setPlotLoading(true);

const formData = new FormData();
if (quantumNetwork === "user_defined" && quantumImage) {
formData.append("quantum_image", quantumImage);
}
formData.append("quantumNetwork", quantumNetwork);
formData.append("n_layers", nLayers);
formData.append("n_qubits", nQubits);
formData.append("t_qubits", tQubits || 8);
formData.append("gate", gate || "RX");

const res = await axios.post(`${backendURL}/generate_circuit_plot/`, formData, {
timeout: 45000,
});

if (res.data.image) {
const imageSrc = `data:image/png;base64,${res.data.image}`;
setCircuitPlot(imageSrc);
showNotification("Quantum circuit plot generated successfully!", "success");
} else {
showNotification(res.data.message || "No circuit plot received", "warning");
}
} catch (error) {
handleError(error, "generateCircuitPlot");
} finally {
setPlotLoading(false);
}
};

// Download Circuit Plot
const downloadCircuitPlot = () => {
if (!circuitPlot) {
showNotification("No circuit plot available to download", "warning");
return;
}

try {
const link = document.createElement('a');
link.href = circuitPlot;
link.download = `quantum-circuit-${quantumNetwork}-${new Date().getTime()}.png`;
document.body.appendChild(link);
link.click();
document.body.removeChild(link);
showNotification("Circuit plot downloaded successfully!", "success");
} catch (error) {
handleError(error, "downloadCircuitPlot");
showNotification("Failed to download circuit plot", "error");
}
};

// Clear model
const clearModel = async () => {
try {
clearError("clearModel");

setLoading(true);
const formData = new FormData();
formData.append("num_feature", numFeature);
formData.append("neuralNetwork", neuralNetwork);

await axios.post(`${backendURL}/clear_model/`, formData, {
timeout: 15000,
});

// Reset all states
if (fileInputRef.current) fileInputRef.current.value = null;
setCsvFile(null);
setNumFeature(4);
setNeuralNetwork("ANN");
setQuantumNetwork("Basic Entangling");
setSelectLayer("dense");
setHiddenNode(8);
setActivation("relu");
setDropout(0.2);
setKsize(3);
setMaxpoolsize(2);
setNumnode(10);
setRsequence("False");
setSummary("");
setNLayers(2);
setNQubits("");
setEpochNum(5);
setBatchNum(32);
setTestPercentage(0.2);
setLossAcc(null);
setCmPath("");
setTQubits("");
setGate("");
setQuantumImage(null);
setModelLayers([]);
setCircuitPreview(null);
setModelInitialized(false);
setCircuitPlot(null);
setTrainingResults(null);
setErrors({});

showNotification("Model cleared successfully!", "success");
} catch (error) {
handleError(error, "clearModel");
} finally {
setLoading(false);
}
};

// Train model
const handleTrain = async () => {
try {
clearError("handleTrain");

if (!modelInitialized) {
showNotification("Please initialize model first", "warning");
return;
}

if (!csvFile) {
showNotification("Please upload a CSV file before training!", "warning");
return;
}

if (quantumNetwork === "Basic Entangling" && (!nLayers || !nQubits || !gate)) {
showNotification("Please provide Number of Layers, Number of Qubits, and Gate Type for Basic Entangling training", "warning");
return;
}

if (quantumNetwork === "Strong Entangling" && (!nLayers || !nQubits)) {
showNotification("Please provide Number of Layers and Number of Qubits for Strong Entangling training", "warning");
return;
}

if (quantumNetwork === "TTN" && (!tQubits || !gate)) {
showNotification("Please provide Target Qubits and Gate Type for TTN training", "warning");
return;
}

if (quantumNetwork === "MPS" && (!tQubits || !gate)) {
showNotification("Please provide Target Qubits and Gate Type for MPS training", "warning");
return;
}

if (quantumNetwork === "user_defined" && (!nQubits || !quantumImage)) {
showNotification("Please provide Number of Qubits and upload Custom Circuit Design for User Defined training", "warning");
return;
}

if (!validateTraining()) {
return;
}

setLoading(true);
setTrainingProgress(0);

const progressInterval = setInterval(() => {
setTrainingProgress(prev => {
if (prev >= 90) {
clearInterval(progressInterval);
return prev;
}
return prev + 10;
});
}, 1000);

const formData = new FormData();
formData.append("csv_file", csvFile);

if (quantumNetwork === "user_defined" && quantumImage) {
formData.append("quantum_image", quantumImage);
}

formData.append("neuralNetwork", neuralNetwork);
formData.append("quantumNetwork", quantumNetwork);
formData.append("n_layers", nLayers);
formData.append("n_qubits", nQubits);
formData.append("t_qubits", tQubits || 8);
formData.append("gate", gate || "RX");
formData.append("epochnum", epochNum);
formData.append("batchnum", batchNum);
formData.append("testpercentage", testPercentage);

const res = await axios.post(`${backendURL}/train_model/`, formData, {
timeout: 300000,
});

clearInterval(progressInterval);
setTrainingProgress(100);

setLossAcc(res.data.lossAcc);
setCmPath(`${backendURL}/${res.data.cmPath}?t=${new Date().getTime()}`);

const lossMatch = res.data.lossAcc?.match(/Loss: ([\d.]+)/);
const accuracyMatch = res.data.lossAcc?.match(/Accuracy: ([\d.]+)/);

setTrainingResults({
loss: lossMatch ? parseFloat(lossMatch[1]) : null,
accuracy: accuracyMatch ? parseFloat(accuracyMatch[1]) : null,
lossAcc: res.data.lossAcc,
cmPath: `${backendURL}/${res.data.cmPath}?t=${new Date().getTime()}`
});

if (res.data.circuitPlot) {
setCircuitPlot(`data:image/png;base64,${res.data.circuitPlot}`);
}

const trainingRecord = {
id: Date.now(),
timestamp: new Date().toLocaleString(),
network: neuralNetwork,
quantum: quantumNetwork,
accuracy: accuracyMatch ? (accuracyMatch[1] * 100).toFixed(2) + '%' : 'N/A',
loss: lossMatch ? lossMatch[1] : 'N/A',
status: 'completed'
};
setTrainingHistory([trainingRecord, ...trainingHistory.slice(0, 9)]);

setTimeout(() => {
setLoading(false);
setTrainingProgress(0);
}, 1000);

showNotification("Training completed successfully!", "success");
} catch (error) {
handleError(error, "handleTrain");
setLoading(false);
setTrainingProgress(0);
}
};

// Enhanced Notification system
const showNotification = (message, type = "info") => {
const existingNotifications = document.querySelectorAll('.notification');
existingNotifications.forEach(notification => {
if (document.body.contains(notification)) {
document.body.removeChild(notification);
}
});

const notification = document.createElement("div");
notification.className = `notification ${type}`;
notification.innerHTML = `
<span class="notification-icon">${type === 'success' ? '✓' : type === 'error' ? '✗' : type === 'warning' ? '⚠' : 'ℹ'}</span>
<span>${message}</span>
`;

document.body.appendChild(notification);

setTimeout(() => {
notification.classList.add('show');
}, 100);

setTimeout(() => {
notification.classList.remove('show');
setTimeout(() => {
if (document.body.contains(notification)) {
document.body.removeChild(notification);
}
}, 300);
}, 5000);
};

// Circuit preview handler
const handleCircuitUpload = (e) => {
try {
clearError("quantumImage");
const file = e.target.files[0];
if (file) {
const validTypes = ['image/jpeg', 'image/png', 'image/gif', 'application/octet-stream'];
if (!validTypes.includes(file.type) && !file.name.match(/\.(qasm|qiskit)$/i)) {
setErrors(prev => ({
...prev,
quantumImage: "Please upload a valid image file (JPEG, PNG, GIF) or quantum circuit file (QASM, Qiskit)"
}));
return;
}

if (file.size > 10 * 1024 * 1024) {
setErrors(prev => ({
...prev,
quantumImage: "File size must be less than 10MB"
}));
return;
}

setQuantumImage(file);
const reader = new FileReader();
reader.onload = (e) => setCircuitPreview(e.target.result);
reader.onerror = () => {
setErrors(prev => ({
...prev,
quantumImage: "Failed to read the file"
}));
};
reader.readAsDataURL(file);
}
} catch (error) {
handleError(error, "handleCircuitUpload");
}
};

// CSV file handler
const handleCsvUpload = (e) => {
try {
clearError("csvFile");
const file = e.target.files[0];
if (file) {
if (!file.name.match(/\.(csv)$/i)) {
setErrors(prev => ({
...prev,
csvFile: "Please upload a valid CSV file"
}));
return;
}

if (file.size > 50 * 1024 * 1024) {
setErrors(prev => ({
...prev,
csvFile: "File size must be less than 50MB"
}));
return;
}

setCsvFile(file);
}
} catch (error) {
handleError(error, "handleCsvUpload");
}
};

// Error display component
const ErrorMessage = ({ error, field }) => {
if (!error) return null;

return (
<div className={`error-message ${field ? 'field-error' : 'global-error'}`}>
<span className="error-icon">⚠</span>
<span className="error-text">{error}</span>
</div>
);
};

return (
<div className="app-container">
<header className="header">
<div className="header-content">
<div className="logo">
<div className="quantum-logo">⚛️</div>
<div className="logo-text">
<h1>CDAC QuantumML Studio</h1>
<span className="logo-subtitle">Hybrid Quantum-Classical Neural Networks</span>
</div>
</div>
<div className="header-actions">
<button
className="btn btn-outline"
onClick={initializeModel}
disabled={loading}
>
{loading ? <div className="spinner small"></div> : "Initialize Model"}
</button>
<button
className="btn btn-danger"
onClick={clearModel}
disabled={loading}
>
Clear All
</button>
</div>
</div>
</header>

{errors.global && (
<div className="global-error-banner">
<div className="error-banner-content">
<span className="error-banner-icon">⚠</span>
<span className="error-banner-text">{errors.global}</span>
<button
className="error-banner-close"
onClick={() => clearError("global")}
>
×
</button>
</div>
</div>
)}

<div className="main-layout">
<nav className="top-nav">
<div className="nav-items">
<button
className={`nav-item ${activeTab === "design" ? "active" : ""}`}
onClick={() => setActiveTab("design")}
>
<span className="nav-icon">🏗️</span>
Architecture Design
</button>
<button
className={`nav-item ${activeTab === "train" ? "active" : ""}`}
onClick={() => setActiveTab("train")}
>
<span className="nav-icon">🚀</span>
Model Training
</button>
<button
className={`nav-item ${activeTab === "results" ? "active" : ""}`}
onClick={() => setActiveTab("results")}
>
<span className="nav-icon">📊</span>
Results & Analysis
</button>
</div>
</nav>

<main className="main-content">
{activeTab === "design" && (
<div className="design-container">
<div className="config-panel">
<div className="panel-section">
<h3 className="section-title">Classical Configuration</h3>
<div className="form-grid">
<div className="form-group">
<label className="form-label">Classical Network</label>
<select
className={`form-select ${errors.neuralNetwork ? 'error' : ''}`}
value={neuralNetwork}
onChange={(e) => {
setNeuralNetwork(e.target.value);
clearError("neuralNetwork");
}}
>
<option value="ANN">ANN</option>
<option value="CNN">CNN</option>
<option value="LSTM">LSTM</option>
</select>
<ErrorMessage error={errors.neuralNetwork} />
</div>

<div className="form-group">
<label className="form-label">Input Features</label>
<input
className={`form-input ${errors.numFeature ? 'error' : ''}`}
type="number"
value={numFeature}
onChange={(e) => {
setNumFeature(Number(e.target.value));
clearError("numFeature");
}}
min="1"
placeholder="Number of input features"
/>
<ErrorMessage error={errors.numFeature} />
</div>

<div className="form-group">
<label className="form-label">Layer Type</label>
<select className="form-select" value={selectLayer} onChange={(e) => setSelectLayer(e.target.value)}>
{neuralNetwork === "ANN" && (
<>
<option value="dense">Dense Layer</option>
<option value="dropout">Dropout Layer</option>
</>
)}
{neuralNetwork === "CNN" && (
<>
<option value="conv">Convolutional Layer</option>
<option value="Max_pooling">Max Pooling</option>
<option value="dense">Dense Layer</option>
<option value="dropout">Dropout Layer</option>
<option value="flatten">Flatten Layer</option>
</>
)}
{neuralNetwork === "LSTM" && (
<>
<option value="lstm">LSTM Layer</option>
<option value="flatten">Flatten Layer</option>
<option value="dense">Dense Layer</option>
<option value="dropout">Dropout Layer</option>
</>
)}
</select>
</div>

{selectLayer === "dense" && (
<>
<div className="form-group">
<label className="form-label">Units *</label>
<input
className={`form-input ${errors.hiddenNode ? 'error' : ''}`}
type="number"
value={hiddenNode}
onChange={(e) => {
setHiddenNode(Number(e.target.value));
clearError("hiddenNode");
}}
min="1"
placeholder="Number of neurons"
required
/>
<ErrorMessage error={errors.hiddenNode} />
</div>
<div className="form-group">
<label className="form-label">Activation Function</label>
<select className="form-select" value={activation} onChange={(e) => setActivation(e.target.value)}>
<option value="relu">ReLU</option>
<option value="sigmoid">Sigmoid</option>
<option value="tanh">Tanh</option>
<option value="softmax">Softmax</option>
</select>
</div>
</>
)}
{selectLayer === "conv" && (
<>
<div className="form-group">
<label className="form-label">Number of Filters *</label>
<input
className={`form-input ${errors.numFilter ? 'error' : ''}`}
type="number"
value={numFilter}
onChange={(e) => {
setNumFilter(Number(e.target.value));
clearError("numFilter");
}}
min="1"
placeholder="Number of filters"
required
/>
<ErrorMessage error={errors.numFilter} />
</div>
<div className="form-group">
<label className="form-label">Kernel Size *</label>
<input
className={`form-input ${errors.kSize ? 'error' : ''}`}
type="number"
value={kSize}
onChange={(e) => {
setKsize(Number(e.target.value));
clearError("kSize");
}}
min="1"
placeholder="Kernel size"
required
/>
<ErrorMessage error={errors.kSize} />
</div>
<div className="form-group">
<label className="form-label">Activation Function</label>
<select className="form-select" value={activation} onChange={(e) => setActivation(e.target.value)}>
<option value="relu">ReLU</option>
<option value="sigmoid">Sigmoid</option>
<option value="tanh">Tanh</option>
<option value="softmax">Softmax</option>
</select>
</div>
</>
)}

{selectLayer === "lstm" && (
<>
<div className="form-group">
<label className="form-label">Number of Nodes *</label>
<input
className={`form-input ${errors.numNode ? 'error' : ''}`}
type="number"
value={numNode}
onChange={(e) => {
setNumnode(Number(e.target.value));
clearError("numNode");
}}
min="1"
placeholder="Number of nodes"
required
/>
<ErrorMessage error={errors.numNode} />
</div>

<div className="form-group">
<label className="form-label">Return Sequence</label>
<select className="form-select" value={rSequence} onChange={(e) => setRsequence(e.target.value)}>
<option value="False">False</option>
<option value="True">True</option>
</select>
</div>
<div className="form-group">
<label className="form-label">Activation Function</label>
<select className="form-select" value={activation} onChange={(e) => setActivation(e.target.value)}>
<option value="relu">ReLU</option>
<option value="sigmoid">Sigmoid</option>
<option value="tanh">Tanh</option>
<option value="softmax">Softmax</option>
</select>
</div>
</>
)}

{selectLayer === "Max_pooling" && (
<>
<div className="form-group">
<label className="form-label">Max Pooling Size</label>
<input
className="form-input"
type="number"
value={maxPoolsize}
onChange={(e) => setMaxpoolsize(Number(e.target.value))}
min="1"
placeholder="Max pooling size"
/>
</div>
</>
)}

{selectLayer === "dropout" && (
<div className="form-group">
<label className="form-label">Dropout Rate *</label>
<input
className={`form-input ${errors.dropout ? 'error' : ''}`}
type="number"
step="0.1"
min="0"
max="1"
value={dropout}
onChange={(e) => {
setDropout(Number(e.target.value));
clearError("dropout");
}}
placeholder="0.0 - 1.0"
required
/>
<ErrorMessage error={errors.dropout} />
</div>
)}
</div>

<button
className="btn btn-primary full-width"
onClick={addLayer}
disabled={loading}
>
{loading ? <div className="spinner small"></div> : "+ Add Layer to Model"}
</button>
{!modelInitialized && (
<div className="form-help">
Initialize the model first to add layers
</div>
)}
</div>

<div className="panel-section">
<h3 className="section-title">Quantum Configuration</h3>
<div className="form-grid">
<div className="form-group">
<label className="form-label">Quantum Network Type</label>
<select
className={`form-select ${errors.quantumNetwork ? 'error' : ''}`}
value={quantumNetwork}
onChange={(e) => {
setQuantumNetwork(e.target.value);
clearError("quantumNetwork");
}}
>
<option value="Basic Entangling">Basic Entangling Circuit</option>
<option value="Strong Entangling">Strong Entangling Circuit</option>
<option value="TTN">TTN</option>
<option value="MPS">MPS</option>
<option value="user_defined">Custom Circuit</option>
</select>
<ErrorMessage error={errors.quantumNetwork} />
</div>

{quantumNetwork === "Basic Entangling" && (
<>
<div className="form-group">
<label className="form-label">Number of Layers *</label>
<input
className={`form-input ${errors.nLayers ? 'error' : ''}`}
type="number"
value={nLayers}
onChange={(e) => {
setNLayers(Number(e.target.value));
clearError("nLayers");
}}
min="1"
max="50"
placeholder="Quantum circuit depth"
required
/>
<ErrorMessage error={errors.nLayers} />
</div>
<div className="form-group">
<label className="form-label">Gate Type *</label>
<select
className={`form-select ${errors.gate ? 'error' : ''}`}
value={gate}
onChange={(e) => {
setGate(e.target.value);
clearError("gate");
}}
required
>
<option value="">Select Gate Type</option>
<option value="RX">RX Gate</option>
<option value="RY">RY Gate</option>
<option value="RZ">RZ Gate</option>
</select>
<ErrorMessage error={errors.gate} />
</div>
<div className="form-group">
<label className="form-label">Number of Qubits *</label>
<input
className={`form-input ${errors.nQubits ? 'error' : ''}`}
type="number"
value={nQubits}
onChange={(e) => {
setNQubits(Number(e.target.value));
clearError("nQubits");
}}
min="1"
max="100"
placeholder="Quantum system size"
required
/>
<ErrorMessage error={errors.nQubits} />
</div>
</>
)}

{quantumNetwork === "Strong Entangling" && (
<>
<div className="form-group">
<label className="form-label">Number of Layers *</label>
<input
className={`form-input ${errors.nLayers ? 'error' : ''}`}
type="number"
value={nLayers}
onChange={(e) => {
setNLayers(Number(e.target.value));
clearError("nLayers");
}}
min="1"
max="50"
placeholder="Quantum circuit depth"
required
/>
<ErrorMessage error={errors.nLayers} />
</div>
<div className="form-group">
<label className="form-label">Number of Qubits *</label>
<input
className={`form-input ${errors.nQubits ? 'error' : ''}`}
type="number"
value={nQubits}
onChange={(e) => {
setNQubits(Number(e.target.value));
clearError("nQubits");
}}
min="1"
max="100"
placeholder="Quantum system size"
required
/>
<ErrorMessage error={errors.nQubits} />
</div>
</>
)}

{(quantumNetwork === "TTN" || quantumNetwork === "MPS") && (
<>
<div className="form-group">
<label className="form-label">Target Qubits *</label>
<input
className={`form-input ${errors.tQubits ? 'error' : ''}`}
type="number"
value={tQubits}
onChange={(e) => {
setTQubits(Number(e.target.value));
clearError("tQubits");
}}
min="1"
max="100"
placeholder="Target quantum system size"
required
/>
<ErrorMessage error={errors.tQubits} />
</div>
<div className="form-group">
<label className="form-label">Gate Type *</label>
<select
className={`form-select ${errors.gate ? 'error' : ''}`}
value={gate}
onChange={(e) => {
setGate(e.target.value);
clearError("gate");
}}
required
>
<option value="">Select Gate Type</option>
<option value="RX">RX Gate</option>
<option value="RY">RY Gate</option>
<option value="RZ">RZ Gate</option>
</select>
<ErrorMessage error={errors.gate} />
</div>
</>
)}

{quantumNetwork === "user_defined" && (
<>
<div className="form-group">
<label className="form-label">Number of Qubits *</label>
<input
className={`form-input ${errors.nQubits ? 'error' : ''}`}
type="number"
value={nQubits}
onChange={(e) => {
setNQubits(Number(e.target.value));
clearError("nQubits");
}}
min="1"
max="50"
placeholder="Custom circuit size"
required
/>
<ErrorMessage error={errors.nQubits} />
</div>
<div className="form-group">
<label className="form-label">Custom Circuit Design *</label>
<div className="upload-area">
<label className={`file-upload-label ${errors.quantumImage ? 'error' : ''}`}>
<input
type="file"
accept="image/*,.qasm,.qiskit"
onChange={handleCircuitUpload}
/>
<div className="upload-content">
{circuitPreview ? (
<img src={circuitPreview} alt="Circuit preview" className="circuit-preview" />
) : (
<>
<div className="upload-icon">📁</div>
<p>Upload Circuit Design</p>
<small>Supported: Images, QASM, Qiskit</small>
</>
)}
</div>
</label>
<ErrorMessage error={errors.quantumImage} />
</div>
</div>
</>
)}
</div>

<button
className="btn btn-secondary full-width"
onClick={generateCircuitPlot}
disabled={plotLoading || loading}
>
{plotLoading ? (
<>
<div className="spinner small"></div>
Generating Circuit Plot...
</>
) : (
"Generate Circuit Plot"
)}
</button>

<div className="status-indicator">
{modelInitialized ? (
<div className="status success">
<div className="status-dot"></div>
Model Initialized & Ready
</div>
) : (
<div className="status warning">
<div className="status-dot"></div>
Initialize Model to Begin
</div>
)}
</div>
</div>
</div>

<div className="summary-panel">
<div className="summary-header">
<h3 className="section-title">Classical Architecture & Quantum Circuit Visualization</h3>
<div className="summary-badge">
{modelLayers.length} Layers
</div>
</div>

<div className="summary-content-grid">
<div className="architecture-section">
<div className="section-header">
<h4 className="subsection-title">
<span className="subsection-icon">🏗️</span>
Classical Architecture
</h4>
<div className="architecture-stats">
<span className="stat-item">
<span className="stat-label">Layers:</span>
<span className="stat-value">{modelLayers.length}</span>
</span>
<span className="stat-item">
<span className="stat-label">Type:</span>
<span className="stat-value">{neuralNetwork}</span>
</span>
</div>
</div>

<div className="architecture-display">
{summary ? (
<div className="architecture-content">
<div className="model-summary-container">
<pre className="model-summary">{summary}</pre>
</div>
</div>
) : (
<div className="architecture-placeholder">
<div className="placeholder-icon">📋</div>
<h4>No Classical Architecture</h4>
<p>Configure classical model to see the architecture summary</p>
<small>Add classical layers and configure parameters</small>
</div>
)}
</div>
</div>

<div className="circuit-section">
<div className="section-header">
<h4 className="subsection-title">
<span className="subsection-icon">⚛️</span>
Quantum Circuit Visualization
</h4>
<div className="circuit-stats">
<span className="stat-item">
<span className="stat-label">Qubits:</span>
<span className="stat-value">{nQubits || '-'}</span>
</span>
<span className="stat-item">
<span className="stat-label">Layers:</span>
<span className="stat-value">{nLayers}</span>
</span>
</div>
{circuitPlot && (
<button
className="btn btn-outline btn-small"
onClick={downloadCircuitPlot}
title="Download Circuit Plot"
>
<span className="btn-icon">📥</span>
Download
</button>
)}
</div>

<div className="circuit-display">
{circuitPlot ? (
<div className="circuit-content">
<div className="circuit-plot-container-large">
<img
src={circuitPlot}
alt="Quantum Circuit"
className="circuit-plot-large"
style={{
maxHeight: '600px',
width: '100%',
objectFit: 'contain',
borderRadius: '8px',
cursor: 'zoom-in'
}}
/>
</div>
<div className="circuit-info">
<div className="circuit-details">
<div className="detail-item">
<span className="detail-label">Quantum Network:</span>
<span className="detail-value">{quantumNetwork}</span>
</div>
{nQubits && (
<div className="detail-item">
<span className="detail-label">Qubits:</span>
<span className="detail-value">{nQubits}</span>
</div>
)}
{nLayers && (
<div className="detail-item">
<span className="detail-label">Circuit Layers:</span>
<span className="detail-value">{nLayers}</span>
</div>
)}
{gate && (
<div className="detail-item">
<span className="detail-label">Gate Type:</span>
<span className="detail-value">{gate}</span>
</div>
)}
</div>
</div>
</div>
) : (
<div className="circuit-placeholder">
<div className="placeholder-icon">🔬</div>
<h4>No Circuit Visualization</h4>
<p>Configure quantum parameters and generate circuit plot to see the quantum circuit design</p>
<small>Set qubits, layers and click "Generate Circuit Plot"</small>
</div>
)}
</div>
</div>
</div>
</div>
</div>
)}

{activeTab === "train" && (
<div className="training-container">
<div className="training-layout">
<div className="training-config">
<div className="config-card">
<h3 className="section-title">Training Configuration</h3>
<div className="form-grid">
<div className="form-group">
<label className="form-label">Training Dataset *</label>
<div className="file-input-wrapper">
<input
type="file"
accept=".csv"
ref={fileInputRef}
onChange={handleCsvUpload}
/>
<div className={`file-input-label ${errors.csvFile ? 'error' : ''}`}>
{csvFile ? (
<div className="file-selected">
<span className="file-icon">📄</span>
<span className="file-name">{csvFile.name}</span>
</div>
) : (
"Choose CSV file..."
)}
</div>
</div>
<ErrorMessage error={errors.csvFile} />
</div>

<div className="form-group">
<label className="form-label">Training Epochs *</label>
<input
className={`form-input ${errors.epochNum ? 'error' : ''}`}
type="number"
value={epochNum}
onChange={(e) => {
setEpochNum(Number(e.target.value));
clearError("epochNum");
}}
min="1"
max="1000"
required
/>
<ErrorMessage error={errors.epochNum} />
</div>

<div className="form-group">
<label className="form-label">Batch Size *</label>
<input
className={`form-input ${errors.batchNum ? 'error' : ''}`}
type="number"
value={batchNum}
onChange={(e) => {
setBatchNum(Number(e.target.value));
clearError("batchNum");
}}
min="1"
max="512"
required
/>
<ErrorMessage error={errors.batchNum} />
</div>

<div className="form-group">
<label className="form-label">Learning Rate *</label>
<input
className={`form-input ${errors.batchNum ? 'error' : ''}`}
type="number"
value={batchNum}
onChange={(e) => {
setBatchNum(Number(e.target.value));
clearError("batchNum");
}}
min="1"
max="512"
required
/>
<ErrorMessage error={errors.batchNum} />
</div>

<div className="form-group">
<label className="form-label">Test Split Ratio *</label>
<input
className={`form-input ${errors.testPercentage ? 'error' : ''}`}
type="number"
step="0.01"
value={testPercentage}
onChange={(e) => {
setTestPercentage(Number(e.target.value));
clearError("testPercentage");
}}
min="0.1"
max="0.5"
required
/>
<ErrorMessage error={errors.testPercentage} />
</div>
</div>

<button
className="btn btn-train full-width"
onClick={handleTrain}
disabled={loading || !csvFile || !modelInitialized}
>
{loading ? (
<>
<div className="spinner"></div>
Quantum Training in Progress...
<div className="progress-bar">
<div className="progress-fill" style={{width: `${trainingProgress}%`}}></div>
</div>
</>
) : (
"Start Quantum Training"
)}
</button>

{!modelInitialized && (
<div className="training-warning">
⚠️ Please initialize the model in Architecture Design tab first
</div>
)}
</div>
</div>

<div className="training-history">
<div className="history-card">
<h3 className="section-title">Training History</h3>
<div className="history-list">
{trainingHistory.length > 0 ? (
trainingHistory.map(record => (
<div key={record.id} className="history-item">
<div className="history-header">
<span className="history-network">{record.network} + {record.quantum}</span>
<span className="history-time">{record.timestamp}</span>
</div>
<div className="history-metrics">
<span className="metric accuracy">Accuracy: {record.accuracy}</span>
<span className="metric loss">Loss: {record.loss}</span>
</div>
<div className={`history-status ${record.status}`}>
{record.status}
</div>
</div>
))
) : (
<div className="no-history">
<div className="history-icon">📊</div>
<p>No training sessions yet</p>
<small>Start training to see history here</small>
</div>
)}
</div>
</div>
</div>
</div>
</div>
)}

{activeTab === "results" && (
<div className="results-container">
{trainingResults ? (
<div className="results-content">
<div className="results-header">
<h2>Training Results</h2>
<div className="model-info">
{neuralNetwork} + {quantumNetwork} Model
</div>
{circuitPlot && (
<button
className="btn btn-outline"
onClick={downloadCircuitPlot}
title="Download Circuit Plot"
>
<span className="btn-icon">📥</span>
Download Circuit
</button>
)}
</div>

<div className="metrics-grid">
<div className="metric-card primary">
<div className="metric-icon">🎯</div>
<div className="metric-content">
<div className="metric-value">
{trainingResults.accuracy ? (trainingResults.accuracy * 100).toFixed(2) : 'N/A'}%
</div>
<div className="metric-label">Test Accuracy</div>
</div>
</div>
<div className="metric-card secondary">
<div className="metric-icon">📉</div>
<div className="metric-content">
<div className="metric-value">
{trainingResults.loss ? trainingResults.loss.toFixed(4) : 'N/A'}
</div>
<div className="metric-label">Final Loss</div>
</div>
</div>
<div className="metric-card success">
<div className="metric-icon">⚡</div>
<div className="metric-content">
<div className="metric-value">
{epochNum}
</div>
<div className="metric-label">Training Epochs</div>
</div>
</div>
<div className="metric-card info">
<div className="metric-icon">📦</div>
<div className="metric-content">
<div className="metric-value">
{batchNum}
</div>
<div className="metric-label">Batch Size</div>
</div>
</div>
</div>

<div className="results-details">
<div className="detail-section">
<h3>Detailed Results</h3>
<div className="detail-content">
<pre className="results-text">{trainingResults.lossAcc}</pre>
</div>
</div>

{trainingResults.cmPath && (
<div className="detail-section">
<h3>Confusion Matrix</h3>
<div className="confusion-matrix-container">
<img
src={trainingResults.cmPath}
alt="Confusion Matrix"
className="confusion-matrix"
onError={(e) => {
e.target.style.display = 'none';
e.target.nextSibling.style.display = 'block';
}}
/>
<div className="matrix-placeholder" style={{display: 'none'}}>
<div className="placeholder-icon">📊</div>
<p>Confusion Matrix will be generated during training</p>
</div>
</div>
</div>
)}

{circuitPlot && (
<div className="detail-section">
<h3>Quantum Circuit</h3>
<div className="circuit-plot-container">
<img
src={circuitPlot}
alt="Quantum Circuit"
className="circuit-plot"
style={{
maxHeight: '500px',
width: '100%',
objectFit: 'contain',
borderRadius: '8px'
}}
/>
</div>
</div>
)}
</div>
</div>
) : (
<div className="empty-results">
<div className="empty-visual">
<div className="quantum-animation">⚛️</div>
<h3>Ready for Quantum Training</h3>
<p>Configure your model and start training to see results</p>
<button
className="btn btn-primary"
onClick={() => setActiveTab("train")}
>
Go to Training
</button>
</div>
</div>
)}
</div>
)}
</main>
</div>

{loading && (
<div className="loading-overlay">
<div className="quantum-loader">
<div className="quantum-spinner">
<div className="quantum-core"></div>
</div>
<div className="loader-content">
<h3>Quantum Training Session</h3>
<p>Executing hybrid quantum-classical optimization...</p>
<div className="progress-bar">
<div className="progress-fill" style={{width: `${trainingProgress}%`}}></div>
</div>
</div>
</div>
</div>
)}
</div>
);
}

export default App;


