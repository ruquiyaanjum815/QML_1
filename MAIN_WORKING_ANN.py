from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from tensorflow.keras.models import Sequential
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import os
app = FastAPI(title="User Defined Hybrid Quantum Models")
os.makedirs("static", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
# Allow frontend (React) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For local React testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_MAP = {
    "ANN": "ann.h5",
    "CNN": "cnn.h5",
    "LSTM": "lstm.h5"
}
MODEL_PATH = "ann.h5"
session_state = {
    "layer_count": 0,
    "model_initialized": False,
    "selected_nn": None,
    "selected_qn": None,
}


@app.post("/initialize_model/")
async def initialize_model(
    num_feature: int = Form(...),
    neural_network: str = Form(...),
    quantum_network: str = Form(...),
):
    """
    Initialize model based on selected classical and quantum network types.
    Currently supports ANN classical network.
    """
    try:
        session_state["selected_nn"] = neural_network
        session_state["selected_qn"] = quantum_network
        #num_feature = data.shape[1] - 1  # exclude label column


        if neural_network == "ANN":
            ann = tf.keras.models.Sequential()
            num_feature = int(num_feature)
            ann.add(tf.keras.Input(shape=(num_feature,), name='input_' + str(session_state["layer_count"])))
            ann.save(MODEL_PATH)
            session_state["model_initialized"] = True
            session_state["layer_count"] = 0
##            print("X_train.shape:", X_train.shape)
##            print("Model input shape:", ann2.input_shape)

            return {
                "message": f"ANN model initialized successfully with {num_feature} features.",
                "neural_network": neural_network,
                "quantum_network": quantum_network,
            }
        else:
            return {
                "message": f"{neural_network} selected — model setup not yet implemented."
            }

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/add_layer/")
async def add_layer(
    selectlayers: str = Form(...),
    hiddennode: int = Form(0),
    activ: str = Form("relu"),
    dropout: float = Form(0.2),
):
    """Add layer (Dense/Dropout) to the existing ANN model."""
    try:
        ann = tf.keras.models.load_model(MODEL_PATH)

        if selectlayers == "dense":
            layer = tf.keras.layers.Dense(
                units=int(hiddennode),
                activation=activ,
                name="dense_" + str(session_state["layer_count"]),
            )
        elif selectlayers == "dropout":
            layer = tf.keras.layers.Dropout(
                rate=dropout,
                name="dropout_" + str(session_state["layer_count"]),
            )
        else:
            return JSONResponse(content={"error": "Invalid layer type"}, status_code=400)

        ann.add(layer)
        session_state["layer_count"] += 1
        ann.save(MODEL_PATH)

        summary_lines = []
        ann.summary(print_fn=lambda x: summary_lines.append(x))
        return {"message": "Layer added successfully", "summary": "\n".join(summary_lines)}

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)



@app.post("/clear_model/")
async def clear_model(num_feature: int = Form(...)):
    """Reset model and clear all layers."""
    try:
        if num_feature <= 0:
            return JSONResponse(content={"error": "num_feature must be > 0"}, status_code=400)

        # Create minimal ANN model
        ann = tf.keras.models.Sequential()
        ann.add(tf.keras.Input(shape=(num_feature,), name="input_layer"))
        ann.add(tf.keras.layers.Dense(8, activation="relu", name="dense_0"))
        ann.add(tf.keras.layers.Dropout(0.2, name="dropout_0"))

        # Compile immediately (critical step)
        ann.compile(optimizer="adam", loss="mse", metrics=["mae"])

        # Save and reset state
        ann.save(MODEL_PATH)
        session_state["layer_count"] = 0
        session_state["model_initialized"] = True

                # 🧹 Clear any old CSV files
        csv_folder = "uploads"
        if os.path.exists(csv_folder):
            for f in os.listdir(csv_folder):
                if f.endswith(".csv"):
                    os.remove(os.path.join(csv_folder, f))

        return {"message": "Model cleared successfully and reset to default"}

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/train_model/")
async def train_model(
    csv_file: UploadFile = File(...),
    quantum_image: UploadFile = File(None),
    neuralNetwork: str = Form(...),
    quantumNetwork: str = Form(...),
    n_layers: int = Form(None),
    n_qubits: int = Form(None),
    t_qubits: int = Form(None),
    gate: str = Form(None),
    epochnum: int = Form(...),
    batchnum: int = Form(...),
    testpercentage: float = Form(...)
):
    if csv_file is None:
        return JSONResponse(status_code=400, content={"error": "CSV file missing"})
    try:
        # --- Load CSV ---
##        data = pd.read_csv(csv_file.file)
##        data.ffill(axis=0, inplace=True)
##        y = data.iloc[:, -1]
##        numberclass = len(np.unique(y))
##        y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
##        X = data.iloc[:, :-1]
        if csv_file is not None:
            data = pd.read_csv(csv_file.file)
            #data = data.interpolate(method='ffill', limit_direction='forward', axis=0)
            data = data.ffill()

            y = data.iloc[:, -1]
            numberclass = len(np.unique(y))
            y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
            X = data.iloc[:, :-1]
        else:
            st.success("Please provide input file")
        # --- Standardize ---
        scaler = StandardScaler()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=testpercentage, random_state=42
        )
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if neuralNetwork != "ANN":
            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        # --- Load classical model ---
##        ann_loaded = tf.keras.models.load_model(MODEL_MAP[neuralNetwork])
##        model_seq = Sequential()
##        for layer in ann_loaded.layers:
##            model_seq.add(layer)
        ##model_seq = tf.keras.models.load_model(MODEL_MAP[neuralNetwork])

        opt = tf.keras.optimizers.SGD(learning_rate=0.001)
        if neuralNetwork=="ANN":
         ann2 = tf.keras.models.load_model('ann.h5')
             # 🔍 Debug: print layer names to confirm model loaded correctly
         print("✅ Loaded layers:", [layer.name for layer in ann2.layers])
        elif neuralNetwork=="CNN":
            ann2 = tf.keras.models.load_model('cnn.h5')
        elif neuralNetwork=="LSTM":
            ann2 = tf.keras.models.load_model('lstm.h5')
        # --- Quantum layer ---
        if quantumNetwork == "Basic Entangling":
            from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
            qlayer = basic_entangling_layer(n_layers, n_qubits)

        elif quantumNetwork == "TTN":
            from quantum_circuits.TTN_layer import TTN_layer
            qlayer = TTN_layer(t_qubits, gate)

        elif quantumNetwork == "MPS":
            from quantum_circuits.MPS_layer import MPS_layer
            qlayer = MPS_layer(t_qubits, gate)

        elif quantumNetwork == "user_defined":
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GOOGLE_API_KEY is not set!")

            genai.configure(api_key=api_key)
            model2 = genai.GenerativeModel("gemini-1.5-flash")
            prompt= ("Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."  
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

            response = model2.generate_content([prompt, image_crkt])
            # print(response.text)

            clean_code = response.text

            # Remove Markdown fences like ```python ... ```
            if clean_code.startswith("```"):
                clean_code = clean_code.split("```")[1]  # take inside block
                if clean_code.strip().startswith("python"):
                    clean_code = clean_code.strip()[6:]  # remove 'python' word
                clean_code = clean_code.strip()

            with open(r"quantum_circuits/user_crkt.py", 'w') as f:
                f.write(clean_code)

            from quantum_circuits.user_crkt import user_crkt
            qlayer = user_crkt(n_qubits)


##        elif quantumNetwork == "user_defined":
##            if quantum_image is None:
##                return JSONResponse(
##                    content={"error": "Quantum image is required for user_defined"},
##                    status_code=400
##                )
##
##            api_key = os.getenv("GOOGLE_API_KEY")
##            if not api_key:
##                return JSONResponse(
##                    content={"error": "GOOGLE_API_KEY not set"}, status_code=500
##                )
##
##            genai.configure(api_key=api_key)
##            model2 = genai.GenerativeModel("gemini-1.5-flash")
##            image_crkt = Image.open(quantum_image.file)
##
##            prompt = (
##                "Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."
##                "Requirements:"
##                "- Add an AngleEmbedding(new version of pennylane, do not specify) that takes classical inputs."
##                "- Implement the provided circuit structure using trainable parameters."
##                "- Add measurement: return expval(PauliZ) for each qubit."
##                "- Define the correct weight_shapes dictionary."
##                "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."
##                "- Output only the complete code for the quantum layer, nothing else."
##                "complete code should be a part of a function called user_crkt which returns qlayer"
##                " Only output valid Python code without any markdown formatting or backticks."
##            )
##
##            response = model2.generate_content([prompt, image_crkt])
##            clean_code = response.text
##            if clean_code.startswith("```"):
##                clean_code = clean_code.split("```")[1]
##                if clean_code.strip().startswith("python"):
##                    clean_code = clean_code.strip()[6:]
##                clean_code = clean_code.strip()
##
##            with open("quantum_circuits/user_crkt.py", "w") as f:
##                f.write(clean_code)
##
##            try:
##                from quantum_circuits.user_crkt import user_crkt
##                qlayer = user_crkt(n_qubits)
##            except Exception as e:
##                return JSONResponse(
##                    content={"error": f"Quantum layer generation failed: {str(e)}"},
##                    status_code=500
##                )

        # --- Add quantum + final layer ---
##        model_seq.add(qlayer)
##        clayer = tf.keras.layers.Dense(units=int(numberclass), activation="softmax", name="clayer_final")
##        model_seq.add(clayer)
##
##        # --- Compile & train ---
##        model_seq.compile(opt, loss="categorical_crossentropy", metrics=["accuracy"])
##        model_seq.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum)
##
##        # --- Evaluate ---
##        results = model_seq.evaluate(X_test, y_test)
##        y_pred = model_seq.predict(X_test)
##        y_pred_pool = np.argmax(y_pred, axis=1)
##        y_test_pool = np.argmax(y_test, axis=1)
##
##        cm = confusion_matrix(y_test_pool, y_pred_pool)
##        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
##        disp.plot(cmap=plt.cm.Blues)
##        plt.title("Confusion Matrix")
##        plt.savefig("xyz.png")
##        plt.close()


##        layer._name = 'qlayer' + str(st.session_state['layer_count']+1)
##        clayer = tf.keras.layers.Dense(units=int(numberclass), activation='softmax', name='dense_' + str(st.session_state['layer_count']))
##        layer._name = 'clayer' + str(st.session_state['layer_count']+2)
        # Use the current number of layers in the model to generate unique names
        # Use the current number of layers in the model to generate unique names
        qlayer_index = len(ann2.layers) + 1  # quantum layer index
        clayer_index = len(ann2.layers) + 2  # classification layer index

        qlayer._name = f'qlayer_{qlayer_index}'  # rename quantum layer
        clayer = tf.keras.layers.Dense(units=int(numberclass), activation='softmax', name=f'dense_{clayer_index}')


        ann2.add(qlayer)
        ann2.add(clayer)

        print(ann2.summary())
        ann2.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
        ann2.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum)

        # results = ann.evaluate(X_test, y_test)
        # y_pred = ann.predict(X_test)
        # y_pred_pool = np.argmax(y_pred, axis=1)
        # y_test_pool = np.argmax(y_test, axis=1)
        from fastapi.staticfiles import StaticFiles

        # Serve files in the current directory (or a "static" folder)


        results = ann2.evaluate(X_test, y_test)
        loss, accuracy = results
        results = f"Loss: {loss:.4f}, Accuracy: {accuracy:.4f}"
        y_pred=ann2.predict(X_test)
        y_pred_pool= np.argmax(y_pred,axis=1)
        y_test_pool= np.argmax(y_test,axis=1)
        cm = confusion_matrix(y_test_pool, y_pred_pool)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')

        plt.savefig("static/xyz.png")
        #plt.savefig("xyz.png")
        plt.close()
        
        return {"lossAcc": results,"message": "Training completed successfully" ,"cmPath": "static/xyz.png"}

    except Exception as e:
        import traceback
        traceback.print_exc() 
        return JSONResponse(content={"error": str(e)}, status_code=500)
    ##@app.post("/clear_model/")
##async def clear_model(num_feature: int = Form(...)):
##    """Reset model and clear all layers."""
##    try:
##        ann = tf.keras.models.Sequential()
##        ann.add(tf.keras.Input(shape=(num_feature,)))
##        ann.save(MODEL_PATH)
##
##        session_state["layer_count"] = 0
##        session_state["model_initialized"] = True
##
##        return {"message": "Model cleared successfully"}
##
##    except Exception as e:
##        return JSONResponse(content={"error": str(e)}, status_code=500)
##
