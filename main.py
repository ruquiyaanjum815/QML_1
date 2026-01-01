# # import google.generativeai as genai
# # from PIL import Image
# # import pennylane as qml
# # from fastapi import FastAPI, Form, UploadFile, File
# # from fastapi.middleware.cors import CORSMiddleware
# # from fastapi.responses import JSONResponse
# # from pydantic import BaseModel
# # from fastapi.staticfiles import StaticFiles
# # import tensorflow as tf
# # from tensorflow.keras.models import Sequential
# # import pandas as pd
# # import numpy as np
# # from sklearn.preprocessing import StandardScaler
# # from sklearn.model_selection import train_test_split
# # from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
# # import matplotlib.pyplot as plt
# # import os
# # import io
# # import base64
# # from silence_tensorflow import silence_tensorflow
# # silence_tensorflow()

# # # --- FastAPI App Setup ---
# # app = FastAPI(title="User Defined Hybrid Quantum Models")
# # os.makedirs("static", exist_ok=True)

# # app.mount("/static", StaticFiles(directory="static"), name="static")

# # # Allow frontend (React) to connect
# # app.add_middleware(
# #     CORSMiddleware,
# #     allow_origins=["*"],  # For local React testing
# #     allow_credentials=True,
# #     allow_methods=["*"],
# #     allow_headers=["*"],
# # )

# # MODEL_MAP = {
# #     "ANN": "ann.h5",
# #     "CNN": "cnn.h5",
# #     "LSTM": "lstm.h5"
# # }
# # MODEL_PATH = "ann.h5"
# # session_state = {
# #     "layer_count": 0,
# #     "model_initialized": False,
# #     "selected_nn": None,
# #     "selected_qn": None,
# # }

# # # --- Initialize Model ---
# # @app.post("/initialize_model/")
# # async def initialize_model(
# #     num_feature: int = Form(...),
# #     neural_network: str = Form(...),
# #     quantum_network: str = Form(...),
# # ):
# #     try:
# #         session_state["selected_nn"] = neural_network
# #         session_state["selected_qn"] = quantum_network
# #         num_feature = int(num_feature)

# #         if neural_network == "ANN":
# #             model = tf.keras.models.Sequential()
# #             model.add(tf.keras.Input(shape=(num_feature,), name='input_' + str(session_state["layer_count"])))
# #             model.save("ann.h5")

# #         elif neural_network == "CNN":
# #             model = tf.keras.models.Sequential()
# #             model.add(tf.keras.Input(shape=(num_feature, 1), name='input_' + str(session_state["layer_count"])))
# #             model.save("cnn.h5")

# #         elif neural_network == "LSTM":
# #             model = tf.keras.models.Sequential()
# #             model.add(tf.keras.Input(shape=(num_feature, 1), name='input_' + str(session_state["layer_count"])))
# #             model.save("lstm.h5")

# #         else:
# #             return {"message": f"{neural_network} selected — model setup not yet implemented."}

# #         session_state["model_initialized"] = True
# #         session_state["layer_count"] = 0

# #         return {
# #             "message": f"{neural_network} model initialized successfully with {num_feature} features.",
# #             "neural_network": neural_network,
# #             "quantum_network": quantum_network,
# #         }
# #     except Exception as e:
# #         return JSONResponse(content={"error": str(e)}, status_code=500)
# # #### 
# # # --- Add Layers ---
# # @app.post("/add_layer/")
# # async def add_layer(
# #     neural_network: str = Form(...),
# #     selectlayers: str = Form(...),
# #     hiddennode: int = Form(0),
# #     activ: str = Form("relu"),
# #     dropout: float = Form(0.2),
# #     numberfilter: int = Form(16),
# #     k_size: int = Form(3),
# #     max_pool_size: int = Form(2),
# #     numnode: int = Form(10),
# #     r_sequence: str = Form("False"),
# # ):
# #     """Add layer to the existing ANN, CNN, or LSTM model."""
# #     try:
# #         model_path = {
# #             "ANN": "ann.h5",
# #             "CNN": "cnn.h5",
# #             "LSTM": "lstm.h5"
# #         }.get(neural_network)

# #         if not model_path:
# #             return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

# #         model = tf.keras.models.load_model(model_path)

# #         # --- ANN Layers ---
# #         if neural_network == "ANN":
# #             if selectlayers == "dense":
# #                 layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
# #                                               name=f"dense_{session_state['layer_count']}")
# #             elif selectlayers == "dropout":
# #                 layer = tf.keras.layers.Dropout(rate=dropout,
# #                                                 name=f"dropout_{session_state['layer_count']}")
# #             else:
# #                 return JSONResponse(content={"error": "Invalid layer type for ANN"}, status_code=400)

# #         # --- CNN Layers ---
# #         elif neural_network == "CNN":
# #             if selectlayers == "conv":
# #                 layer = tf.keras.layers.Conv1D(filters=numberfilter, kernel_size=k_size, activation=activ,
# #                                                name=f"conv_{session_state['layer_count']}")
# #             elif selectlayers == "Max_pooling":
# #                 layer = tf.keras.layers.MaxPooling1D(pool_size=max_pool_size,
# #                                                      name=f"pool_{session_state['layer_count']}")
# #             elif selectlayers == "flatten":
# #                 layer = tf.keras.layers.Flatten(name=f"flatten_{session_state['layer_count']}")
# #             elif selectlayers == "dense":
# #                 layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
# #                                               name=f"dense_{session_state['layer_count']}")
# #             elif selectlayers == "dropout":
# #                 layer = tf.keras.layers.Dropout(rate=dropout, name=f"dropout_{session_state['layer_count']}")
# #             else:
# #                 return JSONResponse(content={"error": "Invalid layer type for CNN"}, status_code=400)

# #         # --- LSTM Layers ---
# #         elif neural_network == "LSTM":
# #             if selectlayers == "lstm":
# #                 layer = tf.keras.layers.LSTM(units=numnode, return_sequences=(r_sequence.lower() == "true"),
# #                                              activation=activ, name=f"lstm_{session_state['layer_count']}")
# #             elif selectlayers == "dense":
# #                 layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
# #                                               name=f"dense_{session_state['layer_count']}")
# #             elif selectlayers == "dropout":
# #                 layer = tf.keras.layers.Dropout(rate=dropout, name=f"dropout_{session_state['layer_count']}")
# #             elif selectlayers == "flatten":
# #                 layer = tf.keras.layers.Flatten(name=f"flatten_{session_state['layer_count']}")
# #             else:
# #                 return JSONResponse(content={"error": "Invalid layer type for LSTM"}, status_code=400)

# #         # Add layer and save
# #         model.add(layer)
# #         session_state["layer_count"] += 1
# #         model.save(model_path)

# #         summary_lines = []
# #         model.summary(print_fn=lambda x: summary_lines.append(x))
# #         return {"message": f"{selectlayers} layer added successfully to {neural_network}",
# #                 "summary": "\n".join(summary_lines)}

# #     except Exception as e:
# #         import traceback
# #         traceback.print_exc()
# #         return JSONResponse(content={"error": str(e)}, status_code=500)

# # # --- Clear Model ---
# # @app.post("/clear_model/")
# # async def clear_model(num_feature: int = Form(...), neuralNetwork: str = Form(...)):
# #     try:
# #         if num_feature <= 0:
# #             return JSONResponse(content={"error": "num_feature must be > 0"}, status_code=400)

# #         model_path = {
# #             "ANN": "ann.h5",
# #             "CNN": "cnn.h5",
# #             "LSTM": "lstm.h5"
# #         }.get(neuralNetwork)

# #         if not model_path:
# #             return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

# #         if neuralNetwork == "ANN":
# #             model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature,), name="input_layer")])
# #         elif neuralNetwork == "CNN":
# #             model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature, 1), name="input_layer")])
# #         elif neuralNetwork == "LSTM":
# #             model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature, 1), name="input_layer")])

# #         model.save(model_path)
# #         session_state["layer_count"] = 0
# #         session_state["model_initialized"] = True

# #         csv_folder = "uploads"
# #         if os.path.exists(csv_folder):
# #             for f in os.listdir(csv_folder):
# #                 if f.endswith(".csv"):
# #                     os.remove(os.path.join(csv_folder, f))

# #         return {"message": f"{neuralNetwork} model cleared successfully and reset to default."}
# #     except Exception as e:
# #         return JSONResponse(content={"error": str(e)}, status_code=500)


# # ###########################################################
# # # --- Generate Circuit Plot Only ---
# # @app.post("/generate_circuit_plot/")
# # async def generate_circuit_plot(
# #     quantumNetwork: str = Form(...),
# #     n_layers: int = Form(1),
# #     n_qubits: int = Form(8),
# #     t_qubits: int = Form(8),
# #     gate: str = Form("RX"),
# #     quantum_image: UploadFile = File(None)
# # ):
# #     """Generate only the quantum circuit plot without training"""
# #     try:
# #         if quantumNetwork == "Basic Entangling":
# #             from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
            
# #             image_base64, qlayer_be = basic_entangling_layer(n_layers, n_qubits,gate)
# #             app.state.qlayer_be = qlayer_be
# #             print("✓ Function call successful")
            
# #             # Return the image in the expected format
# #             return {
# #                 "image": image_base64,
# #                 "message": "Quantum circuit plot generated successfully"
# #             }
        
           
         
# #             # dev = qml.device("default.qubit", wires=n_qubits)

# #             # @qml.qnode(dev)
# #             # def qnode(inputs, weights):
# #             #     qml.AngleEmbedding(inputs, wires=range(n_qubits))
# #             #     qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
# #             #     return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# #             # weight_shapes = {"weights": (n_layers, n_qubits)}
# #             # inputs1 = np.random.random(size=(n_qubits,))
# #             # weights1 = np.random.random(size=weight_shapes["weights"])

# #             # fig, ax = qml.draw_mpl(qnode, level="device")(inputs1, weights1)
# #             # fig.set_size_inches(8, 4)
# #             # fig.tight_layout()

# #             # buf = io.BytesIO()
# #             # fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
# #             # buf.seek(0)
# #             # image_base64 = base64.b64encode(buf.read()).decode("utf-8")
# #             # plt.close(fig)

# #             # return {
# #             #     "image": image_base64,
# #             #     "message": "Quantum circuit plot generated successfully"
# #             # }

# #         elif quantumNetwork == "Strong Entangling":
# #             from quantum_circuits.strong_entanglement_layer import strong_entanglement_layer
            
# #             image_base64, qlayer_se = strong_entanglement_layer(n_layers, n_qubits)
# #             app.state.qlayer_se = qlayer_se
# #             # Return the image in the expected format
# #             return {
# #                 "image": image_base64,
# #                 "message": "Quantum circuit plot generated successfully"
# #             }

# #         elif quantumNetwork == "TTN":
# #             # For TTN, you would need to implement the circuit drawing
# #             dev = qml.device("default.qubit", wires=t_qubits)
# #             from quantum_circuits.TTN_layer import TTN_layer
# #             image_base64, qlayer_ttn = TTN_layer(t_qubits, gate)
# #             app.state.qlayer_ttn = qlayer_ttn

# #             return {
# #                 "image": image_base64,
# #                 "message": "TTN quantum circuit plot generated successfully"
# #             }
        
# #         elif quantumNetwork == "user_defined":
# #             if quantum_image is None:
# #                 return JSONResponse(content={"error": "Quantum image is required for user_defined"}, status_code=400)

# #             api_key = os.getenv("GOOGLE_API_KEY")
# #             if not api_key:
# #                 raise RuntimeError("GOOGLE_API_KEY is not set!")

# #             genai.configure(api_key=api_key)
# #             model2 = genai.GenerativeModel("gemini-2.0-flash")
# #             prompt = ("Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."  
# #             "Requirements:"  
# #             "- Add an AngleEmbedding(new version of pennylane, do not specify) before provided quantum circuit, that takes classical inputs."  
# #             "- Implement the provided circuit structure using trainable parameters."  
# #             "- Add measurement: return expval(PauliZ) for each qubit."  
# #             "- Define the correct weight_shapes dictionary."  
# #             "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."  
# #             "- Output only the complete code for the quantum layer, nothing else."
# #             "complete code should be a part of a function called user_crkt which return qlayer"
# #             " Only output valid Python code without any markdown formatting or backticks."
# #             "generated function should have one input argument n_qubits"
# #             )

# #             image_bytes = await quantum_image.read()
# #             image_crkt = Image.open(io.BytesIO(image_bytes))

# #             response = model2.generate_content([prompt, image_crkt])
# #             clean_code = response.text.strip()

# #             if clean_code.startswith("```"):
# #                 clean_code = clean_code.split("```")[1]
# #                 if clean_code.strip().startswith("python"):
# #                     clean_code = clean_code.strip()[6:]
# #                 clean_code = clean_code.strip()

# #             with open("quantum_circuits/user_crkt.py", 'w') as f:
# #                 f.write(clean_code)

# #             from quantum_circuits.user_crkt import user_crkt
# #             qlayer_ud = user_crkt(n_qubits)
# #             app.state.qlayer_ud = qlayer_ud
# #             drawer = qml.draw_mpl(qlayer_ud.qnode, expansion_strategy="device")
# #             dummy_inputs = np.random.random(size=(n_qubits,))
# #             weights = [np.zeros(s) for s in qlayer_ud.weight_shapes.values()]
# #             fig, ax = drawer(dummy_inputs, *weights)
# #             fig.set_size_inches(4, 2)
# #             fig.tight_layout()
# #             buf = io.BytesIO()
# #             fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
# #             buf.seek(0)
# #             image_base64 = base64.b64encode(buf.read()).decode("utf-8")
# #             plt.close(fig)
# #             return {
# #                 "image": image_base64,
# #                 "message": "User defined quantum circuit plot generated successfully"
# #             }

# #         elif quantumNetwork == "MPS":
# #             # For MPS, you would need to implement the circuit drawing
# #             dev = qml.device("default.qubit", wires=t_qubits)
# #             from quantum_circuits.MPS_layer import MPS_layer
# #             image_base64, qlayer_mps = MPS_layer(t_qubits, gate)
# #             app.state.qlayer_mps = qlayer_mps
# #             # @qml.qnode(dev)
# #             # def mps_circuit(inputs, weights):
# #             #     qml.AngleEmbedding(inputs, wires=range(t_qubits))
# #             #     # Simple MPS-like structure (nearest-neighbor interactions)
# #             #     for i in range(n_layers):
# #             #         for j in range(t_qubits-1):
# #             #             qml.CNOT(wires=[j, j+1])
# #             #         if gate == "RX":
# #             #             for j in range(t_qubits):
# #             #                 qml.RX(weights[i, j], wires=j)
# #             #         elif gate == "RY":
# #             #             for j in range(t_qubits):
# #             #                 qml.RY(weights[i, j], wires=j)
# #             #         elif gate == "RZ":
# #             #             for j in range(t_qubits):
# #             #                 qml.RZ(weights[i, j], wires=j)
# #             #     return [qml.expval(qml.PauliZ(i)) for i in range(t_qubits)]

# #             # weight_shapes = {"weights": (n_layers, t_qubits)}
# #             # inputs1 = np.random.random(size=(t_qubits,))
# #             # weights1 = np.random.random(size=weight_shapes["weights"])

# #             # fig, ax = qml.draw_mpl(mps_circuit, level="device")(inputs1, weights1)
# #             # fig.set_size_inches(8, 4)
# #             # fig.tight_layout()

# #             # buf = io.BytesIO()
# #             # fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
# #             # buf.seek(0)
# #             # image_base64 = base64.b64encode(buf.read()).decode("utf-8")
# #             # plt.close(fig)

# #             return {
# #                 "image": image_base64,
# #                 "message": "MPS quantum circuit plot generated successfully"
# #             }

# #         else:
# #             return JSONResponse(
# #                 content={"error": f"Circuit plot not supported for {quantumNetwork}"},
# #                 status_code=400
# #             )

# #     except Exception as e:
# #         import traceback
# #         traceback.print_exc()
# #         return JSONResponse(content={"error": str(e)}, status_code=500)

# # #############################################################
# # @app.post("/train_model/")
# # async def train_model(
# #     csv_file: UploadFile = File(...),
# #     quantum_image: UploadFile = File(None),
# #     neuralNetwork: str = Form(...),
# #     quantumNetwork: str = Form(...),
# #     n_layers: int = Form(1),
# #     n_qubits: int = Form(8),
# #     t_qubits: int = Form(8),
# #     gate: str = Form("RX"),
# #     epochnum: int = Form(...),
# #     batchnum: int = Form(...),
# #     testpercentage: float = Form(...)
# # ):
# #     if csv_file is None:
# #         return JSONResponse(status_code=400, content={"error": "CSV file missing"})
    
# #     try:
# #         # Read and preprocess data
# #         data = pd.read_csv(csv_file.file).ffill()
# #         y = data.iloc[:, -1]
# #         numberclass = len(np.unique(y))
# #         y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
# #         X = data.iloc[:, :-1]

# #         scaler = StandardScaler()
# #         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testpercentage, random_state=42)
# #         X_train = scaler.fit_transform(X_train)
# #         X_test = scaler.transform(X_test)

# #         if neuralNetwork != "ANN":
# #             X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
# #             X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# #         opt = tf.keras.optimizers.SGD(learning_rate=0.001)

# #         # Load the appropriate model
# #         if neuralNetwork == "ANN":
# #             model = tf.keras.models.load_model('ann.h5')
# #         elif neuralNetwork == "CNN":
# #             model = tf.keras.models.load_model('cnn.h5')
# #         elif neuralNetwork == "LSTM":
# #             model = tf.keras.models.load_model('lstm.h5')
# #         else:
# #             return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

# #         # --- Quantum layer ---
# #         circuit_plot_image = None
# #         print(app.state)

# #         if quantumNetwork == "Basic Entangling":
# #             # image_base64,qlayer = basic_entangling_layer(n_layers, n_qubits)
# #             if hasattr(app.state, "qlayer_be"):
# #                 qlayer = app.state.qlayer_be

# #             # # Generate circuit plot
# #             # dev = qml.device("default.qubit", wires=n_qubits)

# #             # @qml.qnode(dev)
# #             # def qnode(inputs, weights):
# #             #     qml.AngleEmbedding(inputs, wires=range(n_qubits))
# #             #     qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
# #             #     return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# #             # weight_shapes = {"weights": (n_layers, n_qubits)}
# #             # inputs1 = np.random.random(size=(n_qubits,))
# #             # weights1 = np.random.random(size=weight_shapes["weights"])

# #             # fig, ax = qml.draw_mpl(qnode, level="device")(inputs1, weights1)
# #             # fig.set_size_inches(8, 4)
# #             # fig.tight_layout()

# #             # buf = io.BytesIO()
# #             # fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
# #             # buf.seek(0)
# #             # circuit_plot_image = base64.b64encode(buf.read()).decode("utf-8")
# #             # plt.close(fig)
# #         elif quantumNetwork == "Strong Entangling":
# #             # from quantum_circuits.strong_entanglement_layer import strong_entanglement_layer
# #             # image_base64, qlayer = strong_entanglement_layer(n_layers, n_qubits)
# #             if hasattr(app.state, "qlayer_se"):
# #                 qlayer = app.state.qlayer_se

# #         elif quantumNetwork == "TTN":
# #             # from quantum_circuits.TTN_layer import TTN_layer
# #             # qlayer = TTN_layer(t_qubits, gate)
# #             if hasattr(app.state, "qlayer_ttn"):
# #                 qlayer = app.state.qlayer_ttn

# #         elif quantumNetwork == "MPS":
# #             # from quantum_circuits.MPS_layer import MPS_layer
# #             # qlayer = MPS_layer(t_qubits, gate)
# #             if hasattr(app.state, "qlayer_mps"):
# #                 qlayer = app.state.qlayer_mps

# #         elif quantumNetwork == "user_defined":
# #             # if hasattr(app.state, "qlayer_ud"):
# #             #     print(app.state.qlayer_ud)
      
# #             from quantum_circuits.user_crkt import user_crkt
# #             qlayer = user_crkt(n_qubits)
                
# #         else:
# #             # print("Invalid quantum network type")
# #             return JSONResponse(content={"error": "Invalid quantum network type"}, status_code=400)

# #         # Add quantum and classification layers to model
# #         qlayer_index = len(model.layers) + 1
# #         clayer_index = len(model.layers) + 2
# #         qlayer._name = f'qlayer_{qlayer_index}'
# #         clayer = tf.keras.layers.Dense(units=int(numberclass), activation='softmax', name=f'dense_{clayer_index}')

# #         model.add(qlayer)
# #         model.add(clayer)
        
# #         # Compile and train the model
# #         model.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
# #         history = model.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum, verbose=1)

# #         # Evaluate the model
# #         results = model.evaluate(X_test, y_test, verbose=0)
# #         loss, accuracy = results
# #         results_text = f"Loss: {loss:.4f}, Accuracy: {accuracy:.4f}"

# #         # Generate predictions and confusion matrix
# #         y_pred = model.predict(X_test, verbose=0)
# #         y_pred_pool = np.argmax(y_pred, axis=1)
# #         y_test_pool = np.argmax(y_test, axis=1)
        
       

# #         cm = confusion_matrix(y_test_pool, y_pred_pool)
# #         disp = ConfusionMatrixDisplay(confusion_matrix=cm)
# #         disp.plot(cmap=plt.cm.Blues)
# #         plt.title('Confusion Matrix')
# #         cm_filename = f"static/cm_{np.random.randint(10000)}.png"
# #         plt.savefig(cm_filename)
# #         plt.close()
        
        
# #         #Classification Report
       
# #         report = classification_report(y_test_pool, y_pred_pool, output_dict=True)

# #         print(report)
# #         response_data = {
# #             "lossAcc": results_text, 
# #             "message": "Training completed successfully", 
# #             "cmPath": cm_filename,
# #             "classification_report": report
            
# #         }
        
# #         # Add circuit plot to response if available
# #         if circuit_plot_image:
# #             response_data["circuitPlot"] = circuit_plot_image

# #         return response_data

# #     except Exception as e:
# #         import traceback
# #         traceback.print_exc()
# #         return JSONResponse(content={"error": str(e)}, status_code=500)

# # if __name__ == "__main__":
# #     import uvicorn
# #     uvicorn.run(app, host="0.0.0.0", port=8000)




# import google.generativeai as genai
# from PIL import Image
# import pennylane as qml
# from fastapi import FastAPI, Form, UploadFile, File
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.responses import JSONResponse
# from fastapi.staticfiles import StaticFiles
# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import StandardScaler
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
# import matplotlib.pyplot as plt
# import os
# import io
# import base64
# from silence_tensorflow import silence_tensorflow
# silence_tensorflow()

# # --- FastAPI App Setup ---
# app = FastAPI(title="User Defined Hybrid Quantum Models")
# os.makedirs("static", exist_ok=True)

# app.mount("/static", StaticFiles(directory="static"), name="static")

# # Allow frontend (React) to connect
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # For local React testing
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# session_state = {
#     "layer_count": 0,
#     "model_initialized": False,
#     "selected_nn": None,
#     "selected_qn": None,
# }

# # --- Initialize Model ---
# @app.post("/initialize_model/")
# async def initialize_model(
#     num_feature: int = Form(...),
#     neural_network: str = Form(...),
#     quantum_network: str = Form(...),
# ):
#     try:
#         session_state["selected_nn"] = neural_network
#         session_state["selected_qn"] = quantum_network
#         num_feature = int(num_feature)

#         if neural_network == "ANN":
#             model = tf.keras.models.Sequential()
#             model.add(tf.keras.Input(shape=(num_feature,), name='input_' + str(session_state["layer_count"])))
#             model.save("ann.h5")

#         elif neural_network == "CNN":
#             model = tf.keras.models.Sequential()
#             model.add(tf.keras.Input(shape=(num_feature, 1), name='input_' + str(session_state["layer_count"])))
#             model.save("cnn.h5")

#         elif neural_network == "LSTM":
#             model = tf.keras.models.Sequential()
#             model.add(tf.keras.Input(shape=(num_feature, 1), name='input_' + str(session_state["layer_count"])))
#             model.save("lstm.h5")

#         else:
#             return {"message": f"{neural_network} selected — model setup not yet implemented."}

#         session_state["model_initialized"] = True
#         session_state["layer_count"] = 0

#         return {
#             "message": f"{neural_network} model initialized successfully with {num_feature} features.",
#             "neural_network": neural_network,
#             "quantum_network": quantum_network,
#         }
#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)

# # --- Add Layers ---
# @app.post("/add_layer/")
# async def add_layer(
#     neural_network: str = Form(...),
#     selectlayers: str = Form(...),
#     hiddennode: int = Form(0),
#     activ: str = Form("relu"),
#     dropout: float = Form(0.2),
#     numberfilter: int = Form(16),
#     k_size: int = Form(3),
#     max_pool_size: int = Form(2),
#     numnode: int = Form(10),
#     r_sequence: str = Form("False"),
# ):
#     """Add layer to the existing ANN, CNN, or LSTM model."""
#     try:
#         model_path = {
#             "ANN": "ann.h5",
#             "CNN": "cnn.h5",
#             "LSTM": "lstm.h5"
#         }.get(neural_network)

#         if not model_path:
#             return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

#         model = tf.keras.models.load_model(model_path)

#         # --- ANN Layers ---
#         if neural_network == "ANN":
#             if selectlayers == "dense":
#                 layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
#                                               name=f"dense_{session_state['layer_count']}")
#             elif selectlayers == "dropout":
#                 layer = tf.keras.layers.Dropout(rate=dropout,
#                                                 name=f"dropout_{session_state['layer_count']}")
#             else:
#                 return JSONResponse(content={"error": "Invalid layer type for ANN"}, status_code=400)

#         # --- CNN Layers ---
#         elif neural_network == "CNN":
#             if selectlayers == "conv":
#                 layer = tf.keras.layers.Conv1D(filters=numberfilter, kernel_size=k_size, activation=activ,
#                                                name=f"conv_{session_state['layer_count']}")
#             elif selectlayers == "Max_pooling":
#                 layer = tf.keras.layers.MaxPooling1D(pool_size=max_pool_size,
#                                                      name=f"pool_{session_state['layer_count']}")
#             elif selectlayers == "flatten":
#                 layer = tf.keras.layers.Flatten(name=f"flatten_{session_state['layer_count']}")
#             elif selectlayers == "dense":
#                 layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
#                                               name=f"dense_{session_state['layer_count']}")
#             elif selectlayers == "dropout":
#                 layer = tf.keras.layers.Dropout(rate=dropout, name=f"dropout_{session_state['layer_count']}")
#             else:
#                 return JSONResponse(content={"error": "Invalid layer type for CNN"}, status_code=400)

#         # --- LSTM Layers ---
#         elif neural_network == "LSTM":
#             if selectlayers == "lstm":
#                 layer = tf.keras.layers.LSTM(units=numnode, return_sequences=(r_sequence.lower() == "true"),
#                                              activation=activ, name=f"lstm_{session_state['layer_count']}")
#             elif selectlayers == "dense":
#                 layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
#                                               name=f"dense_{session_state['layer_count']}")
#             elif selectlayers == "dropout":
#                 layer = tf.keras.layers.Dropout(rate=dropout, name=f"dropout_{session_state['layer_count']}")
#             elif selectlayers == "flatten":
#                 layer = tf.keras.layers.Flatten(name=f"flatten_{session_state['layer_count']}")
#             else:
#                 return JSONResponse(content={"error": "Invalid layer type for LSTM"}, status_code=400)

#         # Add layer and save
#         model.add(layer)
#         session_state["layer_count"] += 1
#         model.save(model_path)

#         summary_lines = []
#         model.summary(print_fn=lambda x: summary_lines.append(x))
#         return {"message": f"{selectlayers} layer added successfully to {neural_network}",
#                 "summary": "\n".join(summary_lines)}

#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         return JSONResponse(content={"error": str(e)}, status_code=500)

# # --- Clear Model ---
# @app.post("/clear_model/")
# async def clear_model(num_feature: int = Form(...), neuralNetwork: str = Form(...)):
#     try:
#         if num_feature <= 0:
#             return JSONResponse(content={"error": "num_feature must be > 0"}, status_code=400)

#         model_path = {
#             "ANN": "ann.h5",
#             "CNN": "cnn.h5",
#             "LSTM": "lstm.h5"
#         }.get(neuralNetwork)

#         if not model_path:
#             return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

#         if neuralNetwork == "ANN":
#             model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature,), name="input_layer")])
#         elif neuralNetwork == "CNN":
#             model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature, 1), name="input_layer")])
#         elif neuralNetwork == "LSTM":
#             model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature, 1), name="input_layer")])

#         model.save(model_path)
#         session_state["layer_count"] = 0
#         session_state["model_initialized"] = True

#         csv_folder = "uploads"
#         if os.path.exists(csv_folder):
#             for f in os.listdir(csv_folder):
#                 if f.endswith(".csv"):
#                     os.remove(os.path.join(csv_folder, f))

#         return {"message": f"{neuralNetwork} model cleared successfully and reset to default."}
#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)

# # --- Generate Circuit Plot Only ---
# @app.post("/generate_circuit_plot/")
# async def generate_circuit_plot(
#     quantumNetwork: str = Form(...),
#     n_layers: int = Form(1),
#     n_qubits: int = Form(8),
#     t_qubits: int = Form(8),
#     gate: str = Form("RX"),
#     quantum_image: UploadFile = File(None)
# ):
#     """Generate only the quantum circuit plot without training"""
#     try:
#         if quantumNetwork == "Basic Entangling":
#             from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
            
#             image_base64, qlayer_be = basic_entangling_layer(n_layers, n_qubits, gate)
#             app.state.qlayer_be = qlayer_be
#             print("✓ Basic Entangling circuit generated successfully")
            
#             return {
#                 "image": image_base64,
#                 "message": "Quantum circuit plot generated successfully"
#             }

#         elif quantumNetwork == "Strong Entangling":
#             from quantum_circuits.strong_entanglement_layer import strong_entanglement_layer
            
#             image_base64, qlayer_se = strong_entanglement_layer(n_layers, n_qubits)
#             app.state.qlayer_se = qlayer_se
#             return {
#                 "image": image_base64,
#                 "message": "Quantum circuit plot generated successfully"
#             }

#         elif quantumNetwork == "TTN":
#             dev = qml.device("default.qubit", wires=t_qubits)
#             from quantum_circuits.TTN_layer import TTN_layer
#             image_base64, qlayer_ttn = TTN_layer(t_qubits, gate)
#             app.state.qlayer_ttn = qlayer_ttn

#             return {
#                 "image": image_base64,
#                 "message": "TTN quantum circuit plot generated successfully"
#             }
        
#         elif quantumNetwork == "user_defined":
#             if quantum_image is None:
#                 return JSONResponse(content={"error": "Quantum image is required for user_defined"}, status_code=400)

#             api_key = os.getenv("GOOGLE_API_KEY")
#             if not api_key:
#                 raise RuntimeError("GOOGLE_API_KEY is not set!")

#             genai.configure(api_key=api_key)
#             model2 = genai.GenerativeModel("gemini-2.0-flash")
#             prompt = ("Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."  
#             "Requirements:"  
#             "- Add an AngleEmbedding(new version of pennylane, do not specify) before provided quantum circuit, that takes classical inputs."  
#             "- Implement the provided circuit structure using trainable parameters."  
#             "- Add measurement: return expval(PauliZ) for each qubit."  
#             "- Define the correct weight_shapes dictionary."  
#             "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."  
#             "- Output only the complete code for the quantum layer, nothing else."
#             "complete code should be a part of a function called user_crkt which return qlayer"
#             " Only output valid Python code without any markdown formatting or backticks."
#             "generated function should have one input argument n_qubits"
#             )

#             image_bytes = await quantum_image.read()
#             image_crkt = Image.open(io.BytesIO(image_bytes))

#             response = model2.generate_content([prompt, image_crkt])
#             clean_code = response.text.strip()

#             if clean_code.startswith("```"):
#                 clean_code = clean_code.split("```")[1]
#                 if clean_code.strip().startswith("python"):
#                     clean_code = clean_code.strip()[6:]
#                 clean_code = clean_code.strip()

#             with open("quantum_circuits/user_crkt.py", 'w') as f:
#                 f.write(clean_code)

#             from quantum_circuits.user_crkt import user_crkt
#             qlayer_ud = user_crkt(n_qubits)
#             app.state.qlayer_ud = qlayer_ud
#             drawer = qml.draw_mpl(qlayer_ud.qnode, expansion_strategy="device")
#             dummy_inputs = np.random.random(size=(n_qubits,))
#             weights = [np.zeros(s) for s in qlayer_ud.weight_shapes.values()]
#             fig, ax = drawer(dummy_inputs, *weights)
#             fig.set_size_inches(4, 2)
#             fig.tight_layout()
#             buf = io.BytesIO()
#             fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
#             buf.seek(0)
#             image_base64 = base64.b64encode(buf.read()).decode("utf-8")
#             plt.close(fig)
#             return {
#                 "image": image_base64,
#                 "message": "User defined quantum circuit plot generated successfully"
#             }

#         elif quantumNetwork == "MPS":
#             dev = qml.device("default.qubit", wires=t_qubits)
#             from quantum_circuits.MPS_layer import MPS_layer
#             image_base64, qlayer_mps = MPS_layer(t_qubits, gate)
#             app.state.qlayer_mps = qlayer_mps

#             return {
#                 "image": image_base64,
#                 "message": "MPS quantum circuit plot generated successfully"
#             }

#         else:
#             return JSONResponse(
#                 content={"error": f"Circuit plot not supported for {quantumNetwork}"},
#                 status_code=400
#             )

#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         return JSONResponse(content={"error": str(e)}, status_code=500)

# # --- Train Model ---
# @app.post("/train_model/")
# async def train_model(
#     csv_file: UploadFile = File(...),
#     quantum_image: UploadFile = File(None),
#     neuralNetwork: str = Form(...),
#     quantumNetwork: str = Form(...),
#     n_layers: int = Form(1),
#     n_qubits: int = Form(8),
#     t_qubits: int = Form(8),
#     gate: str = Form("RX"),
#     epochnum: int = Form(...),
#     batchnum: int = Form(...),
#     testpercentage: float = Form(...)
# ):
#     if csv_file is None:
#         return JSONResponse(status_code=400, content={"error": "CSV file missing"})
    
#     try:
#         # Read and preprocess data
#         data = pd.read_csv(csv_file.file).ffill()
#         y = data.iloc[:, -1]
#         numberclass = len(np.unique(y))
#         y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
#         X = data.iloc[:, :-1]

#         scaler = StandardScaler()
#         X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testpercentage, random_state=42)
#         X_train = scaler.fit_transform(X_train)
#         X_test = scaler.transform(X_test)

#         if neuralNetwork != "ANN":
#             X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
#             X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

#         opt = tf.keras.optimizers.SGD(learning_rate=0.001)

#         # Load the appropriate model
#         if neuralNetwork == "ANN":
#             model = tf.keras.models.load_model('ann.h5')
#         elif neuralNetwork == "CNN":
#             model = tf.keras.models.load_model('cnn.h5')
#         elif neuralNetwork == "LSTM":
#             model = tf.keras.models.load_model('lstm.h5')
#         else:
#             return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

#         # --- Quantum layer ---
#         circuit_plot_image = None

#         if quantumNetwork == "Basic Entangling":
#             if hasattr(app.state, "qlayer_be"):
#                 qlayer = app.state.qlayer_be
#             else:
#                 from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
#                 _, qlayer = basic_entangling_layer(n_layers, n_qubits, gate)

#         elif quantumNetwork == "Strong Entangling":
#             if hasattr(app.state, "qlayer_se"):
#                 qlayer = app.state.qlayer_se
#             else:
#                 from quantum_circuits.strong_entanglement_layer import strong_entanglement_layer
#                 _, qlayer = strong_entanglement_layer(n_layers, n_qubits)

#         elif quantumNetwork == "TTN":
#             if hasattr(app.state, "qlayer_ttn"):
#                 qlayer = app.state.qlayer_ttn
#             else:
#                 from quantum_circuits.TTN_layer import TTN_layer
#                 _, qlayer = TTN_layer(t_qubits, gate)

#         elif quantumNetwork == "MPS":
#             if hasattr(app.state, "qlayer_mps"):
#                 qlayer = app.state.qlayer_mps
#             else:
#                 from quantum_circuits.MPS_layer import MPS_layer
#                 _, qlayer = MPS_layer(t_qubits, gate)

#         elif quantumNetwork == "user_defined":
#             if hasattr(app.state, "qlayer_ud"):
#                 qlayer = app.state.qlayer_ud
#             else:
#                 from quantum_circuits.user_crkt import user_crkt
#                 qlayer = user_crkt(n_qubits)
#         else:
#             return JSONResponse(content={"error": "Invalid quantum network type"}, status_code=400)

#         # Add quantum and classification layers to model
#         qlayer_index = len(model.layers) + 1
#         clayer_index = len(model.layers) + 2
#         qlayer._name = f'qlayer_{qlayer_index}'
#         clayer = tf.keras.layers.Dense(units=int(numberclass), activation='softmax', name=f'dense_{clayer_index}')

#         model.add(qlayer)
#         model.add(clayer)
        
#         # Compile and train the model
#         model.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
#         history = model.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum, verbose=1)

#         # Evaluate the model
#         results = model.evaluate(X_test, y_test, verbose=0)
#         loss, accuracy = results
#         results_text = f"Loss: {loss:.4f}, Accuracy: {accuracy:.4f}"

#         # Generate predictions and confusion matrix
#         y_pred = model.predict(X_test, verbose=0)
#         y_pred_pool = np.argmax(y_pred, axis=1)
#         y_test_pool = np.argmax(y_test, axis=1)

#         cm = confusion_matrix(y_test_pool, y_pred_pool)
#         disp = ConfusionMatrixDisplay(confusion_matrix=cm)
#         disp.plot(cmap=plt.cm.Blues)
#         plt.title('Confusion Matrix')
#         cm_filename = f"static/cm_{np.random.randint(10000)}.png"
#         plt.savefig(cm_filename)
#         plt.close()
        
#         # Classification Report
#         report = classification_report(y_test_pool, y_pred_pool, output_dict=True)

#         response_data = {
#             "lossAcc": results_text, 
#             "message": "Training completed successfully", 
#             "cmPath": cm_filename,
#             "classification_report": report
#         }
        
#         return response_data

#     except Exception as e:
#         import traceback
#         traceback.print_exc()
#         return JSONResponse(content={"error": str(e)}, status_code=500)

# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=8000)


import google.generativeai as genai
from PIL import Image
import pennylane as qml
from fastapi import FastAPI, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import tensorflow as tf
from tensorflow.keras.models import Sequential
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import os
import io
import base64
from silence_tensorflow import silence_tensorflow
silence_tensorflow()

# --- FastAPI App Setup ---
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

session_state = {
    "layer_count": 0,
    "model_initialized": False,
    "selected_nn": None,
    "selected_qn": None,
}

# --- Initialize Model ---
@app.post("/initialize_model/")
async def initialize_model(
    num_feature: int = Form(...),
    neural_network: str = Form(...),
    quantum_network: str = Form(...),
):
    try:
        session_state["selected_nn"] = neural_network
        session_state["selected_qn"] = quantum_network
        num_feature = int(num_feature)

        if neural_network == "ANN":
            model = tf.keras.models.Sequential()
            model.add(tf.keras.Input(shape=(num_feature,), name='input_' + str(session_state["layer_count"])))
            model.save("ann.h5")

        elif neural_network == "CNN":
            model = tf.keras.models.Sequential()
            model.add(tf.keras.Input(shape=(num_feature, 1), name='input_' + str(session_state["layer_count"])))
            model.save("cnn.h5")

        elif neural_network == "LSTM":
            model = tf.keras.models.Sequential()
            model.add(tf.keras.Input(shape=(num_feature, 1), name='input_' + str(session_state["layer_count"])))
            model.save("lstm.h5")

        else:
            return {"message": f"{neural_network} selected — model setup not yet implemented."}

        session_state["model_initialized"] = True
        session_state["layer_count"] = 0

        return {
            "message": f"{neural_network} model initialized successfully with {num_feature} features.",
            "neural_network": neural_network,
            "quantum_network": quantum_network,
        }
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Add Layers ---
@app.post("/add_layer/")
async def add_layer(
    neural_network: str = Form(...),
    selectlayers: str = Form(...),
    hiddennode: int = Form(0),
    activ: str = Form("relu"),
    dropout: float = Form(0.2),
    numberfilter: int = Form(16),
    k_size: int = Form(3),
    max_pool_size: int = Form(2),
    numnode: int = Form(10),
    r_sequence: str = Form("False"),
):
    """Add layer to the existing ANN, CNN, or LSTM model."""
    try:
        model_path = {
            "ANN": "ann.h5",
            "CNN": "cnn.h5",
            "LSTM": "lstm.h5"
        }.get(neural_network)

        if not model_path:
            return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

        model = tf.keras.models.load_model(model_path)

        # --- ANN Layers ---
        if neural_network == "ANN":
            if selectlayers == "dense":
                layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
                                              name=f"dense_{session_state['layer_count']}")
            elif selectlayers == "dropout":
                layer = tf.keras.layers.Dropout(rate=dropout,
                                                name=f"dropout_{session_state['layer_count']}")
            else:
                return JSONResponse(content={"error": "Invalid layer type for ANN"}, status_code=400)

        # --- CNN Layers ---
        elif neural_network == "CNN":
            if selectlayers == "conv":
                layer = tf.keras.layers.Conv1D(filters=numberfilter, kernel_size=k_size, activation=activ,
                                               name=f"conv_{session_state['layer_count']}")
            elif selectlayers == "Max_pooling":
                layer = tf.keras.layers.MaxPooling1D(pool_size=max_pool_size,
                                                     name=f"pool_{session_state['layer_count']}")
            elif selectlayers == "flatten":
                layer = tf.keras.layers.Flatten(name=f"flatten_{session_state['layer_count']}")
            elif selectlayers == "dense":
                layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
                                              name=f"dense_{session_state['layer_count']}")
            elif selectlayers == "dropout":
                layer = tf.keras.layers.Dropout(rate=dropout, name=f"dropout_{session_state['layer_count']}")
            else:
                return JSONResponse(content={"error": "Invalid layer type for CNN"}, status_code=400)

        # --- LSTM Layers ---
        elif neural_network == "LSTM":
            if selectlayers == "lstm":
                layer = tf.keras.layers.LSTM(units=numnode, return_sequences=(r_sequence.lower() == "true"),
                                             activation=activ, name=f"lstm_{session_state['layer_count']}")
            elif selectlayers == "dense":
                layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ,
                                              name=f"dense_{session_state['layer_count']}")
            elif selectlayers == "dropout":
                layer = tf.keras.layers.Dropout(rate=dropout, name=f"dropout_{session_state['layer_count']}")
            elif selectlayers == "flatten":
                layer = tf.keras.layers.Flatten(name=f"flatten_{session_state['layer_count']}")
            else:
                return JSONResponse(content={"error": "Invalid layer type for LSTM"}, status_code=400)

        # Add layer and save
        model.add(layer)
        session_state["layer_count"] += 1
        model.save(model_path)

        summary_lines = []
        model.summary(print_fn=lambda x: summary_lines.append(x))
        return {"message": f"{selectlayers} layer added successfully to {neural_network}",
                "summary": "\n".join(summary_lines)}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Clear Model ---
@app.post("/clear_model/")
async def clear_model(num_feature: int = Form(...), neuralNetwork: str = Form(...)):
    try:
        if num_feature <= 0:
            return JSONResponse(content={"error": "num_feature must be > 0"}, status_code=400)

        model_path = {
            "ANN": "ann.h5",
            "CNN": "cnn.h5",
            "LSTM": "lstm.h5"
        }.get(neuralNetwork)

        if not model_path:
            return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

        if neuralNetwork == "ANN":
            model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature,), name="input_layer")])
        elif neuralNetwork == "CNN":
            model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature, 1), name="input_layer")])
        elif neuralNetwork == "LSTM":
            model = tf.keras.models.Sequential([tf.keras.Input(shape=(num_feature, 1), name="input_layer")])

        model.save(model_path)
        session_state["layer_count"] = 0
        session_state["model_initialized"] = True

        csv_folder = "uploads"
        if os.path.exists(csv_folder):
            for f in os.listdir(csv_folder):
                if f.endswith(".csv"):
                    os.remove(os.path.join(csv_folder, f))

        return {"message": f"{neuralNetwork} model cleared successfully and reset to default."}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Generate Circuit Plot Only ---
@app.post("/generate_circuit_plot/")
async def generate_circuit_plot(
    quantumNetwork: str = Form(...),
    n_layers: int = Form(1),
    n_qubits: int = Form(8),
    t_qubits: int = Form(8),
    gate: str = Form("RX"),
    quantum_image: UploadFile = File(None)
):
    """Generate only the quantum circuit plot without training"""
    try:
        if quantumNetwork == "Basic Entangling":
            from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
            
            image_base64, qlayer_be = basic_entangling_layer(n_layers, n_qubits, gate)
            app.state.qlayer_be = qlayer_be
            print("✓ Basic Entangling circuit generated successfully")
            
            return {
                "image": image_base64,
                "message": "Quantum circuit plot generated successfully"
            }

        elif quantumNetwork == "Strong Entangling":
            from quantum_circuits.strong_entanglement_layer import strong_entanglement_layer
            
            image_base64, qlayer_se = strong_entanglement_layer(n_layers, n_qubits)
            app.state.qlayer_se = qlayer_se
            return {
                "image": image_base64,
                "message": "Quantum circuit plot generated successfully"
            }

        elif quantumNetwork == "TTN":
            dev = qml.device("default.qubit", wires=t_qubits)
            from quantum_circuits.TTN_layer import TTN_layer
            image_base64, qlayer_ttn = TTN_layer(t_qubits, gate)
            app.state.qlayer_ttn = qlayer_ttn

            return {
                "image": image_base64,
                "message": "TTN quantum circuit plot generated successfully"
            }
        
        elif quantumNetwork == "user_defined":
            if quantum_image is None:
                return JSONResponse(content={"error": "Quantum image is required for user_defined"}, status_code=400)

            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GOOGLE_API_KEY is not set!")

            genai.configure(api_key=api_key)
            model2 = genai.GenerativeModel("gemini-2.0-flash")
            prompt = ("Convert the given quantum circuit image into a PennyLane quantum layer for use in a hybrid QNN."  
            "Requirements:"  
            "- Add an AngleEmbedding(new version of pennylane, do not specify) before provided quantum circuit, that takes classical inputs."  
            "- Implement the provided circuit structure using trainable parameters."  
            "- Add measurement: return expval(PauliZ) for each qubit."  
            "- Define the correct weight_shapes dictionary."  
            "- Provide the final line: qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)."  
            "- Output only the complete code for the quantum layer, nothing else."
            "complete code should be a part of a function called user_crkt which return qlayer"
            " Only output valid Python code without any markdown formatting or backticks."
            "generated function should have one input argument n_qubits"
            )

            image_bytes = await quantum_image.read()
            image_crkt = Image.open(io.BytesIO(image_bytes))

            response = model2.generate_content([prompt, image_crkt])
            clean_code = response.text.strip()

            if clean_code.startswith("```"):
                clean_code = clean_code.split("```")[1]
                if clean_code.strip().startswith("python"):
                    clean_code = clean_code.strip()[6:]
                clean_code = clean_code.strip()

            with open("quantum_circuits/user_crkt.py", 'w') as f:
                f.write(clean_code)

            from quantum_circuits.user_crkt import user_crkt
            qlayer_ud = user_crkt(n_qubits)
            app.state.qlayer_ud = qlayer_ud
            drawer = qml.draw_mpl(qlayer_ud.qnode, expansion_strategy="device")
            dummy_inputs = np.random.random(size=(n_qubits,))
            weights = [np.zeros(s) for s in qlayer_ud.weight_shapes.values()]
            fig, ax = drawer(dummy_inputs, *weights)
            fig.set_size_inches(4, 2)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
            buf.seek(0)
            image_base64 = base64.b64encode(buf.read()).decode("utf-8")
            plt.close(fig)
            return {
                "image": image_base64,
                "message": "User defined quantum circuit plot generated successfully"
            }

        elif quantumNetwork == "MPS":
            dev = qml.device("default.qubit", wires=t_qubits)
            from quantum_circuits.MPS_layer import MPS_layer
            image_base64, qlayer_mps = MPS_layer(t_qubits, gate)
            app.state.qlayer_mps = qlayer_mps

            return {
                "image": image_base64,
                "message": "MPS quantum circuit plot generated successfully"
            }

        else:
            return JSONResponse(
                content={"error": f"Circuit plot not supported for {quantumNetwork}"},
                status_code=400
            )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Train Model ---
@app.post("/train_model/")
async def train_model(
    csv_file: UploadFile = File(...),
    quantum_image: UploadFile = File(None),
    neuralNetwork: str = Form(...),
    quantumNetwork: str = Form(...),
    n_layers: int = Form(1),
    n_qubits: int = Form(8),
    t_qubits: int = Form(8),
    gate: str = Form("RX"),
    epochnum: int = Form(...),
    batchnum: int = Form(...),
    testpercentage: float = Form(...),
    learning_rate: float = Form(0.001)  # Added learning_rate parameter
):
    if csv_file is None:
        return JSONResponse(status_code=400, content={"error": "CSV file missing"})
    
    try:
        # Read and preprocess data
        data = pd.read_csv(csv_file.file).ffill()
        y = data.iloc[:, -1]
        numberclass = len(np.unique(y))
        y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
        X = data.iloc[:, :-1]

        scaler = StandardScaler()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testpercentage, random_state=42)
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if neuralNetwork != "ANN":
            X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
            X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

        # Use learning_rate from frontend
        #opt = tf.keras.optimizers.SGD(learning_rate=learning_rate)
        opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)


        # Load the appropriate model
        if neuralNetwork == "ANN":
            model = tf.keras.models.load_model('ann.h5')
        elif neuralNetwork == "CNN":
            model = tf.keras.models.load_model('cnn.h5')
        elif neuralNetwork == "LSTM":
            model = tf.keras.models.load_model('lstm.h5')
        else:
            return JSONResponse(content={"error": "Invalid neural network type"}, status_code=400)

        # --- Quantum layer ---
        circuit_plot_image = None

        if quantumNetwork == "Basic Entangling":
            if hasattr(app.state, "qlayer_be"):
                qlayer = app.state.qlayer_be
            else:
                from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
                _, qlayer = basic_entangling_layer(n_layers, n_qubits, gate)

        elif quantumNetwork == "Strong Entangling":
            if hasattr(app.state, "qlayer_se"):
                qlayer = app.state.qlayer_se
            else:
                from quantum_circuits.strong_entanglement_layer import strong_entanglement_layer
                _, qlayer = strong_entanglement_layer(n_layers, n_qubits)

        elif quantumNetwork == "TTN":
            if hasattr(app.state, "qlayer_ttn"):
                qlayer = app.state.qlayer_ttn
            else:
                from quantum_circuits.TTN_layer import TTN_layer
                _, qlayer = TTN_layer(t_qubits, gate)

        elif quantumNetwork == "MPS":
            if hasattr(app.state, "qlayer_mps"):
                qlayer = app.state.qlayer_mps
            else:
                from quantum_circuits.MPS_layer import MPS_layer
                _, qlayer = MPS_layer(t_qubits, gate)

        elif quantumNetwork == "user_defined":
            if hasattr(app.state, "qlayer_ud"):
                qlayer = app.state.qlayer_ud
            else:
                from quantum_circuits.user_crkt import user_crkt
                qlayer = user_crkt(n_qubits)
        else:
            return JSONResponse(content={"error": "Invalid quantum network type"}, status_code=400)

        # Add quantum and classification layers to model
        qlayer_index = len(model.layers) + 1
        clayer_index = len(model.layers) + 2
        qlayer._name = f'qlayer_{qlayer_index}'
        clayer = tf.keras.layers.Dense(units=int(numberclass), activation='softmax', name=f'dense_{clayer_index}')

        model.add(qlayer)
        model.add(clayer)
        
        # Compile and train the model
        model.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
        history = model.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum, verbose=1)

        # Evaluate the model
        results = model.evaluate(X_test, y_test, verbose=0)
        loss, accuracy = results
        results_text = f"Loss: {loss:.4f}, Accuracy: {accuracy:.4f}"

        # Generate predictions and confusion matrix
        y_pred = model.predict(X_test, verbose=0)
        y_pred_pool = np.argmax(y_pred, axis=1)
        y_test_pool = np.argmax(y_test, axis=1)

        cm = confusion_matrix(y_test_pool, y_pred_pool)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        cm_filename = f"static/cm_{np.random.randint(10000)}.png"
        plt.savefig(cm_filename)
        plt.close()
        
        # Classification Report
        report = classification_report(y_test_pool, y_pred_pool, output_dict=True)

        response_data = {
            "lossAcc": results_text, 
            "message": "Training completed successfully", 
            "cmPath": cm_filename,
            "classification_report": report
        }
        
        return response_data

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)