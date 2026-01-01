import google.generativeai as genai
import os
import streamlit as st
import pandas as pd
import pennylane as qml
from pennylane import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer, Reshape
from tensorflow.keras.optimizers import Adam
import tensorflow as tf
import pennylane.numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from silence_tensorflow import silence_tensorflow
silence_tensorflow()
# from ydata_profiling import ProfileReport

st.title("User defined Hybrid Quantum Models")

st.text("Classical Part configuration. Selected quantum layer will be added in the end of classical part")

num_feature= int(st.number_input('Enter number of feature'))

if 'layer_count' not in st.session_state:
    st.session_state['layer_count'] = 0

    # Select the type of neural network
coll1,coll2= st.columns([20,20])
with coll1:
    optioncircuit = st.selectbox("Neural Network", ("ANN", "CNN", "LSTM"))
with coll2:
    quantumcircuit = st.selectbox("Quantum Network", ("Basic Entangling", "Strongly Entangling", "TTN","MPS","user_defined"))

if optioncircuit == "ANN":
    ann = tf.keras.models.Sequential()
    ann.add(tf.keras.Input(shape=(num_feature,),name='input_' + str(st.session_state['layer_count'])))
    # ann.add(tf.keras.layers.InputLayer(input_shape=(num_feature,),name='input_' + str(st.session_state['layer_count'])))
    # print(num_feature)

    if 'model_initialized' not in st.session_state:
        ann.save('ann.h5')
        st.session_state['model_initialized'] = True

        # Select the type of layer
    selectlayers = st.selectbox("Add Layer", ("input","dense", "dropout"))
    # , "Strongly_entangling", "Basic_entangling"))

    # if selectlayers == "input":
    #     # layer = tf.keras.Input(shape=(num_feature,), name='input_' + str(st.session_state['layer_count']))
    #     # layer= tf.keras.layers.InputLayer(input_shape=(num_feature,), name="input_layer"),
    #     layer= tf.keras.layers.InputLayer(input_shape=(num_feature,),name='input_' + str(st.session_state['layer_count']))


    if selectlayers == "dense":
        coll1,coll2=st.columns([20,20])
        with coll1:
            hiddennode = int(st.number_input("Number of hidden nodes"))
        with coll2:
            activ = st.text_input("Enter activation ( relu, softmax)", value="relu")  # Updated line
        layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ, name='dense_' + str(st.session_state['layer_count']))

    elif selectlayers == "dropout":
        dropout = st.slider("Dropout rate", min_value=0.0, max_value=1.0, value=0.2)
        layer = tf.keras.layers.Dropout(rate=dropout, name='dropout_' + str(st.session_state['layer_count']))

    # elif selectlayers == "Basic_entangling":
    #     from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
    #     col11, col21 = st.columns([20, 20])
    #     with col11:
    #         n_layers = int(st.number_input("Enter n-layers"))
    #     with col21:
    #         n_qubits = int(st.number_input("Enter n_qubits"))
    #     layer = basic_entangling_layer(n_layers, n_qubits)
    #     layer._name = 'qlayer' + str(st.session_state['layer_count'])

    if st.button('Submit Layer'):
        ann = tf.keras.models.load_model('ann.h5')
        ann.add(layer)
        st.session_state['layer_count'] += 1
        ann.save('ann.h5')
        st.text("Model Summary:")
        ann.summary(print_fn=lambda x: st.text(x))
    
    if st.button('Clear Model'):
        ann = tf.keras.models.Sequential()
        ann.add(tf.keras.Input(shape=(num_feature)))
        ann.save('ann.h5')
        st.session_state['layer_count'] = 0






if optioncircuit == "CNN":
    cnn = tf.keras.models.Sequential()
    cnn.add(tf.keras.Input(shape=(num_feature,1)))

    if 'model_initialized' not in st.session_state:
        cnn.save('cnn.h5')
        st.session_state['model_initialized'] = True

        # Select the type of layer
    selectlayers = st.selectbox("Add Layer", ("conv","Max_pooling","dense","dropout","flatten"))
    # , "Strongly_entangling", "Basic_entangling"))

    if selectlayers == "conv":
        coll1,coll2,coll3=st.columns([20,20,20])
        with coll1:
            numfilter = int(st.number_input("Number of filters", value=16))
        with coll2:
            k_size = int(st.number_input("Kernel size (any integer)", value=2))
        with coll3:
            activ = st.text_input("Enter activation ( relu, softmax)", value="relu")  # Updated line
        # if st.session_state['layer_count']==1:
        #     layer = tf.keras.layers.Conv1D(filters=numfilter, kernel_size=k_size, input_shape=(num_feature,1), activation=activ, name='conv_' + str(st.session_state['layer_count']))
        # else:
        layer = tf.keras.layers.Conv1D(filters=numfilter, kernel_size=k_size, activation=activ, name='conv_' + str(st.session_state['layer_count']))

    elif selectlayers == "Max_pooling":
      
        max_pool_size = int(st.number_input("Max_pooling_size"))
       
        layer = tf.keras.layers.MaxPooling1D(pool_size= max_pool_size, name='pooling_' + str(st.session_state['layer_count']))

    elif selectlayers == "dense":
        coll1,coll2=st.columns([20,20])
        with coll1:
            hiddennode = int(st.number_input("Number of hidden nodes"))
        with coll2:
            activ = st.text_input("Enter activation ( relu, softmax)", value="relu")  # Updated line
        layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ, name='dense_' + str(st.session_state['layer_count']))

    
    elif selectlayers == "dropout":
        dropout = st.slider("Dropout rate", min_value=0.0, max_value=1.0, value=0.2)
        layer = tf.keras.layers.Dropout(rate=dropout, name='dropout_' + str(st.session_state['layer_count']))

    elif selectlayers == "flatten":
        layer = tf.keras.layers.Flatten(name='dropout_' + str(st.session_state['layer_count']))


    if st.button('Submit Layer'):
        cnn = tf.keras.models.load_model('cnn.h5')
        cnn.add(layer)
        st.session_state['layer_count'] += 1
        cnn.save('cnn.h5')
        st.text("Model Summary:")
        cnn.summary(print_fn=lambda x: st.text(x))
    
    if st.button('Clear Model'):
        cnn = tf.keras.models.Sequential()
        cnn.add(tf.keras.Input(shape=(num_feature,1)))
        cnn.save('cnn.h5')
        st.session_state['layer_count'] = 0





if optioncircuit == "LSTM":
    lstm = tf.keras.models.Sequential()
    lstm.add(tf.keras.Input(shape=(num_feature,1)))

    if 'model_initialized' not in st.session_state:
        lstm.save('lstm.h5')
        st.session_state['model_initialized'] = True

        # Select the type of layer
    selectlayers = st.selectbox("Add Layer", ("lstm","dense","dropout","flatten"))
    # , "Strongly_entangling", "Basic_entangling"))

    if selectlayers == "lstm":
        coll1,coll2,coll3=st.columns([20,20,20])
        with coll1:
            numnode = int(st.number_input("Number of nodes", value=10))
        with coll2:
            r_sequence = st.text_input("return sequence: True/False", value= False)
        with coll3:
            activ = st.text_input("Enter activation ( relu, softmax)", value="relu")  # Updated line
        # if st.session_state['layer_count']==1:
        #     layer = tf.keras.layers.Conv1D(filters=numfilter, kernel_size=k_size, input_shape=(num_feature,1), activation=activ, name='conv_' + str(st.session_state['layer_count']))
        # else:
        layer = tf.keras.layers.LSTM(numnode,return_sequences=r_sequence, activation=activ, name='lstm_' + str(st.session_state['layer_count']))

   

    elif selectlayers == "dense":
        coll1,coll2=st.columns([20,20])
        with coll1:
            hiddennode = int(st.number_input("Number of hidden nodes"))
        with coll2:
            activ = st.text_input("Enter activation ( relu, softmax)", value="relu")  # Updated line
        layer = tf.keras.layers.Dense(units=int(hiddennode), activation=activ, name='dense_' + str(st.session_state['layer_count']))

    
    elif selectlayers == "dropout":
        dropout = st.slider("Dropout rate", min_value=0.0, max_value=1.0, value=0.2)
        layer = tf.keras.layers.Dropout(rate=dropout, name='dropout_' + str(st.session_state['layer_count']))

    elif selectlayers == "flatten":
        layer = tf.keras.layers.Flatten(name='dropout_' + str(st.session_state['layer_count']))


    if st.button('Submit Layer'):
        lstm = tf.keras.models.load_model('lstm.h5')
        lstm.add(layer)
        st.session_state['layer_count'] += 1
        lstm.save('lstm.h5')
        st.text("Model Summary:")
        lstm.summary(print_fn=lambda x: st.text(x))
    
    if st.button('Clear Model'):
        lstm = tf.keras.models.Sequential()
        lstm.add(tf.keras.Input(shape=(num_feature,1)))
        lstm.save('lstm.h5')
        st.session_state['layer_count'] = 0












st.text("Input data file and trainning")
# File uploader
uploaded_file = st.file_uploader("Upload file: last column should be labels")

# Columns for input parameters
col1, col2, col3 = st.columns([20, 20, 20])
with col1:
    testpercentage = st.number_input("Enter test sample percentage")
with col2:
    epochnum = int(st.number_input("Enter number of epochs"))
with col3:
    batchnum = int(st.number_input("Enter batch size"))

if quantumcircuit=="Basic Entangling":
    col11, col21 = st.columns([20, 20])
    with col11:
        n_layers = int(st.number_input("Enter n-layers"))
    with col21:
        n_qubits = int(st.number_input("Enter n_qubits"))


elif quantumcircuit=="TTN":
    col11, col21 = st.columns([20,20])
    with col11:
        t_qubits= int(st.number_input("Enter number of TTN qubit (8,4)"))
    with col21:
        gate= st.text_input("Enter gate: RX,RY,RZ")
elif quantumcircuit=="MPS":
    col11, col21 = st.columns([20,20])
    with col11:
        t_qubits= int(st.number_input("Enter number of MPS qubit (8,4)"))
    with col21:
        gate= st.text_input("Enter gate: RX,RY,RZ")
    # st.image('MPS.png',width=200)
elif quantumcircuit=="user_defined":
    # st.title("🧪 Quantum Circuit Builder with PennyLane")

    # Sidebar for user inputs
    # st.sidebar.header("Configure Your Quantum Circuit")
    n_qubits = int(st.number_input("Enter n_qubits"))
    from PIL import Image

    uploaded_file2 = st.file_uploader("Choose an image for quantum circuit", type=["jpg", "png", "jpeg"])

    if uploaded_file2 is not None:
        image_crkt = Image.open(uploaded_file2)
        st.image(image_crkt, caption="User_defined_crkt", width=300)



if st.button('Submit file'):
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        data = data.interpolate(method='ffill', limit_direction='forward', axis=0)
        # profile = ProfileReport(data)
        # profile.to_file("my_report.html")
        # import streamlit as st
        # import streamlit.components.v1 as components
        # path_to_html = "./my_report.html" 

        # with open(path_to_html,'r') as f: 
        #     html_data = f.read()

        # # Show in webpage
        # st.header("Show an external HTML")
        # st.components.v1.html(html_data,scrolling=True, height=500)
        y = data.iloc[:, -1]
        numberclass = len(np.unique(y))
        y = tf.keras.utils.to_categorical(y, num_classes=numberclass)
        X = data.iloc[:, :-1]
    else:
        st.success("Please provide input file")

    # Standardize data
    scaler = StandardScaler()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=testpercentage, random_state=42)
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)


    if optioncircuit!="ANN":
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1],1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1],1))

    # Initialize session state
    



    opt = tf.keras.optimizers.SGD(learning_rate=0.001)
    if optioncircuit=="ANN":
     ann2 = tf.keras.models.load_model('ann.h5')
    elif optioncircuit=="CNN":
        ann2 = tf.keras.models.load_model('cnn.h5')
    elif optioncircuit=="LSTM":
        ann2 = tf.keras.models.load_model('lstm.h5')

    if quantumcircuit=="Basic Entangling":
        from quantum_circuits.Basic_entangling_layer import basic_entangling_layer
        qlayer = basic_entangling_layer(n_layers, n_qubits)
    
    elif quantumcircuit=="TTN":
        from quantum_circuits.TTN_layer import TTN_layer
        qlayer= TTN_layer(t_qubits,gate)

    elif quantumcircuit=="MPS":
        from quantum_circuits.MPS_layer import MPS_layer
        qlayer= MPS_layer(t_qubits,gate)

    elif quantumcircuit=="user_defined":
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


    
    layer._name = 'qlayer' + str(st.session_state['layer_count']+1)
    clayer = tf.keras.layers.Dense(units=int(numberclass), activation='softmax', name='dense_' + str(st.session_state['layer_count']))
    layer._name = 'clayer' + str(st.session_state['layer_count']+2)
    ann2.add(qlayer)
    ann2.add(clayer)

    print(ann2.summary())
    ann2.compile(opt, loss='categorical_crossentropy', metrics=["accuracy"])
    ann2.fit(X_train, y_train, epochs=epochnum, batch_size=batchnum)

    # results = ann.evaluate(X_test, y_test)
    # y_pred = ann.predict(X_test)
    # y_pred_pool = np.argmax(y_pred, axis=1)
    # y_test_pool = np.argmax(y_test, axis=1)

    results = ann2.evaluate(X_test, y_test)

    y_pred=ann2.predict(X_test)
    y_pred_pool= np.argmax(y_pred,axis=1)
    y_test_pool= np.argmax(y_test,axis=1)
    cm = confusion_matrix(y_test_pool, y_pred_pool)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.savefig("xyz.png")
    col1, col2 = st.columns([20,20])
    with col1:
        st.image('xyz.png',width= 400)
    with col2:
        st.success('loss, accuracy:    '+str(results))
    # st.success(f'Loss, Accuracy: {results}')



        