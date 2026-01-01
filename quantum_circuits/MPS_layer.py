############################ trail 

def MPS_layer(t_qubits,gate):
    import pennylane as qml
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    import matplotlib.pyplot as plt
    import pennylane.numpy as np
    import io, base64

    dev = qml.device("default.qubit", wires=t_qubits)
    
    def block(weights, wires):
        if gate=="RX":
            qml.RX(weights[0], wires=wires[0])
            qml.RX(weights[1], wires=wires[1])
        elif gate=="RY":
            qml.RY(weights[0], wires=wires[0])
            qml.RY(weights[1], wires=wires[1])
        else:
            qml.RZ(weights[0], wires=wires[0])
            qml.RZ(weights[1], wires=wires[1])
        qml.CNOT(wires=wires)

    # n_qubits= X_train.shape[1]
    n_qubit2 = 2
    n_layers = t_qubits-1

    dev= qml.device('default.qubit',wires=t_qubits)
    # weights= np.random.random(size=[n_layers,n_qubit2])
    @qml.qnode(dev)
    def qnode(inputs,weights):
        qml.AngleEmbedding(inputs,wires= range(t_qubits))
        qml.MPS(
        wires=range(t_qubits),
        n_block_wires=n_qubit2,
        block=block,
        n_params_block=n_qubit2,
        template_weights=weights,  
        )
        measurement= [qml.measure(wires=i) for i in range(t_qubits)]
        return [qml.expval(op=i) for i in measurement]
    weight_shapes = {"weights": (n_layers, n_qubit2)}
     # Random input + weights for visualization
    inputs1 = np.random.random(size=(t_qubits,))
    weights1 = np.random.random(size=weight_shapes["weights"])
    
    if n_layers <= 10:
        #width = max(10, n_qubits * 1.5)
        width = max(20, n_qubit2 * 8)
        #height = max(6, n_layers * 0.8)
        height = max(20, n_layers * 5)
        dpi = 150
    elif n_layers <= 20:
        width = max(14, n_qubit2 * 2.0)
        height = max(8, n_layers * 3)
        dpi = 200
    elif n_layers <= 30:
        width = max(18, n_qubit2 * 2.5)
        height = max(12, n_layers * 0.6)
        dpi = 250
    else:  # For more than 30 layers
        width = max(22, n_qubit2 * 3.0)
        height = max(16, n_layers * 0.5)
        dpi = 300

     # Create figure with dynamic size
    fig, ax = plt.subplots(figsize=(width, height))
    # Draw and convert to Base64
    qml.draw_mpl(qnode, level="device", fig=fig, ax=ax)(inputs1, weights1)
    
    plt.tight_layout(pad=3.0)
    # fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=dpi, 
                facecolor='white', edgecolor='none', 
                pad_inches=0.5, transparent=False)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)

    # clayer1 = tf.keras.layers.Dense(n_qubits, activation="relu")
    qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=t_qubits)
    return image_base64, qlayer