
################ trial ---- working 


def basic_entangling_layer(n_layers, n_qubits, gate):
    import io, base64
    import pennylane.numpy as np
    import pennylane as qml
    import tensorflow as tf
    import matplotlib.pyplot as plt

    # Quantum device
    dev = qml.device("default.qubit", wires=n_qubits)

    # QNode definition
    @qml.qnode(dev)
    def qnode(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        if gate == "RZ":
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RZ)
        elif gate == "RY":
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RY)
        else:
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RX)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (n_layers, n_qubits)}

    # Random input + weights for visualization
    inputs1 = np.random.random(size=(n_qubits,))
    weights1 = np.random.random(size=weight_shapes["weights"])

    # Dynamic sizing based on layers and qubits
    if n_layers <= 10:
        #width = max(10, n_qubits * 1.5)
        width = max(20, n_qubits * 8)
        #height = max(6, n_layers * 0.8)
        height = max(20, n_layers * 5)
        dpi = 150
    elif n_layers <= 20:
        width = max(14, n_qubits * 2.0)
        height = max(8, n_layers * 3)
        dpi = 200
    elif n_layers <= 30:
        width = max(18, n_qubits * 2.5)
        height = max(12, n_layers * 0.6)
        dpi = 250
    else:  # For more than 30 layers
        width = max(22, n_qubits * 3.0)
        height = max(16, n_layers * 0.5)
        dpi = 300

    # Create figure with dynamic size
    fig, ax = plt.subplots(figsize=(width, height))
    
    # Draw the circuit
    qml.draw_mpl(qnode, level="device", fig=fig, ax=ax)(inputs1, weights1)
    
    # Adjust layout
    plt.tight_layout(pad=3.0)
    
    # Save with high quality
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight', dpi=dpi, 
                facecolor='white', edgecolor='none', 
                pad_inches=0.5, transparent=False)
    
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    
    qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)

    return image_base64, qlayer




