import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt
import os

def generate_basic_entangling_circuit_plot(n_qubits, n_layers, gate="RX", max_layers_to_plot=3):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def qnode(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        if gate.upper() == "RZ":
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RZ)
        elif gate.upper() == "RY":
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RY)
        else:
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits), rotation=qml.RX)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (n_layers, n_qubits)}

    inputs1 = np.random.random(size=(n_qubits,))
    weights1 = np.random.random(size=weight_shapes["weights"])

    # Only keep max_layers_to_plot layers
    weights_to_plot = weights1[:max_layers_to_plot, :]

    fig, ax = qml.draw_mpl(qnode, level="device")(inputs1, weights_to_plot)

    # Increase figure size to reduce overlap
    fig_width = max(12, n_qubits * 2.0)
    fig_height = max(4, max_layers_to_plot * 1.5)
    fig.set_size_inches(fig_width, fig_height)

    # Reduce font size for tick labels
    for label in ax.get_yticklabels() + ax.get_xticklabels():
        label.set_fontsize(6)

    fig.tight_layout(pad=1.5)

    filename = "quantum_circuit_plot.png"
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Quantum circuit plot generated (showing {max_layers_to_plot} of {n_layers} layers)")
    print(f"Plot saved as {filename}")

    # Open image using default Windows image viewer
    os.startfile(filename)

if __name__ == "__main__":
    n_qubits = 8
    n_layers = 6
    gate = "RX"
    generate_basic_entangling_circuit_plot(n_qubits, n_layers, gate)
