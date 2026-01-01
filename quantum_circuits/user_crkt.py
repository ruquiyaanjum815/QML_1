import pennylane as qml
from pennylane import numpy as np

def user_crkt(n_qubits):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def qnode(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))

        for i in range(n_qubits):
            if i == 0:
                qml.RX(weights[0, i], wires=i)
            else:
                qml.RY(weights[0, i], wires=i)
        qml.CNOT(wires=[0, 1])
        qml.RX(weights[1, 1], wires=1)
        qml.CNOT(wires=[1, 2])
        qml.RX(weights[1, 2], wires=2)
        qml.CNOT(wires=[2, 3])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (2, n_qubits)}
    qlayer = qml.qnn.KerasLayer(qnode, weight_shapes, output_dim=n_qubits)
    return qlayer