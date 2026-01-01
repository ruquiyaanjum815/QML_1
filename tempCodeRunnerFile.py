"""Generate only the quantum circuit plot without training"""
    try:
        if quantumNetwork == "Basic Entangling":
            # Create quantum circuit plot for Basic Entangling
            dev = qml.device("default.qubit", wires=n_qubits)

            @qml.qnode(dev)
            def qnode(inputs, weights):
                qml.AngleEmbedding(inputs, wires=range(n_qubits))
                qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
                return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

            weight_shapes = {"weights": (n_layers, n_qubits)}
            inputs1 = np.random.random(size=(n_qubits,))
            weights1 = np.random.random(size=weight_shapes["weights"])

            fig, ax = qml.draw_mpl(qnode, level="device")(inputs1, weights1)
            fig.set_size_inches(8, 4)
            fig.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
            buf.seek(0)
            image_base64 = base64.b64encode(buf.read()).decode("utf-8")
            plt.close(fig)

            return {
                "image": image_base64,
                "message": "Quantum circuit plot generated successfully"
            }

        elif quantumNetwork == "TTN":
            # For TTN, you would need to implement the circuit drawing
            return {"message": "Circuit plot for TTN not yet implemented"}

        elif quantumNetwork == "MPS":
            # For MPS, you would need to implement the circuit drawing
            return {"message": "Circuit plot for MPS not yet implemented"}

        else:
            return JSONResponse(
                content={"error": f"Circuit plot not supported for {quantumNetwork}"},
                status_code=400
            )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)
