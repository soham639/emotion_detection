from tensorflow.keras.models import load_model

print("Loading model...")

model = load_model("model/fer_model.hdf5", compile=False)

print("Model loaded successfully!")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)