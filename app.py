import streamlit as st
from PIL import Image
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

st.set_page_config(page_title="Vehicle Classification", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.eval()
    return model, weights

model, weights = load_model()
preprocess = weights.transforms()
labels = weights.meta["categories"]

# ImageNet labels are grouped into simple vehicle classes.
vehicle_words = {
    "Car": ["car", "sports car", "racer", "limousine", "convertible", "cab", "taxi",
            "jeep", "pickup", "beach wagon", "station wagon", "minivan", "Model T"],
    "Bus": ["bus", "school bus", "minibus", "trolleybus"],
    "Truck": ["truck", "pickup", "trailer", "tow truck", "garbage truck", "fire engine"],
    "Motorcycle": ["motorcycle", "moped", "motor scooter", "scooter"],
    "Bicycle": ["bicycle", "mountain bike", "bicycle-built-for-two"],
}

def classify_vehicle(predictions):
    best_label = predictions[0][1].lower()
    for vehicle_class, words in vehicle_words.items():
        if any(word.lower() in best_label for word in words):
            return vehicle_class, predictions[0][2], predictions[0][1]
    return "Other / Not a supported vehicle", predictions[0][2], predictions[0][1]

st.title("🚗 Vehicle Classification")
st.write("Upload a vehicle image and the AI model will predict its vehicle category.")

uploaded = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Classifying..."):
        tensor = preprocess(image).unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top_probs, top_ids = torch.topk(probabilities, 5)

        predictions = [
            (int(idx), labels[int(idx)], float(prob))
            for prob, idx in zip(top_probs, top_ids)
        ]

        vehicle_class, confidence, original_label = classify_vehicle(predictions)

    st.success(f"Prediction: {vehicle_class}")
    st.metric("Confidence", f"{confidence * 100:.2f}%")
    st.info(f"Model's detailed label: {original_label}")

    st.subheader("Top 5 model predictions")
    for _, label, prob in predictions:
        st.write(f"**{label}** — {prob * 100:.2f}%")

st.divider()
st.caption("Vehicle Classification Project | Built with Python, PyTorch and Streamlit")
