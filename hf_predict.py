# hf_predict.py
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

# Load model and tokenizer once (from Hugging Face)
model_name = "ottoykh/Smart-Traffic"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, torch_dtype="auto")

# Example labels (you can update them after checking the model card)
labels = ["Low Traffic", "Moderate Traffic", "Heavy Traffic"]

def predict_traffic(vehicle_counts):
    # Prepare text input for the model
    text = (
        f"Cars: {vehicle_counts.get('car', 0)}, "
        f"Buses: {vehicle_counts.get('bus', 0)}, "
        f"Trucks: {vehicle_counts.get('truck', 0)}, "
        f"Bikes: {vehicle_counts.get('bike', 0)}, "
        f"Persons: {vehicle_counts.get('person', 0)}"
    )

    # Tokenize and predict
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()

    return labels[prediction]
