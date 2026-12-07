
from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI()

# Load saved model only once
model_path = "fine_tuned_distilbert"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)
model.eval()


# Request format
class TextRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value


# Prediction API
@app.post("/predict")
def predict(request: TextRequest):

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    label = "POSITIVE" if prediction.item() == 1 else "NEGATIVE"

    return {
        "label": label,
        "confidence": round(confidence.item(), 4)
    }
