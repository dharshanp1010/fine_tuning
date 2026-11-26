import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

text = "I love machine learning"

inputs = tokenizer(text, return_tensors="pt")
model.eval()

with torch.no_grad():
    outputs = model(**inputs)
#raw score
logits = outputs.logits
#convert to prob
probabilities = torch.softmax(logits, dim=1)
#high prob
predicted_class = torch.argmax(probabilities, dim=1).item()

print("Logits:", logits)
print("Output shape:", logits.shape)
print("Probabilities:", probabilities)
print("Label mapping:", model.config.id2label)
#convert number to label
print("Prediction:", model.config.id2label[predicted_class])