import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

#  split dataset
dataset = load_dataset("nyu-mll/glue", "sst2")
data = dataset["train"].shuffle(seed=42)

train_data = data.select(range(2000))
val_data = data.select(range(2000, 2500))
test_data = data.select(range(2500, 3000))

# Load model
model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenization of data
train_inputs = tokenizer(list(train_data["sentence"]),padding=True, truncation=True,max_length=128, return_tensors="pt")
val_inputs = tokenizer(list(val_data["sentence"]),padding=True, truncation=True,max_length=128, return_tensors="pt")

test_inputs = tokenizer(list(test_data["sentence"]),padding=True, truncation=True,max_length=128, return_tensors="pt")

# Create tensor datasets
train_dataset = TensorDataset(
    train_inputs["input_ids"],train_inputs["attention_mask"],torch.tensor(list(train_data["label"]))
)

val_dataset = TensorDataset(val_inputs["input_ids"],val_inputs["attention_mask"],torch.tensor(list(val_data["label"])))
test_dataset = TensorDataset(test_inputs["input_ids"],test_inputs["attention_mask"],torch.tensor(list(test_data["label"])))

#DataLoaders for truncate
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)
test_loader = DataLoader(test_dataset, batch_size=8)

# Load pretrained model
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
optimizer = AdamW(model.parameters(), lr=2e-5)

# Evaluate
def evaluate(loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predictions = outputs.logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += len(labels)

    return correct / total * 100


# Fine-tuning
for epoch in range(3):
    model.train()

    for input_ids, attention_mask, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}/3")
    print(f"Validation Accuracy: {evaluate(val_loader):.2f}%")


model.eval()

while True:
    sentence = input("\nEnter a sentence (or type exit): ")

    if sentence.lower() == "exit":
        break

    inputs = tokenizer(sentence, return_tensors="pt",truncation=True, max_length=128)

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = outputs.logits.argmax(dim=1).item()

    if prediction == 0:
        print("Negative")
    else:
        print(" Positive")


















