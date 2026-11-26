import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model

dataset = load_dataset("nyu-mll/glue", "sst2")
data = dataset["train"].shuffle(seed=42)

train_data = data.select(range(2000))
val_data = data.select(range(2000, 2500))
test_data = data.select(range(2500, 3000))

model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

train_inputs = tokenizer(list(train_data["sentence"]),padding=True, truncation=True,max_length=128, return_tensors="pt")
val_inputs = tokenizer(list(val_data["sentence"]),padding=True, truncation=True,max_length=128, return_tensors="pt")
test_inputs = tokenizer(list(test_data["sentence"]),padding=True, truncation=True,max_length=128, return_tensors="pt")

train_dataset = TensorDataset(train_inputs["input_ids"],train_inputs["attention_mask"],torch.tensor(list(train_data["label"])))
val_dataset = TensorDataset(val_inputs["input_ids"],val_inputs["attention_mask"],torch.tensor(list(val_data["label"])))
test_dataset = TensorDataset(test_inputs["input_ids"],test_inputs["attention_mask"],torch.tensor(list(test_data["label"])))

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)
test_loader = DataLoader(test_dataset, batch_size=16)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_lin", "v_lin"],
    lora_dropout=0.1,
    task_type="SEQ_CLS",
    modules_to_save=["pre_classifier", "classifier"]
)
model = get_peft_model(model, config)
#trainable parameters(Query,value)
model.print_trainable_parameters()

optimizer = AdamW(model.parameters(), lr=2e-4)

#training
for epoch in range(3):
    model.train()
    running_loss = 0
    correct = 0
    total = 0

    for input_ids, attention_mask, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,attention_mask=attention_mask,labels=labels)

        loss = outputs.loss
        loss.backward()
        optimizer.step() #freeze original parameters , update A and B

        running_loss += loss.item() * labels.size(0) #mean batch loss 

        predictions = outputs.logits.argmax(dim=1) #returns prediction from logits
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    print(
        f"Epoch {epoch + 1} | "
        f"Train Loss: {running_loss / total:.4f} | "
        f"Train Accuracy: {100 * correct / total:.2f}%"
    )

#validate mode
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for input_ids, attention_mask, labels in val_loader:
            outputs = model(
                input_ids=input_ids,attention_mask=attention_mask,labels=labels)

            test_loss += outputs.loss.item() * labels.size(0)

            predictions = outputs.logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    print(
        f"Val Loss: {test_loss / total:.4f} | "
        f"Val Accuracy: {100 * correct / total:.2f}%"
    )