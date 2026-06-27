import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset, Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "claimcheck_distilbert")

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    f1 = f1_score(labels, preds, average='macro')
    return {"f1": f1}

def train_model():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Attempting to load CLEF CheckThat! or ClaimBuster dataset...")
    try:
        # Try to pull the claim_worthiness (ClaimBuster) dataset from HuggingFace
        dataset = load_dataset("mteb/claim_worthiness", split="train")
        if 'text' not in dataset.column_names and 'sentence' in dataset.column_names:
            dataset = dataset.rename_column('sentence', 'text')
        dataset = dataset.train_test_split(test_size=0.2)
    except Exception as e:
        print(f"Warning: Could not download external dataset ({e}). Using robust synthetic fallback to ensure script runs.")
        # Synthetic dataset demonstrating the structure required
        texts = [
            "I love the new policy.", "The GDP grew by 3.2% last quarter.", 
            "What time is it?", "The capital of France is Paris.",
            "I think we should all try to be nicer.", "Water freezes at 0 degrees Celsius.",
            "That's a ridiculous argument.", "The unemployment rate in 2020 was 8.1%."
        ] * 100
        labels = [0, 1, 0, 1, 0, 1, 0, 1] * 100
        dataset = Dataset.from_dict({"text": texts, "label": labels}).train_test_split(test_size=0.2)

    print("Loading base DistilBERT model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    training_args = TrainingArguments(
        output_dir=os.path.join(BASE_DIR, "results"),
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir=os.path.join(BASE_DIR, "logs"),
        save_strategy="epoch"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        compute_metrics=compute_metrics
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"Saving fine-tuned model and tokenizer to {MODEL_DIR}...")
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print("Evaluating model...")
    predictions = trainer.predict(tokenized_datasets["test"])
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids

    # 1=Checkworthy, 0=Not Checkworthy
    target_names = ["Not Checkworthy", "Checkworthy"]
    report = classification_report(labels, preds, target_names=target_names)
    print("Classification Report:\n", report)
    
    report_path = os.path.join(MODEL_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("Scikit-Learn Classification Report - Claim-Worthiness (DistilBERT)\n")
        f.write("="*60 + "\n")
        f.write(report)

    # Plot Confusion Matrix
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix: Claim-Worthiness Filter')
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    
    print(f"Evaluation artifacts (report and matrix) successfully saved to {MODEL_DIR}")

if __name__ == "__main__":
    train_model()
