import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from datasets import load_dataset

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    dataset = load_dataset("imdb")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    def tokenize(batch):
        return tokenizer(batch['text'], truncation=True, padding='max_length', max_length=256)

    tokenized = dataset.map(tokenize, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    train = tokenized['train'].shuffle(seed=42).select(range(2000))

    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)

    model.train()
    for step in range(500):
        batch = train[step % len(train)]
        input_ids = batch['input_ids'].unsqueeze(0).to(device)
        attn = batch['attention_mask'].unsqueeze(0).to(device)
        labels = batch['labels'].unsqueeze(0).to(device)

        opt.zero_grad()
        out = model(input_ids, attention_mask=attn, labels=labels)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 50 == 0:
            print(f"step {step} loss {out.loss.item():.4f}")

if __name__ == "__main__":
    main()
