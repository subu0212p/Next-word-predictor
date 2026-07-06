pip install --upgrade datasets -q
pip uninstall fsspec -y -q
pip install fsspec -q        #I was geeting error bcz of fsspec aur datasets version like the load_dataset was throwing an error
pip install datasets -q

from datasets import load_dataset
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")   #switched from "wikitext" -> "Salesforce/wikitext": HF dropped script-based dataset loading, bare "wikitext" now throws HfUriError
print(dataset["train"][1])       #row with index 0 was empty which returned{'text':''}

pip install transformers datasets accelerate -q   #without accelerate trainer api was throwing error

from datasets import load_dataset
from transformers import GPT2Tokenizer, GPT2LMHeadModel, DataCollatorForLanguageModeling, Trainer, TrainingArguments
import torch

import random
import numpy as np

SEED = 42                      #fixed seed so training/eval numbers are reproducible run to run
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

from datasets import load_dataset

dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

train_dataset = dataset["train"].select(range(30000))      #the dataset was so big that it was taking a lot of time on cpu so i reduced the sample size of both train and validation class
val_dataset = dataset["validation"].select(range(1000))      #to run it fast i used colab gpu set up

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token       #gpt2 doesnt have built in padding tokens

def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=64)

train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["text"])
val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["text"])    #apply tokenize function on the dataset and remove raw text keeps only tokenized input

model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer))

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,
    eval_strategy="no",
    save_strategy="no",
    logging_steps=10,
    report_to="none",
    seed=SEED,                 #also fixes Trainer's internal train-dataloader shuffling
    data_seed=SEED
)        #eval_strategy could not be recognized by the transformer and throws error due to which i upgraded my transformer version

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,   #newer transformers versions removed the "tokenizer" kwarg in favor of "processing_class"
    data_collator=data_collator
)

trainer.train()     #was taking so much time on jupyter notebook(bcz of no gpu) so i shifted to colab to do it fast

import math

def compute_perplexity(eval_loss):       #function to compute perplexity
    return math.exp(eval_loss)

eval_results = trainer.evaluate()
print("Eval loss:", eval_results["eval_loss"])
print("Perplexity:", compute_perplexity(eval_results["eval_loss"]))

# ---------------------------------------------------------------------------
# Top-1 / Top-5 next-token accuracy
#
# Perplexity tells you how "surprised" the model is on average, but it doesn't
# say how often the model's actual guess is right. Top-1/Top-5 accuracy do:
#   - Top-1 accuracy: at each position, take the model's single highest-
#     probability next token. % of positions where that guess == the real
#     next token.
#   - Top-5 accuracy: % of positions where the real next token is ANYWHERE
#     in the model's 5 highest-probability guesses.
# Both are computed over the same val_dataset used for perplexity above.
# ---------------------------------------------------------------------------

from torch.utils.data import DataLoader

def compute_topk_accuracy(model, dataset, k_values=(1, 5), batch_size=8, device=None):
    if device is None:
        device = model.device
    model.eval()

    def collate(batch):
        input_ids = torch.tensor([ex["input_ids"] for ex in batch])
        attention_mask = torch.tensor([ex["attention_mask"] for ex in batch])
        return input_ids, attention_mask

    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate)

    correct = {k: 0 for k in k_values}
    total_tokens = 0
    max_k = max(k_values)

    with torch.no_grad():
        for input_ids, attention_mask in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            # standard language-modeling shift: logits at position i predict token i+1
            shift_logits = logits[:, :-1, :]
            shift_labels = input_ids[:, 1:]
            shift_mask = attention_mask[:, 1:]  # 0 = padding, ignore those positions

            topk_preds = shift_logits.topk(max_k, dim=-1).indices  # (batch, seq_len-1, max_k)

            for k in k_values:
                match = (topk_preds[:, :, :k] == shift_labels.unsqueeze(-1)).any(dim=-1)
                correct[k] += (match * shift_mask).sum().item()

            total_tokens += shift_mask.sum().item()

    return {k: correct[k] / total_tokens for k in k_values}

topk_results = compute_topk_accuracy(model, val_dataset, k_values=(1, 5))
print("Top-1 accuracy:", round(topk_results[1] * 100, 2), "%")
print("Top-5 accuracy:", round(topk_results[5] * 100, 2), "%")

input_text = "Area of a circle is"
inputs = tokenizer(input_text, return_tensors="pt")
inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}      #its to move the inputs to where the model is present(cpu or gpu)
outputs = model.generate(**inputs, max_new_tokens=20, do_sample=True)      #do_sample adds randomness to the prediction so that the output would be different in each run
print(tokenizer.decode(outputs[0]))
