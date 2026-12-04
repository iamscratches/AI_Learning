from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding

raw_datasets = load_from_disk("/Users/suvnkr/Desktop/own/AI_Learning/LLMCourse/modelCheckpoints/dataset/glue_mrpc")

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)


# To keep the data as a dataset, we will use the Dataset.map() method. This also allows us some extra flexibility, if we need more preprocessing done than just tokenization. The map() method works by applying a function on each element of the dataset, so let’s define a function that tokenizes our inputs:
def tokenize_function(example):
    return tokenizer(example["sentence1"], example["sentence2"], truncation=True)


tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


# Now we’ll see how to achieve the same results as we did in the last section without using the Trainer class, implementing a training loop from scratch

tokenized_datasets = tokenized_datasets.remove_columns(["sentence1", "sentence2", "idx"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets.set_format("torch")
# print(tokenized_datasets["train"].column_names)
# Output:
# ['labels', 'input_ids', 'token_type_ids', 'attention_mask']

from torch.utils.data import DataLoader

train_dataloader = DataLoader(
    tokenized_datasets["train"], shuffle=True, batch_size=8, collate_fn=data_collator
)
eval_dataloader = DataLoader(
    tokenized_datasets["validation"], batch_size=8, collate_fn=data_collator
)

# To quickly check there is no mistake in the data processing, we can inspect a batch like this:
# for batch in train_dataloader:
#     break
# print({k: v.shape for k, v in batch.items()})
# Output:
# {'labels': torch.Size([8]), 'input_ids': torch.Size([8, 78]), 'token_type_ids': torch.Size([8, 78]), 'attention_mask': torch.Size([8, 78])}

# Now that we’re completely finished with data preprocessing (a satisfying yet elusive goal for any ML practitioner), let’s turn to the model. We instantiate it exactly as we did in the previous section:
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
# To make sure that everything will go smoothly during training, we pass our batch to this model:
# outputs = model(**batch)
# print(outputs.loss, outputs.logits.shape)
# Output:
# tensor(0.7826, grad_fn=<NllLossBackward0>) torch.Size([8, 2])
# All 🤗 Transformers models will return the loss when labels are provided, and we also get the logits (two for each input in our batch, so a tensor of size 8 x 2).

# We’re just missing two things: an optimizer and a learning rate scheduler. Since we are trying to replicate what the Trainer was doing by hand, we will use the same defaults. The optimizer used by the Trainer is AdamW, which is the same as Adam, but with a twist for weight decay regularization
from torch.optim import AdamW

optimizer = AdamW(model.parameters(), lr=5e-5)

# Finally, the learning rate scheduler used by default is just a linear decay from the maximum value (5e-5) to 0. To properly define it, we need to know the number of training steps we will take, which is the number of epochs we want to run multiplied by the number of training batches (which is the length of our training dataloader). The Trainer uses three epochs by default, so we will follow that:

from transformers import get_scheduler

num_epochs = 3
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps,
)
# print(num_training_steps)
# Output:
# 1377


# One last thing: we will want to use the GPU if we have access to one (on a CPU, training might take several hours instead of a couple of minutes). To do this, we define a device we will put our model and our batches on:
import torch

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model.to(device)
# print(device)
# Output:
# cpu

# We are now ready to train! To get some sense of when training will be finished, we add a progress bar over our number of training steps, using the tqdm library

from tqdm.auto import tqdm

progress_bar = tqdm(range(num_training_steps))

# model.train()  # Enable training behavior, such as dropout.

# # An epoch is one pass through the training dataloader.
# for epoch in range(num_epochs):       # Repeat over the training data.
#     for batch in train_dataloader:    # Process one batch at a time.
#         # Move every tensor in the batch to the chosen device
#         # (for example, CPU or your Mac's MPS GPU).
#         batch = {k: v.to(device) for k, v in batch.items()}

#         outputs = model(**batch)      # Run the model on the batch.
#         loss = outputs.loss           # Measure prediction error.
#         loss.backward()               # Compute gradients for the weights.
#         optimizer.step()              # Update the weights using the gradients.
#         lr_scheduler.step()           # Update the learning rate.
#         optimizer.zero_grad()         # Clear gradients before the next batch.
#         progress_bar.update(1)        # Advance the progress display.

# import evaluate

# metric = evaluate.load("glue", "mrpc")
# model.eval()
# for batch in eval_dataloader:
#     batch = {k: v.to(device) for k, v in batch.items()}
#     with torch.no_grad():
#         outputs = model(**batch)

#     logits = outputs.logits
#     predictions = torch.argmax(logits, dim=-1)
#     metric.add_batch(predictions=predictions, references=batch["labels"])

# print(metric.compute())

# The training loop we defined earlier works fine on a single CPU or GPU. But using the 🤗 Accelerate library, with just a few adjustments we can enable distributed training on multiple GPUs or TPUs. 🤗 Accelerate handles the complexity of distributed training, mixed precision, and device placement automatically. Starting from the creation of the training and validation dataloaders, here is what our manual training loop looks like:
# from accelerate import Accelerator
# from torch.optim import AdamW
# from transformers import AutoModelForSequenceClassification, get_scheduler

# accelerator = Accelerator()

# model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
# optimizer = AdamW(model.parameters(), lr=3e-5)

# train_dl, eval_dl, model, optimizer = accelerator.prepare(
#     train_dataloader, eval_dataloader, model, optimizer
# )

# num_epochs = 3
# num_training_steps = num_epochs * len(train_dl)
# lr_scheduler = get_scheduler(
#     "linear",
#     optimizer=optimizer,
#     num_warmup_steps=0,
#     num_training_steps=num_training_steps,
# )

# progress_bar = tqdm(range(num_training_steps))

# model.train()
# for epoch in range(num_epochs):
#     for batch in train_dl:
#         outputs = model(**batch)
#         loss = outputs.loss
#         accelerator.backward(loss)

#         optimizer.step()
#         lr_scheduler.step()
#         optimizer.zero_grad()
#         progress_bar.update(1)

