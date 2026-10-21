from transformers.utils import logging
logging.set_verbosity_error()
logging.disable_progress_bar()

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

sequence = "I've been waiting for a HuggingFace course my whole life."

tokens = tokenizer.tokenize(sequence)
ids = tokenizer.convert_tokens_to_ids(tokens)

tokens = tokenizer.tokenize(sequence)
ids = tokenizer.convert_tokens_to_ids(tokens)
input_ids = torch.tensor(ids)
# print("Input IDs:", input_ids)
# Output:
# Input IDs: tensor([ 1045,  1005,  2310,  2042,  3403,  2005,  1037, 17662, 12172,  2607, 2026,  2878,  2166,  1012])

# This line will fail.
# model(input_ids)
# Error:
# The size of tensor a (14) must match the size of tensor b (512) at non-singleton dimension 1

# The problem is that we sent a single sequence to the model, whereas 🤗 Transformers models expect multiple sentences by default.
input_ids = torch.tensor([ids])
# print("Input IDs:", input_ids)

output = model(input_ids)
# print("Logits:", output.logits)
# Output:
# Input IDs: tensor([[ 1045,  1005,  2310,  2042,  3403,  2005,  1037, 17662, 12172,  2607, 2026,  2878,  2166,  1012]])
# Logits: tensor([[-2.7276,  2.8789]], grad_fn=<AddmmBackward0>)

# Batching is the act of sending multiple sentences through the model, all at once.Batching allows the model to work when you feed it multiple sentences. Using multiple sequences is just as simple as building a batch with a single sequence. There’s a second issue, though. When you’re trying to batch together two (or more) sentences, they might be of different lengths. To work around this problem, we usually pad the inputs.

# Attention masks are tensors with the exact same shape as the input IDs tensor, filled with 0s and 1s: 1s indicate the corresponding tokens should be attended to, and 0s indicate the corresponding tokens should not be attended to (i.e., they should be ignored by the attention layers of the model).

# With Transformer models, there is a limit to the lengths of the sequences we can pass the models. Most models handle sequences of up to 512 or 1024 tokens, and will crash when asked to process longer sequences. There are two solutions to this problem:
#     - Use a model with a longer supported sequence length.
#     - Truncate your sequences.

# Models have different supported sequence lengths, and some specialize in handling very long sequences. Longformer is one example, and another is LED. If you’re working on a task that requires very long sequences, we recommend you take a look at those models.

