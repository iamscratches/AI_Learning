# Models and Tokenization — Learner Notes

Source: [Hugging Face LLM Course — Models](https://huggingface.co/learn/llm-course/chapter2/3)

## Models and checkpoints

- A checkpoint combines an architecture definition with learned weights. `AutoModel.from_pretrained()` selects the appropriate architecture from a checkpoint; a specific class such as `BertModel` can be used when the architecture is known.
- `save_pretrained()` stores both configuration and weights locally. `from_pretrained()` can load from either a Hub checkpoint identifier or a local saved directory.
- A saved configuration describes the architecture and metadata; the safe-tensors weights file holds learned parameter values. Both are needed to reconstruct the model.
- Hub sharing can publish model files and documentation, including model cards describing capabilities and limitations. Treat authentication tokens as secrets and keep them out of source files.

## Tokenized model inputs

- Tokenizers return `input_ids`, plus model-dependent fields such as `token_type_ids` for sentence membership and `attention_mask` for attended positions.
- The matching tokenizer adds special tokens expected by its pretrained model; BERT uses `[CLS]` and `[SEP]`.
- Batches must be rectangular tensors. Padding equalizes shorter sequences and uses attention-mask zeros for padding positions; truncation keeps input within the model’s supported length.

## Hands-on practice

[transformerLibsExamples5.py](../examples/transformerLibsExamples5.py) loaded `bert-base-cased` through both auto and architecture-specific model classes, saved and reloaded it locally, and contains Hub-sharing calls. [transformerLibsExamples6.py](../examples/transformerLibsExamples6.py) explored BERT encoding, decoding, paired inputs, PyTorch tensors, padding, truncation, special tokens, and passing `input_ids` to the model.

No remote publishing outcome is recorded here.
