# Tokenizers — Learner Notes

Source: [Hugging Face LLM Course — Tokenizers](https://huggingface.co/learn/llm-course/chapter2/4)

## Purpose and algorithms

Tokenizers translate text into numeric model inputs and convert generated IDs back into readable text. Word-based tokenization is simple but needs a large vocabulary and can produce unknown tokens. Character-based tokenization has broad coverage but creates longer, less meaningful sequences. Subword tokenization balances vocabulary size, coverage, and semantic units by keeping frequent words intact and splitting rare words into meaningful pieces.

Common subword approaches include byte-level BPE (GPT-2), WordPiece (BERT), and SentencePiece or Unigram for several multilingual models.

## Core tokenizer operations

- Load the tokenizer paired with a checkpoint using `AutoTokenizer.from_pretrained()`; this preserves the tokenization rules and vocabulary expected by the pretrained model.
- `tokenize()` exposes text-to-token splitting, `convert_tokens_to_ids()` maps tokens to vocabulary IDs, and `decode()` reconstructs readable text from IDs.
- Direct tokenizer calls combine these steps and add model-specific special tokens where required.
- `save_pretrained()` and `from_pretrained()` support local persistence and reuse, just as they do for models.

## Hands-on practice

[transformerLibsExamples7.py](../examples/transformerLibsExamples7.py) loaded BERT tokenizers through both `BertTokenizer` and `AutoTokenizer`, saved and reloaded a local tokenizer, and contains Hub-sharing calls. It inspected WordPiece output for “Transformer,” converted tokens to IDs, compared that with `encode()` (which includes special tokens), and decoded IDs back to text. No remote publishing outcome is recorded here.
