# LLM Course

Use the chapter indexes to recap lessons and find their learner notes and practical examples. Learning progress remains in the [master roadmap](../learning-roadmap.md), following the [learning workflow](../learningWorkflow.md).

## Chapters

1. [Transformer foundations](chapters/01-transformer-foundations/README.md) — pipelines, architectures, inference, bias, and revision.
2. [Using Transformers](chapters/02-using-transformers/README.md) — models, tokenizers, batches, direct inference, and deployment options.
3. [Fine-tuning a pretrained model](chapters/03-fine-tuning-pretrained-models/README.md) — dataset processing, training APIs, custom loops, and distributed-training foundations.
4. [Sharing models and tokenizers](chapters/04-sharing-models-and-tokenizers/README.md) — the Hugging Face Hub and model sharing.

Future chapters follow `chapters/NN-topic/`, with `notes/`, `examples/`, and a lesson index in `README.md`. Keep notes and examples linked from their chapter index and record confirmed progress in the master roadmap.

## Local setup

For a Windows setup, see the [step-by-step Windows guide](WINDOWS-SETUP.md).

Run these commands from the repository root:

```bash
source LLMCourse/.venv/bin/activate
python -c "import sys; print(sys.executable); print(sys.base_prefix)"
python LLMCourse/chapters/02-using-transformers/examples/transformerLibsExamples8.py
```

The captured environment uses Homebrew Python 3.14.8. To recreate it when `.venv` is absent, use the matching Python installation:

```bash
"$(brew --prefix python@3.14)/bin/python3.14" -m venv LLMCourse/.venv
LLMCourse/.venv/bin/python -m pip install -r LLMCourse/requirements-local.txt
```

[requirements-local.txt](requirements-local.txt) records the installed local package versions; it is a snapshot for this macOS environment rather than a portable deployment dependency set. FFmpeg remains a host dependency installed through `brew install ffmpeg` when required.

## Shared local files

- `.venv/` holds the ignored Python environment.
- `.huggingface-token` is the ignored private credential file. Authentication in the teaching examples remains interactive.
- `modelCheckpoints/BertModel/` holds the saved BERT model and tokenizer; `modelCheckpoints/models/` holds the quantized SmolLM2 GGUF file. Checkpoint downloads remain local; the previously tracked BERT configuration is preserved.

Examples 5, 7, and 10 resolve these checkpoints relative to their own files. Examples 5 and 7 include login and Hub publishing calls. Examples 9 and 11 require serving hardware/software not yet tested in the local course setup; use the practice status in the chapter index before running them.

## Environment recovery

The previous environment is retained at `/private/tmp/ai-learning-venv-backup.XfmNfS/course-env`. It is a temporary recovery copy, and its generated activation scripts still contain their earlier location; use its Python executable directly for inspection. Temporary storage may be cleaned by the operating system.
