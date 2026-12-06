# Sharing Pretrained Models — Learner Notes

Source: [Hugging Face LLM Course: Sharing pretrained models](https://huggingface.co/learn/llm-course/chapter4/3)

- Create model repositories through the Hub website, `huggingface_hub`, or a Transformers `push_to_hub()` workflow. Select the appropriate personal or organization namespace and repository visibility.
- Authenticate with a token that has suitable write access. Keep credentials private and out of code and repository files.
- `Trainer` can be configured to push checkpoints during training; its final push can also generate model-card metadata. Models and tokenizers can be pushed separately to the same repository so others can load both.
- The Hub API can upload files directly; a Git workflow can instead clone the repository, save model and tokenizer artifacts, commit, and push. The lesson describes Git LFS for large files and checking which files it tracks.
- Review the repository's files and versions after upload, and document the model's intended use in a model card. Some examples in the lesson use older CLI or API names, so consult current library documentation for exact commands and limits.

## Learning status

The lesson was read; no Chapter 4 publishing or repository-management exercise has been reported.
