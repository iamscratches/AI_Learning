# AI Learning Roadmap

This is the maintained, sequential knowledge base for the local-first AI learning path. It records confirmed learning, practical work, resources, gaps, and recommended next steps without treating progress as a chronological log.

Browse chapter recaps and practice files in the [LLM Course index](LLMCourse/README.md).

## Learning Domain: Local-First AI Engineering

### Stage 0 — Local AI Lab Setup

**Status:** In progress

**Purpose:** Establish a repeatable local environment for the later LLM, application, RAG, agent, evaluation, and safety modules.

#### Confirmed setup and practical work

- Created the Git repository [iamscratches/AI_Learning](https://github.com/iamscratches/AI_Learning) to store learning progress and project work.
- Installed Ollama locally using the download instructions from [Ollama](https://ollama.com/download).
- Ran a basic local command to confirm that Ollama is installed.
- Chose the existing Rancher Desktop installation as the container runtime for this learning environment rather than Docker Desktop.
- Recreated the Transformers course virtual environment with Homebrew Python, confirming a usable local Python setup.

#### Resources

- [Free, Local-First AI Learning Roadmap](free-local-first-ai-learning-roadmap.md) — source curriculum and Stage 0 setup requirements.
- [Ollama download](https://ollama.com/download) — local Ollama installation source.
- [AI_Learning GitHub repository](https://github.com/iamscratches/AI_Learning) — project-learning progress repository.

#### Current understanding and boundaries

- Ollama is installed and its basic local availability has been checked.
- No model has been downloaded, integrated, or invoked through Ollama yet.
- Rancher Desktop is the chosen Docker-compatible environment; its availability for this roadmap has not yet been confirmed.

#### Dependencies and open items

- Create the required `learning-journal.md` file in the exercise repository, if it is not already present.
- Select and download a suitable local Ollama model.
- Run a command-line prompt successfully and document the result; this completes the Stage 0 deliverable.
- Confirm Rancher Desktop can run the required container workflow when a later module needs it.

#### Recommended next step

Download one small Ollama model appropriate for the available hardware, then run a simple command-line prompt and record the exact command, model name, result, and any issue encountered in `learning-journal.md`.

### Stage 1 — LLM Fundamentals

**Status:** In progress — basic Transformers pipeline practice complete

**Purpose:** Build a local Python and Transformers foundation for learning the mechanics and use of language models.

#### Confirmed setup and practical work

- Followed the Hugging Face LLM Course setup instructions and chose a local Python environment instead of Google Colab.
- Created the course virtual environment at `/Users/suvnkr/Desktop/own/AI_Learning/LLMCourse/.venv`.
- Installed the Transformers dependency with sentencepiece support using `pip install "transformers[sentencepiece]"`.
- Installed PyTorch using `python -m pip install torch`.
- Installed or upgraded Pillow and torchvision inside the virtual environment using `python -m pip install --upgrade Pillow torchvision`.
- Identified FFmpeg as an additional macOS host dependency, installable with `brew install ffmpeg`.
- Opened an interactive Python terminal and ran some examples from the Hugging Face LLM Course's Chapter 1, section 2.
- Watched the Hugging Face LLM Course introductory video.
- Tested `transformerLibsExamples1.py` both outside and inside the course virtual environment.
- Completed the basic Transformers examples in [transformerLibsExamples1.py](LLMCourse/chapters/01-transformer-foundations/examples/transformerLibsExamples1.py) and [transformerLibsExamples2.py](LLMCourse/chapters/01-transformer-foundations/examples/transformerLibsExamples2.py), using the current numbered sequence.
- Experimented with [transformerLibsExamples3.py](LLMCourse/chapters/01-transformer-foundations/examples/transformerLibsExamples3.py), using Gradio clients for the SmolLM2 decoding and beam-search visualizers.
- Used the same script for an intrinsic-bias fill-mask experiment with controlled gendered occupation prompts and `bert-base-uncased`.

#### Example index

| Example | Topic |
| --- | --- |
| 1–2 | Sentiment analysis for one input and a batch of inputs |
| 3 | Zero-shot classification |
| 4–5 | Text generation with a default pipeline and a selected Hub model |
| 6 | Fill-mask prediction |
| 7 | Named-entity recognition |
| 8 | Context-grounded question answering with a chat prompt |
| 9 | Summarization |
| 10 | Translation |
| 11 | Image classification |
| Additional demonstration | Automatic speech recognition with Whisper |

#### Basic Transformers learning summary

- `pipeline()` is the high-level Hugging Face abstraction that combines preprocessing, model inference, and postprocessing behind a task-oriented interface.
- A pipeline can use a default pretrained model for a task or a specifically named model from the Hugging Face Hub. Downloaded models are cached for later reuse.
- Practiced sentiment analysis for individual and batched text, interpreting the returned label and confidence score.
- Practiced zero-shot classification, providing candidate labels at inference time rather than fine-tuning a classifier for those labels.
- Practiced text generation from a prompt and controlled it with parameters such as `max_length`, `num_return_sequences`, and `max_new_tokens`. Generation can vary because it is not inherently deterministic.
- Practiced fill-mask prediction, which ranks likely replacements for a `<mask>` token.
- Practiced named-entity recognition with `aggregation_strategy="simple"`, returning grouped person, organization, and location entities with their spans and scores.
- Used an instruction-tuned chat model (`Qwen/Qwen2.5-0.5B-Instruct`) with structured `system` and `user` messages for context-grounded question answering, summarization, and translation.
- Used the image-classification pipeline with a Vision Transformer model and the automatic-speech-recognition pipeline with Whisper, showing that the same pipeline pattern extends beyond text.
- Suppressed nonessential library logs and download progress during examples with `transformers.utils.logging`.

#### Practical interpretation notes

- The context-based question-answering example is generative: the model produces an answer from the supplied context and instructions. It is not a guaranteed extractive lookup, so its output should still be checked against the context.
- The commented outputs are illustrative. Exact labels, rankings, scores, and generated text can change with model versions, model configuration, and generation settings.

#### Environment test and observation

- With `.venv` deactivated, running `python transformerLibsExamples1.py` raised `ModuleNotFoundError: No module named 'transformers'`.
- With `.venv` activated, the same script ran without error and `which python` resolved to `/Users/suvnkr/Desktop/own/AI_Learning/LLMCourse/.venv/bin/python`.
- After deactivation, `which python` resolved to `/Users/suvnkr/.local/bin/python`.

**Takeaway:** Python packages are environment-specific. Activating the course `.venv` selects the interpreter that contains the installed Transformers dependencies; the separately resolved user-level Python does not have that package available.

#### Debugging note: repaired virtual environment

The original `.venv` was created from a broken or relocated `uv` Python installation (`sys.base_prefix = /install`). It could not locate Python's standard library, including `encodings`. Reinstalling Homebrew Python alone did not repair that already-created environment.

The environment was recreated explicitly with Homebrew Python. The commands below use the current course directory and environment name; run them from the repository root:

```bash
cd LLMCourse
rm -rf .venv
brew reinstall python
"$(brew --prefix python)/bin/python3" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Use the following command to confirm that an active environment uses Homebrew Python rather than `uv`:

```bash
python -c "import sys; print(sys.executable); print(sys.base_prefix)"
```

#### Resources

- [Hugging Face LLM Course: setup](https://huggingface.co/learn/llm-course/chapter0/1) — local-environment setup guidance.
- [Hugging Face LLM Course: Chapter 1, section 2](https://huggingface.co/learn/llm-course/chapter1/2) — executed example source.
- [Hugging Face LLM Course introductory video](https://www.youtube.com/watch?v=00GKzGyWFEs) — introductory course overview.
- [Learner notes: How Transformers Work](LLMCourse/chapters/01-transformer-foundations/notes/transformers-how-they-work-notes.md) — completed summary of Hugging Face LLM Course Chapter 1, section 4.
- [Hugging Face LLM Course: How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1/4) — source material for the learner notes.
- [Learner notes: How Transformers Solve Tasks](LLMCourse/chapters/01-transformer-foundations/notes/transformers-task-solving-notes.md) — completed summary of Hugging Face LLM Course Chapter 1, section 5.
- [Hugging Face LLM Course: How 🤗 Transformers solve tasks](https://huggingface.co/learn/llm-course/chapter1/5) — source material for the learner notes.
- [Learner notes: Transformer Architectures](LLMCourse/chapters/01-transformer-foundations/notes/transformer-architectures-notes.md) — completed summary of Hugging Face LLM Course Chapter 1, section 6.
- [Hugging Face LLM Course: Transformer Architectures](https://huggingface.co/learn/llm-course/chapter1/6) — source material for the learner notes.
- [Learner notes: Chapter 1 Foundations Quiz](LLMCourse/chapters/01-transformer-foundations/notes/chapter1-foundations-quiz-notes.md) — completed quiz revision notes for Hugging Face LLM Course Chapter 1, section 7.
- [Hugging Face LLM Course: Ungraded quiz](https://huggingface.co/learn/llm-course/chapter1/7) — source material for the learner notes.
- [Learner notes: LLM Text Generation Inference](LLMCourse/chapters/01-transformer-foundations/notes/llm-text-generation-inference-notes.md) — completed summary and hands-on practice notes for Hugging Face LLM Course Chapter 1, section 8.
- [Hugging Face LLM Course: Deep dive into Text Generation Inference with LLMs](https://huggingface.co/learn/llm-course/chapter1/8) — source material for the learner notes.
- [Learner notes: Bias and Limitations](LLMCourse/chapters/01-transformer-foundations/notes/bias-and-limitations-notes.md) — completed summary and intrinsic-bias practice notes for Hugging Face LLM Course Chapter 1, section 9.
- [Hugging Face LLM Course: Bias and limitations](https://huggingface.co/learn/llm-course/chapter1/9) — source material for the learner notes.
- [Learner notes: Chapter 1 Summary](LLMCourse/chapters/01-transformer-foundations/notes/chapter1-summary-notes.md) — completed consolidation notes for Hugging Face LLM Course Chapter 1, section 10.
- [Hugging Face LLM Course: Summary](https://huggingface.co/learn/llm-course/chapter1/10) — source material for the learner notes.

#### Current understanding and boundaries

- A local Python environment for the Transformers course is available and has the listed dependencies installed.
- The relationship between virtual-environment activation, interpreter selection, and package availability has been practically verified.
- Some Chapter 1, section 2 examples were executed interactively.
- Specific examples, their outputs, and the concepts confirmed by those runs have not yet been recorded.
- Completed the Chapter 1, section 4 reading on Transformer pretraining, transfer learning, attention, architecture families, and checkpoints; see the linked learner notes.
- Completed the Chapter 1, section 5 reading on how task inputs, model architectures, task heads, and outputs fit together across language, audio, and vision; see the linked learner notes.
- Completed the Chapter 1, section 6 reading on architecture selection and attention variants for long inputs; see the linked learner notes.
- Completed the ungraded Chapter 1 foundations quiz; the reinforcement topics are recorded in the linked learner notes. No score was provided.
- Completed the Chapter 1, section 8 reading and practiced decoding and beam-search visualizer calls; see the linked learner notes.
- Completed the Chapter 1, section 9 reading and an intrinsic-bias fill-mask experiment; see the linked learner notes.
- Completed the Chapter 1 summary section, consolidating the recorded foundations and identifying direct Transformers usage as the next learning focus.

#### Dependencies and open items

- Record the particular examples run, observed outputs, and any questions or errors.
- Install and verify FFmpeg with `brew install ffmpeg` when it is needed; successful installation has not yet been confirmed.
- Continue the curriculum's LLM fundamentals topics: tokens, prompts, context, structured output, embeddings, inference, and model limitations.
- Use the local setup to connect the course work to the separate Ollama model-delivery requirement from Stage 0.

#### Recommended next step

Repeat one Chapter 1, section 2 example in a saved script or notebook, then document the code's purpose, its output, and the concept it demonstrates before moving to the next course section.

#### Module 1.2 — Using Hugging Face Transformers

**Status:** In progress — Chapter 2 basic usage and end-of-chapter quiz complete

**Purpose:** Move from high-level `pipeline()` calls to explicit tokenization, model execution, task heads, and postprocessing.

**Confirmed learning and practice:** Completed the Chapter 2 introduction and “Behind the pipeline” reading, then reproduced the sentiment-analysis pipeline internals in [transformerLibsExamples4.py](LLMCourse/chapters/02-using-transformers/examples/transformerLibsExamples4.py).

**Source material:**

- [Learner notes: Behind the Pipeline](LLMCourse/chapters/02-using-transformers/notes/behind-the-pipeline-notes.md) — Chapter 2, sections 1–2 summary and practice record.
- [Hugging Face LLM Course: Chapter 2 introduction](https://huggingface.co/learn/llm-course/chapter2/1)
- [Hugging Face LLM Course: Behind the pipeline](https://huggingface.co/learn/llm-course/chapter2/2)
- [Learner notes: Models and Tokenization](LLMCourse/chapters/02-using-transformers/notes/models-and-tokenization-notes.md) — Chapter 2, section 3 summary and practice record.
- [Hugging Face LLM Course: Models](https://huggingface.co/learn/llm-course/chapter2/3)
- [Learner notes: Tokenizers](LLMCourse/chapters/02-using-transformers/notes/tokenizers-notes.md) — Chapter 2, section 4 summary and practice record.
- [Hugging Face LLM Course: Tokenizers](https://huggingface.co/learn/llm-course/chapter2/4)
- [Learner notes: Handling Multiple Sequences](LLMCourse/chapters/02-using-transformers/notes/handling-multiple-sequences-notes.md) — Chapter 2, section 5 summary and practice record.
- [Hugging Face LLM Course: Handling multiple sequences](https://huggingface.co/learn/llm-course/chapter2/5)
- [Learner notes: Putting It All Together](LLMCourse/chapters/02-using-transformers/notes/putting-it-all-together-notes.md) — Chapter 2, section 6 summary.
- [Hugging Face LLM Course: Putting it all together](https://huggingface.co/learn/llm-course/chapter2/6)
- [Learner notes: Chapter 2 Completion and Deployment](LLMCourse/chapters/02-using-transformers/notes/chapter2-completion-and-deployment-notes.md) — Chapter 2, sections 7–8 summary and practice record.
- [Hugging Face LLM Course: Basic usage completed](https://huggingface.co/learn/llm-course/chapter2/7)
- [Hugging Face LLM Course: Optimized Inference Deployment](https://huggingface.co/learn/llm-course/chapter2/8)
- [Learner notes: Chapter 2 End-of-Chapter Quiz](LLMCourse/chapters/02-using-transformers/notes/chapter2-end-of-chapter-quiz-notes.md) — completed quiz revision notes for Chapter 2, section 9.
- [Hugging Face LLM Course: End-of-chapter quiz](https://huggingface.co/learn/llm-course/chapter2/9)

**Current learning position:** Chapter 2 basic direct-Transformers usage and its quiz are complete. Local llama.cpp direct-model generation has been practiced; TGI and vLLM are understood as deployment options but remain untested in this environment. Dynamic padding of a mixed-length batch with an attention mask was subsequently practiced in Chapter 3; manually constructing one remains optional reinforcement.

**Recommended next step:** Continue to Chapter 4 on sharing models and tokenizers; the Chapter 3 quiz is complete.

#### Module 1.3 — Fine-Tuning a Pretrained Model

**Status:** Chapter 3 reading and end-of-chapter quiz complete

**Purpose:** Learn to adapt a pretrained Transformer to a specific task with task-relevant data, moving from inference to a repeatable training workflow.

**Confirmed learning:** Completed the Chapter 3 introduction and data-processing lesson. The chapter frames fine-tuning around efficient Hub dataset processing, the high-level `Trainer` API, custom PyTorch training loops, distributed training with Accelerate, evaluation, and current fine-tuning practices. The stated practical target is fine-tuning BERT for text classification. Practiced loading a locally saved GLUE MRPC dataset, inspecting its schema and sample labels, batched pair tokenization with `bert-base-uncased`, and dynamic padding with `DataCollatorWithPadding` in [llmCourseExample1.py](LLMCourse/chapters/03-fine-tuning-pretrained-models/examples/llmCourseExample1.py).

**Source material:**

- [Learner notes: Fine-Tuning a Pretrained Model — Introduction](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/fine-tuning-introduction-notes.md)
- [Hugging Face LLM Course: Chapter 3 introduction](https://huggingface.co/learn/llm-course/chapter3/1)
- [Learner notes: Processing Training Data](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/processing-training-data-notes.md)
- [Hugging Face LLM Course: Processing the data](https://huggingface.co/learn/llm-course/chapter3/2)
- [Learner notes: Fine-Tuning with Trainer](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/trainer-fine-tuning-notes.md) — concepts and practice observations.
- [Hugging Face LLM Course: Fine-tuning a model with the Trainer API](https://huggingface.co/learn/llm-course/chapter3/3)
- [Learner notes: A Full Training Loop](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/full-training-loop-notes.md) — manual and Accelerate workflow and practice.
- [Hugging Face LLM Course: A full training loop](https://huggingface.co/learn/llm-course/chapter3/4)
- [Learner notes: Understanding Learning Curves](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/learning-curves-notes.md) — curve interpretation and practice.
- [Hugging Face LLM Course: Understanding Learning Curves](https://huggingface.co/learn/llm-course/chapter3/5)
- [Learner notes: Fine-Tuning, Check!](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/fine-tuning-chapter-summary-notes.md) — chapter recap.
- [Hugging Face LLM Course: Fine-tuning, Check!](https://huggingface.co/learn/llm-course/chapter3/6)
- [Learner notes: Chapter 3 End-of-Chapter Quiz](LLMCourse/chapters/03-fine-tuning-pretrained-models/notes/chapter3-end-of-chapter-quiz-notes.md) — chapter revision notes.
- [Hugging Face LLM Course: Chapter 3 end-of-chapter quiz](https://huggingface.co/learn/llm-course/chapter3/7)

**Current learning position:** Completed the Trainer lesson and experimented with [llmCourseExample2.py](LLMCourse/chapters/03-fine-tuning-pretrained-models/examples/llmCourseExample2.py). Its recorded three-epoch BERT run reports validation accuracy up to 0.875 and F1 up to 0.9113 at epoch 2. The current code has metric initialization commented out, so it needs restoration to reproduce evaluation.

**Further practice:** Completed the full training loop reading and experimented with [llmCourseExample3.py](LLMCourse/chapters/03-fine-tuning-pretrained-models/examples/llmCourseExample3.py) and [train.py](LLMCourse/chapters/03-fine-tuning-pretrained-models/examples/train.py), covering manual PyTorch training, evaluation, and Accelerate. The files do not record a training-loop evaluation score or distributed-run result.

Completed the learning-curves reading and experimented with [llmCourseExample4.py](LLMCourse/chapters/03-fine-tuning-pretrained-models/examples/llmCourseExample4.py), which configures local TensorBoard logging and early stopping. No curve or early-stopping outcome is recorded; its current `EarlyStoppingCallback` import is missing.

Completed the Chapter 3 recap, consolidating dataset preparation, Trainer and custom loops, evaluation, and training optimization concepts.

Completed the Chapter 3 end-of-chapter quiz. No score or certificate outcome was provided.

**Gaps and dependencies:** Manual construction of a padded batch remains optional reinforcement. Advanced training configurations remain to be explored; example 2's current metric initialization needs attention before rerunning evaluation.

**Recommended next step:** Continue Chapter 4 with model cards, while retaining the practical gaps above for reinforcement.

#### Module 1.4 — Sharing Models and Tokenizers

**Status:** In progress — Chapter 4 sections 1–3 complete

**Confirmed learning:** Read the Hugging Face Hub introduction, covering discovery and reuse of models and datasets across different domains, Git-based model repositories, and the role of sharing. No Chapter 4 publishing or repository-management exercise has been reported.

Completed the pretrained-model lesson and experimented with French and romanized Bengali fill-mask pipelines and direct model loading in [llmCourseExample1.py](LLMCourse/chapters/04-sharing-models-and-tokenizers/examples/llmCourseExample1.py). Recorded predictions illustrate that model scores do not guarantee sensible completions.

Completed the sharing-pretrained-models lesson, covering authentication, repository creation, uploading models and tokenizers, and Git-based workflows.

**Source material:**

- [Learner notes: The Hugging Face Hub](LLMCourse/chapters/04-sharing-models-and-tokenizers/notes/hugging-face-hub-notes.md)
- [Hugging Face LLM Course: The Hugging Face Hub](https://huggingface.co/learn/llm-course/chapter4/1)
- [Learner notes: Using Pretrained Models](LLMCourse/chapters/04-sharing-models-and-tokenizers/notes/using-pretrained-models-notes.md)
- [Hugging Face LLM Course: Using pretrained models](https://huggingface.co/learn/llm-course/chapter4/2)
- [Learner notes: Sharing Pretrained Models](LLMCourse/chapters/04-sharing-models-and-tokenizers/notes/sharing-pretrained-models-notes.md)
- [Hugging Face LLM Course: Sharing pretrained models](https://huggingface.co/learn/llm-course/chapter4/3)

**Recommended next step:** Read Chapter 4, section 4 on building a model card. A Hugging Face account is needed for repository-management exercises.

### Upcoming Sequence

1. Basic local AI application: API and simple interface.
2. RAG fundamentals, evaluation, controlled tool workflows, agents, test automation, performance analysis, security, and safe SDLC integration.

See the [source learning roadmap](free-local-first-ai-learning-roadmap.md) for the detailed module sequence and supplied resources.
