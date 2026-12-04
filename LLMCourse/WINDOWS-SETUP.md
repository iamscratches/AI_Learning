# Windows setup for the LLM course

These steps use PowerShell in Windows Terminal and cover the course examples through Chapter 3. They require internet access for package, model, and dataset downloads. They have not yet been tested on Windows; the existing `requirements-local.txt` is a macOS environment snapshot, not a portable requirements file.

## 1. Install Python

1. Download and install 64-bit Python 3.12 from [Python downloads for Windows](https://www.python.org/downloads/windows/). This is a practical starting version for Windows; the existing Mac environment uses Python 3.14.
2. If offered, select **Add Python to PATH** during installation.
3. Close and reopen Windows Terminal, select a PowerShell tab, and check:

   ```powershell
   py -3.12 --version
   ```

You should see a Python 3.12 version. If `py` is not recognized, reopen the terminal and consult the [Python Windows guide](https://docs.python.org/3/using/windows.html).

## 2. Get the repository

Install [Git for Windows](https://git-scm.com/install/windows) if necessary, reopen the terminal, and check `git --version`. Then choose a location and clone:

```powershell
cd $HOME\Documents
git clone https://github.com/iamscratches/AI_Learning.git
cd AI_Learning
dir
```

You should see `README.md`, `learning-roadmap.md`, and `LLMCourse`. If the repository requires authentication, follow Git's prompt. If you already have a copy, change into its root folder instead. Only committed and pushed changes are included in a clone; transfer other changes separately.

All commands below assume the current directory is the repository root.

## 3. Create a virtual environment

```powershell
py -3.12 -m venv LLMCourse\.venv
.\LLMCourse\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
```

The prompt should begin with `(.venv)`, and the executable should end in `AI_Learning\LLMCourse\.venv\Scripts\python.exe`.

If PowerShell blocks activation, you can instead replace `python` in the following commands with `.\LLMCourse\.venv\Scripts\python.exe`. Python also documents an execution-policy option in its [virtual environment documentation](https://docs.python.org/3/library/venv.html); follow your organization's policies.

## 4. Install packages

With the environment active:

```powershell
python -m pip install --upgrade pip
python -m pip install torch torchvision transformers huggingface_hub gradio_client sentencepiece pillow datasets evaluate accelerate scikit-learn
```

This is a practical starting set, not an exact copy of the Mac package versions. See the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for a specific Windows CPU or NVIDIA CUDA installation.

Check the core imports:

```powershell
python -c "import torch, transformers, datasets, evaluate, accelerate; print('PyTorch:', torch.__version__); print('Transformers:', transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
```

`CUDA available: False` is fine for CPU use, although training can be slow.

## 5. Run a first example

```powershell
python LLMCourse\chapters\02-using-transformers\examples\transformerLibsExamples8.py
```

The first run downloads a model and tokenizer. Its print statements are commented out, so it may finish successfully without showing a result. For a visible check:

```powershell
python -c "from transformers import pipeline; print(pipeline('sentiment-analysis')('I am enjoying learning about transformers.'))"
```

This should print a sentiment label and score after any initial download.

## 6. Prepare and run Chapter 3

The Chapter 3 scripts currently use a hard-coded Mac path for the MRPC dataset. Download it on Windows:

```powershell
python -c "from datasets import load_dataset; ds = load_dataset('nyu-mll/glue', 'mrpc'); ds.save_to_disk('LLMCourse/modelCheckpoints/dataset/glue_mrpc'); print('Dataset saved')"
```

In each of the following files under `LLMCourse\chapters\03-fine-tuning-pretrained-models\examples`, replace the existing `raw_datasets = load_from_disk(...)` line:

- `llmCourseExample1.py`
- `llmCourseExample2.py`
- `llmCourseExample3.py`
- `llmCourseExample4.py`
- `train.py`

Use this line:

```python
raw_datasets = load_from_disk("LLMCourse/modelCheckpoints/dataset/glue_mrpc")
```

The relative path works when the scripts are launched from the repository root. Start with data preparation:

```powershell
python LLMCourse\chapters\03-fine-tuning-pretrained-models\examples\llmCourseExample1.py
```

Then, if you want to run the training experiments:

```powershell
python LLMCourse\chapters\03-fine-tuning-pretrained-models\examples\llmCourseExample2.py
python LLMCourse\chapters\03-fine-tuning-pretrained-models\examples\llmCourseExample3.py
python LLMCourse\chapters\03-fine-tuning-pretrained-models\examples\train.py
```

These may download a BERT checkpoint and take considerable time, especially on CPU. Example 2 has a previous run recorded in the course notes, but the Windows package combination and results still need verification.

Example 4 additionally imports Weights & Biases and requests TensorBoard logging. To try it:

```powershell
python -m pip install wandb tensorboard
python LLMCourse\chapters\03-fine-tuning-pretrained-models\examples\llmCourseExample4.py
```

## 7. Optional: local GGUF generation

Chapter 2 example 10 needs `llama-cpp-python` and a GGUF model file that is ignored by Git:

```powershell
python -m pip install llama-cpp-python
```

Installation may require CMake and a C/C++ build toolchain on Windows; see the [llama-cpp-python installation guide](https://llama-cpp-python.readthedocs.io/en/latest/). Obtain `SmolLM2-1.7B-Instruct-Q4_K_M.gguf` from the existing setup or its original model source and place it at:

```text
AI_Learning\LLMCourse\modelCheckpoints\models\SmolLM2-1.7B-Instruct-Q4_K_M.gguf
```

Then run:

```powershell
python LLMCourse\chapters\02-using-transformers\examples\transformerLibsExamples10.py
```

Examples 9 and 11 need separate serving software or hardware and are marked untested in the course environment.

## 8. Hugging Face and local files

Public model downloads usually do not require a Hugging Face login. Examples 5 and 7 contain interactive login and `push_to_hub` calls; review them before running because they can upload files and reference the `iamscratches` namespace.

The virtual environment, private token, downloaded datasets, and most checkpoints are ignored by Git. Recreate or securely transfer what you need. Do not commit your token or copy the Mac virtual environment to Windows.

## 9. Resume later

In each new PowerShell tab, return to the repository and activate the environment:

```powershell
cd $HOME\Documents\AI_Learning
.\LLMCourse\.venv\Scripts\Activate.ps1
```

Run examples from the repository root. When finished, run `deactivate`. If a command fails, keep the command and full error message for troubleshooting.
