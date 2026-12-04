"""Train the MRPC example with Accelerate, requiring an NVIDIA CUDA GPU.

Run from any directory; the dataset and output paths are relative to LLMCourse.
"""

from pathlib import Path

import torch
from accelerate import Accelerator
from datasets import load_from_disk
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_scheduler,
)


def main():
    # Check before downloading models, loading data, or starting training.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available to PyTorch. Activate the project environment "
            "and check the NVIDIA driver and CUDA-enabled PyTorch installation."
        )

    accelerator = Accelerator()
    if accelerator.device.type != "cuda":
        raise RuntimeError(
            f"Accelerate selected {accelerator.device}, not CUDA. Check the "
            "Accelerate configuration and remove any CPU-only launch option."
        )
    if accelerator.num_processes != 1:
        raise RuntimeError("This example is configured for one GPU and one process.")

    # A small operation confirms CUDA can execute, not just that it is visible.
    try:
        torch.ones(1, device=accelerator.device).add_(1)
        torch.cuda.synchronize(accelerator.device)
    except Exception as exc:
        raise RuntimeError(f"CUDA initialization or execution failed: {exc}") from exc

    accelerator.print(f"Using device: {accelerator.device}")
    accelerator.print(f"GPU: {torch.cuda.get_device_name(accelerator.device)}")
    accelerator.print(f"Mixed precision: {accelerator.mixed_precision}")

    course_dir = Path(__file__).resolve().parents[3]
    dataset_dir = course_dir / "modelCheckpoints" / "dataset" / "glue_mrpc"
    output_dir = course_dir / "modelCheckpoints" / "bert-mrpc-cuda"
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"MRPC dataset not found at {dataset_dir}. See LLMCourse/WINDOWS-SETUP.md "
            "for the dataset download command."
        )

    raw_datasets = load_from_disk(str(dataset_dir))
    checkpoint = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def tokenize_function(example):
        return tokenizer(example["sentence1"], example["sentence2"], truncation=True)

    tokenized_datasets = raw_datasets.map(tokenize_function, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    tokenized_datasets = tokenized_datasets.remove_columns(["sentence1", "sentence2", "idx"])
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")

    train_dataloader = DataLoader(
        tokenized_datasets["train"], shuffle=True, batch_size=8, collate_fn=data_collator
    )
    eval_dataloader = DataLoader(
        tokenized_datasets["validation"], batch_size=8, collate_fn=data_collator
    )
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
    optimizer = AdamW(model.parameters(), lr=3e-5)
    train_dl, eval_dl, model, optimizer = accelerator.prepare(
        train_dataloader, eval_dataloader, model, optimizer
    )

    num_epochs = 3
    num_training_steps = num_epochs * len(train_dl)
    lr_scheduler = get_scheduler(
        "linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )
    progress_bar = tqdm(range(num_training_steps))
    model.train()
    for epoch in range(num_epochs):
        accelerator.print(f"Training epoch {epoch + 1}/{num_epochs}")
        for batch in train_dl:
            outputs = model(**batch)
            accelerator.backward(outputs.loss)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)
    progress_bar.close()

    import evaluate

    metric = evaluate.load("glue", "mrpc")
    model.eval()
    for batch in eval_dl:
        with torch.no_grad():
            outputs = model(**batch)
        predictions = torch.argmax(outputs.logits, dim=-1)
        predictions, labels = accelerator.gather_for_metrics((predictions, batch["labels"]))
        metric.add_batch(predictions=predictions, references=labels)
    accelerator.print(f"Validation metrics: {metric.compute()}")

    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        str(output_dir),
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(str(output_dir))
        accelerator.print(f"Saved model and tokenizer to {output_dir}")


if __name__ == "__main__":
    main()
