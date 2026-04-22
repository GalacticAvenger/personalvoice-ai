"""QLoRA fine-tuning with Unsloth for maximum efficiency."""

import os
import json
from pathlib import Path
from typing import Optional, Dict
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from rich.console import Console
import yaml

console = Console()


class LoRATrainer:
    """Fine-tune LLMs with QLoRA for personal style adaptation."""

    def __init__(self, config: Dict):
        """
        Initialize trainer.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.model = None
        self.tokenizer = None
        self.trainer = None

    def load_model(self):
        """Load base model with QLoRA configuration using Unsloth."""
        try:
            from unsloth import FastLanguageModel
            console.print("[cyan]Loading model with Unsloth (optimized)...[/cyan]")

            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.config['base_model'],
                max_seq_length=self.config.get('max_seq_length', 4096),
                dtype=torch.bfloat16 if self.config.get('bf16', True) else torch.float16,
                load_in_4bit=self.config.get('load_in_4bit', True),
            )

            # Add LoRA adapters
            self.model = FastLanguageModel.get_peft_model(
                self.model,
                r=self.config.get('lora_rank', 64),
                lora_alpha=self.config.get('lora_alpha', 128),
                lora_dropout=self.config.get('lora_dropout', 0.05),
                target_modules=self.config.get('target_modules', [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"
                ]),
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=3407,
            )

            console.print(f"[green]✓ Loaded {self.config['base_model']} with LoRA adapters[/green]")

        except ImportError:
            console.print("[yellow]Unsloth not available, using standard PEFT...[/yellow]")
            self._load_model_standard()

    def _load_model_standard(self):
        """Fallback: Load model with standard transformers + PEFT."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model

        # Check if 4-bit quantization is enabled
        use_4bit = self.config.get('load_in_4bit', False)

        if use_4bit:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training

            # Quantization config
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.config.get('bnb_4bit_quant_type', 'nf4'),
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=self.config.get('bnb_4bit_use_double_quant', True),
            )

            # Load model with quantization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config['base_model'],
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )

            # Prepare for training
            self.model = prepare_model_for_kbit_training(self.model)
        else:
            # Load model without quantization (for Mac/CPU)
            console.print("[cyan]Loading model without quantization (Mac-compatible mode)...[/cyan]")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config['base_model'],
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['base_model'],
            trust_remote_code=True
        )

        # Fix tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # LoRA config
        lora_config = LoraConfig(
            r=self.config.get('lora_rank', 64),
            lora_alpha=self.config.get('lora_alpha', 128),
            lora_dropout=self.config.get('lora_dropout', 0.05),
            target_modules=self.config.get('target_modules', [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]),
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.model = get_peft_model(self.model, lora_config)
        console.print(f"[green]✓ Loaded {self.config['base_model']} with LoRA (standard PEFT)[/green]")

    def load_dataset(self, train_file: str, test_file: Optional[str] = None):
        """
        Load training dataset.

        Args:
            train_file: Path to train.jsonl
            test_file: Optional path to test.jsonl

        Returns:
            Tuple of (train_dataset, eval_dataset)
        """
        console.print(f"[cyan]Loading dataset from {train_file}...[/cyan]")

        train_dataset = load_dataset('json', data_files=train_file, split='train')

        eval_dataset = None
        if test_file and os.path.exists(test_file):
            eval_dataset = load_dataset('json', data_files=test_file, split='train')
            console.print(f"[green]✓ Loaded {len(train_dataset)} train, {len(eval_dataset)} eval examples[/green]")
        else:
            console.print(f"[green]✓ Loaded {len(train_dataset)} train examples[/green]")

        return train_dataset, eval_dataset

    def format_prompt(self, example: Dict) -> str:
        """
        Format example into a training prompt.

        Args:
            example: Dict with 'instruction', 'input', 'output'

        Returns:
            Formatted prompt string
        """
        # Alpaca-style format
        if example.get('input'):
            prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}"""
        else:
            prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{example['instruction']}

### Response:
{example['output']}"""

        return prompt

    def train(
        self,
        train_file: str,
        test_file: Optional[str] = None,
        output_dir: Optional[str] = None
    ):
        """
        Run fine-tuning.

        Args:
            train_file: Path to training JSONL
            test_file: Optional path to eval JSONL
            output_dir: Directory for checkpoints
        """
        # Load model if not already loaded
        if self.model is None:
            self.load_model()

        # Load dataset
        train_dataset, eval_dataset = self.load_dataset(train_file, test_file)

        # Set output directory
        if output_dir is None:
            output_dir = self.config.get('output_dir', 'models/adapters')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.get('num_epochs', 2),
            per_device_train_batch_size=self.config.get('batch_size', 2),
            per_device_eval_batch_size=self.config.get('batch_size', 2),
            gradient_accumulation_steps=self.config.get('gradient_accumulation_steps', 8),
            learning_rate=self.config.get('learning_rate', 2e-4),
            warmup_ratio=self.config.get('warmup_ratio', 0.1),
            lr_scheduler_type=self.config.get('scheduler', 'cosine'),
            weight_decay=self.config.get('weight_decay', 0.01),
            logging_steps=self.config.get('logging_steps', 10),
            save_steps=self.config.get('save_steps', 100),
            eval_steps=self.config.get('eval_steps', 100) if eval_dataset else None,
            save_total_limit=self.config.get('save_total_limit', 3),
            fp16=self.config.get('fp16', False),
            bf16=self.config.get('bf16', True),
            optim=self.config.get('optimizer', 'adamw_8bit'),
            gradient_checkpointing=self.config.get('gradient_checkpointing', True),
            eval_strategy="steps" if eval_dataset else "no",
            save_strategy="steps",
            load_best_model_at_end=True if eval_dataset else False,
            report_to=["wandb"] if self.config.get('wandb', {}).get('enabled', False) else [],
            run_name=self.config.get('wandb', {}).get('run_name', 'lora-training'),
        )

        # Initialize trainer
        try:
            from unsloth import is_bfloat16_supported

            self.trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                dataset_text_field="text",
                max_seq_length=self.config.get('max_seq_length', 4096),
                formatting_func=lambda x: self.format_prompt(x),
                args=training_args,
            )
        except ImportError:
            # Standard trainer
            self.trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                formatting_func=lambda x: self.format_prompt(x),
                max_seq_length=self.config.get('max_seq_length', 4096),
                args=training_args,
            )

        # Train
        console.print("\n[cyan]Starting training...[/cyan]\n")
        self.trainer.train()

        # Save final model
        final_output = output_dir / "final"
        self.model.save_pretrained(str(final_output))
        self.tokenizer.save_pretrained(str(final_output))

        console.print(f"\n[green]✓ Training complete! Model saved to {final_output}[/green]")

        # Save training info
        info = {
            'base_model': self.config['base_model'],
            'lora_rank': self.config.get('lora_rank', 64),
            'lora_alpha': self.config.get('lora_alpha', 128),
            'num_epochs': self.config.get('num_epochs', 2),
            'train_samples': len(train_dataset),
            'eval_samples': len(eval_dataset) if eval_dataset else 0,
        }

        with open(final_output / 'training_info.json', 'w') as f:
            json.dump(info, f, indent=2)


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune model with QLoRA")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file")
    parser.add_argument("--train", type=str, default="data/datasets/train.jsonl", help="Training data")
    parser.add_argument("--test", type=str, default="data/datasets/test.jsonl", help="Test data")
    parser.add_argument("--output", type=str, help="Output directory (overrides config)")
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        full_config = yaml.safe_load(f)
        training_config = full_config.get('training', {})

    # Initialize trainer
    trainer = LoRATrainer(training_config)

    # Train
    trainer.train(
        train_file=args.train,
        test_file=args.test if os.path.exists(args.test) else None,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
