"""Text generation with fine-tuned personal style model."""

import torch
from pathlib import Path
from typing import Optional, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rich.console import Console

console = Console()


class StyleGenerator:
    """Generate text in personal writing style."""

    def __init__(
        self,
        base_model: str,
        adapter_path: str,
        device: str = "auto",
        load_in_8bit: bool = False,
        rag_retriever: Optional[object] = None,
        humanizer: Optional[object] = None,
    ):
        """
        Initialize generator.

        Args:
            base_model: Base model name/path
            adapter_path: Path to LoRA adapters
            device: Device to use (cuda/cpu/mps/auto)
            load_in_8bit: Use 8-bit quantization for inference
            rag_retriever: Optional RAGRetriever instance for context augmentation
            humanizer: Optional Humanizer instance for post-processing
        """
        self.base_model = base_model
        self.adapter_path = Path(adapter_path)
        self.device = self._determine_device(device)
        self.load_in_8bit = load_in_8bit
        self.rag_retriever = rag_retriever
        self.humanizer = humanizer

        self.model = None
        self.tokenizer = None
        self._load_model()

    def _determine_device(self, device: str) -> str:
        """Determine the best available device."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                console.print("[cyan]Using Apple Silicon MPS acceleration[/cyan]")
                return "mps"
            else:
                console.print("[yellow]Using CPU (slower, consider GPU for better performance)[/yellow]")
                return "cpu"
        return device

    def _load_model(self):
        """Load model with adapters."""
        console.print(f"[cyan]Loading model: {self.base_model}...[/cyan]")

        try:
            # Try Unsloth for faster inference
            from unsloth import FastLanguageModel

            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(self.adapter_path),
                max_seq_length=4096,
                dtype=torch.bfloat16,
                load_in_4bit=False,
            )

            # Enable inference mode
            FastLanguageModel.for_inference(self.model)
            console.print("[green]✓ Loaded with Unsloth (optimized)[/green]")

        except (ImportError, Exception) as e:
            # Standard loading
            console.print("[yellow]Using standard transformers loading...[/yellow]")

            # Determine dtype based on device
            if self.device == "mps":
                # MPS works best with float16
                dtype = torch.float16
            elif self.device == "cuda":
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

            if self.load_in_8bit and self.device == "cuda":
                # 8-bit quantization only works on CUDA
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model,
                    load_in_8bit=True,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
                # Move to device
                if self.device != "auto":
                    self.model = self.model.to(self.device)

            # Load LoRA adapters
            if self.adapter_path.exists():
                console.print(f"[cyan]Loading adapters from {self.adapter_path}...[/cyan]")
                self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
                console.print("[green]✓ Adapters loaded[/green]")

            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)

        # Set padding
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        console.print(f"[green]✓ Model ready for generation on {self.device}[/green]")

    def format_prompt(self, user_input: str, instruction: Optional[str] = None) -> str:
        """
        Format input into model prompt.

        Args:
            user_input: User's generation request
            instruction: Optional custom instruction (default: style matching)

        Returns:
            Formatted prompt
        """
        if instruction is None:
            instruction = "Write a response in my exact personal writing style. Match my vocabulary, tone, sentence structure, and quirks."

        # Optional RAG augmentation — prepends retrieved examples as context
        augmented_input = user_input
        if self.rag_retriever is not None:
            try:
                context = self.rag_retriever.format_context(user_input, top_k=3)
                if context:
                    augmented_input = f"{context}\n\nRequest: {user_input}"
            except Exception as e:
                console.print(f"[yellow]RAG retrieval failed, continuing without: {e}[/yellow]")

        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{augmented_input}

### Response:
"""
        return prompt

    def generate(
        self,
        prompt: str,
        temperature: float = 0.9,
        top_p: float = 0.95,
        top_k: int = 50,
        max_new_tokens: int = 2048,
        repetition_penalty: float = 1.1,
        **kwargs
    ) -> str:
        """
        Generate text in personal style.

        Args:
            prompt: Input prompt (already formatted)
            temperature: Sampling temperature (higher = more creative)
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling
            max_new_tokens: Maximum tokens to generate
            repetition_penalty: Penalty for repeating tokens
            **kwargs: Additional generation parameters

        Returns:
            Generated text
        """
        # Tokenize (aggressive truncation helps CPU latency; long prompts on CPU
        # dominate wall time because the prompt's full forward pass is serial)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

        # Move to device
        if self.device == "cuda":
            inputs = inputs.to("cuda")
        elif self.device == "mps":
            inputs = inputs.to("mps")

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **kwargs
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the response part
        if "### Response:" in generated_text:
            response = generated_text.split("### Response:")[-1].strip()
        else:
            response = generated_text

        # Optional post-processing pass
        if self.humanizer is not None:
            try:
                response = self.humanizer.process(response)
            except Exception as e:
                console.print(f"[yellow]Humanizer failed, returning raw: {e}[/yellow]")

        return response

    def generate_from_input(
        self,
        user_input: str,
        gen_config: Optional[Dict] = None
    ) -> str:
        """
        High-level generation from user input.

        Args:
            user_input: What the user wants to generate
            gen_config: Optional generation config dict

        Returns:
            Generated text
        """
        # Format prompt
        prompt = self.format_prompt(user_input)

        # Default config
        if gen_config is None:
            gen_config = {
                'temperature': 0.9,
                'top_p': 0.95,
                'top_k': 50,
                'max_new_tokens': 2048,
                'repetition_penalty': 1.1,
            }

        # Generate
        return self.generate(prompt, **gen_config)


def generator_from_config(config: Dict, adapter_path: Optional[str] = None) -> "StyleGenerator":
    """Construct a StyleGenerator from a parsed config dict.

    Wires optional RAG retriever and humanizer based on config flags so callers
    (CLI, server, UI) don't each duplicate this logic.
    """
    inference_config = config.get("inference", {})
    training_config = config.get("training", {})
    rag_config = config.get("rag", {})
    humanization_config = config.get("humanization", {})

    adapter = adapter_path or inference_config.get("adapter_path", "models/adapters/final")

    rag_retriever = None
    if rag_config.get("enabled"):
        try:
            from .rag_retriever import RAGRetriever
            rag_retriever = RAGRetriever(
                db_path=rag_config.get("db_path", "data/vector_db"),
                embedding_model=rag_config.get(
                    "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
                ),
            )
        except Exception as e:
            console.print(f"[yellow]RAG disabled due to init error: {e}[/yellow]")

    humanizer = None
    if humanization_config.get("enabled"):
        from .humanizer import Humanizer, HumanizerConfig
        humanizer = Humanizer(HumanizerConfig.from_dict(humanization_config))

    return StyleGenerator(
        base_model=training_config["base_model"],
        adapter_path=adapter,
        device=inference_config.get("device", "auto"),
        load_in_8bit=inference_config.get("load_in_8bit", False),
        rag_retriever=rag_retriever,
        humanizer=humanizer,
    )


def main():
    """CLI demo."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Generate text with personal style")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file")
    parser.add_argument("--adapter", type=str, help="Adapter path (overrides config)")
    parser.add_argument("--prompt", type=str, help="Generation prompt")
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    inference_config = config.get('inference', {})

    # Initialize generator (handles RAG + humanizer wiring)
    generator = generator_from_config(config, adapter_path=args.adapter)

    # Interactive mode if no prompt
    if not args.prompt:
        console.print("\n[cyan]PersonalVoice AI - Interactive Mode[/cyan]")
        console.print("[dim]Type 'quit' to exit[/dim]\n")

        while True:
            user_input = input("\n[You] ")
            if user_input.lower() in ['quit', 'exit', 'q']:
                break

            console.print("\n[dim]Generating...[/dim]")
            response = generator.generate_from_input(user_input, inference_config)
            console.print(f"\n[AI]\n{response}\n")
    else:
        # Single generation
        response = generator.generate_from_input(args.prompt, inference_config)
        console.print(response)


if __name__ == "__main__":
    main()
