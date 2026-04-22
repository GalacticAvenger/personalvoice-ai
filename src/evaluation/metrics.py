"""Style evaluation metrics."""

import numpy as np
from typing import List, Dict
from bert_score import score
from rouge_score import rouge_scorer
import torch
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics.pairwise import cosine_similarity
from rich.console import Console
from rich.table import Table

console = Console()


class StyleEvaluator:
    """Evaluate generated text quality and style match."""

    def __init__(self):
        """Initialize evaluator."""
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

        # Load sentence transformer for style similarity
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        self.style_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.style_model = AutoModel.from_pretrained(model_name)

    def compute_bertscore(
        self,
        candidates: List[str],
        references: List[str]
    ) -> Dict[str, float]:
        """
        Compute BERTScore between generated and reference texts.

        Args:
            candidates: Generated texts
            references: Reference texts (your original writing)

        Returns:
            Dict with precision, recall, F1 scores
        """
        console.print("[cyan]Computing BERTScore...[/cyan]")

        # Default to roberta-large; override via env var BERTSCORE_MODEL.
        # microsoft/deberta-xlarge-mnli triggers an OverflowError in older
        # bert_score releases on newer transformers; roberta-large is stable.
        import os
        model_type = os.getenv("BERTSCORE_MODEL", "roberta-large")
        P, R, F1 = score(
            candidates,
            references,
            lang="en",
            verbose=False,
            model_type=model_type,
        )

        return {
            'precision': P.mean().item(),
            'recall': R.mean().item(),
            'f1': F1.mean().item()
        }

    def compute_rouge(
        self,
        candidate: str,
        reference: str
    ) -> Dict[str, float]:
        """
        Compute ROUGE scores.

        Args:
            candidate: Generated text
            reference: Reference text

        Returns:
            ROUGE scores
        """
        scores = self.rouge_scorer.score(reference, candidate)

        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure,
        }

    def compute_style_similarity(
        self,
        generated_texts: List[str],
        reference_texts: List[str]
    ) -> float:
        """
        Compute style similarity using sentence embeddings.

        Args:
            generated_texts: Generated samples
            reference_texts: Your original texts

        Returns:
            Average cosine similarity score
        """
        console.print("[cyan]Computing style similarity...[/cyan]")

        # Encode texts
        def encode(texts):
            inputs = self.style_tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            with torch.no_grad():
                outputs = self.style_model(**inputs)
                # Mean pooling
                embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings.cpu().numpy()

        gen_embeddings = encode(generated_texts)
        ref_embeddings = encode(reference_texts)

        # Compute pairwise similarities
        similarities = cosine_similarity(gen_embeddings, ref_embeddings)

        # Average max similarity for each generated text
        avg_similarity = np.mean(np.max(similarities, axis=1))

        return avg_similarity

    def compute_perplexity(
        self,
        texts: List[str],
        model_name: str = "gpt2"
    ) -> float:
        """
        Compute perplexity of texts using a reference model.

        Lower perplexity = more natural/coherent text.

        Args:
            texts: List of texts to evaluate
            model_name: Model for perplexity calculation

        Returns:
            Average perplexity
        """
        console.print(f"[cyan]Computing perplexity with {model_name}...[/cyan]")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()

        perplexities = []

        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
                perplexity = torch.exp(loss).item()
                perplexities.append(perplexity)

        return np.mean(perplexities)

    def evaluate_batch(
        self,
        generated_texts: List[str],
        reference_texts: List[str]
    ) -> Dict[str, float]:
        """
        Run full evaluation suite.

        Args:
            generated_texts: Generated samples
            reference_texts: Your original texts

        Returns:
            Dictionary of all metrics
        """
        console.print("\n[cyan]Running comprehensive evaluation...[/cyan]\n")

        results = {}

        # BERTScore
        if len(generated_texts) == len(reference_texts):
            bert_scores = self.compute_bertscore(generated_texts, reference_texts)
            results.update({f"bertscore_{k}": v for k, v in bert_scores.items()})

        # Style similarity
        style_sim = self.compute_style_similarity(generated_texts, reference_texts)
        results['style_similarity'] = style_sim

        # Perplexity
        gen_ppl = self.compute_perplexity(generated_texts)
        ref_ppl = self.compute_perplexity(reference_texts)
        results['generated_perplexity'] = gen_ppl
        results['reference_perplexity'] = ref_ppl
        results['perplexity_ratio'] = gen_ppl / ref_ppl

        # Basic stats
        results['avg_gen_length'] = np.mean([len(t.split()) for t in generated_texts])
        results['avg_ref_length'] = np.mean([len(t.split()) for t in reference_texts])

        # Display results
        self._display_results(results)

        return results

    def _display_results(self, results: Dict[str, float]):
        """Display results in a formatted table."""
        table = Table(title="Evaluation Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Score", style="green")

        for metric, value in results.items():
            table.add_row(metric, f"{value:.4f}")

        console.print(table)


def main():
    """CLI for evaluation."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Evaluate generated texts")
    parser.add_argument("--generated", type=str, required=True, help="JSONL with generated texts")
    parser.add_argument("--reference", type=str, required=True, help="JSONL with reference texts")
    parser.add_argument("--output", type=str, default="evaluation_results.json", help="Output file")
    args = parser.parse_args()

    # Load texts
    with open(args.generated, 'r') as f:
        generated = [json.loads(line)['text'] for line in f]

    with open(args.reference, 'r') as f:
        reference = [json.loads(line)['text'] for line in f]

    # Evaluate
    evaluator = StyleEvaluator()
    results = evaluator.evaluate_batch(generated[:50], reference[:50])  # Sample for speed

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    console.print(f"\n[green]✓ Results saved to {args.output}[/green]")


if __name__ == "__main__":
    main()
