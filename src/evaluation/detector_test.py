"""Test generated text against AI detectors."""

import time
from typing import List, Dict, Optional
import requests
from rich.console import Console
from rich.progress import track
from rich.table import Table

console = Console()


class DetectorTester:
    """Test text samples against AI detection tools."""

    def __init__(self):
        """Initialize detector tester."""
        self.results = []

    def test_gptzero(self, text: str, api_key: Optional[str] = None) -> Dict:
        """
        Test with GPTZero.

        Args:
            text: Text to test
            api_key: Optional API key

        Returns:
            Detection results
        """
        if not api_key:
            console.print("[yellow]GPTZero API key not provided. Skipping.[/yellow]")
            return {'detector': 'GPTZero', 'status': 'skipped'}

        try:
            url = "https://api.gptzero.me/v2/predict/text"
            headers = {
                "X-Api-Key": api_key,
                "Content-Type": "application/json"
            }
            payload = {"document": text}

            response = requests.post(url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()

            data = response.json()
            return {
                'detector': 'GPTZero',
                'ai_probability': data.get('documents', [{}])[0].get('completely_generated_prob', 0),
                'human_probability': 1 - data.get('documents', [{}])[0].get('completely_generated_prob', 0),
                'status': 'success'
            }

        except Exception as e:
            console.print(f"[red]GPTZero error: {e}[/red]")
            return {'detector': 'GPTZero', 'status': 'error', 'error': str(e)}

    def test_originality_ai(self, text: str, api_key: Optional[str] = None) -> Dict:
        """
        Test with Originality.ai.

        Args:
            text: Text to test
            api_key: API key

        Returns:
            Detection results
        """
        if not api_key:
            console.print("[yellow]Originality.ai API key not provided. Skipping.[/yellow]")
            return {'detector': 'Originality.ai', 'status': 'skipped'}

        try:
            url = "https://api.originality.ai/api/v1/scan/ai"
            headers = {
                "X-OAI-API-KEY": api_key,
                "Content-Type": "application/json"
            }
            payload = {"content": text}

            response = requests.post(url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()

            data = response.json()
            return {
                'detector': 'Originality.ai',
                'ai_probability': data.get('score', {}).get('ai', 0),
                'human_probability': data.get('score', {}).get('original', 0),
                'status': 'success'
            }

        except Exception as e:
            console.print(f"[red]Originality.ai error: {e}[/red]")
            return {'detector': 'Originality.ai', 'status': 'error', 'error': str(e)}

    def test_zerogpt(self, text: str) -> Dict:
        """
        Test with ZeroGPT (free web version via scraping - use cautiously).

        Args:
            text: Text to test

        Returns:
            Detection results
        """
        console.print("[yellow]ZeroGPT integration requires web scraping or paid API. Skipping.[/yellow]")
        return {'detector': 'ZeroGPT', 'status': 'not_implemented'}

    def test_batch(
        self,
        texts: List[str],
        gptzero_api_key: Optional[str] = None,
        originality_api_key: Optional[str] = None,
        rate_limit_delay: float = 2.0
    ) -> List[Dict]:
        """
        Test multiple texts against all available detectors.

        Args:
            texts: List of texts to test
            gptzero_api_key: GPTZero API key
            originality_api_key: Originality.ai API key
            rate_limit_delay: Delay between requests (seconds)

        Returns:
            List of results for each text
        """
        all_results = []

        for i, text in enumerate(track(texts, description="Testing detectors...")):
            text_results = {
                'sample_id': i,
                'text_length': len(text.split()),
                'detectors': []
            }

            # Test GPTZero
            if gptzero_api_key:
                result = self.test_gptzero(text, gptzero_api_key)
                text_results['detectors'].append(result)
                time.sleep(rate_limit_delay)

            # Test Originality.ai
            if originality_api_key:
                result = self.test_originality_ai(text, originality_api_key)
                text_results['detectors'].append(result)
                time.sleep(rate_limit_delay)

            all_results.append(text_results)

        return all_results

    def summarize_results(self, results: List[Dict]):
        """
        Display summary of detector results.

        Args:
            results: Results from test_batch
        """
        table = Table(title="AI Detector Results Summary")
        table.add_column("Detector", style="cyan")
        table.add_column("Avg Human %", style="green")
        table.add_column("Avg AI %", style="red")
        table.add_column("Tests Run", style="yellow")

        # Aggregate by detector
        detector_stats = {}

        for result in results:
            for detector_result in result['detectors']:
                detector_name = detector_result['detector']

                if detector_name not in detector_stats:
                    detector_stats[detector_name] = {
                        'human_probs': [],
                        'ai_probs': [],
                        'count': 0
                    }

                if detector_result['status'] == 'success':
                    detector_stats[detector_name]['human_probs'].append(
                        detector_result.get('human_probability', 0)
                    )
                    detector_stats[detector_name]['ai_probs'].append(
                        detector_result.get('ai_probability', 0)
                    )
                    detector_stats[detector_name]['count'] += 1

        # Display
        for detector, stats in detector_stats.items():
            if stats['count'] > 0:
                avg_human = sum(stats['human_probs']) / len(stats['human_probs']) * 100
                avg_ai = sum(stats['ai_probs']) / len(stats['ai_probs']) * 100

                table.add_row(
                    detector,
                    f"{avg_human:.1f}%",
                    f"{avg_ai:.1f}%",
                    str(stats['count'])
                )

        console.print(table)

        # Print pass/fail based on 70% threshold
        console.print("\n[bold]Undetectability Goal (>70% Human):[/bold]")
        for detector, stats in detector_stats.items():
            if stats['count'] > 0:
                avg_human = sum(stats['human_probs']) / len(stats['human_probs']) * 100
                status = "✓ PASS" if avg_human >= 70 else "✗ FAIL"
                color = "green" if avg_human >= 70 else "red"
                console.print(f"[{color}]{detector}: {status} ({avg_human:.1f}% human)[/{color}]")


def main():
    """CLI for detector testing."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Test texts against AI detectors")
    parser.add_argument("--input", type=str, required=True, help="JSONL file with generated texts")
    parser.add_argument("--samples", type=int, default=10, help="Number of samples to test")
    parser.add_argument("--gptzero-key", type=str, help="GPTZero API key")
    parser.add_argument("--originality-key", type=str, help="Originality.ai API key")
    parser.add_argument("--output", type=str, default="detector_results.json", help="Output file")
    args = parser.parse_args()

    # Load texts
    with open(args.input, 'r') as f:
        texts = [json.loads(line)['text'] for line in f][:args.samples]

    console.print(f"[cyan]Testing {len(texts)} samples...[/cyan]")

    # Test
    tester = DetectorTester()
    results = tester.test_batch(
        texts,
        gptzero_api_key=args.gptzero_key,
        originality_api_key=args.originality_key
    )

    # Summarize
    tester.summarize_results(results)

    # Save
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    console.print(f"\n[green]✓ Results saved to {args.output}[/green]")


if __name__ == "__main__":
    main()
