"""Advanced text cleaning and preprocessing for personal writing samples."""

import re
from pathlib import Path
from typing import List, Dict, Optional, Set
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rich.console import Console
from rich.progress import track
import spacy
from collections import Counter

console = Console()


class TextCleaner:
    """Clean and preprocess personal writing samples."""

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize text cleaner.

        Args:
            config: Preprocessing configuration dictionary
        """
        self.config = config or {}
        self.min_length = self.config.get('min_text_length', 50)
        self.max_length = self.config.get('max_text_length', 10000)
        self.remove_signatures = self.config.get('remove_signatures', True)
        self.anonymize_pii = self.config.get('anonymize_pii', False)
        self.dedup_threshold = self.config.get('deduplicate_threshold', 0.9)
        self.remove_patterns = self.config.get('remove_patterns', [])

        # Load spaCy for NER (if anonymization enabled)
        self.nlp = None
        if self.anonymize_pii:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                console.print("[yellow]Warning: spaCy model not found. Run: python -m spacy download en_core_web_sm[/yellow]")
                self.anonymize_pii = False

    def clean_text(self, text: str) -> str:
        """
        Clean a single text sample.

        Args:
            text: Raw text

        Returns:
            Cleaned text
        """
        # Remove email headers/metadata
        text = self._remove_email_headers(text)

        # Remove signatures
        if self.remove_signatures:
            text = self._remove_signatures(text)

        # Remove custom patterns
        for pattern in self.remove_patterns:
            text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)

        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)

        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        text = text.strip()

        # Anonymize PII
        if self.anonymize_pii and self.nlp:
            text = self._anonymize_pii(text)

        return text

    def _remove_email_headers(self, text: str) -> str:
        """Remove email headers like From:, To:, Subject:, Date:."""
        # Remove common email header lines
        header_patterns = [
            r'^From:.*$',
            r'^To:.*$',
            r'^Cc:.*$',
            r'^Subject:.*$',
            r'^Date:.*$',
            r'^Sent:.*$',
            r'^Received:.*$',
            r'^Reply-To:.*$',
        ]

        for pattern in header_patterns:
            text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)

        # Remove email thread indicators
        text = re.sub(r'^On .* wrote:.*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^-{3,}.*?-{3,}$', '', text, flags=re.MULTILINE)

        return text

    def _remove_signatures(self, text: str) -> str:
        """Remove email signatures."""
        # Common signature patterns
        signature_markers = [
            r'Best regards,.*',
            r'Best,.*',
            r'Sincerely,.*',
            r'Thanks,.*',
            r'Thank you,.*',
            r'Cheers,.*',
            r'Regards,.*',
            r'Sent from my iPhone.*',
            r'Sent from my iPad.*',
            r'Get Outlook for .*',
            r'--\s*\n.*',  # Common -- delimiter
        ]

        for pattern in signature_markers:
            # Only remove if at end of text
            text = re.sub(pattern + r'$', '', text, flags=re.IGNORECASE | re.DOTALL)

        return text

    def _anonymize_pii(self, text: str) -> str:
        """Replace personally identifiable information with placeholders."""
        doc = self.nlp(text)
        anonymized = text

        # Replace named entities
        replacements = []
        for ent in doc.ents:
            if ent.label_ == 'PERSON':
                replacements.append((ent.text, '[PERSON]'))
            elif ent.label_ == 'ORG':
                replacements.append((ent.text, '[ORGANIZATION]'))
            elif ent.label_ in ['GPE', 'LOC']:
                replacements.append((ent.text, '[LOCATION]'))
            elif ent.label_ == 'DATE':
                replacements.append((ent.text, '[DATE]'))

        # Apply replacements (longest first to avoid partial replacements)
        replacements.sort(key=lambda x: len(x[0]), reverse=True)
        for original, placeholder in replacements:
            anonymized = anonymized.replace(original, placeholder)

        # Replace email addresses
        anonymized = re.sub(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            '[EMAIL]',
            anonymized
        )

        # Replace phone numbers
        anonymized = re.sub(
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            '[PHONE]',
            anonymized
        )

        return anonymized

    def filter_by_length(self, texts: List[str]) -> List[str]:
        """
        Filter texts by word count.

        Args:
            texts: List of text strings

        Returns:
            Filtered texts within length bounds
        """
        filtered = []
        for text in texts:
            word_count = len(text.split())
            if self.min_length <= word_count <= self.max_length:
                filtered.append(text)
            elif word_count > self.max_length:
                # Split long texts into chunks
                words = text.split()
                for i in range(0, len(words), self.max_length):
                    chunk = ' '.join(words[i:i + self.max_length])
                    if len(chunk.split()) >= self.min_length:
                        filtered.append(chunk)

        console.print(f"[green]Filtered: {len(texts)} → {len(filtered)} texts[/green]")
        return filtered

    def deduplicate(self, texts: List[str]) -> List[str]:
        """
        Remove near-duplicate texts using TF-IDF cosine similarity.

        Args:
            texts: List of text strings

        Returns:
            Deduplicated texts
        """
        if len(texts) < 2:
            return texts

        console.print(f"[cyan]Deduplicating {len(texts)} texts (threshold={self.dedup_threshold})...[/cyan]")

        # Compute TF-IDF vectors
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(texts)

        # Compute pairwise similarities
        similarities = cosine_similarity(tfidf_matrix)

        # Keep only unique texts
        to_keep = set(range(len(texts)))
        for i in range(len(texts)):
            if i not in to_keep:
                continue
            for j in range(i + 1, len(texts)):
                if j in to_keep and similarities[i, j] > self.dedup_threshold:
                    to_keep.remove(j)  # Remove duplicate

        unique_texts = [texts[i] for i in sorted(to_keep)]
        console.print(f"[green]Removed {len(texts) - len(unique_texts)} duplicates[/green]")
        return unique_texts

    def process_directory(self, input_dir: Path, output_dir: Path):
        """
        Process all text files in a directory.

        Args:
            input_dir: Directory with raw .txt files
            output_dir: Directory for cleaned .txt files
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load all texts
        text_files = list(input_dir.glob('**/*.txt'))
        console.print(f"[cyan]Processing {len(text_files)} text files...[/cyan]")

        texts = []
        file_names = []
        for file_path in track(text_files, description="Loading files..."):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                raw_text = f.read()
                cleaned = self.clean_text(raw_text)
                if cleaned:
                    texts.append(cleaned)
                    file_names.append(file_path.name)

        # Filter by length
        valid_texts = []
        valid_names = []
        for text, name in zip(texts, file_names):
            word_count = len(text.split())
            if self.min_length <= word_count <= self.max_length:
                valid_texts.append(text)
                valid_names.append(name)

        console.print(f"[yellow]Length filter: {len(texts)} → {len(valid_texts)} texts[/yellow]")

        # Deduplicate
        if self.dedup_threshold < 1.0:
            # Track which texts to keep
            vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(valid_texts)
            similarities = cosine_similarity(tfidf_matrix)

            to_keep = set(range(len(valid_texts)))
            for i in range(len(valid_texts)):
                if i not in to_keep:
                    continue
                for j in range(i + 1, len(valid_texts)):
                    if j in to_keep and similarities[i, j] > self.dedup_threshold:
                        to_keep.remove(j)

            final_texts = [valid_texts[i] for i in sorted(to_keep)]
            final_names = [valid_names[i] for i in sorted(to_keep)]
            console.print(f"[yellow]Deduplication: {len(valid_texts)} → {len(final_texts)} texts[/yellow]")
        else:
            final_texts = valid_texts
            final_names = valid_names

        # Save processed texts
        for text, name in track(zip(final_texts, final_names), description="Saving cleaned files...", total=len(final_texts)):
            output_path = output_dir / name

            # Handle name collisions
            counter = 1
            while output_path.exists():
                output_path = output_dir / f"{Path(name).stem}_{counter}.txt"
                counter += 1

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(text)

        # Save stats
        stats = {
            'input_files': len(text_files),
            'after_cleaning': len(texts),
            'after_length_filter': len(valid_texts),
            'after_deduplication': len(final_texts),
            'total_words': sum(len(t.split()) for t in final_texts),
            'avg_words_per_text': int(np.mean([len(t.split()) for t in final_texts])) if final_texts else 0,
        }

        stats_file = output_dir / 'preprocessing_stats.txt'
        with open(stats_file, 'w') as f:
            for key, value in stats.items():
                f.write(f"{key}: {value}\n")

        console.print(f"\n[green]✓ Processed {len(final_texts)} texts → {output_dir}[/green]")
        console.print(f"[cyan]Stats saved to {stats_file}[/cyan]")


def main():
    """CLI entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Clean and preprocess text files")
    parser.add_argument("--input", type=str, required=True, help="Input directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--config", type=str, help="Config YAML file")
    args = parser.parse_args()

    # Load config if provided
    config = {}
    if args.config:
        with open(args.config, 'r') as f:
            full_config = yaml.safe_load(f)
            config = full_config.get('preprocessing', {})

    # Process files
    cleaner = TextCleaner(config)
    cleaner.process_directory(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
