"""Convert various file formats to plain text."""

import re
from pathlib import Path
from typing import Optional
import docx
from PyPDF2 import PdfReader
from rich.console import Console

console = Console()


class FileConverter:
    """Convert documents to plain text."""

    @staticmethod
    def convert_to_text(file_path: Path) -> Optional[str]:
        """
        Convert any supported file to plain text.

        Args:
            file_path: Path to input file

        Returns:
            Extracted text content, or None if failed
        """
        suffix = file_path.suffix.lower()

        try:
            if suffix == '.txt':
                return FileConverter._read_txt(file_path)
            elif suffix in ['.docx', '.doc']:
                return FileConverter._read_docx(file_path)
            elif suffix == '.pdf':
                return FileConverter._read_pdf(file_path)
            else:
                console.print(f"[yellow]Unsupported file type: {suffix}[/yellow]")
                return None
        except Exception as e:
            console.print(f"[red]Error converting {file_path.name}: {e}[/red]")
            return None

    @staticmethod
    def _read_txt(file_path: Path) -> str:
        """Read plain text file."""
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']

        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue

        # Fallback: read as binary and decode with errors='ignore'
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='ignore')

    @staticmethod
    def _read_docx(file_path: Path) -> str:
        """Read .docx file."""
        doc = docx.Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return '\n\n'.join(paragraphs)

    @staticmethod
    def _read_pdf(file_path: Path) -> str:
        """Read PDF file."""
        reader = PdfReader(file_path)
        text_parts = []

        for page in reader.pages:
            text = page.extract_text()
            if text.strip():
                text_parts.append(text)

        return '\n\n'.join(text_parts)

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Basic text cleaning.

        Args:
            text: Raw text

        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)

        # Remove common artifacts
        text = re.sub(r'\x00', '', text)  # Null bytes
        text = re.sub(r'\ufeff', '', text)  # BOM

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    @staticmethod
    def batch_convert(
        input_dir: Path,
        output_dir: Path,
        file_extensions: Optional[list] = None
    ):
        """
        Convert all files in directory to .txt.

        Args:
            input_dir: Directory with raw files
            output_dir: Directory for converted .txt files
            file_extensions: List of extensions to process (default: all supported)
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if file_extensions is None:
            file_extensions = ['.txt', '.docx', '.doc', '.pdf']

        files_to_convert = []
        for ext in file_extensions:
            files_to_convert.extend(input_dir.glob(f'**/*{ext}'))

        console.print(f"[cyan]Converting {len(files_to_convert)} files...[/cyan]")

        converted_count = 0
        for file_path in files_to_convert:
            text = FileConverter.convert_to_text(file_path)

            if text:
                # Clean text
                text = FileConverter.clean_text(text)

                # Skip if too short
                if len(text.split()) < 10:
                    console.print(f"[yellow]Skipping {file_path.name} (too short)[/yellow]")
                    continue

                # Save as .txt
                output_path = output_dir / f"{file_path.stem}.txt"

                # Handle duplicate names
                counter = 1
                while output_path.exists():
                    output_path = output_dir / f"{file_path.stem}_{counter}.txt"
                    counter += 1

                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(text)

                converted_count += 1

        console.print(f"[green]✓ Converted {converted_count} files to {output_dir}[/green]")


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Convert files to plain text")
    parser.add_argument("--input", type=str, required=True, help="Input directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    FileConverter.batch_convert(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
