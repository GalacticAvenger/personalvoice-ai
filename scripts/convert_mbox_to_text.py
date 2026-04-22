#!/usr/bin/env python3
"""Convert Gmail .mbox export to plain text files."""

import mailbox
import re
from pathlib import Path
from email import policy
from email.parser import BytesParser
import argparse
from rich.console import Console
from rich.progress import track

console = Console()


def clean_email_text(text):
    """Clean email text for training."""
    # Remove quoted replies (lines starting with >)
    lines = text.split('\n')
    cleaned_lines = []

    for line in lines:
        # Skip quoted text
        if line.strip().startswith('>'):
            continue
        # Skip common footer patterns
        if any(x in line.lower() for x in ['unsubscribe', 'privacy policy', 'terms of service']):
            continue
        cleaned_lines.append(line)

    text = '\n'.join(cleaned_lines)

    # Remove excessive whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    # Remove URLs
    text = re.sub(r'http[s]?://\S+', '', text)

    # Remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)

    return text.strip()


def extract_sent_emails(mbox_path, output_dir, min_length=50):
    """
    Extract sent emails from .mbox file.

    Args:
        mbox_path: Path to .mbox file
        output_dir: Directory to save text files
        min_length: Minimum word count for emails
    """
    mbox_path = Path(mbox_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[cyan]Reading {mbox_path}...[/cyan]")

    # Open mbox file
    mbox = mailbox.mbox(str(mbox_path))

    sent_emails = []

    for i, message in enumerate(track(mbox, description="Processing emails...")):
        try:
            # Get email body
            if message.is_multipart():
                # Get text/plain parts
                body = ''
                for part in message.walk():
                    if part.get_content_type() == 'text/plain':
                        try:
                            body = part.get_payload(decode=True).decode('utf-8', errors='ignore')
                            break
                        except:
                            continue
            else:
                try:
                    body = message.get_payload(decode=True).decode('utf-8', errors='ignore')
                except:
                    body = str(message.get_payload())

            if not body or len(body.strip()) < 20:
                continue

            # Clean the text
            cleaned = clean_email_text(body)

            # Check minimum length
            word_count = len(cleaned.split())
            if word_count < min_length:
                continue

            sent_emails.append({
                'text': cleaned,
                'subject': message.get('Subject', 'No Subject'),
                'date': message.get('Date', 'Unknown'),
                'word_count': word_count
            })

        except Exception as e:
            console.print(f"[yellow]Warning: Skipped email {i}: {e}[/yellow]")
            continue

    console.print(f"\n[green]Found {len(sent_emails)} valid sent emails[/green]")

    # Save to files
    # Option 1: One file per email
    console.print("[cyan]Saving emails to individual files...[/cyan]")
    for i, email in enumerate(sent_emails[:500]):  # Limit to 500 for now
        filename = f"email_{i+1:04d}.txt"
        output_path = output_dir / filename

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(email['text'])

    # Option 2: Batched into larger files
    batch_dir = output_dir / 'batched'
    batch_dir.mkdir(exist_ok=True)

    console.print("[cyan]Creating batched files...[/cyan]")
    batch_size = 50
    for i in range(0, len(sent_emails), batch_size):
        batch = sent_emails[i:i+batch_size]
        batch_num = i // batch_size + 1

        output_path = batch_dir / f"emails_batch_{batch_num:02d}.txt"

        with open(output_path, 'w', encoding='utf-8') as f:
            for email in batch:
                f.write(f"# {email['subject']}\n")
                f.write(f"# Date: {email['date']}\n\n")
                f.write(email['text'])
                f.write('\n\n' + '='*80 + '\n\n')

    # Save stats
    stats_file = output_dir / 'stats.txt'
    with open(stats_file, 'w') as f:
        f.write(f"Total emails extracted: {len(sent_emails)}\n")
        f.write(f"Total words: {sum(e['word_count'] for e in sent_emails)}\n")
        f.write(f"Average words per email: {sum(e['word_count'] for e in sent_emails) / len(sent_emails):.0f}\n")
        f.write(f"Min length filter: {min_length} words\n")

    console.print(f"\n[green]✓ Saved {len(sent_emails)} emails to {output_dir}[/green]")
    console.print(f"[cyan]Stats: {stats_file}[/cyan]")

    return sent_emails


def main():
    parser = argparse.ArgumentParser(description="Convert Gmail .mbox to text files")
    parser.add_argument("--input", type=str, required=True, help="Path to .mbox file")
    parser.add_argument("--output", type=str, default="data/raw/emails", help="Output directory")
    parser.add_argument("--min-words", type=int, default=50, help="Minimum word count")
    args = parser.parse_args()

    extract_sent_emails(args.input, args.output, args.min_words)


if __name__ == "__main__":
    main()
