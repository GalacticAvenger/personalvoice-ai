"""Google Drive file downloader with OAuth2 authentication."""

import os
import io
import pickle
from pathlib import Path
from typing import List, Optional, Dict
from googleapiclient.discovery import build
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.http import MediaIoBaseDownload
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
import yaml

console = Console()

# OAuth2 scopes
SCOPES = ['https://www.googleapis.com/auth/drive.readonly']


class DriveDownloader:
    """Download files from Google Drive with OAuth2 authentication."""

    def __init__(self, credentials_file: str, token_file: str = "token.pickle"):
        """
        Initialize Drive downloader.

        Args:
            credentials_file: Path to OAuth2 credentials.json from Google Cloud Console
            token_file: Path to save/load authentication token
        """
        self.credentials_file = credentials_file
        self.token_file = token_file
        self.service = None
        self._authenticate()

    def _authenticate(self):
        """Authenticate with Google Drive API."""
        creds = None

        # Load existing token if available
        if os.path.exists(self.token_file):
            with open(self.token_file, 'rb') as token:
                creds = pickle.load(token)

        # If no valid credentials, let user log in
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                console.print("[yellow]Refreshing expired token...[/yellow]")
                creds.refresh(Request())
            else:
                if not os.path.exists(self.credentials_file):
                    console.print(
                        f"[red]Error: Credentials file not found at {self.credentials_file}[/red]\n"
                        "Follow instructions at: https://developers.google.com/drive/api/quickstart/python"
                    )
                    raise FileNotFoundError(f"Missing {self.credentials_file}")

                console.print("[cyan]Opening browser for Google Drive authentication...[/cyan]")
                flow = InstalledAppFlow.from_client_secrets_file(
                    self.credentials_file, SCOPES
                )
                creds = flow.run_local_server(port=0)

            # Save credentials for next run
            with open(self.token_file, 'wb') as token:
                pickle.dump(creds, token)
            console.print("[green]✓ Authentication successful![/green]")

        self.service = build('drive', 'v3', credentials=creds)

    def list_files_in_folder(
        self,
        folder_id: str,
        file_types: Optional[List[str]] = None,
        recursive: bool = True
    ) -> List[Dict]:
        """
        List all files in a Google Drive folder.

        Args:
            folder_id: Google Drive folder ID
            file_types: List of file extensions to include (e.g., ['.txt', '.docx'])
            recursive: Whether to search subfolders

        Returns:
            List of file metadata dictionaries
        """
        all_files = []

        def _list_folder(fid: str):
            """Recursively list folder contents."""
            query = f"'{fid}' in parents and trashed=false"
            page_token = None

            while True:
                results = self.service.files().list(
                    q=query,
                    pageSize=100,
                    fields="nextPageToken, files(id, name, mimeType, size, createdTime, modifiedTime)",
                    pageToken=page_token
                ).execute()

                items = results.get('files', [])

                for item in items:
                    # If it's a folder and recursive mode, search it
                    if item['mimeType'] == 'application/vnd.google-apps.folder':
                        if recursive:
                            console.print(f"[dim]Exploring folder: {item['name']}[/dim]")
                            _list_folder(item['id'])
                    else:
                        # Check file type filter
                        if file_types:
                            # Google Docs have special MIME types
                            if item['mimeType'] == 'application/vnd.google-apps.document':
                                all_files.append(item)
                            elif any(item['name'].endswith(ext) for ext in file_types):
                                all_files.append(item)
                        else:
                            all_files.append(item)

                page_token = results.get('nextPageToken')
                if not page_token:
                    break

        console.print(f"[cyan]Scanning folder {folder_id}...[/cyan]")
        _list_folder(folder_id)
        console.print(f"[green]Found {len(all_files)} files[/green]")
        return all_files

    def download_file(
        self,
        file_id: str,
        file_name: str,
        mime_type: str,
        output_dir: Path
    ) -> Optional[Path]:
        """
        Download a single file from Google Drive.

        Args:
            file_id: Google Drive file ID
            file_name: Original filename
            mime_type: File MIME type
            output_dir: Directory to save file

        Returns:
            Path to downloaded file, or None if failed
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Google Docs need special export
            if mime_type == 'application/vnd.google-apps.document':
                request = self.service.files().export_media(
                    fileId=file_id,
                    mimeType='text/plain'
                )
                file_name = f"{file_name}.txt"
            else:
                request = self.service.files().get_media(fileId=file_id)

            output_path = output_dir / file_name
            fh = io.FileIO(output_path, 'wb')
            downloader = MediaIoBaseDownload(fh, request)

            done = False
            while not done:
                status, done = downloader.next_chunk()

            fh.close()
            return output_path

        except Exception as e:
            console.print(f"[red]Error downloading {file_name}: {e}[/red]")
            return None

    def download_all(
        self,
        folder_ids: List[str],
        output_dir: Path,
        file_types: Optional[List[str]] = None,
        max_files: Optional[int] = None
    ) -> List[Path]:
        """
        Download all files from multiple folders.

        Args:
            folder_ids: List of Google Drive folder IDs
            output_dir: Directory to save files
            file_types: File extensions to include
            max_files: Maximum number of files to download (safety limit)

        Returns:
            List of downloaded file paths
        """
        all_files_metadata = []

        # Collect files from all folders
        for folder_id in folder_ids:
            files = self.list_files_in_folder(folder_id, file_types)
            all_files_metadata.extend(files)

        # Remove duplicates by file ID
        unique_files = {f['id']: f for f in all_files_metadata}.values()
        files_to_download = list(unique_files)

        # Apply max_files limit
        if max_files and len(files_to_download) > max_files:
            console.print(f"[yellow]Warning: Found {len(files_to_download)} files, limiting to {max_files}[/yellow]")
            files_to_download = files_to_download[:max_files]

        # Download with progress bar
        downloaded_paths = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task(
                f"[cyan]Downloading {len(files_to_download)} files...",
                total=len(files_to_download)
            )

            for file_meta in files_to_download:
                path = self.download_file(
                    file_meta['id'],
                    file_meta['name'],
                    file_meta['mimeType'],
                    output_dir
                )
                if path:
                    downloaded_paths.append(path)
                progress.advance(task)

        console.print(f"[green]✓ Successfully downloaded {len(downloaded_paths)} files to {output_dir}[/green]")
        return downloaded_paths


def main():
    """CLI entry point for testing."""
    import argparse

    parser = argparse.ArgumentParser(description="Download files from Google Drive")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory")
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Initialize downloader
    downloader = DriveDownloader(
        credentials_file=config['google_drive']['credentials_file']
    )

    # Download files
    downloader.download_all(
        folder_ids=config['google_drive']['folder_ids'],
        output_dir=Path(args.output),
        file_types=config['google_drive']['file_types'],
        max_files=config['google_drive'].get('max_files')
    )


if __name__ == "__main__":
    main()
