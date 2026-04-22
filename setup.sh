#!/bin/bash
# PersonalVoice AI Setup Script

set -e

echo "🚀 PersonalVoice AI Setup"
echo "========================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python 3.8+ required. You have $python_version"
    exit 1
fi

echo "✓ Python $python_version detected"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate
echo "✓ Virtual environment created"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip
echo "✓ pip upgraded"
echo ""

# Install requirements
echo "Installing dependencies (this may take several minutes)..."
pip install -r requirements.txt
echo "✓ Dependencies installed"
echo ""

# Download spaCy model
echo "Downloading spaCy model for text processing..."
python3 -m spacy download en_core_web_sm
echo "✓ spaCy model downloaded"
echo ""

# Create config from example
if [ ! -f "configs/config.yaml" ]; then
    echo "Creating config.yaml from example..."
    cp configs/config.example.yaml configs/config.yaml
    echo "✓ Config file created"
    echo ""
    echo "⚠️  IMPORTANT: Edit configs/config.yaml with your settings!"
else
    echo "✓ config.yaml already exists"
fi

# Create necessary directories
mkdir -p logs
mkdir -p outputs

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Set up Google Drive API credentials (see README.md)"
echo "3. Edit configs/config.yaml with your folder IDs"
echo "4. Run: python src/ingestion/drive_downloader.py --config configs/config.yaml"
echo ""
