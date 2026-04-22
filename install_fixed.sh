#!/bin/bash
# Fixed installation script that skips problematic packages

set -e

echo "🔧 PersonalVoice AI - Fixed Installation"
echo "========================================"
echo ""

# Verify Python version
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "Using Python: $python_version"
echo ""

# Install core packages first
echo "📦 Installing core ML packages..."
pip install torch transformers accelerate peft datasets trl bitsandbytes

echo ""
echo "📦 Installing Google Drive integration..."
pip install google-api-python-client google-auth-httplib2 google-auth-oauthlib PyDrive2

echo ""
echo "📦 Installing file processing..."
pip install python-docx PyPDF2

echo ""
echo "📦 Installing text processing..."
pip install nltk spacy pandas "numpy<2.0.0" tqdm scikit-learn

echo ""
echo "📦 Installing web frameworks..."
pip install fastapi "uvicorn[standard]" pydantic

echo ""
echo "📦 Installing vector DB (without faiss)..."
pip install chromadb sentence-transformers
# Skip faiss-cpu - it's optional and causing build issues

echo ""
echo "📦 Installing UI frameworks..."
pip install streamlit gradio

echo ""
echo "📦 Installing evaluation tools..."
pip install bert-score rouge-score sacrebleu

echo ""
echo "📦 Installing utilities..."
pip install python-dotenv pyyaml rich

echo ""
echo "📦 Installing development tools..."
pip install pytest black flake8 jupyter ipywidgets

echo ""
echo "📥 Downloading spaCy language model..."
python -m spacy download en_core_web_sm

echo ""
echo "✅ Installation complete!"
echo ""
echo "⚠️  Note: faiss-cpu was skipped (optional RAG feature)"
echo "   The system works perfectly without it."
echo ""
echo "🧪 Running verification..."
python << 'EOF'
import torch
import transformers
import spacy
import streamlit
import fastapi
import chromadb

print(f"\n✓ PyTorch: {torch.__version__}")
print(f"✓ Transformers: {transformers.__version__}")
print(f"✓ spaCy: {spacy.__version__}")
print(f"✓ Streamlit: {streamlit.__version__}")
print(f"✓ FastAPI: {fastapi.__version__}")
print(f"✓ ChromaDB: {chromadb.__version__}")
print(f"✓ MPS Available: {torch.backends.mps.is_available()}")
print("\n✅ All core packages working!")
print("\n🚀 You're ready to use PersonalVoice AI!")
print("\nNext steps:")
print("1. Follow QUICKSTART.md to set up Google Drive API")
print("2. Edit configs/config.yaml with your settings")
print("3. Run: ./run_pipeline.sh")
EOF

echo ""
