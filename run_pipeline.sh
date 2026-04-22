#!/bin/bash
# Complete end-to-end pipeline

set -e

echo "🤖 PersonalVoice AI - Full Pipeline"
echo "===================================="
echo ""

# Configuration
CONFIG_FILE="configs/config.yaml"
RAW_DIR="data/raw"
PROCESSED_DIR="data/processed"
DATASET_DIR="data/datasets"
ADAPTER_OUTPUT="models/adapters/$(date +%Y%m%d_%H%M%S)"

# Activate venv if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "📥 PHASE 1: Data Ingestion"
echo "=========================="
read -p "Download files from Google Drive? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python src/ingestion/drive_downloader.py --config $CONFIG_FILE --output $RAW_DIR
fi
echo ""

echo "🧹 PHASE 2: Text Cleaning"
echo "========================="
read -p "Clean and preprocess texts? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python src/preprocessing/text_cleaner.py --input $RAW_DIR --output $PROCESSED_DIR --config $CONFIG_FILE
fi
echo ""

echo "📝 PHASE 3: Dataset Creation"
echo "============================="
read -p "Create training dataset? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python src/preprocessing/dataset_creator.py --input $PROCESSED_DIR --output $DATASET_DIR --config $CONFIG_FILE
fi
echo ""

echo "🎓 PHASE 4: Fine-Tuning (Optional RAG Index)"
echo "============================================="
read -p "Build RAG index? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python src/inference/rag_retriever.py --input $PROCESSED_DIR
fi
echo ""

echo "🔥 PHASE 5: Model Training"
echo "=========================="
read -p "Start fine-tuning? This will take 2-6 hours on GPU. (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python src/training/finetune_qlora.py \
        --config $CONFIG_FILE \
        --train $DATASET_DIR/train.jsonl \
        --test $DATASET_DIR/test.jsonl \
        --output $ADAPTER_OUTPUT

    echo ""
    echo "✓ Training complete! Adapters saved to: $ADAPTER_OUTPUT"
    echo ""
    echo "⚠️  Update 'adapter_path' in configs/config.yaml to use this model:"
    echo "    adapter_path: \"$ADAPTER_OUTPUT/final\""
fi
echo ""

echo "🎉 Pipeline complete!"
echo ""
echo "Next steps:"
echo "1. Update adapter_path in configs/config.yaml"
echo "2. Test generation: python src/inference/generator.py --config configs/config.yaml"
echo "3. Launch UI: streamlit run ui/app.py"
echo ""
