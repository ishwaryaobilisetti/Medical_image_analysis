#!/bin/bash
set -e

echo "========================================"
echo " Medical Image Analysis System Pipeline"
echo "========================================"

# Create default .env if not present
if [ ! -f .env ]; then
    echo "Creating .env from .env.example"
    cp .env.example .env
fi

echo ""
echo "=== Step 1: Data Preprocessing ==="
python -m source_code.preprocess

echo ""
echo "=== Step 2: Training Classifier ==="
python -m source_code.train_classifier

echo ""
echo "=== Step 3: Training Segmentation Model ==="
python -m source_code.train_segmentation

echo ""
echo "=== Step 4: Evaluation ==="
python -m source_code.evaluate

echo ""
echo "========================================"
echo " Pipeline completed successfully!"
echo "========================================"
