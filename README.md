# Plant Disease Classification using EfficientNetV2

A deep learning model for classifying 112 different plant disease categories across multiple crop types using transfer learning with EfficientNetV2-S.

## Results

- **Test Accuracy**: 96.34%
- **Validation Accuracy**: 96.40%
- **Training Accuracy**: 97.29%

## Dataset

The model is trained on the **Drishti AI Balanced Dataset** containing:
- **112 disease classes** across 25+ plant species
- **282,740** training images
- **30,850** validation images
- **30,984** test images

### Supported Plants & Diseases

The model can identify diseases in:
- **Fruits**: Apple, Blueberry, Cherry, Grape, Orange, Peach, Strawberry, Watermelon
- **Vegetables**: Tomato, Potato, Pepper, Squash, Cucumber
- **Crops**: Corn, Rice, Wheat, Soybean, Sugarcane, Cassava, Coffee
- **Others**: Tea, Rose, Chili, Mango, Lemon, Pomegranate, Guava, Jamun, Raspberry

##  Model Architecture

- **Base Model**: EfficientNetV2-S (pretrained on ImageNet)
- **Transfer Learning Strategy**: 
  - Initial training with frozen backbone (3 epochs)
  - Progressive unfreezing of top layers for fine-tuning
- **Optimization**: AdamW optimizer with Cosine Annealing scheduler
- **Mixed Precision Training**: Using AMP for faster training

## Training Strategy

### Phase 1: Feature Extraction (Epochs 1-3)
- Freeze all layers except classifier
- Learning rate: 2e-4
- Focus on adapting classifier to new classes

### Phase 2: Fine-tuning (Epochs 4-10)
- Unfreeze top 4 feature layers
- Learning rate: 5e-5
- Fine-tune backbone for domain-specific features

### Data Augmentation
- Random horizontal flips
- Random rotation (±8°)
- Color jitter (brightness, contrast, saturation)
- ImageNet normalization

## Requirements

```
torch>=2.0.0
torchvision
numpy
scikit-learn
Pillow
tqdm
```

## Usage

### Training

```bash
python train.py
```

The script will:
1. Auto-detect dataset location (Kaggle or local)
2. Train the model with automatic checkpointing
3. Save the best model based on validation accuracy
4. Generate detailed classification report

### Key Features
- **Auto-resume**: Automatically resumes from latest checkpoint if available
- **Early stopping**: Stops training if validation accuracy doesn't improve for 3 epochs
- **Checkpoint saving**: Saves model state after each epoch
- **Mixed precision**: Faster training with automatic mixed precision

## Project Structure

```
.
├── train.py                    # Main training script
├── checkpoints/
│   ├── best_model.pth         # Best model weights
│   └── latest_checkpoint.pth  # Resume checkpoint
└── Drishti_AI_Balanced/
    ├── train/
    ├── validation/
    └── test/
```

## Performance Highlights

### Top Performing Classes (100% F1-Score)
- Multiple apple diseases (Black Rot, Brown Spot, Healthy)
- Grape diseases (Black Rot, Esca, Leaf Blight)
- Tomato diseases (Bacterial Spot, Early Blight, Late Blight)
- Rose diseases (Healthy, Rust, Slug Sawfly)

### Challenging Classes
- Tomato Leaf Curl (0.00 precision/recall) - requires further investigation
- Cassava diseases (0.64-0.80 F1-scores) - class imbalance or visual similarity
- Chili diseases (0.55-0.86 F1-scores) - limited training samples

## Configuration

Key hyperparameters can be modified at the top of `train.py`:

```python
NUM_CLASSES = 112
EPOCHS = 10
BATCH_SIZE = 24
EARLY_STOPPING_PATIENCE = 3
UNFREEZE_AFTER = 3
```

## Training Progress

| Epoch | Train Acc | Val Acc | Notes |
|-------|-----------|---------|-------|
| 1 | 72.66% | 84.49% | Classifier only |
| 3 | 81.74% | 87.01% | Last frozen epoch |
| 4 | 92.47% | 95.75% | **After unfreezing** |
| 7 | 96.59% | 96.35% | Peak performance |
| 10 | 97.29% | 96.40% | Final model |

## Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA support (tested on Kaggle TPU)
- **RAM**: 16GB+ recommended
- **Storage**: ~1GB for model checkpoints

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Dataset: Drishti AI Balanced Dataset
- Base Model: EfficientNetV2 by Google Research
- Framework: PyTorch

## 📧 Contact

For questions or collaboration opportunities, please open an issue in this repository or email us at theansh63@gmail.com.

---

**Note**: The model shows excellent performance on most classes but struggles with Tomato Leaf Curl disease. Future work should investigate data quality and potential class overlap issues.