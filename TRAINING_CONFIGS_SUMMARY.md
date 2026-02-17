# X3D Training Configurations Summary

## Projection Head Location
**X3D Projection Head**: `model.blocks[-1].proj`
- This is a `torch.nn.Linear` layer at the output of the last block
- Input features: Equal to the output channels of the final feature maps
- Output features: Number of classes (7 in this case)

---

## Three Training Configurations Implemented

### **Configuration 1: All Layers Unfrozen** 🔓
- **Status**: All parameters have `requires_grad=True`
- **Training**: Every layer in the network is updated
- **Use Case**: Fine-tuning the entire model when you have sufficient data
- **Output Files**:
  - Model: `x3d_pytorchvideo_finetuned/model_config1_all_unfrozen.pt`
  - Plot: `results/Config1_AllLayers_Unfrozen_metrics.png`

### **Configuration 2: All Except Projection Head Frozen** ❄️
- **Status**: All layers frozen except `model.blocks[-1].proj`
- **Training**: Only the projection head is updated
- **Use Case**: When you want to keep the pretrained feature extractor and only adapt the classification head
- **Output Files**:
  - Model: `x3d_pytorchvideo_finetuned/model_config2_proj_head_only.pt`
  - Plot: `results/Config2_ProjHead_Only_metrics.png`

### **Configuration 3: New Projection Head** 🆕
- **Status**: All layers frozen, new projection head created from scratch
- **Training**: A randomly initialized linear layer is trained
- **Use Case**: When you want to completely replace the classification head while keeping pretrained features
- **Output Files**:
  - Model: `x3d_pytorchvideo_finetuned/model_config3_new_proj_head.pt`
  - Plot: `results/Config3_NewProjHead_metrics.png`

---

## Metrics Tracked

For **each epoch** in all three configurations:

### Training Metrics
- **Train Loss**: Cross-entropy loss on training set
- **Train Accuracy**: Percentage of correct predictions on training set

### Validation Metrics
- **Val Loss**: Cross-entropy loss on validation set
- **Val Accuracy**: Percentage of correct predictions on validation set

### Test Metrics
- **Test Loss**: Cross-entropy loss on test set
- **Test Accuracy**: Percentage of correct predictions on test set

---

## Visualization

Each configuration generates a figure with **2 subplots**:

### Subplot 1: Loss vs Epoch
- X-axis: Epoch number (1 to EPOCHS)
- Y-axis: Loss value
- Lines: Train Loss (blue), Val Loss (green), Test Loss (red)

### Subplot 2: Accuracy vs Epoch
- X-axis: Epoch number (1 to EPOCHS)
- Y-axis: Accuracy (0 to 1)
- Lines: Train Accuracy (blue), Val Accuracy (green), Test Accuracy (red)

---

## How to Run

```bash
python finetune.py
```

The script will:
1. Load datasets from `Datasets_split/` (train, val, test)
2. Train all three configurations sequentially
3. Save models with metrics to `x3d_pytorchvideo_finetuned/`
4. Generate plots to `results/`
5. Print a summary of final metrics for all configurations

---

## Expected Output Structure

```
x3d_pytorchvideo_finetuned/
├── model_config1_all_unfrozen.pt
├── model_config2_proj_head_only.pt
└── model_config3_new_proj_head.pt

results/
├── Config1_AllLayers_Unfrozen_metrics.png
├── Config2_ProjHead_Only_metrics.png
└── Config3_NewProjHead_metrics.png
```

---

## Key Functions

### `get_projection_head(model)`
Extracts the projection head from the X3D model.

### `freeze_all_except_projection_head(model)`
Freezes all parameters except the projection head.

### `build_new_projection_head(model, num_classes)`
Replaces the projection head with a new randomly initialized one.

### `plot_metrics(metrics_dict, config_name, output_dir="results")`
Creates and saves the loss and accuracy plots.

### Training Functions
- `train_all_layers_unfrozen()` - Config 1
- `train_all_except_projection_head_frozen()` - Config 2
- `train_with_new_projection_head()` - Config 3

Each returns the trained model and a metrics dictionary.
