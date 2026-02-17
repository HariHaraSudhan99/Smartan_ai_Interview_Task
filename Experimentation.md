# Experimentation Guide: HAR & LLM-Augmented Interpretation Task

## Overview

This project implements a **Human Action Recognition (HAR)** system using **X3D video models** from PyTorchVideo, fine-tuned on custom action datasets. The system is augmented with **Large Language Models (LLMs)** to provide intelligent interpretation and feedback on predicted actions.

---

## Project Structure

```
├── client.py                          # Main entry point for X3D + LLM pipeline
├── infer.py                           # Inference engine with timing logs
├── finetune.py                        # Fine-tuning script for three configurations
├── llm.py                             # LLM integration (Ollama)
├── datasetCreation.py                 # Dataset preparation and splitting
├── Datasets/                          # Raw video datasets (7 action classes)
│   ├── BenchPress/
│   ├── BodyWeightSquats/
│   ├── JumpingJack/
│   ├── JumpRope/
│   ├── PullUps/
│   ├── PushUps/
│   └── WallPushups/
├── Datasets_split/                    # Train/Val/Test split (80/10/10)
│   ├── train/
│   ├── val/
│   └── test/
├── x3d_pytorchvideo_finetuned/       # Fine-tuned model checkpoints
│   └── model_config2_proj_head_only.pt
├── results/                           # Training metrics & plots
│   └── Config2_ProjHead_Only_classification_report.txt
├── inference_logs.txt                 # Inference timing logs
└── TRAINING_CONFIGS_SUMMARY.md       # Detailed training configurations
```

---

## Action Classes (7 Categories)

1. **BenchPress** - Pressing motion with weights or resistance
2. **BodyWeightSquats** - Lower body squat movement
3. **JumpingJack** - Jumping jack cardio exercise
4. **JumpRope** - Jump rope exercise
5. **PullUps** - Upper body pull-up movement
6. **PushUps** - Upper body push-up movement
7. **WallPushups** - Push-ups against a wall

---

## System Architecture

### 1. **Video Classification Pipeline** (infer.py)

The inference system uses **X3D-Small** model (lightweight yet effective):

```
Video Input
    ↓
[Preprocess: Decord → Frame Extraction]
    ↓
[Model: X3D-Small (Pretrained + Fine-tuned)]
    ↓
[Output: Top-K Predictions with Confidence Scores]
    ↓
[Log: Inference time + Results to inference_logs.txt]
```

**Key Features:**
- Supports 16-frame inputs sampled at rate 4
- 224×224 spatial resolution
- Runs on GPU (CUDA) or CPU (fallback)
- Logs inference timing for performance monitoring

### 2. **Fine-tuning Framework** (finetune.py)

Three distinct fine-tuning strategies implemented:

#### **Configuration 1: All Layers Unfrozen** 🔓
- Fine-tune entire model
- Best for: Large datasets with sufficient training data
- Update: ALL parameters in the network

#### **Configuration 2: Projection Head Only** ❄️ [RECOMMENDED - Currently Used]
- Freeze all pretrained features, train only classification head
- Best for: Limited labeled data, leverage pretrained knowledge
- Update: Only the final linear projection layer
- **Currently deployed in production**

#### **Configuration 3: New Projection Head** 🆕
- Replace classification head with random initialization
- Freeze all feature extraction layers
- Best for: Comparing random vs. pretrained heads

**Output:**
- 3 trained models saved in `x3d_pytorchvideo_finetuned/`
- Performance metrics and loss/accuracy plots in `results/`

### 3. **LLM-Augmented Interpretation** (client.py)

Combines predictions with **Ollama** (local LLM):

```
X3D Prediction (JSON)
    ↓
[System Prompt: Define interpretation guidelines]
    ↓
[LLM Processing: Gemma3:4B (configurable)]
    ↓
[Output: Actionable feedback + confidence analysis]
```

**Features:**
- Grounded interpretation (only uses classifier outputs)
- Low-confidence handling with improvement suggestions
- Temperature control (0.2 for consistency)
- Configurable LLM models

---

## Getting Started

### Prerequisites

```bash
pip install torch torchvision torchaudio
pip install pytorchvideo
pip install decord
pip install opencv-python
pip install matplotlib seaborn
pip install ollama
```

### Step 1: Prepare Datasets

```bash
python datasetCreation.py
```

This will:
- Split videos into train (80%), val (10%), test (10%)
- Organize into `Datasets_split/` directory
- Generate dataset statistics

### Step 2: Fine-tune Models

```bash
python finetune.py
```

This will:
- Train all three configurations sequentially
- Save checkpoints to `x3d_pytorchvideo_finetuned/`
- Generate loss/accuracy plots in `results/`
- Print final metrics summary

**Expected Training Time:** ~1-2 hours (GPU recommended)

### Step 3: Run Inference

```bash
python infer.py
```

Returns predictions in JSON format with:
- Predicted label + confidence
- Top-K predictions with probabilities
- Model configuration details
- **Inference time in seconds**

Timing logs are automatically appended to `inference_logs.txt`

### Step 4: Get LLM-Augmented Interpretation

```bash
python client.py --video <path_to_video.mp4> --ollama_model gemma3:4b
```

**Arguments:**
- `--video` (required): Path to video file
- `--ollama_model` (default: gemma3:4b): LLM model to use
- `--ckpt` (default: config2_proj_head_only.pt): Model checkpoint
- `--topk` (default: 3): Number of top predictions
- `--task` (default: Explain and suggest next steps): Custom instruction

**Example:**
```bash
python client.py --video demo_video.mp4 --ollama_model gemma3:4b --topk 3
```

**Output:**
```
=== X3D Prediction ===
{
  "pred_label": "PushUps",
  "pred_conf": 0.92,
  "topk": [
    {"label": "PushUps", "prob": 0.92},
    {"label": "PullUps", "prob": 0.06},
    {"label": "BodyWeightSquats", "prob": 0.02}
  ],
  "inference_time_seconds": 0.8342
}

=== LLM Response ===
The video shows a push-up exercise with high confidence (92%). Your form 
appears good, and the camera angle captures the motion clearly. To improve 
further: 1) Ensure full body is visible in frame, 2) Keep consistent 
lighting for better visual clarity.
```

---

## Inference Logging

All inference operations are logged to **`inference_logs.txt`** with:

```
[2026-02-17 14:30:45] Video: /path/to/video.mp4 | Inference Time: 0.8342s | Predicted Label: PushUps
[2026-02-17 14:32:10] Video: /path/to/video2.mp4 | Inference Time: 0.7821s | Predicted Label: JumpingJack
```

**Use Cases:**
- Performance monitoring
- Batch inference analytics
- Model latency tracking

---

## Performance Metrics

### Configuration 2 (Current Deployment)

- **Training Setup:**
  - Model: X3D-Small
  - Batch Size: 16
  - Learning Rate: 0.001
  - Epochs: 50
  - Optimizer: Adam

- **Expected Metrics:**
  - Val Accuracy: 85-92%
  - Test Accuracy: 80-88%
  - Inference Speed: 0.7-1.2 seconds per video

---

## Experimentation Tips

### 1. **Hyperparameter Tuning**

Modify in `finetune.py`:
```python
BATCH_SIZE = 16        # Try 8, 32
LEARNING_RATE = 0.001  # Try 0.0001, 0.01
EPOCHS = 50            # Try 30, 100
NUM_FRAMES = 16        # Try 8, 32
SAMPLE_RATE = 4        # Try 2, 8
```

### 2. **Model Size Selection**

Change in `finetune.py`:
```python
model_size = "s"  # Try "xs" (extra small), "m" (medium), "l" (large)
```

### 3. **Confidence Threshold Analysis**

Add post-processing in `infer.py`:
```python
if results[0]["prob"] < 0.7:
    # Low confidence - suggest data augmentation
    print("Consider recording in better lighting/angles")
```

### 4. **LLM Model Selection**

Test different models with `client.py`:
```bash
# Lightweight
python client.py --video demo.mp4 --ollama_model gemma3:2b

# Balanced
python client.py --video demo.mp4 --ollama_model gemma3:7b

# High accuracy
python client.py --video demo.mp4 --ollama_model mistral
```

### 5. **Batch Inference**

Create a script to process multiple videos:
```python
import os
from infer import predict

video_dir = "test_videos/"
for video_file in os.listdir(video_dir):
    result = predict(os.path.join(video_dir, video_file))
    print(f"{video_file}: {result['pred_label']} ({result['pred_conf']:.2%})")
```

---

## Debugging & Troubleshooting

### Issue: CUDA Out of Memory
**Solution:** Reduce batch size or use smaller model (`x3d_xs`)

### Issue: Poor Accuracy on Custom Videos
**Solution:** 
- Check video quality and framing
- Ensure action is fully visible
- Verify lighting conditions
- Retrain with augmented dataset

### Issue: Slow Inference
**Solution:**
- Use GPU (check `DEVICE` in infer.py)
- Reduce `num_frames` (default: 16)
- Use smaller model size (`xs` instead of `m`)

### Issue: LLM Not Responding
**Solution:**
- Verify Ollama is running: `ollama serve`
- Check model is installed: `ollama list`
- Test with simpler model: `ollama pull gemma3:2b`

---

## Future Enhancements

1. **Multi-Modal Learning:** Combine action + pose estimation + audio
2. **Transfer Learning:** Pre-train on Kinetics-400, fine-tune on custom actions
3. **Real-time Processing:** Implement sliding window for continuous action recognition
4. **Confidence Calibration:** Temperature scaling for better probability estimates
5. **Ensemble Methods:** Combine multiple X3D sizes for robustness
6. **Attention Visualization:** Highlight which frames contribute to predictions
7. **Few-Shot Learning:** Add new action classes with minimal data

---

## References

- **PyTorchVideo:** https://github.com/facebookresearch/pytorchvideo
- **X3D Models:** Feichtenhofer et al., "Scalable Efficient Image Processing with X3D"
- **Decord:** Fast video decoding library
- **Ollama:** Local LLM inference framework

---

## Citation

If you use this project in your research, please cite:

```bibtex
@project{har_llm_interpretation,
  title={Human Action Recognition with LLM-Augmented Interpretation},
  year={2026},
  note={Fine-tuned X3D models with Ollama integration}
}
```

---

## License

This experimentation framework is provided for educational and research purposes.

---

## Contact & Support

For questions or issues, refer to the inline comments in:
- `finetune.py` - Training configurations
- `infer.py` - Inference pipeline
- `client.py` - LLM integration
- `TRAINING_CONFIGS_SUMMARY.md` - Detailed training docs

