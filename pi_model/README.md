# How the Pi 4 model was trained

These files made `models/road_damage_5class_v8n.onnx`, the model the Raspberry Pi 4 runs. They are copied
unchanged from the training run `road_q` (2026-11-23). The model's own metadata says it was trained on
`ds\data_q.yaml`, and the run's exported `best.onnx` has the same SHA-256 as the model in `models/`
(`f0b0e4b28f5773571ae572a6fc6fc8ded0edc1f1fff7566705f300d1bc7d07ae`).

| File | What it is |
|---|---|
| `train_q.py` | The training script: YOLOv8n from `yolov8n.pt`, 36 epochs, 640 x 640, batch 16, seed 7 |
| `data_q.yaml` | The dataset file: 5 classes (longitudinal_crack, transverse_crack, alligator_crack, pothole, speed_bump) |
| `args.yaml` | Every setting Ultralytics used for the run |
| `results.csv` | Losses and mAP after each epoch |

## To train again

```bash
pip install ultralytics
python train_q.py
python -c "from ultralytics import YOLO; YOLO('runs/road_q/weights/best.pt').export(format='onnx', opset=12, simplify=True)"
```

- The photos are not in git. `data_q.yaml` points to `C:/Users/ibila/road_mapper_training/ds`, whose
  `train_q.txt` and `val_q.txt` list the training and validation photos. Change `path:` to your own copy.
  The photo sources are listed in [../models/README.md](../models/README.md).
- `train_q.py` expects to find `data_q.yaml` at `ds/data_q.yaml`, and writes to the `project` folder in it.
- It trains on an NVIDIA GPU (`device=0`) and uses `ctypes.windll` to keep Windows awake: on another system,
  remove the `SetThreadExecutionState` line. It stops itself after 30 minutes.
- Ultralytics is AGPL-3.0.
