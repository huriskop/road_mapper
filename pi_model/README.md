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
| `dataset/` | The photos and labels it trained on (453 MB), with a `data.yaml` that works on any computer |

## The dataset

`dataset/` holds exactly the photos of this run: 4,279 training and 584 validation photos, each with a YOLO
label file (`labels/`, one line per box: class x-center y-center width height, as fractions).
`train.txt` lists some training photos more than once (5,055 lines), as in training, so the rarer
classes are seen more often. The training photos are split into `part_1` to `part_5` (900 each at most),
because GitHub's web page shows only 1,000 files per folder. The 1,135 test photos used for the mAP in `models/README.md` are not included.

Photo sources and licences are in [../models/README.md](../models/README.md) (RDD2022, a speed-breaker
dataset, and pothole datasets); credit them when sharing. File name prefixes show the source:
`Japan_`, `India_`, `United_States_`, `China_`, `Czech_` (RDD2022), `bump_` (speed bumps), `rup_`, `ryu_`, `kb_` (potholes).

## To train again

From this folder (`pi_model`):

```bash
pip install ultralytics
# in train_q.py change data="ds/data_q.yaml" to data="dataset/data.yaml" and project= to a folder of yours
python train_q.py
python -c "from ultralytics import YOLO; YOLO('runs/road_q/weights/best.pt').export(format='onnx', opset=12, simplify=True)"
```

- `data_q.yaml` is the original file, kept as a record: it points to the trainer's own laptop.
  Use `dataset/data.yaml` instead.
- It trains on an NVIDIA GPU (`device=0`) and uses `ctypes.windll` to keep Windows awake: on another system,
  remove the `SetThreadExecutionState` line. It stops itself after 30 minutes.
- Ultralytics is AGPL-3.0.
