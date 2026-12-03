import ctypes,time
from ultralytics import YOLO
LIMIT=30*60; T0=time.time()
def guard(tr):
    print(f"\n[clock] {(time.time()-T0)/60:.1f} min after epoch {tr.epoch+1}",flush=True)
    if time.time()-T0>LIMIT: tr.stop=True
if __name__=="__main__":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    m=YOLO("yolov8n.pt"); m.add_callback("on_fit_epoch_end",guard)
    m.train(data="ds/data_q.yaml",epochs=36,imgsz=640,batch=16,device=0,workers=6,project=r"C:\Users\ibila\road_mapper_training\runs",
        name="road_q",exist_ok=True,close_mosaic=8,degrees=3,scale=.5,hsv_s=.6,hsv_v=.45,cos_lr=True,seed=7,plots=False)
