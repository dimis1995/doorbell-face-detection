import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from monitor import FaceMonitor, SAVE_DIR

app = FastAPI()
monitor = FaceMonitor()


@app.get("/monitor/start")
def start_monitor():
    started = monitor.start()
    if not started:
        raise HTTPException(status_code=400, detail="Monitor is already running")
    return {"status": "started"}


@app.get("/monitor/stop")
def stop_monitor():
    stopped = monitor.stop()
    if not stopped:
        raise HTTPException(status_code=400, detail="Monitor is not running")
    return {"status": "stopped"}


@app.get("/images")
def list_images():
    if not os.path.exists(SAVE_DIR):
        return {"images": []}
    files = sorted(
        f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")
    )
    return {"images": files}


@app.get("/images/{filename}")
def get_image(filename: str):
    # Prevent path traversal
    if "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    filepath = os.path.join(SAVE_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(filepath, media_type="image/jpeg")