from fastapi import APIRouter, File, UploadFile, Form, HTTPException
import os
import uuid
import csv

from helpers.fileHelper import _save_file_to_disk
from helpers.videoHelper import runDetectionOnVideo

router = APIRouter(
    prefix="/detection",
    responses={404: {"description": "Not Found"}}
)

allowedExtensions = ['.mp4', '.avi', '.mov', '.mkv']


@router.post("/analyze")
async def analyzeVideo(video: UploadFile = File(...), model: str = Form("yolov8n.pt"), dwellFrames: int = Form(5)):
    extension = os.path.splitext(video.filename)[-1].lower()
    if extension not in allowedExtensions:
        return "Invalid file format"

    jobId = str(uuid.uuid4())
    tempPath = _save_file_to_disk(video, path="temp", save_as=jobId)

    outputPath = os.path.join("logs", "annotated_" + jobId + ".mp4")
    logPath = os.path.join("logs", "detections_" + jobId + ".csv")

    try:
        result = runDetectionOnVideo(source=tempPath, output=outputPath, logPath=logPath, modelPath=model, dwellFrames=dwellFrames)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

    result['jobId'] = jobId
    return result


@router.get("/results/{jobId}")
async def getResults(jobId):
    logPath = os.path.join("logs", "detections_" + jobId + ".csv")
    if not os.path.exists(logPath):
        raise HTTPException(status_code=404, detail="Job not found")

    events = []
    with open(logPath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            events.append(row)

    result = {}
    result['jobId'] = jobId
    result['totalEvents'] = len(events)
    result['events'] = events
    return result
