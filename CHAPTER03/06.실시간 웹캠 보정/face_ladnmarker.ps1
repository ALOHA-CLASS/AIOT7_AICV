$modelDir = Join-Path $PSScriptRoot "models"
New-Item -ItemType Directory -Force $modelDir | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile (Join-Path $modelDir "face_landmarker.task")