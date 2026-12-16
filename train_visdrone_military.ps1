$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$model = Join-Path $env:USERPROFILE "Downloads\VisDrone-runs\visdrone-640-e20\weights\best.pt"
$data  = Join-Path $env:USERPROFILE "Downloads\VisDrone-Military-Merged\data.yaml"
$runs  = Join-Path $env:USERPROFILE "Downloads\VisDrone-runs"

$yoloArgs = @(
    "detect", "train",
    "model=$model",
    "data=$data",
    "epochs=20",
    "imgsz=640",
    "batch=16",
    "device=0",
    "workers=2",
    "exist_ok=True",
    "seed=42",
    "optimizer=AdamW",
    "lr0=0.0005",
    "cls_remap=True",
    "project=$runs",
    "name=visdrone-military-15cls-640-e20"
)

& ".\.venv\Scripts\yolo.exe" @yoloArgs
