# Teknofest Görüntü İşleme

VisDrone ve askerî hedef veri setleriyle nesne tespiti eğitimi ve YOLO tahminlerini JSON olarak dışa aktarma.

## Ortam

- Python 3.12.10
- PyTorch 2.11.0 + CUDA 12.8
- Ultralytics 8.4.229

## Veri setleri

### 1. VisDrone (10 sınıf)

Kaynak: https://github.com/VisDrone/VisDrone-Dataset

`VisDrone2019-DET-train` 6.471 eğitim görüntüsü, `VisDrone2019-DET-val`
548 doğrulama görüntüsü içerir. `prepare_visdrone.py`, Downloads altındaki
açılmış arşivleri okuyup `Downloads\VisDrone-YOLO` altında YOLO biçimini hazırlar.

Sınıf sırası (`0–9`): `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`,
`tricycle`, `awning-tricycle`, `bus`, `motor`.

### 2. VisDrone + Military birleşik veri seti (15 sınıf)

`prepare_visdrone_military.py`, `Downloads\VisDrone-YOLO` ile
`Downloads\Military.v1i.yolov8` klasörlerini çakışma olmadan
`Downloads\VisDrone-Military-Merged` altında birleştirir (`12.542` train,
`1.004` val):

- Görseller disk tasarrufu için hardlink ile aktarılır; uzun Roboflow dosya adları
  Windows yol sınırına takılmaması için hash ile kısaltılır.
- Military içindeki `civilian_car` etiketi VisDrone'daki `3: car` sınıfıyla
  birleştirilir; diğer 5 sınıf `10–14` ID'lerine eklenir:
  `10: civilian_aircraft`, `11: military_aircraft`, `12: military_helicopter`,
  `13: military_tank`, `14: military_truck`.

## Eğitim

### VisDrone (10 sınıf)

PowerShell'de repo klasöründen, GPU destekli `.venv` ortamıyla çalıştır:

    $data = "$env:USERPROFILE\Downloads\VisDrone-YOLO\data.yaml"
    $runs = "$env:USERPROFILE\Downloads\VisDrone-runs"
    & .\.venv\Scripts\yolo.exe detect train model=yolo26n.pt "data=$data" epochs=20 imgsz=640 batch=4 device=0 workers=0 seed=42 "project=$runs" name=visdrone-640-e20

### VisDrone + Military fine-tuning (15 sınıf)

Önceki VisDrone `best.pt` ağırlığından `cls_remap=True` ile 15 sınıfa devam etmek için:

    powershell -EP Bypass -File .\train_visdrone_military.ps1

## Raporlar

- [VisDrone YOLO26n · 10 sınıf · 640 px · 20 epoch](reports/visdrone-640-e20/README.md)
- [VisDrone + Military YOLO26n · 15 sınıf · 640 px · 20 epoch](reports/visdrone-military-15cls-640-e20/README.md)

## JSON örneği

`export_detections.py` şu an pilot modelin `weights\best.pt` dosyasını
kullanır. Bir doğrulama karesindeki sınıfları, güven skorlarını ve
kaynak görüntüdeki kutu koordinatlarını `tespitler.json` dosyasına yazar.
