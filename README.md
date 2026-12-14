# Teknofest Görüntü İşleme

VisDrone ile nesne tespiti eğitimi ve YOLO tahminlerini JSON olarak dışa aktarma.

## Ortam

- Python 3.12.10
- PyTorch 2.11.0 + CUDA 12.8
- Ultralytics 8.4.229

## Veri seti

Kaynak: https://github.com/VisDrone/VisDrone-Dataset

`VisDrone2019-DET-train` 6471 eğitim görüntüsü, `VisDrone2019-DET-val`
548 doğrulama görüntüsü içerir. `prepare_visdrone.py`, Downloads altındaki
açılmış arşivleri okuyup `Downloads\VisDrone-YOLO` altında YOLO biçimini hazırlar.

`data.yaml` dosyasında `path` alanı bu veri klasörünü, `train` alanı
`images/train` yolunu ve `val` alanı `images/val` yolunu gösterir.
Sınıf sırası: pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor.

## Eğitim

PowerShell'de repo klasöründen, GPU destekli `.venv` ortamıyla çalıştır:

    $data = "$env:USERPROFILE\Downloads\VisDrone-YOLO\data.yaml"
    $runs = "$env:USERPROFILE\Downloads\VisDrone-runs"
    & .\.venv\Scripts\yolo.exe detect train model=yolo26n.pt "data=$data" epochs=20 imgsz=640 batch=4 device=0 workers=0 seed=42 "project=$runs" name=visdrone-640-e20

## JSON örneği

`export_detections.py` şu an pilot modelin `weights\best.pt` dosyasını
kullanır. Bir doğrulama karesindeki sınıfları, güven skorlarını ve
kaynak görüntüdeki kutu koordinatlarını `tespitler.json` dosyasına yazar.
