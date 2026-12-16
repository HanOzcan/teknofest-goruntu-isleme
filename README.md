# Teknofest Görüntü İşleme

VisDrone ve askerî hedef veri setleriyle 15 sınıflı YOLO26n nesne tespiti modeli, eğitim pipeline'ı ve tahmin/JSON dışa aktarma araçları.

## Hızlı Kurulum ve Kullanım (Hazır Model)

Eğitilmiş 15 sınıflı ağırlık dosyası doğrudan repoda yer alır:
`models/visdrone-military-15cls-best.pt` (`5,5 MB`)

### 1. Repoyu klonla ve sanal ortam kur (Windows PowerShell)

```powershell
git clone https://github.com/HanOzcan/teknofest-goruntu-isleme.git
cd teknofest-goruntu-isleme

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
```

*(NVIDIA GPU ile hızlandırmak isterseniz PyTorch CUDA sürümünü de kurabilirsiniz:
`.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu128`)*

### 2. Hazır modelle tahmin çalıştır

`predict.py` varsa GPU'yu (`device=0`), yoksa otomatik olarak CPU'yu kullanır:

```powershell
# Tek bir görsel üzerinde (JSON çıktısıyla birlikte)
.\.venv\Scripts\python.exe predict.py --source "ornek.jpg" --json

# Bir klasördeki tüm görsellerde
.\.venv\Scripts\python.exe predict.py --source "C:\yol\gorseller"

# Video dosyasında
.\.venv\Scripts\python.exe predict.py --source "ucus_videosu.mp4"

# Canlı kamera (webcam)
.\.venv\Scripts\python.exe predict.py --source 0 --show
```

Çıktılar `runs/predict/` klasörüne kaydedilir.

**Desteklenen 15 sınıf (`0–14`):**
`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`,
`awning-tricycle`, `bus`, `motor`, `civilian_aircraft`, `military_aircraft`,
`military_helicopter`, `military_tank`, `military_truck`.

---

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

### 2. VisDrone + Military birleşik veri seti (15 sınıf)

`prepare_visdrone_military.py`, `Downloads\VisDrone-YOLO` ile
`Downloads\Military.v1i.yolov8` klasörlerini çakışma olmadan
`Downloads\VisDrone-Military-Merged` altında birleştirir (`12.542` train,
`1.004` val):

- Görseller disk tasarrufu için hardlink ile aktarılır; uzun Roboflow dosya adları
  Windows yol sınırına takılmaması için hash ile kısaltılır.
- Military içindeki `civilian_car` etiketi VisDrone'daki `3: car` sınıfıyla
  birleştirilir; diğer 5 sınıf `10–14` ID'lerine eklenir.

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

`export_detections.py` pilot modelin `weights\best.pt` dosyasıyla örnek JSON
üretir. Güncel 15 sınıflı modelle JSON çıktısı almak için `predict.py --source ... --json`
komutunu kullanabilirsiniz.
