# VisDrone + Military YOLO26n · 15 sınıf · 640 px · 20 epoch

## Veri ve eğitim

- Veri: [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) (10 sınıf) ve Roboflow `Military.v1i.yolov8` (6 sınıf) veri setleri `prepare_visdrone_military.py` ile çakışmasız **15 sınıf** altında birleştirildi.
- Sınıf eşleme:
  - `0–9`: VisDrone sınıfları olduğu gibi korundu (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`).
  - Military `civilian_car` → `3: car` sınıfıyla birleştirildi.
  - Yeni eklenen 5 sınıf: `10: civilian_aircraft`, `11: military_aircraft`, `12: military_helicopter`, `13: military_tank`, `14: military_truck`.
- Eğitim: **12.542** kare (`6.471` VisDrone + `6.071` Military), `349.275` kutu.
- Doğrulama: **1.004** kare (`548` VisDrone + `456` Military), `39.215` kutu.
- Ortam: Python 3.12.10, Ultralytics 8.4.229, PyTorch 2.11.0+cu128, RTX 4060 Laptop GPU.
- Başlangıç ağırlığı: `visdrone-640-e20/weights/best.pt` (`cls_remap=True` ile 10/15 sınıf başlığı ve 708/708 katman aktarıldı).
- Ayarlar: Giriş 640 px, Batch 16, Workers 2, Optimizer `AdamW`, `lr0=0.0005`, Seed 42, Epoch 20 (`0,958` saat).
- Epoch kayıtları: [results.csv](results.csv) · Eğitim grafiği: [results.png](results.png)

## Birebir VisDrone doğrulama karşılaştırması (548 kare, 38.759 nesne)

Aynı orijinal VisDrone doğrulama bölümü üzerinde yapılan ölçüm, yeni 5 sınıf eklenirken eski 10 sınıfta unutma (catastrophic forgetting) yaşanmadığını ve tüm ana metriklerin yükseldiğini gösterir:

| Çalıştırma | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Pilot, 1 epoch, 320 px (10 sınıf) | %35,90 | %10,20 | %6,67 | %3,24 |
| VisDrone, 20 epoch, 640 px (10 sınıf) | %38,62 | %29,67 | %27,23 | %14,96 |
| **VisDrone + Military, 20 epoch, 640 px (15 sınıf)** | **%42,33** | **%31,77** | **%29,26** | **%16,17** |

Orijinal VisDrone doğrulamasında `car` için recall %73,7 ve mAP50–95 %46,0 (önceki: %72,9 / %44,4); `bicycle` için recall %10,5 ve mAP50–95 %2,25 (önceki: %8,0 / %1,76).

## Birleşik 15 sınıf doğrulama sonuçları (1.004 kare, 39.215 nesne)

Genel sonuçlar: **Precision %52,5 · Recall %45,7 · mAP50 %45,9 · mAP50–95 %26,7** (`1,9 ms` çıkarım / kare).

| Sınıf | Örnek | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pedestrian` | 8.844 | %47,2 | %33,7 | %32,9 | %13,6 |
| `people` | 5.125 | %50,8 | %22,2 | %24,7 | %8,24 |
| `bicycle` | 1.287 | %27,2 | %8,39 | %7,39 | %2,35 |
| `car` | 14.170 | %63,0 | %71,8 | %71,2 | %46,0 |
| `van` | 1.975 | %49,6 | %31,3 | %34,2 | %22,4 |
| `truck` | 750 | %49,3 | %25,6 | %28,4 | %17,9 |
| `tricycle` | 1.045 | %37,7 | %19,0 | %19,5 | %10,1 |
| `awning-tricycle` | 532 | %28,3 | %11,5 | %11,3 | %6,72 |
| `bus` | 251 | %63,0 | %35,9 | %37,9 | %24,2 |
| `motor` | 4.886 | %50,2 | %31,6 | %33,1 | %12,7 |
| **`civilian_aircraft`** | **52** | **%70,9** | **%84,6** | **%84,4** | **%47,0** |
| **`military_aircraft`** | **65** | **%65,6** | **%75,4** | **%79,7** | **%48,8** |
| **`military_helicopter`** | **50** | **%56,0** | **%86,0** | **%82,3** | **%50,7** |
| **`military_tank`** | **124** | **%68,2** | **%81,5** | **%75,0** | **%47,9** |
| **`military_truck`** | **59** | **%60,8** | **%67,8** | **%66,1** | **%42,1** |

## Görsel örnekler

Tüm örnekler `imgsz=640`, `conf=0.25` eşiğiyle üretildi:

- [Referans VisDrone doğrulama karesi (15 sınıflı model)](visdrone-15cls-640.jpg) — önceki [visdrone-640-e20](../visdrone-640-e20/trained-640.jpg) raporuyla aynı kare.
- [Askerî tank örneği](military-tank-sample.jpg)
- [Askerî helikopter örneği (havadan bakış)](military-helicopter-sample.jpg)
- [Askerî uçak örneği](military-aircraft-sample.jpg)

Model ağırlığı: `visdrone-military-15cls-640-e20/weights/best.pt` (5.468.869 bayt).
