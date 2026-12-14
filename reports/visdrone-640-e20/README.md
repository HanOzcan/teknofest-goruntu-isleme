# VisDrone YOLO26n · 640 px · 20 epoch

## Veri ve eğitim

- Veri: [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset), resmî train ve val bölümleri.
- Eğitim: 6.471 kare. Doğrulama: 548 kare ve 38.759 işaretli nesne.
- Ortam: Python 3.12.10, Ultralytics 8.4.229, PyTorch 2.11.0+cu128, RTX 4060 Laptop GPU.
- Başlangıç ağırlığı: `yolo26n.pt`. Giriş: 640 px. Batch: 4. Seed: 42. Epoch: 20.
- Eğitim 5. epoch sonrasında kesildi ve `last.pt` ile 6. epoch'tan devam etti. [results.csv](results.csv) 1–20 arasındaki tüm epoch kayıtlarını içerir.

## Doğrulama sonuçları

| Çalıştırma | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Pilot, 1 epoch, 320 px | %35,9 | %10,2 | %6,67 | %3,24 |
| 20 epoch, 640 px | %38,62 | %29,67 | %27,23 | %14,96 |

İki çalıştırma aynı VisDrone doğrulama bölümünü kullanır. Eğitim süresi ve giriş çözünürlüğü birlikte değiştiği için her ayarın katkısı ayrı ayrı ölçülmedi. Nihai `best.pt` doğrulamasında otomobil sınıfının recall değeri %72,9 ve mAP50–95 değeri %44,4. Bisiklet için recall %8,0 ve mAP50–95 %1,76.

## Görsel örnek

Aynı doğrulama karesi ve aynı `conf=0.25` eşiği kullanıldı. Yeni model ilk pilotta kutu çizilmeyen bazı motosikletlere kutu çizdi. Görsel örnek, yukarıdaki 548 karelik doğrulama ölçümünü tamamlar.

- [İlk model, 320 px](pilot-320.jpg)
- [Yeni model, 640 px](trained-640.jpg)

Model ağırlığı: `visdrone-640-e20/weights/best.pt` (5.441.093 bayt).
