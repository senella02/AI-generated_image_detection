# Preprocessing สำหรับ CIFAKE (แผน v4)

รันจากโฟลเดอร์หลักของ repo ผู้ที่ติดตั้ง requirements.txt ของทีมแล้วเริ่มได้ทันที ถ้าใช้เฉพาะ preprocessing ให้ติดตั้งด้วย `python -m pip install -r preprocess/requirements.txt` ภาพอินพุตหนึ่งภาพเป็น RGB uint8 รูปร่าง (32, 32, 3)

## A — สร้าง feature สำหรับ SVM

```python
import numpy as np
from preprocess import fft_radial, residual_stats, RandomJpegBlur

with np.load("data/cifake_split.npz") as data:
    images = data["X_train"][data["subset20k_idx"]]
    labels = data["y_train"][data["subset20k_idx"]]

fft_features = np.stack([fft_radial(im) for im in images])      # (20000, 23)
res_features = np.stack([residual_stats(im) for im in images]) # (20000, 9)
```

ให้ส่งภาพ RGB ต้นทางเข้าแต่ละฟังก์ชันโดยตรง ทั้งคู่คำนวณ transform ภายในครั้งเดียว สำหรับ SVM แบบ aug ให้เรียก `aug = RandomJpegBlur()` แล้วส่ง `aug(im)` เข้า feature extractor เฉพาะตอนฝึก ใช้ StandardScaler ที่ fit จาก train แล้วนำไป transform val/test

- `fft_radial` คำนวณ 2D FFT แยก R/G/B, fftshift และ log(1 + magnitude) แล้วเฉลี่ยช่องสีและเฉลี่ยในแต่ละวงรัศมี 0–22 รอบตำแหน่ง (16,16) ได้ float32 จำนวน 23 ค่า ช่องแรกคือ DC
- `noise_residual` ใช้ Laplacian สี่ทิศ (กลาง +4 เพื่อนบ้าน −1) แยกช่องสี สะท้อนขอบ ให้แผนที่ signed float32 ขนาด 32×32×3 ส่วน `residual_stats` สรุป mean absolute, standard deviation และ percentile 90 ของค่าสัมบูรณ์ ตามลำดับในแต่ละช่อง R, G, B ได้ float32 จำนวน 9 ค่า

## B/C/D — สร้างภาพ FFT และ residual สำหรับโมเดล

```powershell
python preprocess/run.py --method fft --in data/cifake_split.npz --out data/prep/fft__cifake_split.npz
python preprocess/run.py --method residual --in data/cifake_split.npz --out data/prep/residual__cifake_split.npz
```

CLI แปลงทุกคีย์ที่ขึ้นต้นด้วย X และคงคีย์อื่นตามต้นฉบับ รวม y และ subset20k_idx ภาพออกเป็น RGB uint8 ขนาดเดิมและลำดับเดิม ใช้ cache ร่วมกันได้เมื่อไฟล์ต้นทางและเวอร์ชันโค้ดตรงกัน หรือเรียก `fft_image(im)` / `residual_image(im)` โดยตรง

- FFT ใช้สเกลคงที่ round(255 × log(1+|FFT|) / log(1+32×32×255)) ค่าสูงสุดทางทฤษฎีมาจากผลรวมพิกเซลทั้งช่อง ใช้สเกลเดียวตลอดทุก split
- Residual ใช้ round((r+1020)/8) เพราะ Laplacian ให้ค่าระหว่าง −1020 ถึง +1020 ค่า residual ศูนย์จึงแสดงเป็นสีเทา 128 สถิติสำหรับ A คำนวณก่อนบีบเป็น uint8

## A/B/C — augmentation เฉพาะ train

`from preprocess import RandomJpegBlur` แล้ววาง `RandomJpegBlur()` ก่อน resize, ToTensor และ normalize ใน data loader รับ NumPy uint8 RGB หรือ PIL RGB คืนชนิดเดิม สุ่ม JPEG ด้วยโอกาส 0.5 (quality จำนวนเต็ม 50–95) ตามด้วย blur อิสระด้วยโอกาส 0.5 (sigma สม่ำเสมอ 0–1.5) จึงมีภาพที่ผ่านทั้งสองขั้นหรือผ่านโดยไม่เปลี่ยน ตั้ง seed ของ Python random ในงานฝึกและใน worker ตามโปรโตคอลของทีม

## ชุดทดสอบ JPEG และ blur

```powershell
python preprocess/run.py --method all-test --in data/cifake_split.npz --out data
python preprocess/run.py --method fft --in data/test_jpeg_q70.npz --out data/prep/fft__test_jpeg_q70.npz
```

all-test สร้าง 6 ไฟล์จาก X_test ต้นฉบับแต่ละรอบ โดยใช้ JPEG quality 90/70/50 และ blur sigma 0.5/1.0/1.5 คีย์คือ X_test, y_test ทุกชุด ใช้ JPEG subsampling 4:2:0 และ GaussianBlur ของ Pillow เก็บ idx โดยลำดับในไฟล์ ทีมใช้ไฟล์ที่ D สร้างเป็นชุดกลาง

ลำดับการประเมินคือ JPEG/blur (เมื่อเลือกชุดเสื่อมคุณภาพ) → raw/residual/FFT → resize และ normalization ของโมเดล → ทำนาย สำหรับ CLIP ใช้สามเงื่อนไข raw/res/fft และใช้ prompt คู่เดียวกันทั้งหมด
