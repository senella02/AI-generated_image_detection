# Preprocessing สำหรับ CIFAKE (แผน v4)

รันจากโฟลเดอร์หลักของ repo ผู้ที่ติดตั้ง requirements.txt ของทีมแล้วเริ่มได้ทันที ถ้าใช้เฉพาะ preprocessing ให้ติดตั้งด้วย `python -m pip install -r preprocess/requirements.txt` ภาพอินพุตหนึ่งภาพเป็น RGB uint8 รูปร่าง (32, 32, 3)

## ขอบเขตอินพุตและผลลัพธ์

ฟังก์ชันประมวลผลครั้งละหนึ่งภาพ ใช้ค่าพิกเซล 0–255 และลำดับช่อง R, G, B เตรียมภาพให้อยู่ในรูปแบบนี้ก่อนเรียก ฟังก์ชันจะยก `ValueError` เมื่อขนาดหรือ dtype ต่างจากที่กำหนด เช่น ภาพ grayscale, RGBA, ภาพที่ขยายเป็น 224×224 หรือ float ช่วง 0–1 การส่ง batch ต้องวนเรียกทีละภาพตามตัวอย่างด้านล่าง

| ฟังก์ชัน | ผลลัพธ์ต่อภาพ | ใช้กับ |
|---|---|---|
| `fft_radial(image)` | float32 รูปร่าง (23,) | feature ของ SVM |
| `residual_stats(image)` | float32 รูปร่าง (9,) | feature ของ SVM |
| `spectrum(image)` | floating-point รูปร่าง (32,32,3) | log-magnitude spectrum ก่อนสเกล |
| `noise_residual(image)` | signed float32 รูปร่าง (32,32,3) | residual ก่อนสเกล |
| `fft_image(image)` | uint8 รูปร่าง (32,32,3) | ภาพอินพุตเงื่อนไข fft |
| `residual_image(image)` | uint8 รูปร่าง (32,32,3) | ภาพอินพุตเงื่อนไข res |
| `jpeg(image, q=70)` | uint8 รูปร่าง (32,32,3) | ภาพหลังบีบอัดและถอดรหัส JPEG |
| `blur(image, sigma=1.0)` | uint8 รูปร่าง (32,32,3) | ภาพหลัง Gaussian blur |

`jpeg` ใช้ quality จำนวนเต็ม 1–100 ส่วน `blur` ใช้ sigma ที่เป็นจำนวนบวกและมีค่าจำกัด หน่วยของ sigma อ้างอิงพิกเซลในภาพ 32×32 ทำ preprocessing ก่อน resize และ normalization ของโมเดลเสมอ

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

ลำดับคอลัมน์ของ `residual_stats` คือ `R_mean_abs, R_std, R_p90_abs, G_mean_abs, G_std, G_p90_abs, B_mean_abs, B_std, B_p90_abs` ใช้ extractor และลำดับ feature เดียวกันกับ train, val และ test ทุกชุด รวมถึงชุด generator อื่น

ภาพที่ส่งเข้า feature extractor ต้องเป็น RGB ต้นทางของชุดที่เลือก เช่น ภาพใน `test_jpeg_q70.npz` สำหรับการทดสอบ JPEG Q70 ตัว extractor ทำ FFT/residual ภายในแล้ว การนำภาพจาก cache FFT/residual มาเรียก extractor อีกครั้งจะทำ transform ซ้ำและเปลี่ยนความหมายของ feature

## B/C/D — สร้างภาพ FFT และ residual สำหรับโมเดล

```powershell
python preprocess/run.py --method fft --in data/cifake_split.npz --out data/prep/fft__cifake_split.npz
python preprocess/run.py --method residual --in data/cifake_split.npz --out data/prep/residual__cifake_split.npz
```

CLI แปลงทุกคีย์ที่ขึ้นต้นด้วย X และคงคีย์อื่นตามต้นฉบับ รวม y และ subset20k_idx ภาพออกเป็น RGB uint8 ขนาดเดิมและลำดับเดิม ใช้ cache ร่วมกันได้เมื่อไฟล์ต้นทางและเวอร์ชันโค้ดตรงกัน หรือเรียก `fft_image(im)` / `residual_image(im)` โดยตรง

ชื่อคีย์แยกตัวพิมพ์ใหญ่เล็ก ภาพทุกคีย์ `X*` ต้องเป็น uint8 รูปร่าง (N,32,32,3) โดยไฟล์รวมใช้ `X_train/y_train, X_val/y_val, X_test/y_test` และไฟล์ทดสอบใช้ `X_test/y_test` CLI คัดลอกคีย์อื่นตามเดิม จึงควรตรวจจำนวน label ให้ตรงกับภาพก่อนรัน โปรแกรมประมวลผลทุกภาพตามลำดับและสร้างโฟลเดอร์ปลายทางให้ เมื่อใช้ชื่อ output ที่มีอยู่แล้วจะเขียนทับไฟล์นั้น

ตัวอย่างใช้กับข้อมูล generator อื่น

```powershell
python preprocess/run.py --method fft --in data/test_othergen_a.npz --out data/prep/fft__test_othergen_a.npz
python preprocess/run.py --method residual --in data/test_othergen_b.npz --out data/prep/residual__test_othergen_b.npz
```

เมื่อโหลด cache ให้ใช้ label และ index เดิม เช่น `subset20k_idx` อ้างถึงตำแหน่งใน `X_train` ของ cache ได้ตรงกับไฟล์ต้นทาง ส่วน `idx` ใน CSV ผลทำนายให้อ้างลำดับใน test set นั้น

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

## ข้อจำกัดและการรันซ้ำ

- FFT radial profile เฉลี่ยทั้งช่องสีและทิศทาง จึงสูญเสียข้อมูลความต่างระหว่างช่องสีและตำแหน่งเชิงมุม วงรัศมี 17–22 มีข้อมูลจากบางทิศทางบริเวณมุม spectrum เท่านั้น ค่า DC ยังสะท้อนความสว่างโดยรวมของภาพ
- Laplacian ตอบสนองต่อทั้ง noise และขอบวัตถุ ค่าสถิติ residual จึงอาจสะท้อนความคมและเนื้อหาของภาพด้วย การใช้ Laplacian เป็น high-pass แบบคงที่เป็นวิธีที่ D เลือกสำหรับเวอร์ชันนี้
- การแปลง spectrum/residual เป็น uint8 มีการปัดเศษและลดความละเอียดของค่า ใช้ภาพเหล่านี้ตามเงื่อนไขการทดลอง ส่วน feature ของ SVM คำนวณจากค่าก่อนสเกล
- ภาพต้นทางมีเพียง 32×32 พิกเซล การ resize ภายหลังเพิ่มขนาดอินพุตให้โมเดล แต่รายละเอียดที่ตรวจได้ยังจำกัดโดยภาพต้นทาง
- FFT และ residual ไม่มีการสุ่ม ส่วน JPEG/blur แบบตายตัวควรได้ผลเดิมเมื่อใช้ข้อมูล โค้ด และไลบรารีรุ่นเดียวกัน โดยเฉพาะ JPEG อาจให้ค่าพิกเซลต่างกันระหว่างรุ่นของ Pillow หรือ JPEG codec ทีมควรใช้ไฟล์ test กลางชุดเดียวกันและบันทึกเวอร์ชันไลบรารี
- `RandomJpegBlur` สุ่มใหม่ทุกครั้งที่เรียก การรันซ้ำต้องตั้ง seed ของ Python random รวมถึง worker ของ data loader และคงลำดับการเรียก ใช้เฉพาะ train ส่วน val/test ใช้ภาพตามเงื่อนไขแบบตายตัว

ตรวจการติดตั้งและรูปแบบผลลัพธ์จากโฟลเดอร์หลักของ repo ได้ด้วย

```powershell
python -m unittest preprocess.test_preprocess
```
