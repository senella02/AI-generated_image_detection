# CLIP zero-shot ของ Member D

รันจากโฟลเดอร์หลักของ repo ใช้แพ็กเกจใน requirements.txt ของทีม ตัวรันใช้ OpenCLIP รุ่น ViT-B/32 กับน้ำหนัก OpenAI และตรึงน้ำหนักตลอดการทดลอง

## ลำดับการทำงาน

1. เลือก prompt บน raw validation ด้วยคำสั่ง select
2. เก็บไฟล์ prompts.json ที่ได้ แล้วใช้ไฟล์เดิมตอน evaluate
3. ประเมิน raw, res และ fft บน test ทั้ง 9 ชุด
4. ส่ง CSV ทั้ง 27 ไฟล์ให้ B พร้อมเก็บ JSON กำกับสำหรับตรวจย้อนกลับ

## เลือก prompt ครั้งเดียว

```powershell
python -m clip_zeroshot.run select
```

ครั้งแรกโปรแกรมดาวน์โหลดน้ำหนักลง models/clip_cache จึงต้องเชื่อมต่ออินเทอร์เน็ต เตรียม data/cifake_split.npz ที่มี X_val และ y_val โปรแกรมอ่าน validation ครบ 10,000 ภาพ ใช้ภาพ raw ทดสอบข้อความสามคู่ที่กำหนดไว้ใน PAIRS ของ run.py แล้วเลือกคู่ที่ accuracy สูงสุดที่ threshold 0.5 หากเท่ากันใช้คู่แรกตามลำดับ

ผลอยู่ใน clip_zeroshot/prompts.json มีข้อความทุกคู่ คะแนน validation คู่ที่เลือก รุ่นโมเดล ลายนิ้วมือ SHA256 ของน้ำหนักและชุดข้อมูล รวมถึงรุ่นไลบรารี โปรแกรมหยุดเมื่อไฟล์ config มีอยู่แล้ว เพื่อให้การเลือกครั้งใหม่ใช้ชื่อไฟล์แยกผ่าน --config

การเลือก prompt ใช้ label ของ validation ถือเป็นการเลือกวิธีบน validation ส่วนคำว่า zero-shot ในงานนี้หมายถึงใช้น้ำหนัก CLIP ที่ pretrain มาโดยตรึงไว้

## ประเมิน test ทั้ง 9 ชุด

```powershell
python -m clip_zeroshot.run evaluate
```

เตรียม cifake_split.npz, test_jpeg_q90/q70/q50.npz, test_blur_s0.5/s1.0/s1.5.npz และ test_othergen_a/b.npz ใน data ทุกไฟล์ทดสอบใช้ X_test/y_test ภาพเป็น RGB uint8 ขนาด 32×32×3 และ label คือ REAL=0, FAKE=1

ลำดับของแต่ละภาพคือภาพ RGB ใน test file ที่เลือก ผ่าน fft_image หรือ residual_image สำหรับเงื่อนไขนั้น ตามด้วย processor ของน้ำหนัก OpenAI ที่ resize แบบ bicubic เป็น 224×224, center crop, ToTensor และ CLIP normalization จากนั้นเข้า image encoder ส่วน prompt เข้า text encoder โปรแกรมทำเวกเตอร์ให้ยาวหนึ่งหน่วย คำนวณ cosine similarity คูณ logit scale ของโมเดล แล้ว softmax สองคลาส คะแนนฝั่ง FAKE คือ y_score

ใช้ภาพ raw จากไฟล์ทดสอบเป็นต้นทางเสมอ เช่น ภาพจาก test_jpeg_q70.npz ผ่าน JPEG อยู่แล้ว ตัวรันจะเพิ่มเฉพาะเงื่อนไข raw/res/fft ตอนประเมิน การแปลงเป็น uint8 ของ res/fft ใช้ฟังก์ชันกลางใน preprocess ตามแผน v4

ผลอยู่ใน results/clip/results/ ชื่อ clip_raw__clean.csv, clip_res__clean.csv, clip_fft__clean.csv และรูปแบบเดียวกันสำหรับอีก 8 test sets คอลัมน์คือ idx,y_true,y_score โดย idx เริ่มจาก 0 ตามลำดับใน test file และคง label เดิม คะแนน softmax สะท้อนความสัมพันธ์กับ prompt ที่เลือก จึงต้องตีความร่วมกับผลการประเมิน

แต่ละ CSV มี JSON ชื่อเดียวกันกำกับ SHA256 ของข้อมูล prompt config และโค้ด preprocessing พร้อมจำนวนภาพและรุ่นไลบรารี ตัวรันตรวจน้ำหนักกับ CIFAKE split ให้ตรงกับตอนเลือก prompt ก่อนประเมิน

เมื่อรันครบ ตรวจทั้ง 27 CSV และสรุป metric ของ CLIP สำหรับ D ได้ด้วย

```powershell
python -m clip_zeroshot.check_results
```

ตัวตรวจอ่าน label จากไฟล์ต้นทาง เทียบ idx, y_true, จำนวนภาพ, ช่วงคะแนน และ SHA256 ของข้อมูลกับ config/โค้ด preprocessing ก่อนบันทึก results/clip/metrics.csv ซึ่งมี Accuracy, Precision, Recall, F1, AUC และจำนวน TN/FP/FN/TP ใช้ FAKE เป็น positive class และ threshold 0.5 ตัวตรวจรับเฉพาะผลเต็มชุดและ config ที่เลือกจาก validation ครบ 10,000 ภาพ

สร้างกราฟเปรียบเทียบ Accuracy และ AUC จากตารางที่ตรวจแล้วได้ด้วย `python -m clip_zeroshot.plot_results` ผลอยู่ใน results/clip/figs/clip_comparison.png

## รันทีละส่วนหรือรันต่อเมื่อหยุดกลางทาง

```powershell
python -m clip_zeroshot.run evaluate --sets clean --conditions raw res fft
python -m clip_zeroshot.run evaluate --sets jpeg_q90 jpeg_q70 jpeg_q50 blur_s0.5 blur_s1.0 blur_s1.5 othergen_a othergen_b
```

โปรแกรมหยุดเมื่อปลายทางของชุด/เงื่อนไขที่กำลังจะเขียนมี CSV หรือ JSON อยู่แล้ว ให้เลือกเฉพาะงานที่ยังเหลือผ่าน --sets และ --conditions เมื่อทดสอบวิธีใหม่ให้ใช้ --results กับโฟลเดอร์ใหม่ เก็บ config เดิมไว้เพื่อเทียบผลได้ถูกต้อง

## เครื่องที่ใช้และการทดสอบเบื้องต้น

ค่าเริ่มต้นคือ CPU, 4 threads, batch size 16 ปรับด้วย --threads และ --batch-size ได้ ถ้า torch ในเครื่องรองรับ CUDA ใช้ --device cuda ได้ การประเมินครบทุกภาพบน CPU อาจใช้เวลานาน

เครื่องของ D มีชุดรัน CUDA แยกใน models/clip_gpu ใช้ PyTorch 2.6.0+cu124 และ torchvision 0.21.0+cu124 ร่วมกับแพ็กเกจของทีม ชุดนี้เป็น environment เฉพาะเครื่องและอยู่ในส่วนที่ Git ignore ผู้ใช้เครื่องอื่นเลือก environment ที่มีแพ็กเกจและ GPU รองรับของตนได้

```powershell
models/clip_gpu/Scripts/python.exe -m clip_zeroshot.run evaluate --device cuda --batch-size 32
```

การเลือก prompt เต็มชุดของ D ใช้ CPU ส่วนการประเมิน test ใช้ GPU โดยตัวรันตรวจ SHA256 ของน้ำหนักให้ตรงกันก่อนเริ่มงาน

ตรวจตัวรันด้วยภาพจริงจำนวนน้อยก่อน โดยเก็บ config และผลแยกไว้ใน models ซึ่ง repo ตั้งให้ Git ignore

```powershell
python -m clip_zeroshot.run select --limit 16 --config models/clip_smoke/prompts.json --results models/clip_smoke/results
python -m clip_zeroshot.run evaluate --limit 16 --config models/clip_smoke/prompts.json --results models/clip_smoke/results
```

ตอน select แบบ --limit โปรแกรมเลือกภาพจากสองคลาสให้ใกล้เคียงกันด้วย seed 42 และบันทึก index ที่เลือก ตอน evaluate แบบ --limit โปรแกรมใช้ภาพตามลำดับแรกของแต่ละ test set เพื่อให้ idx ยังอ้างต้นทางได้ตรง

ผลจาก --limit มี smoke_check=true ใน JSON ใช้ตรวจการทำงานของโปรแกรม ส่วนผลหลักต้องรันครบชุดด้วย config ที่เลือกบน validation ครบทุกภาพ ตัวรันแยกโหมด smoke check กับโหมดเต็มและตรวจให้ config ตรงโหมด

FFT และ residual อาจทำให้ภาพต่างจากข้อมูลที่ CLIP เคยเห็นมาก และการขยายภาพ 32×32 เพิ่มรายละเอียดต้นฉบับกลับมาไม่ได้ รายงานผลที่วัดได้จริงพร้อมข้อจำกัดเหล่านี้

## ผลทดลองและอภิปรายผล

อ่านผลทั้งหมด ตารางเปรียบเทียบกับ SVM และอภิปรายผลที่ [results/clip/README.md](../results/clip/README.md)
เก็บผลไว้ในส่วน results ของทีม ส่วนโฟลเดอร์นี้เก็บโค้ด วิธีใช้งาน และ prompts.json ที่ใช้เลือกวิธีทดลอง

```text
clip_zeroshot/               โค้ดและ prompt config
results/clip/
  README.md                 ผลทดลอง อภิปรายผล และข้อจำกัด
  metrics.csv               metrics ครบ 27 การประเมิน
  results/                  27 prediction CSV + 27 metadata JSON
  figs/                     กราฟเปรียบเทียบ raw/res/fft
  compare/                  ตาราง metrics, ROC และที่มาของผล SVM ที่ใช้เทียบ
```

ตำแหน่งใหม่แทน results/clip_*__*.csv, clip_zeroshot/metrics.csv และ clip_zeroshot/figures/
CSV และ metadata ถูกย้ายโดยไม่เปลี่ยนค่า คอลัมน์ ชื่อไฟล์ หรือ SHA256 ของเนื้อหา
ผู้ที่ใช้สคริปต์รวมผลให้ชี้ input ไปที่ results/clip/results/; ชื่อ experiment ยังเป็น clip_raw, clip_res, clip_fft
สคริปต์ resnet/make_tables.py บน main อ่าน CSV เฉพาะชั้นแรกของ --results ไม่ค้นโฟลเดอร์ย่อย
จึงต้องส่ง --results results/clip/results เมื่อต้องการอ่าน D อย่างเดียว ส่วนรายงานรวมทุกโมเดลต้องรวบรวมจากแต่ละโฟลเดอร์โดยผู้ทำรายงานรวม

เมื่อมีผล SVM จาก main อยู่ที่ results/svm/results/ แล้ว สร้างตารางและ ROC เปรียบเทียบซ้ำได้ด้วย

```powershell
python -m clip_zeroshot.compare_svm
```

คำสั่งนี้ตรวจ idx และ y_true ให้ตรงกันทุกแถวก่อนเทียบ CLIP raw กับ SVM residual
พร้อมรายงาน SVM residual + augmentation เป็นบริบทเพิ่มเติม มี --svm-results สำหรับเปลี่ยนตำแหน่งผล baseline
ไม่รัน inference หรือฝึกโมเดลใหม่
