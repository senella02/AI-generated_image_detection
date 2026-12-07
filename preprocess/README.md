# preprocess/ (owner: D)

TODO (D): implement and document here.

Required API:

```python
from preprocess import fft_radial, noise_residual, jpeg, blur
```

CLI:

```bash
python preprocess/run.py --method {fft,residual,jpeg,blur} --in data/X.npz --out data/Y.npz [--q 70] [--sigma 1.0]
```

Deliverables: FFT + residual functions to A by day 5; everything plus degraded
test files (`test_jpeg_q{90,70,50}.npz`, `test_blur_s{0.5,1.0,1.5}.npz`) by end of week 1.
