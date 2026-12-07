# results/

One CSV per (experiment, test set): `results/<exp>__<testset>.csv`

Columns: `idx, y_true, y_score`
- `idx`: row index in that test file
- `y_true`: 0 = REAL, 1 = FAKE
- `y_score`: probability the image is FAKE

`<exp>`: `svm_fft`, `svm_res`, `resnet50`, `vit_b16`, `clip_zs`
`<testset>`: `clean`, `jpeg_q90`, `jpeg_q70`, `jpeg_q50`, `blur_s0.5`, `blur_s1.0`, `blur_s1.5`, `othergen_a`, `othergen_b`

Example: `results/resnet50__jpeg_q70.csv`. Record the seed used in your own folder's README or log.
