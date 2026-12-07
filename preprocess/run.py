"""Transform image arrays in NPZ archives while keeping labels and indices aligned."""
import argparse
from functools import partial
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess import blur, fft_image, jpeg, residual_image


def transform(images, fn):
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError("Expected RGB uint8 images with shape (N,32,32,3)")
    result = np.empty_like(images)
    for idx, image in enumerate(images):
        result[idx] = fn(image)
    return result


def save_arrays(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            for name, value in entries:
                with archive.open(name + ".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, value, allow_pickle=False)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["fft", "residual", "jpeg", "blur", "all-test"])
    parser.add_argument("--in", dest="src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--q", type=int, default=70)
    parser.add_argument("--sigma", type=float, default=1.0)
    args = parser.parse_args()
    with np.load(args.src, allow_pickle=False) as data:
        if args.method == "all-test":
            x, y = data["X_test"], data["y_test"]
            if len(x) != len(y):
                parser.error("X_test and y_test lengths differ")
            jobs = [(f"test_jpeg_q{q}.npz", partial(jpeg, q=q)) for q in (90, 70, 50)]
            jobs += [(f"test_blur_s{s}.npz", partial(blur, sigma=s)) for s in (0.5, 1.0, 1.5)]
            if any((args.out / name).resolve() == args.src.resolve() for name, _ in jobs):
                parser.error("Output would overwrite the input archive")
            for name, fn in jobs:
                save_arrays(args.out / name, [("X_test", transform(x, fn)), ("y_test", y)])
                print(args.out / name, flush=True)
        else:
            if args.out.resolve() == args.src.resolve():
                parser.error("Input and output must differ")
            if not any(key.startswith("X") for key in data.files):
                parser.error("Archive must contain at least one X* array")
            fn = {"fft": fft_image, "residual": residual_image,
                  "jpeg": partial(jpeg, q=args.q), "blur": partial(blur, sigma=args.sigma)}[args.method]
            save_arrays(args.out, ((k, transform(data[k], fn) if k.startswith("X") else data[k])
                                   for k in data.files))


if __name__ == "__main__":
    main()
