"""在 9 张独立真值上对比：整图推理 vs 2x2 切片 vs 3x3 切片。

用法：
    python eval_sliced.py <model.onnx> <imgsz> [conf...]
"""
import os
import sys
import csv
import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location("gc", r"D:\yolo_test\lab\geo_check.py")
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)
spec2 = importlib.util.spec_from_file_location("sl", r"D:\yolo_test\lab\sliced.py")
sl = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(sl)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else r"D:\yolo_test\models\best_1920.onnx"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 1920
    confs = [float(x) for x in sys.argv[3:]] or [0.5]

    rows = list(csv.DictReader(open(os.path.join(gc.D9, "counts.csv"), encoding="utf-8-sig")))
    only = os.environ.get("ONLY", "")
    if only:
        rows = [r for r in rows if r["file"][:2] in only.split(",")]
    det = gc.Det(model, size, 0.5)

    for conf in confs:
        det.conf = conf
        err = {"whole": [], "2x2": [], "3x3": []}
        lines = []
        for r in rows:
            im = gc.load(os.path.join(gc.D9, "images", r["file"]))
            gt = int(r["count"])
            a = len(det.boxes(im))
            b = len(sl.sliced_boxes(det, im, 2))
            c = len(sl.sliced_boxes(det, im, 3))
            err["whole"].append(a - gt)
            err["2x2"].append(b - gt)
            err["3x3"].append(c - gt)
            lines.append((r["file"], gt, a, b, c))

        print(f"\n=== {os.path.basename(model)} @{size} conf={conf} ===")
        print(f"{'文件':<12}{'真值':>5}{'整图':>6}{'2x2':>6}{'3x3':>6}")
        for f, g, a, b, c in lines:
            print(f"{f:<12}{g:>5}{a:>6}{b:>6}{c:>6}")
        for k in ("whole", "2x2", "3x3"):
            e = np.abs(np.array(err[k]))
            print(f"  {k:<6} MAE {e.mean():5.2f}  全对 {(e==0).sum()}/{len(e)}  "
                  f"±2 {(e<=2).sum()}/{len(e)}  最大 {e.max():.0f}")


if __name__ == "__main__":
    main()
