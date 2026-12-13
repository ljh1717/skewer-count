from pathlib import Path

labels_dir = Path(r"D:\yolo_test\runs\detect\predict-7\labels")   # ① 填你的 labels 文件夹路径

for txt in  labels_dir.glob("*.txt"): # ② 遍历所有 txt
    lines = txt.read_text().splitlines() # ③ 读取并按行切分
    n=len(lines)
    print(f"{txt.stem}: {n}根")      # ④ 打印 "文件名: N 根"
