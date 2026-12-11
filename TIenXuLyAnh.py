import cv2
import numpy as np
import os
import csv

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# ================= CONFIG =================
INPUT_DIR  = r"C:\Users\Admin\Downloads\brain_tumor_dataset\brain_tumor_dataset"
OUTPUT_CSV = r"C:\code.python\ThiGiacMayTinh\Resize_Results.csv"

# Thư mục lưu ảnh sau tiền xử lý
SAVE_DIR   = r"C:\code.python\ThiGiacMayTinh\SauTienXuLy"

IMG_SIZES = [(8,8), (16,16), (32,32), (64,64), (128,128), (256,256)]


# ================= PADDING RESIZE =================
def resize_with_padding(img, target_size):
    h, w = img.shape
    th, tw = target_size

    scale = min(tw / w, th / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((th, tw), dtype=np.uint8)
    x_offset = (tw - new_w) // 2
    y_offset = (th - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized

    return canvas


# ================= LOAD DATA + LƯU ẢNH =================
def load_data(img_size):
    X = []
    y = []

    size_str = f"{img_size[0]}x{img_size[1]}"

    for label in os.listdir(INPUT_DIR):
        path = os.path.join(INPUT_DIR, label)
        if not os.path.isdir(path):
            continue

        # Tạo thư mục lưu trữ cho từng size và nhãn (yes/no)
        save_label_dir = os.path.join(SAVE_DIR, size_str, label)
        os.makedirs(save_label_dir, exist_ok=True)

        for file in os.listdir(path):
            img_path = os.path.join(path, file)

            # Đọc ảnh xám
            img = cv2.imread(img_path, 0)
            if img is None:
                continue

            # --- BƯỚC 1: GAUSSIAN BLUR NHẸ (Khử nhiễu đầu vào) ---
            # Sử dụng kernel (3,3) để làm mịn nhẹ mà không mất biên khối u
            img = cv2.GaussianBlur(img, (3, 3), 0)

            # --- BƯỚC 2: PADDING RESIZE ---
            img = resize_with_padding(img, img_size)

            # --- BƯỚC 3: CLAHE (Tăng tương phản trên nền ảnh đã sạch nhiễu) ---
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img = clahe.apply(img)

            # --- BƯỚC 4: LƯU ẢNH ĐÃ XỬ LÝ ---
            save_path = os.path.join(save_label_dir, file)
            cv2.imwrite(save_path, img)

            # --- BƯỚC 5: CHUẨN HÓA DỮ LIỆU CHO SVM ---
            img_scaled = img.flatten() / 255.0
            X.append(img_scaled)
            y.append(label)

    return np.array(X), np.array(y)


# ================= MAIN =================
def main():
    results = []

    for size in IMG_SIZES:
        print(f"🔄 Testing size: {size}")

        X, y = load_data(size)

        # Chia tập dữ liệu 80% train - 20% test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Huấn luyện mô hình SVM với Kernel RBF
        svm = SVC(kernel='rbf')
        svm.fit(X_train, y_train)

        # Dự đoán và tính Accuracy
        y_pred = svm.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        results.append({
            "size": f"{size[0]}x{size[1]}",
            "acc": acc
        })

        print(f"✅ {size} -> Acc: {acc:.4f}")

    # Tìm kích thước có độ chính xác cao nhất
    max_acc = max(r["acc"] for r in results)
    for r in results:
        r["best"] = "YES" if abs(r["acc"] - max_acc) < 1e-6 else "NO"

    # Lưu kết quả so sánh vào CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Resize", "Accuracy", "Best"])
        for r in results:
            writer.writerow([r["size"], r["acc"], r["best"]])

    print("\n🏆 KẾT QUẢ TỐT NHẤT:")
    for r in results:
        if r["best"] == "YES":
            print(f"👉 Size: {r['size']} | Accuracy: {r['acc']:.4f}")

    print(f"\n📁 Toàn bộ ảnh đã tiền xử lý được lưu tại: {SAVE_DIR}")
    print("🎉 Hoàn tất!")


if __name__ == "__main__":
    main()