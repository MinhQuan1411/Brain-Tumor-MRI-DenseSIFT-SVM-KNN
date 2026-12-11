import cv2
import numpy as np
import os
import csv
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

# ================= CONFIG =================
DATA_DIR      = r"C:\code.python\ThiGiacMayTinh\SauTienXuLy"
RESIZE_RESULT = r"C:\code.python\ThiGiacMayTinh\Resize_Results.csv"
RESULT_CSV    = r"C:\code.python\ThiGiacMayTinh\KetquaKiemtra-DenseSIFT.csv"
# kết quả chọn size sau khi tính accuracy
STEP     = 8 # nhập tay sau mỗi lần đổi thông số 
SIZE     = 14 # nhập tay sau mỗi lần đổi thông số
K_VALUES = [50, 100, 150, 200] # BOW từ thị giác
N_SPLITS = 5 


# ================= GET BEST RESIZE =================
def get_best_resizes():
    df = pd.read_csv(RESIZE_RESULT)
    best_list = df[df["Best"] == "YES"]["Resize"].tolist()

    sizes = []
    for r in best_list:
        w, h = map(int, r.split("x"))
        sizes.append((w, h))

    return sizes


# ================= CHECK DUPLICATE =================
def is_duplicate(resize, step, size, k, acc):
    if not os.path.exists(RESULT_CSV):
        return False

    df = pd.read_csv(RESULT_CSV, on_bad_lines="skip")
    df["Accuracy"] = pd.to_numeric(df["Accuracy"], errors="coerce")

    dup = df[
        (df["Resize"] == resize) &
        (df["STEP"]   == step)   &
        (df["SIZE"]   == size)   &
        (df["K"]      == k)      &
        (abs(df["Accuracy"] - acc) < 1e-5)
    ]

    return len(dup) > 0


# ================= DENSE SIFT =================
def dense_sift(img):
    sift = cv2.SIFT_create()

    keypoints = [
        cv2.KeyPoint(x, y, SIZE)
        for y in range(0, img.shape[0], STEP)
        for x in range(0, img.shape[1], STEP)
    ]

    _, des = sift.compute(img, keypoints)
    return des


# ================= LOAD DATA =================
def load_data(img_size):
    descriptors_list = []
    labels = []

    # ✅ Đọc đúng thư mục theo kích thước: SauTienXuLy/128x128/
    size_str  = f"{img_size[0]}x{img_size[1]}"
    size_dir  = os.path.join(DATA_DIR, size_str)

    if not os.path.isdir(size_dir):
        print(f"⚠️  Không tìm thấy thư mục: {size_dir}")
        print(f"    → Hãy chạy TienXuLyAnh.py trước để tạo ảnh đã xử lý.")
        return [], []

    for label in os.listdir(size_dir):
        label_dir = os.path.join(size_dir, label)
        if not os.path.isdir(label_dir):
            continue

        for file in os.listdir(label_dir):
            img_path = os.path.join(label_dir, file)

            img = cv2.imread(img_path, 0)
            if img is None:
                continue

            # ✅ KHÔNG resize lại — ảnh đã đúng kích thước từ TienXuLyAnh.py
            # ✅ KHÔNG cần CLAHE lại — đã được xử lý sẵn

            des = dense_sift(img)

            if des is not None:
                descriptors_list.append(des)
                labels.append(label)

    return descriptors_list, labels


# ================= SAVE FEATURE =================
def save_feature_csv(X, y, img_size, K):
    file_path = (
        f"C:\\code.python\\ThiGiacMayTinh\\"
        f"DenseSIFT_resize{img_size[0]}x{img_size[1]}_k{K}.csv"
    )

    with open(file_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = [f"f{i}" for i in range(K)] + ["label"]
        writer.writerow(header)
        for i in range(len(X)):
            writer.writerow(list(X[i]) + [y[i]])

    return file_path


# ================= CROSS VALIDATION =================
def cross_validate_model(X, y):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    acc_list = []
    f1_list  = []

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        svm = SVC(kernel='rbf')   # ✅ thống nhất kernel với TienXuLyAnh
        svm.fit(X_train, y_train)

        y_pred = svm.predict(X_test)

        acc_list.append(accuracy_score(y_test, y_pred))
        f1_list.append(f1_score(y_test, y_pred, average="weighted"))

    return np.mean(acc_list), np.mean(f1_list)


# ================= MAIN =================
def main():

    best_sizes = get_best_resizes()
    print(f"Best resizes từ CSV: {best_sizes}")

    for img_size in best_sizes:
        size_str = f"{img_size[0]}x{img_size[1]}"
        print(f"\nProcessing: {size_str}")

        des_list, labels = load_data(img_size)

        if len(des_list) == 0:
            print(f"  Không có descriptor → bỏ qua {size_str}")
            continue

        print(f"  Loaded {len(des_list)} ảnh từ SauTienXuLy/{size_str}/")

        all_des = np.vstack(des_list)

        for K in K_VALUES:
            print(f"  Testing K={K} ...", end=" ")

            kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
            kmeans.fit(all_des)

            # ===== XÂY DỰNG FEATURE (Bag of Words) =====
            X = []
            for des in des_list:
                hist    = np.zeros(K)
                cluster = kmeans.predict(des)
                for i in cluster:
                    hist[i] += 1
                hist = hist / (np.sum(hist) + 1e-6)
                X.append(hist)

            X = np.array(X)
            y = np.array(labels)

            # ===== CROSS VALIDATION =====
            acc, f1 = cross_validate_model(X, y)

            # ===== CHECK DUPLICATE =====
            if is_duplicate(size_str, STEP, SIZE, K, acc):
                print(f"duplicate → bỏ qua")
                continue

            # ===== SAVE FEATURE CSV =====
            feature_file = save_feature_csv(X, y, img_size, K)

            # ===== SAVE KẾT QUẢ =====
            file_exists = os.path.isfile(RESULT_CSV)
            with open(RESULT_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "Resize", "STEP", "SIZE", "K",
                        "Accuracy", "F1", "Feature_File"
                    ])
                writer.writerow([
                    size_str, STEP, SIZE, K,
                    round(acc, 6), round(f1, 6),
                    feature_file
                ])

            print(f"Acc={acc:.4f} | F1={f1:.4f}")

    print("\nDONE!")


if __name__ == "__main__":
    main()