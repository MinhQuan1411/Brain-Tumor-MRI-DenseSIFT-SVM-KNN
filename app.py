import streamlit as st
import pandas as pd
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import cv2

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

# ================= 1. CẤU HÌNH ĐƯỜNG DẪN =================
RESULT_CSV = r"C:\code.python\ThiGiacMayTinh\KetquaKiemtra-DenseSIFT.csv"
TRAIN_RESULT = r"C:\code.python\ThiGiacMayTinh\Train_Model_Results.csv"
PREPROCESSED_DIR = r"C:\code.python\ThiGiacMayTinh\SauTienXuLy"

st.set_page_config(page_title="MRI Classification Optimization", layout="wide")
st.title("🧠 MRI Brain Tumor Classification")
st.markdown("---")

# ================= 2. TẢI VÀ XỬ LÝ DỮ LIỆU CẤU HÌNH =================
if not os.path.exists(RESULT_CSV):
    st.error(f"❌ Không tìm thấy file: {RESULT_CSV}. Hãy chạy bước trích xuất đặc trưng trước.")
    st.stop()

@st.cache_data
def load_config_data(file_path):
    data = pd.read_csv(file_path, on_bad_lines="skip")
    data["Accuracy"] = pd.to_numeric(data["Accuracy"], errors="coerce")
    data = data.dropna(subset=["Accuracy"])
    data = data.drop_duplicates(subset=["Resize", "STEP", "SIZE", "K", "Accuracy"])
    data = data.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
    return data

df = load_config_data(RESULT_CSV)

# ================= 3. GIAO DIỆN CHỌN CẤU HÌNH =================
st.sidebar.header("⚙️ Cấu hình Hệ thống")

df["display"] = df.apply(
    lambda r: f"🖼️ {r['Resize']} | 🪜 S:{r['STEP']} | 🔍 SZ:{r['SIZE']} | 📖 K:{r['K']} | ⭐ Acc:{r['Accuracy']:.3f}",
    axis=1
)

selected_idx = st.sidebar.selectbox(
    "Chọn cấu hình Dense SIFT tốt nhất:",
    options=df.index,
    format_func=lambda x: df.loc[x, "display"]
)

conf = df.loc[selected_idx]
feature_file = conf["Feature_File"]
resize_str = conf["Resize"]

st.sidebar.info(f"📂 **Feature File:** {os.path.basename(feature_file)}")

st.sidebar.subheader("🤖 Tham số Mô hình")
col_c, col_k = st.sidebar.columns(2)
svm_c = col_c.number_input("SVM - C", value=1.0, min_value=0.01)
knn_k = col_k.number_input("KNN - K", value=5, step=1, min_value=1)

# ================= 4. HUẤN LUYỆN MÔ HÌNH =================
if st.sidebar.button("🚀 Bắt đầu Huấn luyện", use_container_width=True):
    if not os.path.exists(feature_file):
        st.error(f"⚠️ Không tìm thấy tệp đặc trưng: {feature_file}")
        st.stop()

    data = pd.read_csv(feature_file)
    X = data.drop(columns=["label"]).values
    y = data["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model_svm = SVC(C=svm_c, kernel="rbf", probability=True)
    model_svm.fit(X_train, y_train)
    y_pred_svm = model_svm.predict(X_test)

    model_knn = KNeighborsClassifier(n_neighbors=int(knn_k))
    model_knn.fit(X_train, y_train)
    y_pred_knn = model_knn.predict(X_test)

    def get_metrics(y_true, y_pred):
        return [
            accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred, average="weighted", zero_division=0),
            recall_score(y_true, y_pred, average="weighted", zero_division=0),
            f1_score(y_true, y_pred, average="weighted", zero_division=0),
            confusion_matrix(y_true, y_pred)
        ]

    m_svm = get_metrics(y_test, y_pred_svm)
    m_knn = get_metrics(y_test, y_pred_knn)

    st.subheader("📊 Kết quả Đánh giá Hiện tại")
    metrics_df = pd.DataFrame({
        "Chỉ số (Metric)": ["Accuracy", "Precision", "Recall", "F1-score"],
        "SVM Model": m_svm[:4],
        "KNN Model": m_knn[:4]
    }).set_index("Chỉ số (Metric)")
    st.table(metrics_df)

    # Hiển thị ảnh dự đoán (Rút gọn để tập trung vào logic mới)
    # ... (Giữ nguyên phần vẽ Confusion Matrix và Ảnh dự đoán từ code trước của bạn)

    # ================= 6. LƯU LỊCH SỬ =================
    header = ["Feature_File", "Resize", "STEP", "SIZE", "K", "SVM_C", "KNN_K", "SVM_Acc", "KNN_Acc", "SVM_F1", "KNN_F1"]
    row = [feature_file, conf['Resize'], conf['STEP'], conf['SIZE'], conf['K'], 
           svm_c, int(knn_k), round(m_svm[0], 4), round(m_knn[0], 4), round(m_svm[3], 4), round(m_knn[3], 4)]
    
    f_exists = os.path.isfile(TRAIN_RESULT)
    with open(TRAIN_RESULT, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not f_exists: writer.writerow(header)
        writer.writerow(row)
    st.toast("✅ Đã lưu kết quả!")

# ================= 7. HIỂN THỊ LỊCH SỬ & BEST MODELS =================
st.markdown("---")
st.subheader("📜 Lịch sử huấn luyện & Cấu hình tối ưu")

if os.path.exists(TRAIN_RESULT):
    # Dùng on_bad_lines='skip' để tránh lỗi ParserError nếu file bị lệch cột
    h_df = pd.read_csv(TRAIN_RESULT, on_bad_lines='skip')
    
    if not h_df.empty:
        # Chuyển đổi dữ liệu số để tìm Max chính xác
        h_df["SVM_Acc"] = pd.to_numeric(h_df["SVM_Acc"], errors='coerce')
        h_df["KNN_Acc"] = pd.to_numeric(h_df["KNN_Acc"], errors='coerce')
        h_df = h_df.dropna(subset=["SVM_Acc", "KNN_Acc"])

        # Tìm 2 cấu hình tốt nhất
        best_svm_row = h_df.loc[h_df["SVM_Acc"].idxmax()]
        best_knn_row = h_df.loc[h_df["KNN_Acc"].idxmax()]

        # Hiển thị dạng cột nổi bật
        b1, b2 = st.columns(2)
        with b1:
            st.success(f"🏆 **KỶ LỤC SVM**")
            st.metric("Accuracy Cao Nhất", f"{best_svm_row['SVM_Acc']:.4f}")
            st.caption(f"Cấu hình: {best_svm_row['Resize']} | K={best_svm_row['K']} | C={best_svm_row['SVM_C']}")
        
        with b2:
            st.success(f"🏆 **KỶ LỤC KNN**")
            st.metric("Accuracy Cao Nhất", f"{best_knn_row['KNN_Acc']:.4f}")
            st.caption(f"Cấu hình: {best_knn_row['Resize']} | K={best_knn_row['K']} | K_láng-giềng={best_knn_row['KNN_K']}")

        # Hiển thị bảng toàn bộ lịch sử
        with st.expander("Xem chi tiết bảng lịch sử"):
            st.dataframe(h_df.sort_values(by="SVM_Acc", ascending=False), use_container_width=True)
    else:
        st.info("File lịch sử trống.")
else:
    st.info("Chưa có lịch sử huấn luyện.")