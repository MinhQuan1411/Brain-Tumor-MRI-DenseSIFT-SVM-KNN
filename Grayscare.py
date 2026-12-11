import cv2
import numpy as np
import os

# Đường dẫn đến file ảnh MRI của bạn
input_path = r"C:\code.python\ThiGiacMayTinh\brain_tumor_dataset\brain_tumor_dataset\yes\Y11.jpg"
output_path = 'mri_processed.jpg'

# 1. Đọc ảnh gốc
img = cv2.imread(input_path)

if img is None:
    print(f"⚠️ Không tìm thấy hoặc không đọc được ảnh tại: {input_path}")
else:
    # 2. Chuyển đổi sang ảnh xám (1 kênh)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. THÊM GAUSSIAN BLUR NHẸ
    # ksize=(3, 3): Kích thước vùng làm mờ (càng lớn càng mờ nhiều, 3x3 là mức nhẹ nhất)
    # sigmaX=0: Tự động tính toán độ lệch chuẩn dựa trên ksize
    blurred_img = cv2.GaussianBlur(gray_img, (3, 3), 0)

    # 4. Lưu ảnh sau xử lý
    cv2.imwrite(output_path, blurred_img)

    # 5. Chuẩn bị hiển thị so sánh (Gốc - Xám - Blurred)
    # Chuyển các ảnh 1 kênh về 3 kênh để có thể ghép hàng ngang (hstack)
    gray_3ch = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    blurred_3ch = cv2.cvtColor(blurred_img, cv2.COLOR_GRAY2BGR)

    # Ghép 3 ảnh: [Gốc | Xám thường | Xám đã Blur]
    combined_img = np.hstack((img, gray_3ch, blurred_3ch))

    # 6. Hiển thị
    cv2.imshow('So sanh: Goc - Gray - Gaussian Blur (3x3)', combined_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print(f"Đã xử lý xong và lưu tại: {output_path}")