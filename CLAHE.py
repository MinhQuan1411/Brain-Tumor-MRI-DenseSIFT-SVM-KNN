import cv2
import numpy as np

def resize_with_padding(img, target_size):
    """Resize giữ nguyên tỷ lệ và thêm viền đen"""
    h, w = img.shape[:2]
    tw, th = target_size
    scale = min(tw / w, th / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw), dtype=np.uint8)
    
    x_offset = (tw - new_w) // 2
    y_offset = (th - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_resized
    return canvas

# --- CẤU HÌNH ---
input_path = r"C:\code.python\ThiGiacMayTinh\mri_grayscale.jpg"
IMG_SIZES = [(8, 8), (16, 16), (32, 32), (64, 64), (128, 128), (256, 256)]
DISPLAY_SIZE = (160, 160) # Kích thước mỗi ô trên dải ngang

# 1. Đọc ảnh xám
img_gray = cv2.imread(input_path, 0)

if img_gray is None:
    print("Không tìm thấy ảnh!")
else:
    # 2. Áp dụng CLAHE (Tăng tương phản trước khi resize để giữ chi tiết)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_gray)

    all_columns = []

    for size in IMG_SIZES:
        # 3. Resize ảnh đã qua CLAHE
        img_res = resize_with_padding(img_clahe, size)
        
        # 4. Upscale để soi pixel (dùng INTER_NEAREST)
        view_img = cv2.resize(img_res, DISPLAY_SIZE, interpolation=cv2.INTER_NEAREST)
        
        # 5. Vẽ Label kích thước
        label = f"{size[0]}x{size[1]}"
        cv2.putText(view_img, label, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255), 1)

        all_columns.append(view_img)

    # 6. Ghép tất cả thành dải hàng ngang
    final_strip = np.hstack(all_columns)

    # 7. Hiển thị
    cv2.imshow('MRI Pipeline: CLAHE + Multi-Size Resize', final_strip)
    
    # Lưu ảnh kết quả so sánh
    cv2.imwrite('mri_clahe_multi_resize.jpg', final_strip)
    
    print("Hoàn thành! Bạn đang nhìn thấy ảnh đã qua CLAHE ở các kích thước khác nhau.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()