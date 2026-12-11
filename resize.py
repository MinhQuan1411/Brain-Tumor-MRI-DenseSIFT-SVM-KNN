import cv2
import numpy as np

def resize_standard(img, target_size):
    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

def resize_with_padding(img, target_size):
    h, w = img.shape[:2]
    tw, th = target_size
    scale = min(tw / w, th / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw), dtype=np.uint8)
    x_offset = (tw - new_w) // 2
    y_offset = (th - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_resized
    return canvas

# --- CHƯƠNG TRÌNH CHÍNH ---
input_path = r"C:\code.python\ThiGiacMayTinh\mri_grayscale.jpg"
IMG_SIZES = [(8, 8), (16, 16), (32, 32), (64, 64), (128, 128), (256, 256)]
# Giảm DISPLAY_SIZE xuống 150 để dàn hàng ngang không bị tràn màn hình
DISPLAY_SIZE = (150, 150) 

img = cv2.imread(input_path, 0)

if img is None:
    print("Không tìm thấy ảnh! Kiểm tra lại đường dẫn.")
else:
    all_pairs = []

    for size in IMG_SIZES:
        # 1. Resize thực tế
        img_std = resize_standard(img, size)
        img_pad = resize_with_padding(img, size)
        
        # 2. Upscale để hiển thị (INTER_NEAREST để soi pixel)
        view_std = cv2.resize(img_std, DISPLAY_SIZE, interpolation=cv2.INTER_NEAREST)
        view_pad = cv2.resize(img_pad, DISPLAY_SIZE, interpolation=cv2.INTER_NEAREST)
        
        # 3. Vẽ Label (Text nhỏ hơn để khớp khung hình 150)
        cv2.putText(view_std, f"S {size[0]}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255), 1)
        cv2.putText(view_pad, f"P {size[0]}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255), 1)

        # 4. Ghép cặp Standard và Padding của cùng 1 size theo chiều dọc trước
        # Cách này giúp mỗi cột là 1 kích thước, nhìn rất chuyên nghiệp
        column = np.vstack((view_std, view_pad))
        all_pairs.append(column)

    # 5. Ghép tất cả các cột thành một dải nằm ngang duy nhất
    final_horizontal_strip = np.hstack(all_pairs)

    # 6. Hiển thị
    cv2.imshow('MRI Horizontal Comparison (Top: Std / Bottom: Pad)', final_horizontal_strip)
    
    cv2.imwrite('mri_horizontal_comparison.jpg', final_horizontal_strip)
    print("Đã hiển thị dải ảnh ngang. Hàng trên là Standard, hàng dưới là Padding.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()