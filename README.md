# Brain Tumor MRI Classification – Tiền xử lý ảnh, Dense SIFT + Bag of Visual Words, SVM & KNN

Đồ án môn **Thị giác máy tính**: phân loại ảnh **MRI não có khối u ("yes") / không có khối u ("no")** bằng kỹ thuật thị giác máy tính cổ điển. Quy trình gồm tiền xử lý (Gaussian Blur, resize giữ tỷ lệ, CLAHE), trích đặc trưng **Dense SIFT**, mã hoá thành **Bag of Visual Words** bằng K-Means, rồi phân loại bằng **SVM (RBF)** và **KNN**. Kết quả được so sánh và tối ưu tham số trên giao diện **Streamlit**.

---

## 👥 Sinh viên thực hiện

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |

## 1. 📊 Dữ liệu & tiền xử lý

### 1.1 Bộ dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | **Brain MRI Images for Brain Tumor Detection** (Kaggle, Navoneel Chakrabarty) |
| Số ảnh | **254 ảnh**: `yes` (có khối u) **155** · `no` (không có khối u) **99**, theo các file `results/features/*.csv` |
| Tỉ lệ lớp | 61 % / 39 %, **lệch lớp nhẹ** |
| Định dạng | JPG/PNG, kích thước và tỉ lệ khung hình **không đồng nhất**, có ảnh màu lẫn ảnh xám |
| Nhãn | Lấy theo **tên thư mục** `yes/` và `no/` |
| Chia dữ liệu | Bước A: `train_test_split` 80/20 (≈ 51 ảnh test, **không** stratify) · Bước B: `StratifiedKFold` 5 fold · App: 80/20 có stratify |
| Có trong repo? | **Không** đưa ảnh lên repo (tải từ Kaggle). Repo chỉ chứa đặc trưng BoW đã trích (`results/features/`, 16 file) và các CSV kết quả |

### 1.2 Các bước tiền xử lý

```mermaid
flowchart LR
    subgraph RAW["📥 Ảnh gốc"]
        I["🩻 254 ảnh MRI<br/>JPG/PNG · nhiều kích thước<br/>yes 155 · no 99"]
    end
    subgraph PRE["🧹 Tiền xử lý · TIenXuLyAnh.load_data"]
        G["⚫ Đọc ảnh xám<br/>cv2.imread(…, 0)<br/>H×W×1"] --> BL["🌫️ Gaussian Blur 3×3"] --> RS["📐 Resize giữ tỷ lệ + viền đen<br/>S×S · S ∈ {8…256}"] --> CL["🔆 CLAHE<br/>clip 2.0 · lưới 8×8"]
    end
    subgraph FA["Nhánh A · điểm ảnh"]
        FL["🔢 flatten ÷ 255<br/>vector S² chiều"]
    end
    subgraph FB["Nhánh B · Dense SIFT + BoW"]
        DS["🔍 Lưới keypoint bước 8 px<br/>(S/8)² điểm × 128 chiều"] --> KM["🧩 K-Means K từ thị giác"] --> HI["📊 Histogram chuẩn hoá<br/>vector K chiều · tổng = 1"]
    end
    Y["🎯 Nhãn yes / no<br/>(tên thư mục)"]
    I --> G
    CL --> FL
    CL --> DS
    FL --> Y
    HI --> Y
    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class I input
    class G,BL,RS,CL comm
    class FL,DS,KM,HI proc
    class Y out
    style RAW fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style PRE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style FA fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style FB fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Dữ liệu vào · 🟨 Tiền xử lý · 🟪 Trích đặc trưng / mô hình · 🩵 Lưu trữ · 🟥 Đầu ra</sub>

| # | Việc làm | Code | Lý do | Kết quả |
|:-:|---|---|---|---|
| 1 | Đọc ảnh ở chế độ **xám** | `cv2.imread(path, 0)` | MRI là ảnh cường độ; màu không mang thông tin; giảm 3 kênh → 1 | Ma trận H×W, giá trị 0–255 |
| 2 | **Gaussian Blur 3×3** | `cv2.GaussianBlur(img, (3,3), 0)` | Giảm nhiễu hạt của ảnh MRI trước khi thu nhỏ và tăng tương phản | Ảnh mượt hơn, giữ biên |
| 3 | **Resize giữ tỷ lệ + viền đen** | `resize_with_padding()`: hệ số `min(S/w, S/h)`, `INTER_AREA`, đặt giữa khung đen S×S | Mọi ảnh có cùng kích thước nhưng **không méo** hộp sọ / khối u | S×S với S ∈ (8, 16, 32, 64, 128, 256) |
| 4 | **CLAHE** | `createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` | Tăng tương phản cục bộ, làm rõ biên khối u mà không khuếch đại nhiễu như cân bằng histogram toàn cục | Lưu vào `SauTienXuLy/<S>x<S>/<nhãn>/` |
| 5A | **Làm phẳng + chuẩn hoá** (nhánh A) | `img.flatten() / 255.0` | SVM cần vector số cố định, thang 0–1 | Vector **S²** chiều (16×16 → 256 chiều) |
| 5B | **Dense SIFT** (nhánh B) | Lưới `cv2.KeyPoint` bước `STEP = 8`, kích thước `SIZE = 14/16`; `sift.compute` | Ảnh MRI ít góc nổi bật, SIFT dò điểm thường bắt được rất ít keypoint → lấy đều trên lưới | **(S/8)²** descriptor × 128 chiều mỗi ảnh (128×128 → 256 descriptor) |
| 6B | **K-Means từ điển thị giác** | `KMeans(K, n_init=10)` trên **toàn bộ** descriptor | Gom descriptor giống nhau thành K "từ thị giác" | K ∈ (50, 100, 150, 200) tâm cụm |
| 7B | **Histogram BoW chuẩn hoá** | Đếm số descriptor thuộc mỗi cụm, chia cho tổng | Biến số lượng descriptor thay đổi thành vector **cố định K chiều**, không phụ thuộc kích thước ảnh | Vector K chiều, tổng = 1 → lưu `DenseSIFT_resize<S>_k<K>.csv` |

### 1.3 🎯 Đầu vào → đầu ra của mô hình

| Thành phần | Nhánh A – điểm ảnh (`TIenXuLyAnh.py`) | Nhánh B – Dense SIFT + BoW (`dense_sift.py`, `app.py`) |
|---|---|---|
| **Đầu vào** | Vector **S²** giá trị cường độ 0–1 (ví dụ 32×32 → 1.024 chiều) | Histogram **K** chiều (50–200): tần suất xuất hiện của từng "từ thị giác" |
| **Mô hình** | SVM RBF (tham số mặc định) | SVM RBF (`C` chỉnh được) và KNN (`k` chỉnh được) |
| **Đầu ra** | 1 nhãn nhị phân: `yes` (có khối u) / `no` | 1 nhãn nhị phân: `yes` / `no` (SVM có thêm xác suất `probability=True`) |

**Vì sao số chiều thay đổi như vậy:**
- Ảnh gốc có hàng trăm nghìn điểm ảnh và kích thước khác nhau, trong khi SVM/KNN chỉ nhận **vector cùng độ dài**. Resize về S×S cho ra vector cố định S² chiều, nhưng nhạy với vị trí và độ sáng.
- Dense SIFT mô tả **hình dạng / hướng biên** quanh mỗi điểm lưới (128 chiều). BoW nén **tập** descriptor đó thành một histogram K chiều. Vì vậy dù ảnh 128×128 có 256 descriptor (32.768 số), đầu vào mô hình chỉ còn K = 100 số, **ít chiều hơn và bất biến với vị trí** của khối u.
- Đầu ra chỉ có 2 lớp vì bộ dữ liệu chỉ gán nhãn có/không có khối u. Bộ dữ liệu không có vị trí hay loại u, nên mô hình không phân đoạn hay phân loại loại u.

**Cách lấy dữ liệu:** tải bộ dữ liệu từ Kaggle rồi giải nén thành `brain_tumor_dataset/brain_tumor_dataset/{yes,no}/`.

## 2. Pipeline

```mermaid
flowchart TB
    subgraph PRE["🩻 Tiền xử lý ảnh MRI"]
        direction LR
        A["Ảnh MRI gốc"] --> B["Ảnh xám"] --> C["Gaussian Blur 3×3"] --> D["Resize giữ tỷ lệ + viền đen<br/>8 · 16 · 32 · 64 · 128 · 256 px"] --> E["CLAHE<br/>clip 2.0 · lưới 8×8"]
    end
    subgraph SA["Bước A – TIenXuLyAnh.py"]
        A1["Điểm ảnh /255 → SVM RBF<br/>chia 80/20"] --> A2["Chọn kích thước tốt nhất<br/>📄 Resize_Results.csv"]
    end
    subgraph SB["Bước B – dense_sift.py"]
        B1["Lưới keypoint STEP 8 px · SIZE 14/16<br/>SIFT 128 chiều mỗi điểm"] --> B2["K-Means K = 50/100/150/200<br/>'từ thị giác'"] --> B3["Histogram BoW chuẩn hoá<br/>K chiều"] --> B4["SVM RBF · StratifiedKFold 5<br/>📄 KetquaKiemtra-DenseSIFT.csv"]
    end
    subgraph SC["Bước C – app.py (Streamlit)"]
        C1["Chọn cấu hình<br/>chỉnh SVM C / KNN k"] --> C2["Train 80/20 stratify"] --> C3["Accuracy · Precision · Recall · F1<br/>📄 Train_Model_Results.csv · kỷ lục tốt nhất"]
    end
    E --> A1
    E --> B1
    B3 --> C1

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class A input
    class B,C,D,E,A1,B1,B2,B3,C1,C2 proc
    class A2,B4 store
    class C3 out
    style PRE fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style SA fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style SB fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style SC fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Đầu vào / cảm biến · 🟩 Vi điều khiển / bộ điều khiển · 🟨 Truyền thông · 🟪 Xử lý / AI · 🩵 Lưu trữ / Cloud · 🟥 Đầu ra / cơ cấu chấp hành</sub>

### Các script
| File | Vai trò |
|---|---|
| `Grayscare.py` | Minh hoạ: ảnh gốc → xám → Gaussian Blur 3×3 (ghép 3 ảnh để so sánh) |
| `resize.py` | So sánh **resize thường** (méo ảnh) với **resize giữ tỷ lệ + padding** ở 6 kích thước |
| `CLAHE.py` | Minh hoạ CLAHE (cân bằng histogram thích nghi, giới hạn tương phản) ở 6 kích thước |
| `TIenXuLyAnh.py` | Tiền xử lý toàn bộ dataset, lưu vào `SauTienXuLy/<size>/<label>/`, thử SVM trên điểm ảnh để chọn kích thước |
| `dense_sift.py` | Dense SIFT + BoW + SVM (CV 5-fold) cho các kích thước tốt nhất và các giá trị K |
| `app.py` | Giao diện Streamlit huấn luyện và so sánh SVM với KNN, lưu lịch sử |

**Vì sao chọn các kỹ thuật này:**
- **Padding resize** giữ nguyên hình dạng hộp sọ và khối u, không bị méo.
- **CLAHE** làm rõ biên khối u mà không khuếch đại nhiễu như cân bằng histogram toàn cục.
- **Dense SIFT** lấy đặc trưng đều trên toàn ảnh. Ảnh MRI ít "góc" nổi bật nên SIFT dò điểm thông thường bắt được rất ít keypoint.
- **BoW** biến số lượng descriptor thay đổi theo từng ảnh thành một vector cố định K chiều cho SVM/KNN.

## 3. Kết quả (từ các CSV trong `results/`)

**Bước A – SVM trên điểm ảnh** (test 20 % ≈ 51 ảnh):

| Kích thước | 8×8 | 16×16 | 32×32 | 64×64 | 128×128 | 256×256 |
|---|---|---|---|---|---|---|
| Accuracy | 72.5 % | **88.2 %** | **88.2 %** | **88.2 %** | **88.2 %** | 84.3 % |

**Bước B – Dense SIFT + BoW + SVM** (CV 5-fold), lấy một số cấu hình tiêu biểu:

| Resize | SIZE | K | Accuracy | F1 |
|---|---|---|---|---|
| 16×16 | 16 | 50 | 63.4 % | 0.607 |
| 32×32 | 16 | 200 | 73.6 % | 0.725 |
| 128×128 | 16 | 100–150 | 73.7 % | 0.73 |
| **128×128** | **14** | **150** | **75.6 %** | **0.750** |

**Bước C – Streamlit** (69 lần thử, chia 80/20):
- SVM tốt nhất: **86.3 %** (32×32, K = 200, C = 10).
- KNN tốt nhất: **80.4 %** (128×128, K = 100, k = 7).

**Nhận xét:** trong các thí nghiệm này, **Dense SIFT + BoW (~74–76 % CV) chưa vượt được SVM trên điểm ảnh đã tiền xử lý (~88 %)**. Cả hai đều có điểm cần lưu ý về cách đánh giá (mục 6).

## 4. Cài đặt và chạy

```bash
pip install -r requirements.txt
# Sửa các đường dẫn tuyệt đối C:\... trong từng file cho phù hợp máy của bạn
python TIenXuLyAnh.py        # tạo SauTienXuLy/ + Resize_Results.csv
python dense_sift.py         # chỉnh STEP/SIZE ở đầu file rồi chạy lại cho mỗi cấu hình
streamlit run app.py
```
Thư mục `results/features/` chứa sẵn các file đặc trưng BoW, nên có thể mở `app.py` ngay (cần sửa đường dẫn `Feature_File` trong `KetquaKiemtra-DenseSIFT.csv`).

## 5. Ưu điểm
- Pipeline tiền xử lý hợp lý và **có minh hoạ trực quan** từng bước (blur, resize giữ tỷ lệ, CLAHE).
- **Khảo sát có hệ thống** ảnh hưởng của kích thước ảnh, số từ thị giác K và kích thước keypoint. Kết quả được ghi CSV, có kiểm tra trùng lặp trước khi ghi.
- Dense SIFT dùng **StratifiedKFold 5** (giữ tỉ lệ lớp), báo cáo cả F1 có trọng số, phù hợp với dữ liệu lệch lớp (155/98).
- Giao diện Streamlit cho phép **chỉnh tham số SVM/KNN và so sánh ngay**, lưu lịch sử và hiển thị "kỷ lục".
- Không cần GPU, chạy nhanh trên máy cá nhân.

## 6. Nhược điểm / hạn chế
1. **Rò rỉ dữ liệu ở bước BoW**: từ điển K-Means được học trên descriptor của **toàn bộ** ảnh, kể cả ảnh test của các fold, trước khi chạy cross-validation.
2. **Chọn tham số trên chính tập test**: Bước A chọn kích thước bằng một lần chia 80/20 duy nhất (khoảng 51 ảnh test). App chạy 69 lần thử trên cùng tập test rồi báo "kỷ lục". Các con số 88 % và 86 % vì vậy **lạc quan**, chênh lệch 1–2 ảnh đã thay đổi vài phần trăm.
3. **Dữ liệu rất nhỏ** (253 ảnh) và lệch lớp. Chỉ báo accuracy và F1 có trọng số, **không báo độ nhạy (recall) của lớp "yes"**, trong khi với bài toán y tế bỏ sót khối u nguy hiểm hơn báo nhầm.
4. **File đặc trưng bị ghi đè**: tên file chỉ phụ thuộc vào `resize` và `K`, không chứa `SIZE`. Chạy lần SIZE = 14 đã ghi đè file của SIZE = 16, nên các dòng SIZE = 16 trong CSV kết quả trỏ tới đặc trưng của SIZE = 14.
5. `STEP`/`SIZE` phải **sửa tay** trong code cho mỗi lần chạy. Rất nhiều **đường dẫn tuyệt đối** `C:\...`. `CLAHE.py` và `resize.py` đọc `mri_grayscale.jpg`, nhưng `Grayscare.py` lại ghi ra `mri_processed.jpg`.
6. Bước A áp dụng CLAHE **sau** khi đã thu nhỏ ảnh. Ở 8×8 hoặc 16×16, lưới CLAHE 8×8 chỉ còn 1–2 pixel mỗi ô, không còn ý nghĩa.
7. SVM dùng tham số mặc định ở bước A và B, đặc trưng chưa được chuẩn hoá. App không lưu mô hình đã huấn luyện, nên không dự đoán được ảnh mới. Phần vẽ ma trận nhầm lẫn và ảnh dự đoán trong app đang bị lược bỏ (comment "…").
8. **Lưới Dense SIFT quá thưa ở ảnh nhỏ**: với bước 8 px, ảnh 16×16 chỉ có **4 keypoint**, nên histogram BoW K = 50 chỉ có tối đa 4 ô khác 0 (kiểm tra trong `DenseSIFT_resize16x16_k50.csv`). Đặc trưng gần như không mang thông tin, giải thích vì sao cấu hình 16×16 chỉ đạt khoảng 63 %.
9. **Bước A chia 80/20 không `stratify`** trên dữ liệu lệch lớp (155/99), nên tỉ lệ lớp trong 51 ảnh test có thể khác tập train. Kết quả 6 kích thước ảnh lại chỉ dựa trên một lần chia này.
10. **Viền đen do padding** chiếm diện tích khác nhau tuỳ tỉ lệ khung hình ảnh gốc, nên mô hình điểm ảnh có thể học **hình dạng khung ảnh** thay vì khối u. Chưa có bước cắt vùng não (crop) trước khi resize.

## 7. Hướng khắc phục & tối ưu
- Đưa K-Means BoW vào **bên trong từng fold** (`Pipeline` với transformer tự viết). Dùng **nested CV** hoặc tách riêng tập test chỉ dùng một lần ở cuối.
- Dùng `GridSearchCV` cho C/gamma (SVM) và k (KNN) kèm `StandardScaler`. Báo cáo **sensitivity/specificity, ROC-AUC**, ma trận nhầm lẫn. Xử lý lệch lớp bằng `class_weight="balanced"`.
- Đưa `STEP`, `SIZE`, `K` vào tên file đặc trưng. Nhận tham số bằng `argparse`. Dùng đường dẫn tương đối (`pathlib`). Lưu mô hình bằng `joblib` và thêm chức năng **dự đoán ảnh tải lên** trong Streamlit.
- Cải tiến đặc trưng: **cắt vùng não** (threshold + contour lớn nhất) trước khi resize; thử **VLAD/Fisher Vector**, Spatial Pyramid, HOG, LBP; áp dụng CLAHE ở độ phân giải gốc.
- Thử **transfer learning** (ResNet50, EfficientNet) với tăng cường dữ liệu. Trên bộ dữ liệu này các mô hình như vậy thường đạt trên 90 % accuracy. Có thể kết hợp Grad-CAM để giải thích vùng ảnh mô hình dựa vào.

## 🔐 Lỗ hổng còn tồn tại & hướng khắc phục (dành cho người tải về sử dụng)

> Đánh giá tĩnh mã nguồn ngày 13/12/2026. Dự án phục vụ **học tập**, chưa được kiểm thử bảo mật để dùng trong môi trường thật. Nếu tải về sử dụng, hãy đọc bảng dưới và khắc phục các mục 🔴 trước khi triển khai.

| # | Lỗ hổng | Vị trí | Mức | Rủi ro | Cách khắc phục |
|:-:|---|---|:-:|---|---|
| 1 | Streamlit lắng nghe trên mọi địa chỉ mạng | `streamlit run …` (mặc định) | 🟠 Trung bình | Ai cùng mạng LAN mở được địa chỉ *Network URL* là dùng được giao diện, không cần đăng nhập | Chạy `streamlit run app.py --server.address 127.0.0.1`; nếu cần chia sẻ, đặt sau reverse proxy có đăng nhập |
| 2 | Kết quả mô hình có thể bị hiểu nhầm là chẩn đoán y khoa | `app.py` (giao diện kết quả) | 🟠 Trung bình | Người dùng không chuyên dựa vào kết quả SVM/KNN để kết luận có/không có khối u | Ghi rõ trên giao diện: *chỉ phục vụ nghiên cứu, không dùng để chẩn đoán*; mọi kết luận phải do bác sĩ |
| 3 | Dữ liệu ảnh MRI là dữ liệu sức khoẻ | thư mục dữ liệu bên ngoài repo | 🟠 Trung bình | Nếu thay bằng ảnh bệnh nhân thật, metadata DICOM/tên file có thể lộ thông tin cá nhân | Chỉ dùng bộ dữ liệu công khai; ẩn danh hoá (xoá metadata, đổi tên file) trước khi xử lý |
| 4 | Đường dẫn tuyệt đối viết cứng (`C:\…`) | `app.py`, `TIenXuLyAnh.py`, `CLAHE.py`, `Grayscare.py` | 🟡 Thấp | Chạy trên máy khác sẽ lỗi, hoặc ghi/ghi đè file vào thư mục ngoài ý muốn nếu thư mục đó tồn tại | Đổi sang đường dẫn tương đối theo thư mục dự án (`pathlib.Path(__file__).parent`) hoặc tham số dòng lệnh |
| 5 | Thư viện không ghim phiên bản | `requirements.txt` | 🟡 Thấp | Cài vào thời điểm khác có thể kéo bản mới không tương thích hoặc bản đã bị lỗi bảo mật | Tạo môi trường ảo (`python -m venv .venv`), cài rồi `pip freeze > requirements.lock`; kiểm tra bằng `pip-audit` |

### ✅ Checklist trước khi chạy

- [ ] Sửa các đường dẫn `C:\…` trong code trước khi chạy.
- [ ] Chạy Streamlit với `--server.address 127.0.0.1`.

---
*Đồ án Thị giác máy tính · Python, OpenCV (SIFT, CLAHE), scikit-learn (K-Means, SVM, KNN), Streamlit.*
