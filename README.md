# Diffusion-based Image Colorization

Dự án này triển khai **mô hình Diffusion có điều kiện** để tô màu ảnh đen–trắng: đầu vào là **kênh độ sáng L** (ảnh xám) và đầu ra là **hai kênh màu a,b** trong không gian màu **Lab**. Ý tưởng bám theo hướng tiếp cận kiểu *Palette: Image-to-Image Diffusion Models*, áp dụng cho bài toán **Image Colorization**. :contentReference[oaicite:0]{index=0}

---

## 1) Bài toán & Ý tưởng chính

### Mục tiêu
- **Input**: ảnh xám (L channel).
- **Output**: trường màu (ab channels) sao cho khi ghép (L + ab) → ảnh màu hợp lý.

### Vì sao dùng Diffusion?
- Ở **forward process**, ta thêm nhiễu Gaussian dần dần.
- Ở **reverse process**, mô hình học **dự đoán nhiễu** để khử nhiễu từng bước và khôi phục lại kênh màu `ab` có điều kiện theo `L`.

### Lưu ý về “multimodal predictions”
Trong tô màu ảnh, **một pixel có thể có nhiều màu hợp lý** → ngoài metric định lượng, cần nhìn **chất lượng thị giác** (định tính). Một cách đánh giá định tính thường nhắc tới là kiểu **Turing test / fool rate**. :contentReference[oaicite:1]{index=1}

---

## 2) Dữ liệu

### Dataset
- **CelebA (CelebFaces Attributes)**: tập ảnh khuôn mặt quy mô lớn (thường dùng cho bài toán thị giác).

### Tiền xử lý (Lab)
- Đọc ảnh (OpenCV thường là BGR).
- Chuyển sang **LAB**.
- Chuẩn hoá pixel từ `[0..255]` → `[-1..1]`.
- Tách:
  - `L` làm điều kiện (input xám)
  - `ab` làm ground truth (target)

---

## 3) Mô hình

### UNet (Denoising Network)
- UNet dùng trong diffusion, có các khối:
  - Residual blocks
  - Attention blocks
  - (Theo mô tả) cơ chế conditioning bằng embedding timestep/noise-level

### ColorDiffusion (Conditional Diffusion)
- Dùng lịch **beta schedule tuyến tính (linear)**.
- Mạng UNet nhận `concat([y_cond=L, y_t=ab_noisy])` để dự đoán nhiễu tại bước tương ứng.
- Hàm `restoration()` thực hiện sampling theo chiều ngược để sinh `ab` cuối cùng.

---

## 4) Loss & Metrics

- **Loss (train)**: MSE / L2 loss trên nhiễu dự đoán (noise prediction).
- **Metric (val)**: MAE (L1) để theo dõi chất lượng dự đoán.

---

## 5) Theo dõi huấn luyện với Weights & Biases (wandb)

- Log:
  - `train_loss`, `val_loss`, `val_mae`
  - Ảnh dự đoán (pred_images) và ảnh ground truth (gt_images) trong mỗi epoch
- Khuyến nghị:
  - **Không commit API key** lên repo.
  - Dùng biến môi trường hoặc `wandb login` tương tác.

---
## 6) Cài đặt

### Yêu cầu môi trường
- Python 3.9+ (khuyến nghị)
- GPU CUDA (khuyến nghị mạnh để train)

### Cài thư viện
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  
pip install opencv-python numpy tqdm matplotlib wandb  

Nếu bạn chạy Google Colab: chỉ cần `pip install wandb opencv-python` và kiểm tra PyTorch đã có CUDA.

---

## 7) Huấn luyện (Training)

### Chuẩn bị CelebA
Đặt ảnh vào: `./data/celeba/img_align_celeba/*.jpg`

### Chạy training (ý tưởng quy trình)
- Tạo `DataLoader` cho train/val.
- Khởi tạo `UNet + ColorDiffusion`.
- Set noise schedule: `set_new_noise_schedule(device)`.
- Train theo epoch:
  - Forward: chọn timestep ngẫu nhiên, tạo `ab_noisy`, dự đoán `noise_hat`.
  - Tối ưu `MSE(noise, noise_hat)`.
- Validate:
  - Gọi `restoration(L)` để sinh `ab_pred`.
  - Tính `MAE` và log ảnh lên `wandb`.

Trong quá trình validate, thường log vài ảnh của batch đầu để theo dõi trực quan.

---

## 8) Suy luận (Inference)

### Load checkpoint
Đặt file vào `./checkpoints/best_model.pth` (hoặc đường dẫn bạn chọn)

### Infer 1 ảnh
- Đọc ảnh gốc → chuyển `LAB`.
- Lấy `L` làm input.
- Gọi `model.restoration(L)` để ra `ab_pred`.
- Ghép `L + ab_pred` → chuyển `RGB` để hiển thị / lưu file.

---

## 9) Ghi chú & Troubleshooting
- OpenCV BGR vs RGB: khi hiển thị bằng `matplotlib`, nên chuyển về `RGB`.
- Resize: đảm bảo kích thước nhất quán (ví dụ 128×128) giữa train và infer.
- wandb: nếu không muốn dùng, set `use_wandb=False` trong Trainer.

