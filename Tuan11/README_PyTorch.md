# Deep Learning Example Programs (PyTorch Edition)

Bộ mã nguồn được chuyển đổi hoàn toàn từ **TensorFlow/Keras** sang **PyTorch**, giữ nguyên cấu trúc thư mục và kiến trúc mạng của bộ bài giảng gốc.

## 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```
*(Nếu máy tính có GPU NVIDIA hỗ trợ CUDA, cài đặt PyTorch theo hướng dẫn tại https://pytorch.org/get-started/locally/ hoặc chạy trực tiếp trên Google Colab với Runtime GPU.)*

## 2. Cấu trúc thư mục
- `colab_getting_started.ipynb`: Hướng dẫn chạy PyTorch với GPU và Google Drive trên Google Colab.
- `0. Getting Started/`
  - `getting_started.ipynb`: Kiểm tra phiên bản PyTorch và thiết bị GPU (CUDA).
  - `Iris_Bayesian_decision_making.ipynb`: Phân loại hoa Iris bằng Naive Bayes & ước lượng tham số với PyTorch Tensor.
- `1. MLP/`
  - `Func_apxm_MLP.ipynb`: Xấp xỉ hàm phân phối chuẩn 2 chiều (2D Gaussian) bằng MLP.
  - `MNIST_MLP.ipynb`: Phân loại chữ số viết tay MNIST bằng MLP và trích xuất đặc trưng tầng `fc2`.
- `2. CNN + MLP/`
  - `1_MNIST_CNN.ipynb`: Phân loại MNIST bằng CNN + MLP và trực quan hóa đặc trưng bằng PCA.
  - `2_Human_Gender_CNN.ipynb`: Dự đoán giới tính khuôn mặt (WIKI dataset) bằng kiến trúc CNN dạng VGG.
  - `3_Emotion_Reg_CNN.ipynb`: Nhận dạng 7 biểu cảm khuôn mặt (FER2013 dataset) bằng CNN.
- `3. CNN + LSTM/`
  - `MNIST_CNN_LSTM.ipynb`: Dự đoán tổng chuỗi ảnh MNIST (tối đa 8 ảnh) bằng kiến trúc CNN + 2 tầng LSTM và hàm mất mát MAE (`L1Loss`).
- `4. Training Utilities/`
  - `2_Human_Gender_CNN.ipynb`: Áp dụng `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau` và `TensorBoard` (`SummaryWriter`).
  - `3_Emotion_Reg_CNN.ipynb`: Áp dụng tăng cường dữ liệu (`torchvision.transforms`) kết hợp `EarlyStopping`.
- `5. Others/`
  - `1_segnet.ipynb`: Phân đoạn ngữ nghĩa ảnh độ sâu bàn tay (Kinect) bằng kiến trúc SegNet Encoder-Decoder.
  - `2_obj_detection.ipynb`: Phát hiện xe ô tô bằng mạng tích chập hoàn toàn (FCN) và bản đồ nhiệt (heatmap).

## 3. Cách chạy
```bash
jupyter notebook
```
Mở từng file `.ipynb` và chọn `Cell > Run All`. Đối với các bài toán dùng dữ liệu ngoài (`2_Human_Gender_CNN`, `3_Emotion_Reg_CNN`, `1_segnet`, `2_obj_detection`), cần giải nén hoặc đặt tập dữ liệu vào đúng đường dẫn như ghi chú trong notebook.
