# Báo cáo Day 17 — Neural Network Architectures

**Các lượt phân loại:** MNIST, 55.000 ảnh train và 5.000 validation; mọi lượt dùng cùng `n_train`. **Thiết bị:** CPU, PyTorch 2.15.0. Accuracy dưới đây ghi theo phần trăm; các độ lệch chuẩn là độ lệch chuẩn mẫu giữa ba seed. Diffusion dùng cấu hình riêng 20.000 ảnh train.

## 1. MLP và CNN

| Model | Tham số | `val_acc` qua seed 0–2 |
|---|---:|---:|
| `raw_mlp` / `default` | 50.890 | 95,23% ± 0,41% |
| `cnn` / `w8-flatten` | 9.098 | 98,09% ± 0,16% |

CNN đạt validation accuracy cao hơn với ít hơn khoảng 5,6 lần tham số. Conv dùng cùng một kernel ở mọi vị trí ảnh (weight sharing), nên học đặc trưng cục bộ như nét và cạnh mà không cần một bộ trọng số riêng cho từng vị trí; MLP nối phẳng pixel và học trọng số theo từng vị trí đầu vào.

## 2. Xáo pixel cố định ở seed 0

| Model | `val_acc` ảnh gốc | `val_acc` ảnh xáo | Chênh lệch |
|---|---:|---:|---:|
| `raw_mlp` | 94,82% | 95,28% | +0,46 điểm % |
| `cnn` | 98,20% | 94,52% | −3,68 điểm % |

Hoán vị cố định áp dụng giống nhau cho train, validation và test nên MLP vẫn có thể học ánh xạ từ từng vị trí mới; ở lượt này độ chính xác gần như không giảm. CNN dựa vào các pixel kề nhau để phát hiện đặc trưng dùng chung. Xáo vị trí phá vỡ quan hệ lân cận đó, làm giảm accuracy rõ rệt dù cùng một phép hoán vị được dùng nhất quán.

## 3. Thử nghiệm thay đổi riêng lẻ ở seed 0

| Model | Config | `val_acc` | `val_shift4` | Tham số | `p95_ms` | `train_s` |
|---|---|---:|---:|---:|---:|---:|
| CNN | `w8-flatten` (gốc) | 98,20% | 61,26% | 9.098 | 1,284 | 59,0 |
| CNN | `w8-flatten-aug2` | 98,00% | **89,96%** | 9.098 | 0,771 | 48,6 |
| CNN | `w8-flatten-bn` | 98,16% | 63,86% | 9.146 | 0,916 | 62,0 |
| LSTM | `default` | 96,82% | 47,62% | 24.714 | 1,045 | 11,7 |

Ngưỡng được xác định từ CNN gốc seed 0: `val_acc ≥ 98,20% − 0,50 điểm % = 97,70%`. Augmentation đạt 98,00% nên đủ điều kiện và cho `val_shift4` cao nhất. BatchNorm cũng đạt ngưỡng nhưng cải thiện chịu dịch ít hơn; LSTM là kiến trúc khác CNN nhưng không đạt ngưỡng. Augmentation dịch ảnh train ngẫu nhiên tối đa hai pixel, giúp model thấy nhiều vị trí chữ số hơn. Kết quả latency đo trên CPU và có thể dao động giữa các lượt.

## 4. Cấu hình đề xuất và kiểm tra qua ba seed

Chọn **`cnn`, config `w8-flatten-aug2`** theo `val_shift4` sau khi lọc bằng `val_acc` (không dùng test để chọn). Các giá trị là trung bình ± độ lệch chuẩn mẫu:

| Model / config | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` test | `shift4_acc` test |
|---|---:|---:|---:|---:|---:|
| CNN gốc / `w8-flatten` | 98,09% ± 0,16% | 60,55% ± 1,12% | 98,48% ± 0,10% | 95,30% ± 0,68% | 63,06% ± 1,25% |
| CNN chọn / `w8-flatten-aug2` | 97,95% ± 0,05% | 90,03% ± 0,23% | 98,50% ± 0,13% | 97,72% ± 0,05% | 91,51% ± 0,31% |

Augmentation giữ test accuracy tương đương CNN gốc và tăng đáng kể độ chính xác trên ảnh dịch; đánh đổi là huấn luyện lâu hơn trung bình trong các lượt này (120,6 giây so với 54,5 giây) và thêm giả định rằng dịch chuyển nhỏ là biến thiên quan trọng. Rủi ro thực tế: kết quả không đảm bảo cho biến dạng khác như xoay, che khuất hoặc ảnh ngoài phân phối MNIST.

## Bonus: diffusion

Phần diffusion tùy chọn được kiểm tra bằng `tests/test_extra.py`. TinyUNet (349.633 tham số) được train 3 epoch trên 20.000 ảnh, mất 631,0 giây. Với cùng sampler, seed và batch 64, thời gian lấy mẫu là 40,53 giây ở 200 calls, 5,12 giây ở 20 calls và 1,03 giây ở 5 calls. Ảnh 200/20 calls nhìn rõ hình chữ số hơn; ở 5 calls, nhiễu và nét chưa rõ hơn. Ảnh và số đo được lưu thành `samples_200.png`, `samples_20.png`, `samples_5.png` và `diffusion.csv`.
