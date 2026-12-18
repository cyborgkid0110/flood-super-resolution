# Thiết kế: Pipeline Super-Resolution cho bản đồ ngập (PyTorch)

Ngày: 2026-12-18
Nguồn tham chiếu: Choi et al. (2025), *Comparative Evaluation of Deep Learning-Based Super-Resolution Models for Urban Flood Mapping*, J. Flood Risk Management 18:e70144; repo gốc (TensorFlow/Keras, notebook) tại `G:\workspace\github\Deep-Learning-Based-Super-Resolution-Model-for-Urban-Flood-Mapping`.

## 1. Mục đích và lý do

Bài báo cho thấy có thể chạy mô phỏng thủy lực ở lưới thô (4 m / 8 m) rồi dùng mô hình CNN super-resolution (ResUNet, EDSR, RCAN) để tái tạo bản đồ độ sâu ngập ở lưới mịn (1 m). Cách này nhanh hơn nhiều so với chạy trực tiếp lưới mịn (giảm 75–86% thời gian). Code gốc là notebook TensorFlow, hard-code đường dẫn, chỉ làm việc với ảnh PNG tô màu.

Người dùng cần:

- Một codebase PyTorch dạng script, module hóa. Dữ liệu, model, train/validation, metric và I/O độc lập với nhau, để đổi model hoặc định dạng vào/ra mà không phải sửa phần khác.
- Áp dụng được cho kết quả mô phỏng D-Flow FM (Delft3D FM) dạng `.nc`, có chiều không gian và thời gian, chạy song song MPI (nhiều partition) hoặc chạy đơn (một file).
- Tái lập được thí nghiệm của bài báo trên bộ PNG có sẵn để kiểm chứng.
- Chạy trong WSL.

## 2. Mục tiêu, ngoài phạm vi, điều không được để xảy ra

**Mục tiêu**

1. Ba model ResUNet, EDSR, RCAN viết bằng PyTorch theo mô tả trong bài báo; siêu tham số đặt qua config.
2. Hai nguồn dữ liệu dùng chung một giao diện Dataset:
   - (a) cặp PNG của bài báo;
   - (b) cặp mô phỏng D-Flow FM `.nc` (lưới thô / lưới mịn) đã chuyển về lưới đều.
3. Tỉ lệ phóng tùy ý (x2, x3, x4, x6, x8…). Tự nhận diện tỉ lệ từ dữ liệu và kiểm tra tương thích với model trước khi train/infer; báo lỗi rõ ràng nếu không khớp.
4. Một `main.py` chung với các lệnh con: `prepare`, `train`, `validate`, `infer`.
5. Config YAML tách riêng: một file base cho pipeline, mỗi model một file, mỗi nguồn dữ liệu một file. Không hard-code đường dẫn hay siêu tham số trong code.
6. Infer trên toàn miền cho mọi bước thời gian, ghi ra `.nc` lưới đều đầy đủ chiều thời gian, kể cả khi **chỉ có** mô phỏng lưới thô (trường hợp dùng thực tế).
7. Metric như bài báo: PSNR, SSIM, RMSE (m), CSI, recall theo 3 cấp ngập; so với baseline nội suy bicubic từ LR.
8. Chạy được trên GPU RTX 500 Ada 4 GB trong WSL (AMP, batch nhỏ).

**Ngoài phạm vi (giai đoạn này)**

- Model không gian–thời gian, tức nhận chuỗi nhiều bước thời gian (3D CNN, ConvLSTM). Dataset phải để ngỏ khả năng thêm sau (xem §6.4), nhưng chưa làm.
- GAN/diffusion, loss vật lý, vận tốc, mạng cống 1D.
- Multi-GPU / phân tán.
- Tái lập đúng từng con số của bài báo: repo không có dữ liệu 8× và không cho biết khoảng độ sâu ứng với thang màu PNG.
- Chạy mô phỏng D-Flow FM (pipeline chỉ đọc kết quả đã có).

**Điều không được để xảy ra (dù code vẫn "chạy")**

- HR và LR lệch nhau về không gian hoặc thời gian mà không bị phát hiện. Ví dụ: tỉ lệ sai, gốc toạ độ khác, bước thời gian không khớp.
- Model hoặc trainer chứa logic riêng của định dạng file (PNG/NetCDF/D-Flow FM).
- Train trên ảnh màu khi đã có độ sâu thật từ `.nc`.
- Ô "ma" (ghost cells) ở biên partition MPI bị đếm hai lần hoặc gây đường nối trên raster.
- Vùng ngoài miền tính toán bị coi như "khô" (độ sâu 0) trong loss và metric.

## 3. Ràng buộc

- **Môi trường:** WSL2 Ubuntu, Python 3.12.3. Hiện chưa có `torch`, `netCDF4`, `xarray`; kế hoạch phải gồm bước tạo virtualenv và cài PyTorch bản CUDA.
- **GPU:** NVIDIA RTX 500 Ada Laptop, 4 GB VRAM. Cấu hình gốc của bài báo (F=128, RCAN G=10, batch 16) gần như chắc chắn không vừa. Bắt buộc có AMP và batch nhỏ, kèm thông báo gợi ý khi hết bộ nhớ.
- **Ổ đĩa:** dữ liệu trên `G:` được WSL truy cập qua `/mnt/g`, đọc chậm. Thư mục dữ liệu đã chuẩn bị (`prepared_dir`) phải cấu hình được để đặt trên ổ ext4 của WSL (vd. `~/data/flood-sr`).
- **Định dạng D-Flow FM:** `*_map.nc` dạng UGRID, lưới phi cấu trúc. Biến độ sâu mặc định là `mesh2d_waterdepth(time, mesh2d_nFaces)`. Khi chạy MPI, mỗi partition là một file `<name>_NNNN_map.nc` và có ô chồng lấn với partition bên cạnh.

## 4. Các phương án đã cân nhắc

| | Mô tả | Ưu | Nhược |
|---|---|---|---|
| **A (đã chọn)** | Chuyển đổi 2 bước: `prepare` ghép partition và chuyển UGRID sang lưới đều, lưu thành `grid.nc` chuẩn; Dataset chỉ đọc định dạng chuẩn này | Chuyển đổi tốn kém chỉ chạy một lần; thêm nguồn mới (SWMM, HEC-RAS, GeoTIFF) chỉ cần thêm bộ chuyển đổi; HR/LR căn chỉnh và kiểm tra chính xác | Tốn thêm dung lượng đĩa |
| B | Dataset đọc UGRID và chuyển sang lưới đều mỗi lần lấy mẫu | Không có file trung gian | Chậm, dễ làm nghẽn GPU; Dataset gắn chặt với D-Flow FM |
| C | Chuyển hết ra `.npy`/`.zarr` theo từng ô cắt | Train nhanh nhất | Mất toạ độ và chiều thời gian; ghép lại `.nc` khó |

Người dùng chọn **A**.

## 5. Kiến trúc tổng thể

```
flood-sr/
├── main.py                      # CLI: prepare | train | validate | infer
├── configs/
│   ├── base.yaml                # pipeline: đường dẫn, train, eval, infer, hệ thống
│   ├── model/
│   │   ├── resunet.yaml
│   │   ├── edsr.yaml
│   │   └── rcan.yaml
│   └── data/
│       ├── portland_png.yaml    # bộ PNG của bài báo
│       └── dflowfm_example.yaml # mẫu cho cặp mô phỏng D-Flow FM
├── floodsr/
│   ├── config.py                # nạp và gộp YAML (base + model + data + override CLI)
│   ├── registry.py              # đăng ký model / data source theo tên
│   ├── io/
│   │   ├── dflowfm.py           # mở map.nc (1 file / nhiều partition), ghép, chọn biến
│   │   ├── rasterize.py         # UGRID → lưới đều theo lưới đích cho trước
│   │   ├── gridnc.py            # đọc/ghi định dạng chuẩn grid.nc
│   │   └── png.py               # đọc/ghi PNG; tùy chọn đổi màu turbo ↔ độ sâu
│   ├── data/
│   │   ├── prepare.py           # điều phối bước prepare cho từng nguồn
│   │   ├── manifest.py          # danh sách cặp và chia train/val/test
│   │   ├── datasets.py          # PngPairDataset, GridPairDataset → cùng kiểu mẫu
│   │   ├── sampling.py          # chọn (t, ô cắt), lọc ô theo tỉ lệ ướt/hợp lệ
│   │   ├── transforms.py        # chuẩn hóa / giải chuẩn hóa
│   │   └── scale.py             # suy ra tỉ lệ, kiểm tra tương thích
│   ├── models/
│   │   ├── base.py              # lớp cơ sở SRModel: in/out channels, supported_scale()
│   │   ├── common.py            # Upsampler (pixel shuffle ×2/×3), ResBlock, ChannelAttention
│   │   ├── resunet.py
│   │   ├── edsr.py
│   │   └── rcan.py
│   ├── engine/
│   │   ├── trainer.py           # vòng train: AMP, lịch LR, early stopping, checkpoint
│   │   ├── evaluator.py         # validate trên tập val/test, baseline bicubic
│   │   └── inference.py         # infer toàn miền theo ô có chồng lấn + trộn biên
│   ├── losses.py                # L1 có mask
│   ├── metrics.py               # PSNR, SSIM, RMSE, CSI, recall theo cấp ngập
│   └── utils/                   # seed, logging, thư mục run, vẽ hình
├── tests/                       # pytest với dữ liệu tổng hợp nhỏ
├── scripts/setup_wsl.sh         # tạo venv, cài torch CUDA và thư viện
├── requirements.txt
└── README.md
```

**Quy tắc phụ thuộc (bắt buộc):**

- `models/` không import gì từ `io/` hay `data/`. Model chỉ biết tensor `(B, C, H, W)`.
- `engine/` chỉ biết giao diện Dataset (§6.3), giao diện model (§7.1) và config.
- `io/` không import `torch`.
- Model và data source được tạo qua `registry` theo tên trong config. Thêm model mới = thêm 1 file Python + 1 file YAML, không sửa trainer.

## 6. Dữ liệu

### 6.1 Định dạng chuẩn `grid.nc`

Một file cho mỗi (mô phỏng, độ phân giải), do `prepare` tạo ra:

- Chiều: `time`, `y`, `x`.
- Biến dữ liệu: mỗi biến vật lý được chọn là một kênh. Mặc định chỉ có `depth` (float32, m), kiểu `(time, y, x)`. Giá trị `NaN` nghĩa là ngoài miền tính toán (không phải ô khô).
- Toạ độ: `x`, `y` là tâm ô (đơn vị của CRS); `time` là datetime.
- Thuộc tính: `dx`, `dy`, `crs` (lấy từ file gốc nếu có), `source` (đường dẫn file gốc), `variable_map` (tên biến gốc → tên chuẩn), `rasterize_method`.

### 6.2 Bước `prepare`

**Nguồn D-Flow FM** (`configs/data/dflowfm_*.yaml`). Mỗi *sự kiện* (event) khai báo:

- Đường dẫn kết quả lưới mịn (HR) và lưới thô (LR). Mỗi đường dẫn có thể là một file, một thư mục, hoặc một glob.
- `dx_hr` (m) và `scale`, hoặc `dx_lr`. Nếu cho cả hai thì phải nhất quán.
- Biến cần lấy (mặc định `mesh2d_waterdepth`) và vùng bao (bbox) hoặc polygon mask (tùy chọn).

Các bước xử lý:

1. **Tự nhận diện partition:** nếu đường dẫn khớp nhiều file `*_NNNN_map.nc` thì ghép bằng `xugrid` (`open_mfdataset` + `merge_partitions`, loại ô "ma" theo thông tin domain của từng partition). Nếu chỉ có một file thì mở trực tiếp.
2. **Khớp thời gian:** lấy giao các mốc thời gian của HR và LR, với dung sai cấu hình được. Không có mốc chung thì báo lỗi. Tùy chọn `time_stride`, `time_range`, `drop_initial_dry`.
3. **Xác định lưới đích chung:**
   - Vùng bao lấy theo config, hoặc giao vùng bao của hai mô phỏng.
   - Gốc toạ độ được làm tròn về bội số của `dx_lr`.
   - Kích thước miền được cắt về bội số của `dx_lr`.
   - Lưới HR có bước `dx_hr`, lưới LR có bước `dx_lr = scale × dx_hr`, cùng gốc toạ độ, để ô LR `(i, j)` phủ đúng khối `scale × scale` ô HR.
4. **Chuyển sang lưới đều:** gán giá trị của ô UGRID chứa tâm ô raster (`xugrid` `rasterize_like`). Ô raster không thuộc ô UGRID nào thì gán `NaN`.
5. **Kiểm tra sanity, cảnh báo nếu:** kích thước ô lưới phi cấu trúc khác `dx` cấu hình quá nhiều; tỉ lệ `NaN` lệch nhau giữa HR và LR; độ sâu âm. Độ sâu âm được kẹp về 0.
6. **Ghi kết quả:** `prepared_dir/<event>/hr.nc`, `prepared_dir/<event>/lr.nc`, và cập nhật `manifest.yaml`.
   - Xử lý và ghi lần lượt từng bước thời gian (không nạp toàn bộ chuỗi thời gian vào RAM), vì lưới 1 m cho cả đô thị có thể tới hàng chục triệu ô.
   - Nén zlib, chunk theo `(1, tile, tile)`, để Dataset đọc lười từng `(t, ô cắt)`.

**Nguồn PNG của bài báo** (`configs/data/portland_png.yaml`):

- Đọc thư mục `x1/` (HR) và `x4/` (LR, hoặc thư mục bất kỳ), ghép cặp theo tên file. Các file chỉ có ở một bên được bỏ qua và liệt kê ra (hiện có 89 file thừa ở `x4/`).
- Chia train/val ngẫu nhiên theo seed, mặc định 700/300 như bài báo. Kết quả ghi vào `manifest.yaml`.
- Không chuyển sang `grid.nc`: ảnh được đọc trực tiếp ở dạng RGB `[0, 1]`, 3 kênh, như code gốc.
- Tùy chọn `colormap: {name: turbo, vmin, vmax}`: nếu khai báo thì đổi màu ngược về độ sâu (1 kênh, mét), để tính RMSE/CSI theo mét. Mặc định tắt vì không biết `vmin`/`vmax`.

**Chia tập** (khai báo trong config data): `by_event` (khuyến nghị cho `.nc`, phản ánh kiểm định chéo sự kiện), `by_time`, hoặc `random` (cho PNG). Có thể có tập `test` riêng.

### 6.3 Giao diện Dataset (chung cho mọi nguồn)

Mỗi mẫu là một dict:

```python
{
  "lr":   Tensor[C, h, w],        # đã chuẩn hóa
  "hr":   Tensor[C, h*s, w*s],    # đã chuẩn hóa
  "mask": Tensor[1, h*s, w*s],    # 1 = ô hợp lệ (trong miền), 0 = NaN/ngoài miền
  "meta": {"event", "t_index", "y0", "x0", "scale", "source"}
}
```

Dataset có thêm các thuộc tính `channels`, `scale`, `variables`, `normalizer` (§6.5). `NaN` trong `lr`/`hr` được thay bằng 0 sau khi lấy mask.

### 6.4 Lấy mẫu `(t, ô cắt)`

- Một mẫu = (sự kiện, bước thời gian, vị trí ô cắt). Ô cắt LR có kích thước `patch_lr` (mặc định 64); ô HR tương ứng có kích thước `patch_lr × scale`, cắt ở toạ độ `scale × (y0, x0)`.
- Khi train: chọn ngẫu nhiên `t` và vị trí. `steps_per_epoch` cố định (mặc định 100 như bài báo).
- Lọc ô qua config: `min_valid_frac` (tỉ lệ ô trong miền tối thiểu) và `min_wet_frac` (tỉ lệ ô có độ sâu > ngưỡng). Mục đích là giảm mất cân bằng "khô nhiều, ngập ít" mà bài báo nêu.
- Khi validate: dùng lưới ô cố định, xác định (deterministic), để kết quả lặp lại được.
- Để mở rộng sang phương án (b) sau này: bộ lấy mẫu trả về chỉ số `t`, Dataset đọc `lr[t]`. Sau này chỉ cần thêm tùy chọn `temporal_window: k` để đọc `lr[t-k..t]` thành `C × k` kênh hoặc tensor 5D, không phải đổi cấu trúc thư mục hay `prepare`.

### 6.5 Chuẩn hóa

- **PNG:** chia 255 để đưa về `[0, 1]`, giống code gốc.
- **Độ sâu:** `depth / depth_scale` với `depth_scale` khai báo trong config data. Mặc định do `prepare` tính từ phân vị 99.9 của HR tập train và lưu vào `manifest.yaml`.
- Biến đổi phi tuyến (vd. `log1p`) là tùy chọn; người code quyết định có thêm hay không.
- Khi infer, đầu ra được giải chuẩn hóa và kẹp về ≥ 0 m.

## 7. Model

### 7.1 Giao diện chung (`SRModel`)

- Constructor nhận `in_channels`, `out_channels`, `scale` và các siêu tham số riêng của model.
- `@classmethod supported_scale(scale, **hparams) -> (bool, reason)`.
- `@classmethod input_multiple(**hparams) -> int`: kích thước LR phải chia hết cho số này. ResUNet = `2**D`; EDSR/RCAN = 1.
- `forward(lr) -> sr`: kích thước ra bằng kích thước vào × `scale`.

### 7.2 Ba kiến trúc (bám theo bài báo; các điểm lệch so với code gốc ghi rõ)

**EDSR** (Lim et al. 2017):

- Conv đầu → R ResBlock (conv–ReLU–conv, không có BatchNorm, cộng skip) → conv → skip toàn cục → Upsampler → conv ra.
- Siêu tham số: `F`, `R`, `res_scale` (mặc định 1.0 như code gốc).
- Lệch so với code gốc: khối upsampling của code gốc cố định ở 4×; ở đây Upsampler tự sinh theo tỉ lệ.

**RCAN** (Zhang et al. 2018):

- Conv đầu → G Residual Group. Mỗi group gồm B khối RCAB (conv–ReLU–conv–Channel Attention, cộng skip) + conv, rồi cộng skip của group.
- Sau các group: conv → skip toàn cục → Upsampler → conv ra.
- Siêu tham số: `F`, `G`, `B` (mặc định 5), `reduction` (mặc định 16).

**ResUNet** (Zhang, Li et al. 2018):

- Encoder D tầng. Mỗi tầng: conv–ReLU + residual block, rồi max-pool.
- Bottleneck, rồi decoder đối xứng: upsampling bilinear + nối skip + conv + residual block.
- Conv 1×1 → nội suy bilinear lên `scale` lần.
- Siêu tham số: `F`, `D`, `filter_growth`.
  - Mặc định `filter_growth = 1` (số filter không đổi qua các tầng), vì bài báo ghi khoảng 3,0 triệu tham số với F=128, D=4.
  - `filter_growth = 2` tái tạo code gốc (128 → 2048 filter), nhưng sẽ không vừa 4 GB.
- Lệch so với code gốc: code gốc không chuẩn hóa đầu vào; ở đây dùng chung bước chuẩn hóa §6.5 cho cả 3 model.

**Upsampler chung:** phân tích `scale` thành tích các thừa số 2 và 3. Mỗi thừa số `k` là một lớp conv(F → F·k²) + PixelShuffle(k).

| Model | Tỉ lệ hỗ trợ | Ví dụ |
|---|---|---|
| EDSR, RCAN | `scale = 2^a · 3^b` | x2, x3, x4, x6, x8, x9, x12 |
| ResUNet | mọi số nguyên ≥ 2 | |

**Siêu tham số mặc định** trong YAML là giá trị tối ưu của bài báo (F=128; ResUNet D=4; EDSR R=32; RCAN G=10, B=5). Mỗi file YAML ghi chú cấu hình nhỏ gợi ý cho GPU 4 GB, ví dụ F=64, RCAN G=5, EDSR R=16, batch 4. Người dùng ghi đè qua CLI.

### 7.3 Kiểm tra tương thích (`data/scale.py`)

Chạy trước `train`/`validate`/`infer`, dừng ngay với thông báo cụ thể nếu sai:

1. **Tỉ lệ của dữ liệu:**
   - PNG: `H_hr/H_lr` và `W_hr/W_lr` phải là số nguyên, bằng nhau, và giống nhau trên mọi cặp.
   - grid.nc: `dx_lr/dx_hr` (sai số tương đối ≤ 1e-6) và kích thước lưới khớp.
   - Không thống nhất trong toàn bộ dataset thì báo lỗi và liệt kê các cặp lệch.
2. **Tỉ lệ trong config `model.scale`:**
   - `auto`: lấy tỉ lệ từ dữ liệu.
   - Số cụ thể: phải bằng tỉ lệ của dữ liệu.
3. **Model hỗ trợ tỉ lệ đó** (`supported_scale`). Nếu không, gợi ý model hoặc tỉ lệ khác.
4. **Số kênh:** `in_channels`/`out_channels` (mặc định `auto`) khớp với số kênh của dataset.
5. **Kích thước ô:** `patch_lr` chia hết cho `input_multiple`. Khi infer, ô được pad cho chia hết.
6. **Khi infer hoặc validate bằng checkpoint:** `scale`, số kênh, các biến và tham số chuẩn hóa lưu trong checkpoint phải khớp với dữ liệu vào.

## 8. Train, validate, infer

### 8.1 Train (`engine/trainer.py`)

- Loss: L1 có mask (chỉ tính ô hợp lệ).
- Optimizer: Adam. Lịch LR piecewise: 1e-4 → 5e-5 sau 5000 bước, như bài báo; giá trị đặt trong `base.yaml`.
- `epochs` (mặc định 800) × `steps_per_epoch` (100). Validate cuối mỗi epoch.
- Early stopping theo `val_loss`, `patience` mặc định 20, bật/tắt được.
- AMP (bf16/fp16 tùy GPU hỗ trợ) bật mặc định. Tùy chọn gradient accumulation.
- Khi CUDA hết bộ nhớ: bắt lỗi và in gợi ý cụ thể (giảm `train.batch_size`, `data.patch_lr`, `model.F`…).
- Checkpoint `best.pt` và `last.pt`, có resume. Checkpoint lưu: trọng số, trạng thái optimizer/scheduler, config đã gộp, `scale`, `channels`, `variables`, tham số chuẩn hóa.
- Log ra `metrics.csv` và TensorBoard: loss, PSNR, SSIM, LR, thời gian mỗi epoch, tổng thời gian train (bài báo có báo cáo thời gian train).
- Mỗi lần chạy có thư mục riêng `runs/<YYYYmmdd-HHMM>_<model>_<data>_x<scale>[_<tag>]/`, chứa `config.yaml`, `checkpoints/`, `metrics.csv`, `tb/`, `figures/`.
- Seed cố định, cấu hình được.

### 8.2 Validate (`engine/evaluator.py`)

- Chạy trên tập val hoặc test theo manifest. Tính metric cho SR **và** cho baseline: LR phóng lên lưới HR bằng nội suy bicubic, như bài báo.
- Metric chỉ tính trên ô hợp lệ. Xuất `per_sample.csv`, `summary.csv` (trung bình, trung vị, độ lệch chuẩn) và hình so sánh HR / LR / SR / sai số tuyệt đối cho một số mẫu.

### 8.3 Metric (`metrics.py`)

- **PSNR:** trên giá trị đã chuẩn hóa, `data_range` lấy từ config (PNG: 1.0; độ sâu: `depth_scale`).
- **SSIM:** tính có mask (trung bình bản đồ SSIM trên ô hợp lệ), `data_range` như PSNR.
- **RMSE:** đơn vị m. Với PNG chỉ có khi đã bật đổi màu → độ sâu; nếu không thì báo theo đơn vị pixel đã chuẩn hóa và ghi rõ.
- **CSI:** `TP / (TP + FP + FN)`, ngưỡng ngập `wet_threshold` cấu hình được (mặc định 0.15 m; bài báo không nêu ngưỡng CSI).
- **Recall theo cấp ngập:** không ngập < 0.15 m, nhẹ 0.15–0.30 m, nặng > 0.30 m (ngưỡng cấu hình được), kèm ma trận nhầm lẫn.

### 8.4 Infer (`engine/inference.py`)

- Đầu vào: một `lr.nc` lưới đều (từ `prepare`), hoặc trực tiếp kết quả D-Flow FM lưới thô. Trường hợp sau gọi lại bước chuyển lưới của `prepare` với `dx_lr` từ checkpoint, nên **không cần** có HR.
- Chạy qua toàn miền, từng bước thời gian, theo ô có chồng lấn (`tile_lr`, `overlap` cấu hình được), trộn biên bằng cửa sổ trọng số để không lộ đường nối. Cách này vừa VRAM 4 GB.
- Mask HR:
  - Mặc định là mask LR phóng nearest: ô có `NaN` ở LR thì vùng HR tương ứng cũng là `NaN`.
  - Tùy chọn `infer.hr_mask`: một lưới mịn D-Flow FM (`*_net.nc`) hoặc một `grid.nc` mẫu. Nếu khai báo thì dùng mask đó, ví dụ để giữ lỗ toà nhà của lưới 1 m mà lưới thô không có. Có lưới mịn là đủ, không cần đã chạy mô phỏng mịn.
- Đầu ra: `sr.nc` lưới đều `(time, y, x)` ở bước `dx_hr`, giữ thuộc tính và CRS, thêm thuộc tính `model`, `checkpoint`, `scale`.
- PNG: infer từng ảnh, ghi ra PNG.
- Đưa kết quả về lưới UGRID mịn: ngoài phạm vi; để ngỏ làm sau.

## 9. Config

- `configs/base.yaml`:
  - `paths`: `raw_root`, `prepared_dir`, `runs_dir`;
  - `system`: `device`, `num_workers`, `seed`, `amp`;
  - `train`: `batch_size`, `epochs`, `steps_per_epoch`, `optimizer`, `lr_schedule`, `early_stopping`, `grad_accum`;
  - `eval`: `wet_threshold`, `depth_classes`, `save_figures`;
  - `infer`: `tile_lr`, `overlap`.
- `configs/model/<name>.yaml`: `name`, `scale: auto`, `in_channels: auto`, `out_channels: auto` và siêu tham số riêng của model.
- `configs/data/<name>.yaml`: `source: png | dflowfm`, các đường dẫn hoặc danh sách event, biến, `dx`/`scale`, cách chia tập, `patch_lr`, các thông số lọc ô, chuẩn hóa.
- Thứ tự gộp: `base` ← `model/<x>` ← `data/<y>` ← override từ CLI (`key.sub=value`).
- Thư viện: OmegaConf (gộp và đọc override dạng chấm). Không dùng Hydra.
- Ví dụ lệnh:
  - `python main.py train model=rcan data=portland_png train.batch_size=4 model.F=64`
  - `python main.py prepare data=dflowfm_example`
  - `python main.py validate ckpt=runs/.../best.pt`
  - `python main.py infer ckpt=runs/.../best.pt input=/path/to/LR_output_dir output=sr.nc`

## 10. Môi trường và kiểm thử

- `scripts/setup_wsl.sh`: tạo `.venv` (bằng `uv` nếu có, không thì `python3 -m venv`), cài `torch` bản CUDA khớp driver, rồi cài `numpy`, `xarray`, `netCDF4`, `xugrid`, `omegaconf`, `scikit-image`, `pillow`, `matplotlib`, `tqdm`, `tensorboard`, `pytest`.
- Kiểm thử (pytest, dữ liệu tổng hợp nhỏ, chạy được trên CPU):
  - Mỗi model ở x2/x3/x4/x6/x8 cho đúng kích thước đầu ra. Model từ chối tỉ lệ không hỗ trợ.
  - Kiểm tra tương thích bắt được: tỉ lệ không nguyên, tỉ lệ lệch giữa các cặp, sai số kênh, `patch_lr` không chia hết.
  - Tạo một lưới UGRID tổng hợp nhỏ, tách thành 2 partition có ô ma; sau khi ghép và chuyển lưới phải trùng với bản không tách.
  - HR/LR sau `prepare` căn chỉnh đúng: trung bình khối `scale × scale` của HR ≈ LR với dữ liệu tổng hợp.
  - Infer theo ô với chồng lấn cho kết quả bằng infer cả ảnh (sai số nhỏ) với một model xác định.
  - Metric trên các ví dụ biết trước đáp án.
- Thử nhanh trên GPU thật: train 2 epoch với cấu hình nhỏ trên bộ PNG, rồi `validate` và `infer` ra file.

### Quy ước code (người dùng yêu cầu)

- Comment tối thiểu: chỉ khi thật cần, 1 dòng, tiếng Anh, theo phong cách comment ngắn trong notebook gốc. Không docstring dài.
- Mỗi tính năng/nhóm tính năng chỉ commit khi tester và orchestrator đồng ý.

## 11. Để lại cho người code quyết định

- Chi tiết cửa sổ trộn khi infer theo ô.
- Định dạng log, cách vẽ hình.
- Biến đổi phi tuyến của độ sâu (`log1p`) có thêm hay không.
- Tối ưu I/O khi đọc `grid.nc` (cache trong RAM, mở lười, chunking).
- Cấu hình nhỏ cụ thể nào vừa 4 GB: đo trên máy, rồi ghi vào chú thích YAML và README.

## 12. Các quyết định (người dùng đã duyệt 2026-12-18)

- Vị trí project: thư mục `flood-sr/` trong repo của tác giả (`G:\workspace\github\Deep-Learning-Based-Super-Resolution-Model-for-Urban-Flood-Mapping\flood-sr`, WSL: `/mnt/g/workspace/github/Deep-Learning-Based-Super-Resolution-Model-for-Urban-Flood-Mapping/flood-sr`), nhánh git `flood-sr-pytorch`. Dữ liệu PNG lấy từ `../Input/crop-resize.zip`.
- Bám theo bài báo khi code gốc lệch: ResUNet `filter_growth = 1`, khối upsampling tổng quát, baseline bicubic.
- OmegaConf thay vì Hydra; vòng train PyTorch thuần.
- `xugrid` để ghép partition và chuyển lưới.
- Ngưỡng CSI mặc định 0.15 m.
- Bộ PNG đọc dạng RGB như code gốc; đổi màu → độ sâu là tùy chọn.
- `prepare` ghi từng bước thời gian, nén và chunk theo ô; infer có tùy chọn mask HR lấy từ lưới mịn.
