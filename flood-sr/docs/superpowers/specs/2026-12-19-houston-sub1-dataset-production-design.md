# Thiết kế: dataset D-Flow FM Houston sub1 cho flood-sr, chạy trên production

Ngày: 2026-12-19. Tác giả: orchestrator (Claude Opus 5.5) + co-planner (GPT 6.3 Astra).
Nguồn khảo sát: `flood-sr/.audit/prod/opus-recon-findings.md`, `flood-sr/.audit/prod/astra-recon-findings.md` (không commit).

## 1. Mục tiêu

Tạo bộ dữ liệu cặp HR/LR thật (hai mô phỏng D-Flow FM độc lập: lưới mịn và lưới thô gấp 4) cho vùng sub1 của White Oak Bayou, Houston. Sau đó train và đánh giá ResUNet, EDSR, RCAN của `flood-sr` trên máy production `homeserver`. Máy Windows/WSL hiện tại chỉ dùng để dev và test.

## 2. Quyết định đã chốt với người dùng

| Chủ đề | Quyết định |
|---|---|
| Vùng tính | sub1 trước (676k ô lưới mịn). Mở rộng ra toàn lưu vực sẽ quyết định sau khi có kết quả SR. |
| Cặp lưới | Lưới mịn giữ kích thước hiện tại (AOI: đường 4 m, ô phố 16 m). Lưới thô nhân kích thước ô với 4 (đường 16 m, ô phố 64 m). Raster: `dx_hr = 4 m`, `scale = 4`, nên `dx_lr = 16 m`. |
| Mưa | Chuỗi thời gian đều trên toàn sub1: trung bình MRMS 1 giờ trên đa giác sub1. Hai lưới dùng cùng một chuỗi. |
| Số trận | Tối đa 50 trận mưa lớn và cực hạn. Thời gian mô phỏng tính từ lúc bắt đầu mưa đến lúc hết mưa, tối đa 3 giờ. |
| Chia dữ liệu | Chia theo trận, phân tầng theo cường độ: 30 train / 12 val / 8 test (test tách ra từ 20 trận "validation" 40%, không dùng cho early stopping). |
| Nhám, thấm 2D | Phân loại land use từ `LandbaseAndRoads.gpkg:parcels_landuse` và `OSM_Roads.gpkg:roads`. Manning: đường 0,016, nhà ở 0,08, thương mại 0,05, đất trống 0,05. Thấm theo mô hình constant capacity (`InfiltrationModel=2`): bề mặt không thấm có capacity 0, phần thấm được dùng giá trị của nhóm đất D (1–4 mm/h), nhân với tỉ lệ thấm được của từng loại đất. Mọi giá trị nằm trong một file YAML và được ghi là chưa hiệu chỉnh. |
| Bước thời gian | `dtUser = dtMax = 900 s`, `MapInterval = 900 s`. Bước tính thực tế do `AutoTimestep` và CFL quyết định. |
| Partition | 20 rank. Mỗi lưới partition một lần thành template, mỗi trận chỉ thay file mưa và mốc thời gian, không partition lại. |
| Lưu trữ | Mô hình và output mô phỏng nằm trong thư mục dataset `houston/houston_white_oak_bayou/` trên host. Dataset SR đã prepare nằm trong repo `flood-sr`, ở `flood-sr/data/` (gitignore). |
| CI/CD | GitHub Actions: CI chạy test CPU trên GitHub, CD qua self-hosted runner trên `homeserver`. Repo chuyển sang private. Người dùng tạo runner token. |
| Env | `delft3d_dhydamo` và `HyDAMOAdapter` dùng `hydrolib_env`. `flood-sr` dùng conda env `flood-sr` (torch 2.14.1+cu126, có sm_70). |

## 3. Hạ tầng production (đã đo)

- CPU EPYC 7K62 48 nhân / 96 luồng, RAM 62 GB, không có swap. GPU Tesla V100-SXM2 16 GB (sm_70; bf16 chỉ là giả lập, nên phải dùng fp16).
- Đĩa `/` còn trống 76 GB (sau khi người dùng dọn).
- D-Flow FM build từ source ở `~/Documents/workspace/github/Delft3D/build_fm-suite_release/install/bin`. Chạy trực tiếp trên host thì gặp lỗi glibc, nên chạy trong container `delft3d-third-party-libs:oneapi-2024-ifx-release` theo `houston/SIMULATION_FIXES.md`.
- Ước tính: một trận 3 giờ trên lưới mịn sub1 chạy 16 rank mất khoảng 2,5–4 giờ thật. Lưới thô rẻ hơn rất nhiều. Tổng 50 × 2 mô phỏng khoảng 5,5–8,7 ngày nếu chạy nối tiếp, khoảng 3–5 ngày nếu chạy 2 job song song (mỗi job 20 nhân vật lý, pin CPU riêng).
- Dung lượng: map chỉ giữ độ sâu, khoảng 12 GB cho sub1 × 50 cặp, chưa nén. Raster đã prepare chỉ vài GB.

## 4. Bố cục thư mục trên host

```
~/Documents/workspace/github/
  delft3d_dhydamo/                       branch sr-dataset (code)
    houston/houston_white_oak_bayou/     = D (dữ liệu, không nằm trong git)
      output/                            DAMO 2.2 (HyDAMOAdapter) + hậu xử lý
      submodels/sub1/                    ROI sub1 (split_wob_submodels)
      sr/                                toàn bộ chiến dịch SR
        landuse_params.yaml              bảng hệ số nhám/thấm (bản sao từ repo)
        fields/{fine,coarse}/            *.xyz nhám, thấm cho từng lưới
        template/{fine,coarse}/          mô hình đã build và partition 20 rank (chỉ đọc)
        rain/events.yaml                 danh mục trận: thời gian, độ sâu, lớp cường độ, split
        rain/<event>.bc                  chuỗi mưa đều cho từng trận
        runs/{fine,coarse}/<event>/      thư mục làm việc: link tới template, MDU riêng, output/*_map.nc
        campaign_state.json              trạng thái từng run (pending/running/done/failed)
  flood-sr/flood-sr/
    configs/data/houston_sub1.yaml       sinh tự động từ events.yaml + runs/
    data/houston_sub1/                   output của prepare (gitignore)
```

## 5. Các giai đoạn và cổng kiểm tra

Mỗi giai đoạn chỉ bắt đầu khi giai đoạn trước qua cổng kiểm tra. Mọi script phải idempotent (chạy lại thì cho cùng kết quả cuối, bỏ qua phần đã xong).

1. **Setup.** Đồng bộ code `delft3d_dhydamo` (commit các thay đổi local chưa commit vào branch `sr-dataset`, push, host checkout). Cài `triangle` vào `hydrolib_env`. Smoke test container D-Flow FM. Khôi phục `output/{build.json,source.yaml}`.
   *Cổng:* `import triangle` chạy được; container chạy được ví dụ `01_dflowfm_sequential`.
2. **DAMO 2.2.** HyDAMOAdapter `python -m src run rules.prod.yaml` (sửa đường dẫn DEM), rồi chạy các script hậu xử lý theo `preprocessing.md`. Sau đó `split_wob_submodels` chỉ cho sub1.
   *Cổng:* mọi rule báo thành công; `template.gpkg` của sub1 có đủ các lớp; số nhánh và cống tương đương lần build cũ.
3. **Cặp lưới.** Thêm tuỳ chọn `--size-scale` vào `build_triangular_mesh.py` để nhân kích thước ô ngoài kênh. Build sub1 với hệ số 1 và 4.
   *Cổng:* tỉ lệ trung vị căn diện tích ô trong AOI, thô/mịn, nằm trong 4 ± 0,6; lưới đạt orthogonality; không có lỗ ở kênh.
4. **Nhám và thấm.** Script mới `tool/scripts/landuse_fields.py`: phân loại tâm ô theo thửa đất và đường đệm OSM, vùng trống coi là đất trống; ghi file XYZ cho từng lưới, thêm block `[Parameter]` vào `fieldFile.ini`, đặt `[grw] InfiltrationModel=2`. Hệ số lấy từ `houston/landuse_params.yaml`.
   *Cổng:* ≥ 99% số ô được gán lớp (tính cả các ô gán mặc định "đất trống"). Báo cáo riêng tỉ lệ khớp trực tiếp với thửa đất: lần đo local được 91,33%, phần còn lại do đường OSM và mặc định bù. Kiểm tra thấm bằng một mô hình chẩn đoán riêng: lưới thô 2D, đáy phẳng, biên đóng, xung mưa 900 s, so với mô hình đối chứng có capacity 0. Lượng thấm đo được phải khớp tính tay trong 5%.
5. **Build và partition template.** `build_wob_submodel_model.py` cho từng lưới; map chỉ ghi độ sâu (cấu hình theo §8 của findings của Astra); `partition_wob_submodel.py --ndomains 20`.
   *Cổng:* 20 MDU, mỗi MDU trỏ tới net riêng của nó; chạy thử 1 trận trên lưới mịn để đo RAM đỉnh và thời gian, rồi quyết định chạy 1 hay 2 job song song.
6. **Danh mục trận mưa.** Tải Stage IV **1 giờ** từ kho IEM (`mesonet.agron.iastate.edu/archive/data/YYYY/MM/DD/stage4/ST4.YYYYMMDDHH.01h.grib`) cho giai đoạn 2020-10 → 2026-10, xử lý dạng luồng và chỉ giữ chuỗi trung bình theo tháng. Không dùng các file tar NOAA đang có trên máy: review xác nhận đó là tổng mưa 24 giờ. Giờ thiếu dữ liệu phải được đánh dấu riêng, không coi là giờ khô. Tính chuỗi trung bình theo giờ trên đa giác sub1 và tách trận: trận là chuỗi giờ có mưa, ngăn cách bởi ít nhất 6 giờ khô. Chọn các trận có thời lượng ≤ 3 giờ, xếp hạng theo tổng lượng mưa và cường độ giờ lớn nhất. Chỉ tải MRMS cho các trận đã chọn và ghi chuỗi mưa từ MRMS; trận nào MRMS trống thì dùng Stage IV. Nếu không đủ 50 trận thật thì bổ sung bằng mưa thiết kế NOAA Atlas 14 (1–3 giờ, chu kỳ 10–500 năm), đánh dấu `synthetic: true`. Gán split theo phân tầng.
   *Cổng:* `events.yaml` có đúng số trận; tổng lượng mưa trong file `.bc` khớp chuỗi nguồn; không trận nào dài quá 3 giờ.
7. **Chiến dịch mô phỏng.** `tool/scripts/sr_campaign.py`: với mỗi trận × mỗi lưới, tạo thư mục run (link tới template, MDU riêng: `RefDate` = ngày UTC bắt đầu, `TStart` = số giây tính từ nửa đêm, `TStop = TStart + thời lượng`, đồng bộ trên cả 20 MDU), chạy 20 rank trong container, có watchdog phát hiện rank bị treo, ghi trạng thái, cho phép chạy lại. Chạy lưới thô trước để phát hiện lỗi sớm.
   *Cổng mỗi run:* đủ 20 file map; số mốc thời gian = thời lượng / 900 + 1; độ sâu hữu hạn; không có rank nào lỗi.
8. **Prepare dataset SR.** Script sinh `configs/data/houston_sub1.yaml` từ `events.yaml` và các run `done`. `python main.py prepare data=houston_sub1` ghi vào `flood-sr/data/houston_sub1`.
   *Cổng:* manifest có 3 split; `depth_scale` hợp lý; xem hình mẫu HR/LR của 3 trận.
9. **Train và đánh giá.** Train ResUNet, EDSR, RCAN trên V100 với AMP fp16. Đánh giá trên `val` và `test` (so với baseline bicubic). Báo cáo một bảng theo kiểu Bảng 1 của bài báo.

## 6. Thay đổi trong `flood-sr`

- Chọn kiểu AMP: chỉ dùng bf16 khi GPU hỗ trợ bf16 thật (compute capability ≥ 8.0), còn lại dùng fp16 + GradScaler. Có key cấu hình `system.amp_dtype: auto|bf16|fp16`.
- Thêm `data/` vào `.gitignore`. Thêm `configs/data/houston_sub1.yaml` (sinh tự động, có commit) và script `scripts/make_dflowfm_config.py`.
- Hướng dẫn đánh giá split `test` (`validate split=test`) trong README.
- Config cho V100: batch size và `num_workers` để qua dòng lệnh, không hard code.

## 7. CI/CD

- `.github/workflows/ci.yml`: chạy trên push và pull_request, `ubuntu-latest`, torch CPU, lệnh `pytest -o addopts= -q` trong `flood-sr/`.
- `.github/workflows/deploy.yml`: chỉ chạy khi push lên `main` (không bao giờ chạy cho `pull_request`), `runs-on: [self-hosted, homeserver]`. Các bước: cập nhật checkout ở `~/Documents/workspace/github/flood-sr` (fetch + reset về đúng commit), cập nhật env `flood-sr` khi `requirements.txt` thay đổi, chạy smoke test CUDA và một tập test nhanh.
- `scripts/install_runner.sh`: cài runner dưới user `quanh` thành service (user chạy, cần token).
- Việc người dùng phải làm: chuyển repo sang private, tạo runner registration token, chạy script cài đặt (hoặc cấp token để orchestrator chạy).

## 8. Quy trình làm việc

- Co-planner (GPT 6.3 Astra High): review spec này, viết plan chi tiết cho phần thủy lực (giai đoạn 1–7), review mọi thay đổi trong `delft3d_dhydamo`.
- Orchestrator (Claude Opus 5.5 High): viết plan cho phần `flood-sr` và CI/CD (giai đoạn 8–9), điều phối dev/tester, commit sau khi tester và orchestrator duyệt.
- Dev: GPT 6.2 Sol High, Gemini Neon 4 Medium, Sonnet 5.5 High. Tester: GPT 6.2 Sol High, Gemini Neon 4 High.
- Code `delft3d_dhydamo`: dev trên worktree local, branch `sr-dataset`, push lên origin; host pull. Dữ liệu thì không commit.
- Comment trong code: tối thiểu, 1 dòng, tiếng Anh.
- Mọi chạy dài trên host (build, mô phỏng, train) chạy bằng `nohup`/`tmux` kèm log, không giữ phiên ssh.

## 9. Rủi ro

- sub1 là ROI bị cắt: sông bị cắt dùng outfall tự do, ống bị cắt thì đóng. Độ sâu gần biên ROI kém tin cậy, nên dùng `bbox` trong để prepare.
- Mưa giờ không tái hiện được đỉnh mưa 15 phút. Bắt đầu từ trạng thái khô và dừng đúng lúc hết mưa nên có thể bỏ sót ngập muộn. Các giả định này được ghi vào metadata của dataset.
- Hệ số nhám và thấm chưa hiệu chỉnh.
- RAM: 2 job × 20 rank chưa được đo. Phải chạy thử trước.
