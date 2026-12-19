# Thiết kế: dataset D-Flow FM Houston sub1 cho flood-sr, chạy trên production

Ngày: 2026-12-19. Tác giả: orchestrator (Claude Opus 5.5) + co-planner (GPT 6.3 Astra).
Nguồn khảo sát: `flood-sr/.audit/prod/opus-recon-findings.md`, `flood-sr/.audit/prod/astra-recon-findings.md` (không commit).

**Trạng thái ngày 2026-12-19.** Các cổng 2–6 đã đạt. Chiến dịch bắt đầu lúc 13:17 UTC với `--jobs 2`, `cpu_sets` 0–19 và 20–39, chạy lưới thô trước rồi đến lưới mịn. Đã hoàn thành mã F1–F3. CI/CD chưa đi vào hoạt động vì repo vẫn công khai và runner chưa đăng ký.

## Nhật ký thay đổi và quyết định ngày 2026-12-19

- **Cổng 2–3.** DAMO đạt yêu cầu. Tỉ lệ kích thước ô ban đầu chỉ đạt 3,0. Người dùng chọn giữ mục tiêu 4× nên T6b thêm `--free-roads --scale-geometry` cho lưới thô. Lưới thô có 96.337 ô, lưới mịn có 676.456 ô. Tỉ lệ trung vị căn bậc hai diện tích ô (thô/mịn) đạt 3,661, tỉ lệ số ô (mịn/thô) là 7,02.
- **Cổng 4–5.** T10b đối chiếu từng ô trên bản đồ xung mưa với lưới theo chu trình đỉnh. Sai số tương đối của lượng thấm là 9,6 × 10⁻⁴. Kernel ghi `crossdeffile` hai lần. T16a loại khóa trùng cùng giá trị trong MDU từng rank và báo lỗi nếu giá trị khác nhau. Kết quả chạy thử ở §3.
- **Nguồn mưa (T11b, T12b).** IEM Stage IV quá chậm để lập toàn bộ danh mục nên chỉ dùng dự phòng. PFDS chuyển sang `/cgi-bin/new/`. Máy chủ thiếu chứng chỉ trung gian của NOAA nên nhập bảng Atlas 14 bằng `sr_events atlas14 --export <tệp.csv>`.
- **Cổng 6 (T12c).** Trong 6 năm MRMS, có 359 trận kéo dài ≤ 3 giờ và đủ thời gian khô để tách trận, trong đó chỉ có 16 trận mưa lớn và 5 trận cực hạn. Đã loại 106 trận mưa lớn hoặc cực hạn dài hơn 3 giờ. Người dùng chọn `rain.min_class: heavy` và dùng đủ 18 trận thiết kế. Hai mã loại là `below_min_class` khi chọn trận và `below_min_class_after_resolve` sau khi xác định nguồn. Nếu thay đổi tiêu chí lọc, phải chọn lại trước khi chạy `resolve` hoặc `publish`. Đã công bố và kiểm tra `events.yaml` (SHA-256 `11da71a3…`).

## 1. Mục tiêu

Tạo bộ dữ liệu cặp HR/LR thật (hai mô phỏng D-Flow FM độc lập: lưới mịn và lưới thô gấp 4) cho vùng sub1 của White Oak Bayou, Houston. Sau đó train và đánh giá ResUNet, EDSR, RCAN của `flood-sr` trên máy production `homeserver`. Máy Windows/WSL hiện tại chỉ dùng để dev và test.

## 2. Quyết định đã chốt với người dùng

| Chủ đề | Quyết định |
|---|---|
| Vùng tính | sub1 trước (676k ô lưới mịn). Mở rộng ra toàn lưu vực sẽ quyết định sau khi có kết quả SR. |
| Cặp lưới | Lưới mịn giữ kích thước hiện tại (đường 4 m, ô phố 16 m). Lưới thô dùng hệ số 4 và bỏ ràng buộc hình học theo đường. Raster có `dx_hr = 4 m`, `scale = 4`, `dx_lr = 16 m`. |
| Mưa | Hai lưới dùng cùng chuỗi mưa trung bình theo giờ trên đa giác sub1, ưu tiên MRMS và dùng Stage IV dự phòng. |
| Số trận | 39 trận gồm 21 trận quan trắc và 18 trận thiết kế NOAA Atlas 14 (giới hạn ban đầu là 50 trận). Mô phỏng từ lúc bắt đầu đến lúc hết mưa, tối đa 3 giờ. |
| Chia dữ liệu | Chia theo trận với tỉ lệ mục tiêu 60%/24%/16%. Tập train có 24 trận (18 trận thiết kế và 6 trận mưa lớn quan trắc, không có trận cực hạn quan trắc). Tập val có 9 trận và test có 6 trận, đều là mưa quan trắc. |
| Nhám, thấm 2D | Phân loại land use từ `LandbaseAndRoads.gpkg:parcels_landuse` và `OSM_Roads.gpkg:roads`. Manning: đường 0,016, nhà ở 0,08, thương mại 0,05, đất trống 0,05. Thấm theo mô hình constant capacity (`InfiltrationModel=2`): bề mặt không thấm có capacity 0, phần thấm được dùng giá trị của nhóm đất D (1–4 mm/h), nhân với tỉ lệ thấm được của từng loại đất. Mọi giá trị nằm trong một file YAML và được ghi là chưa hiệu chỉnh. |
| Bước thời gian | `dtUser = dtMax = 900 s`, `MapInterval = 900 s`. Bước tính thực tế do `AutoTimestep` và CFL quyết định. |
| Partition | 20 rank. Mỗi lưới partition một lần thành template, mỗi trận chỉ thay file mưa và mốc thời gian, không partition lại. |
| Lưu trữ | Mô hình và output mô phỏng nằm trong thư mục dataset `houston/houston_white_oak_bayou/` trên host. Dataset SR đã prepare nằm trong repo `flood-sr`, ở `flood-sr/data/` (gitignore). |
| CI/CD | GitHub Actions chạy test CPU trên GitHub. Cần chuyển repo sang private và đăng ký self-hosted runner trên `homeserver` để triển khai. |
| Env | `delft3d_dhydamo` và `HyDAMOAdapter` dùng `hydrolib_env`. `flood-sr` dùng conda env `flood-sr` (torch 2.14.1+cu126, có sm_70). |

## 3. Hạ tầng production (đã đo)

- CPU EPYC 7K62 48 nhân / 96 luồng, RAM 62 GB, không có swap. GPU Tesla V100-SXM2 16 GB (sm_70; bf16 chỉ là giả lập, nên phải dùng fp16).
- Đĩa `/` còn trống 76 GB (sau khi người dùng dọn).
- D-Flow FM build từ source ở `~/Documents/workspace/github/Delft3D/build_fm-suite_release/install/bin`. Chạy trực tiếp trên host thì gặp lỗi glibc, nên chạy trong container `delft3d-third-party-libs:oneapi-2024-ifx-release` theo `houston/SIMULATION_FIXES.md`.
- Chạy thử mưa đều 50 mm/h trong 3 giờ với 20 rank trên mỗi lưới. Lưới thô mất 362 s, RAM đỉnh 5,66 GB. Lưới mịn mất 4.613 s, RAM đỉnh 12,5 GB. Cả hai lần thử đều cho phép chạy 2 job song song.
- Chiến dịch gồm 39 cặp mô phỏng (78 lượt chạy). Map chỉ lưu độ sâu.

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
3. **Cặp lưới.** Chạy `build_triangular_mesh.py` với `--size-scale 1` cho lưới mịn và `--size-scale 4 --free-roads --scale-geometry` cho lưới thô.
   *Cổng:* tỉ lệ trung vị căn diện tích ô trong AOI, thô/mịn, nằm trong 4 ± 0,6; lưới đạt orthogonality; không có lỗ ở kênh.
4. **Nhám và thấm.** Script mới `tool/scripts/landuse_fields.py`: phân loại tâm ô theo thửa đất và đường đệm OSM, vùng trống coi là đất trống; ghi file XYZ cho từng lưới, thêm block `[Parameter]` vào `fieldFile.ini`, đặt `[grw] InfiltrationModel=2`. Hệ số lấy từ `houston/landuse_params.yaml`.
   *Cổng:* ≥ 99% số ô được gán lớp (tính cả các ô gán mặc định "đất trống"). Báo cáo riêng tỉ lệ khớp trực tiếp với thửa đất: lần đo local được 91,33%, phần còn lại do đường OSM và mặc định bù. Kiểm tra thấm bằng một mô hình chẩn đoán riêng: lưới thô 2D, đáy phẳng, biên đóng, xung mưa 900 s, so với mô hình đối chứng có capacity 0. Lượng thấm đo được phải khớp tính tay trong 5%.
5. **Build và partition template.** `build_wob_submodel_model.py` cho từng lưới; map chỉ ghi độ sâu (cấu hình theo §8 của findings của Astra); `partition_wob_submodel.py --ndomains 20`.
   *Cổng:* 20 MDU, mỗi MDU trỏ tới net riêng của nó; chạy thử 1 trận trên từng lưới để đo RAM đỉnh và thời gian, rồi quyết định chạy 1 hay 2 job song song.
6. **Danh mục trận mưa.** Lập chuỗi trung bình trên sub1 từ tháng 10/2020 đến hết tháng 10/2026. Mỗi giờ ưu tiên MRMS MultiSensor QPE 01H Pass2 trên AWS S3, dùng IEM Stage IV 1 giờ nếu thiếu. Giờ thiếu cả hai nguồn được đánh dấu riêng. Tách trận bằng ít nhất 6 giờ khô, lọc theo thời lượng và cường độ rồi xếp theo tổng lượng mưa và đỉnh mưa giờ. Mỗi trận quan trắc dùng một nguồn cho toàn trận, ưu tiên MRMS. Kiểm tra lại cường độ sau khi chọn nguồn. Bổ sung mưa thiết kế Atlas 14 (1–3 giờ, chu kỳ 10–500 năm) với `synthetic: true`.
   *Cổng:* `events.yaml` có 39 trận, chia 24/9/6; tổng lượng mưa trong file `.bc` khớp chuỗi nguồn; không trận nào dài quá 3 giờ.
7. **Chiến dịch mô phỏng.** `tool/scripts/sr_campaign.py`: với mỗi trận × mỗi lưới, tạo thư mục run (link tới template, MDU riêng: `RefDate` = ngày UTC bắt đầu, `TStart` = số giây tính từ nửa đêm, `TStop = TStart + thời lượng`, đồng bộ trên cả 20 MDU), chạy 20 rank trong container, có watchdog phát hiện rank bị treo, ghi trạng thái, cho phép chạy lại. Chạy lưới thô trước để phát hiện lỗi sớm.
   *Cổng mỗi run:* đủ 20 file map; số mốc thời gian = thời lượng / 900 + 1; độ sâu hữu hạn; không có rank nào lỗi.
8. **Prepare dataset SR.** Script sinh `configs/data/houston_sub1.yaml` từ `events.yaml` và các run `done`. `python main.py prepare data=houston_sub1 paths.prepared_dir=data` ghi vào `flood-sr/data/houston_sub1`.
   *Cổng:* manifest có 3 split; `depth_scale` hợp lý; xem hình mẫu HR/LR của 3 trận.
9. **Train và đánh giá.** Train ResUNet, EDSR, RCAN trên V100 với AMP fp16. Đánh giá trên `val` và `test` (so với baseline bicubic). Báo cáo một bảng theo kiểu Bảng 1 của bài báo.

## 6. Thay đổi trong `flood-sr`

- Chọn kiểu AMP: chỉ dùng bf16 khi GPU hỗ trợ bf16 thật (compute capability ≥ 8.0), còn lại dùng fp16 + GradScaler. Có key cấu hình `system.amp_dtype: auto|bf16|fp16|off`.
- F2 dùng `/data/` trong `flood-sr/.gitignore` để chỉ bỏ qua thư mục dữ liệu ở gốc dự án. `scripts/make_dflowfm_config.py` mặc định ghi YAML ra stdout. Dùng `--out configs/data/houston_sub1.yaml` để ghi ra tệp.
- Hướng dẫn đánh giá split `test` (`validate split=test`) trong README.
- Config cho V100: batch size và `num_workers` để qua dòng lệnh, không hard code.

## 7. CI/CD

- `.github/workflows/ci.yml`: chạy trên push và pull_request, `ubuntu-latest`, torch CPU, lệnh `pytest -o addopts= -q` trong `flood-sr/`.
- `.github/workflows/deploy.yml` chỉ triển khai khi repo ở chế độ private và CI thành công cho push lên `main` hoặc chạy thủ công trên `main`. Runner `[self-hosted, linux, homeserver]` kiểm tra checkout sạch, chuyển sang đúng commit đã qua CI nếu `main` vẫn trỏ tới đó, cập nhật env khi `requirements.txt` thay đổi rồi chạy `scripts/smoke.sh`.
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
- RAM khi chạy đồng thời 2 job × 20 rank cần được theo dõi vì các phép đo ở §3 là cho từng job riêng lẻ.
