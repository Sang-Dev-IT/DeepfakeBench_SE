# Dashboard DeepfakeBench

Web viết bằng Rust (axum) để xem quá trình huấn luyện theo từng bước, xem kết quả đánh giá
và demo phát hiện ảnh giả. Training và model vẫn chạy bằng Python.

Mọi lệnh dưới đây chạy từ **thư mục gốc của repo**, trong **PowerShell**.
Đừng build bằng Git Bash: lệnh `link` của nó che mất `link.exe` của MSVC.

## Chạy

```powershell
# 1. Build (một lần, và sau mỗi lần sửa code Rust)
cargo build --release --manifest-path dashboard\Cargo.toml

# 2. Chạy dashboard, rồi mở http://127.0.0.1:8080
dashboard\target\release\dashboard.exe

# 3. (tuỳ chọn, cho trang Demo) máy chủ suy luận
.venv\Scripts\python.exe dashboard\sidecar\server.py               # chạy CPU (mặc định, an toàn khi đang train)
.venv\Scripts\python.exe dashboard\sidecar\server.py --device cuda # chỉ khi không train
```

Sidecar mặc định nạp checkpoint Xception mới nhất trong `logs/`. Chọn checkpoint khác:

```powershell
.venv\Scripts\python.exe dashboard\sidecar\server.py --ckpt xception=logs\training\<run>\test\<dataset>\ckpt_best.pth
```

Chạy nhiều model cùng lúc (trang Demo hiện một thẻ kết quả cho mỗi model). Run UCF được train bằng
`ucf_140k.yaml`, nên phải chỉ file cấu hình đó bằng `--config`, nếu không checkpoint không nạp được:

```powershell
.venv\Scripts\python.exe dashboard\sidecar\server.py `
  --ckpt xception=logs\training\xception_2026-12-07-22-01-00\test\RealFake140k\ckpt_best.pth `
  --ckpt ucf=logs\training\ucf_2026-12-09-12-18-22\test\RealFake140k\ckpt_best.pth `
  --config ucf=training\config\detector\ucf_140k.yaml
```

UCF cũng có bản đồ nhiệt. Head của UCF (trung bình → Linear → LeakyReLU → Linear) tuyến tính từng đoạn, nên với từng ảnh
logit "giả" trừ "thật" tách đúng thành tổng đóng góp của các ô cộng một hằng số (gradient × kích hoạt). Mỗi model
trả bản đồ của riêng nó; trang Demo vẽ bản đồ của model đầu tiên có bản đồ.

Sidecar chỉ nạp checkpoint lúc khởi động. Có checkpoint mới thì khởi động lại nó.
Trên GPU 4 GB, đừng chạy sidecar bằng GPU trong lúc train.

## Theo dõi training

Training như bình thường. Trainer ghi `metrics.jsonl` vào thư mục log của run, dashboard tự thấy.

- Mỗi **20 iteration** có một điểm dữ liệu. Đổi bằng khoá `dashboard_every` trong config; `0` là tắt.
- Lỗi của phần ghi dashboard không làm dừng training.
- Trong lúc trainer đang đánh giá sẽ không có điểm mới. Trạng thái "Chờ dữ liệu mới" là bình thường.

## Xem lại khi không train

Không có run thật thì tạo run mẫu (số liệu tổng hợp, giao diện gắn nhãn "Dữ liệu mẫu"):

```powershell
.venv\Scripts\python.exe dashboard\tools\make_fixture.py
dashboard\target\release\dashboard.exe --runs-dir dashboard\fixtures\runs
```

Với run thật đã xong, trang Huấn luyện mở ở chế độ **Phát lại**: tạm dừng, tua và đổi tốc độ được.

## Tham số của dashboard

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--runs-dir` | `./logs` | Nơi tìm các run |
| `--data-root` | `datasets/rgb` | Thư mục được phép đọc ảnh mẫu (lặp lại được) |
| `--web-dir` | `dashboard/web` | Giao diện |
| `--port` | `8080` | Cổng |
| `--bind` | `127.0.0.1` | Chỉ máy này truy cập được. Đổi nếu thật sự muốn mở ra mạng |
| `--sidecar-url` | `http://127.0.0.1:8765` | Máy chủ suy luận |

## Khoanh vùng dấu hiệu (trang Demo)

Khi chấm trực tiếp, sidecar trả thêm bản đồ 8×8 cho biết từng ô đóng góp bao nhiêu vào kết luận
"giả" hay "thật". Với Xception, phép cộng này **chính xác**: các ô cộng với bias đúng bằng logit của
model, và sidecar chỉ gửi bản đồ khi khớp xác suất model báo (sai số dưới 0.001).

Trang Demo vẽ bản đồ nhiệt (đỏ về "giả", xanh về "thật") và khoanh tối đa 3 vùng mạnh nhất.
Bấm một ảnh mẫu bên dưới để chấm trực tiếp và xem vùng khoanh.

Cách đọc đúng: đây là nơi model đặt sự chú ý khi quyết định. **Không phải bằng chứng rằng vùng đó bị
chỉnh sửa**, vì model chỉ học nhãn cả ảnh, chưa từng được dạy chỉ ra vùng giả. Độ phân giải chỉ 8×8
nên khung khá thô. Chỉ làm được với model có đầu `trung bình → linear` (Xception); model khác vẫn
chấm bình thường nhưng không có bản đồ.

## Trang Workflow

`workflow.html` (tab đầu tiên) có 5 section, theo thứ tự người xem sẽ hỏi:

1. **Cả quy trình:** dữ liệu, huấn luyện, kiểm tra, sử dụng. Khuôn mặt, số câu đúng lấy qua API từ run UCF tốt nhất
   (chưa có run UCF thì dùng run có AUC cao nhất).
2. **Một ảnh đi qua model:** 5 tầng (Ảnh, Số, Lọc, Tách, Chấm). Mỗi tầng ghi rõ Vào, Làm gì, Ra, kèm ảnh và số thật. Một
   ảnh nhỏ chạy dọc thanh tầng. Tự chạy khi cuộn tới; bấm tầng, nút Trước/Tiếp hoặc phím mũi tên để tự điều khiển.
3. **Model học thế nào:** vòng đoán, so đáp án, sửa, lặp lại (tự sáng lần lượt khi nhìn thấy), cùng phần "chỉ lúc học"
   (ráp lại ảnh để ép tách dấu chung khỏi dấu riêng). Có nút sang trang Huấn luyện.
4. **Kết quả:** số câu đúng, AUC, ma trận đoán đúng/sai, và ba điều con số chưa chứng minh được.
5. **Thử ngay:** nút sang trang Demo.

Hình động chỉ dùng `transform` và `opacity`, dừng khi section không hiện, và tắt khi máy bật giảm chuyển động.

Trang kể câu chuyện của **UCF**: dấu vết được tách thành phần riêng (từng kiểu giả, chỉ giúp lúc học) và phần chung (dùng
để chấm điểm). Run này chỉ có một kiểu giả nên phần riêng không mang thêm thông tin. Bản đồ đỏ ở tầng 5 là **Grad-CAM**
trên phần chung (head của UCF không tuyến tính nên không có CAM chính xác như Xception), không phải bằng chứng ảnh bị
chỉnh sửa. Ảnh UCF tự "ráp lại" lúc huấn luyện còn rất mờ nên không đưa lên trang.

Hình và các con số của ảnh mẫu (một khuôn mặt do máy tạo) nằm ở `web/img/workflow/`, sinh từ checkpoint (chạy CPU).
Có model mới thì tạo lại (mặc định dùng `ucf_140k.yaml`, đổi bằng `--config`):

```powershell
.venv\Scripts\python.exe dashboard\tools\make_workflow_images.py --run logs\training\<run UCF>
```

## Đấu với máy, thử làm khó máy

- **Đấu với máy** (`game.html`): 10 ảnh, bạn đoán bằng phím **R** (thật) hoặc **F** (giả), rồi xem máy đoán gì và vùng nó khoanh. Cuối ván so điểm. Ảnh lấy từ 48 mẫu mà sink lưu (những ca máy chắc chắn nhất, đúng lẫn sai), nên điểm của máy trong trò chơi chỉ để so vui. Độ chính xác thật trên cả tập test được in ngay trên màn kết quả.
- **Thử làm khó máy** (trang Demo, sau khi chấm một ảnh): làm mờ, nén JPEG hoặc thu nhỏ ảnh qua 6 mức, máy chấm lại từng mức. Giao diện báo mức nào máy đổi ý. Cần sidecar đang chạy.

## Patch cho sink

`sink-fixes.patch` gộp các sửa của sink (số epoch, cadence rỗng, ghi lỗi khi crash, ảnh mẫu theo lần tốt nhất).
Chỉ áp khi **không có lượt train nào đang chạy**:

```powershell
git apply dashboard\sink-fixes.patch
.venv\Scripts\python.exe -m unittest discover -s training\tests    # phải qua 33 test
```

## Trước buổi trình diễn

- [ ] Có ít nhất một run đã đánh giá xong, và biết AUC của nó.
- [ ] Sidecar đã nạp đúng checkpoint (trang Demo ghi tên run và AUC).
- [ ] Không tạo lại bộ dữ liệu sau run đó (xem mục dưới).
- [ ] Thử một ảnh trước, vì lần chấm đầu tiên chậm hơn.

## Giới hạn cần biết

- **Tạo lại dữ liệu sẽ làm sai ảnh mẫu của run cũ.** `prepare_140k_faces.py` ghi đè cùng tên file,
  nên lưới ảnh của run cũ sẽ hiện khuôn mặt khác với ảnh đã được chấm.
- Model học trên ảnh khuôn mặt đã cắt sát. Ảnh khác loại cho điểm kém tin cậy.
- Ảnh tải lên tối đa 5 MB, định dạng JPEG, PNG hoặc WebP.
- Mới thử demo trực tiếp với Xception. Effort cần thêm trọng số CLIP theo đường dẫn cố định
  trong `effort_detector.py`.

## Kiểm thử

```powershell
cargo test --manifest-path dashboard\Cargo.toml
cargo clippy --manifest-path dashboard\Cargo.toml --all-targets -- -D warnings
.venv\Scripts\python.exe -m unittest discover -s training\tests
.venv\Scripts\python.exe -m unittest discover -s dashboard\sidecar
node --test "dashboard/tools/*.test.mjs"
```
