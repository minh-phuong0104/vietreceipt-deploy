# VietReceipt

Đọc hóa đơn JPEG, PNG bằng trình duyệt và xuất JSON, Excel, ảnh vùng nhận diện. Giao diện chạy trên Vercel. FastAPI chạy OCR trên máy chủ Docker x86-64 riêng. Trình duyệt gửi ảnh trực tiếp đến máy chủ này để giữ nguyên ảnh đầu vào, tối đa 30 MiB.

**Cần cả hai dịch vụ để nhận diện.** Repo chứa mã ứng dụng. Các gói model riêng, ảnh người dùng và khóa truy cập được giữ ngoài Git. Bản Docker CPU sử dụng PaddleOCR, Tesseract, VietOCR, TATR và Header KIE. Gói OCR vượt [giới hạn kích thước thông thường của Vercel Functions](https://vercel.com/docs/functions/limitations).

## 1. Import vào Vercel

[Import repo VietReceipt_deploy](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2Fphamduyductam-design%2FVietReceipt_deploy) hoặc chọn **Add New → Project** và chọn repo GitHub hiện tại.

| Thiết lập | Giá trị |
| --- | --- |
| Framework Preset | Other |
| Root Directory | `./` |
| Build Command | `node build.mjs` |
| Output Directory | `dist` |
| Environment Variable | `OCR_API_URL=https://ocr.example.com` |

Thay ví dụ bằng địa chỉ HTTPS gốc của API, bỏ phần /predict. Địa chỉ này công khai trong config.json. Nếu chưa có máy chủ, vẫn có thể deploy để lấy tên miền giao diện. Trang sẽ báo chưa cấu hình. Sau khi đặt biến cho Production, bấm **Redeploy**. [Tài liệu cấu hình Vercel](https://vercel.com/docs/project-configuration/vercel-json).

## 2. Khởi động máy chủ OCR

Dùng Docker Compose v2. API mặc định giới hạn ở 4 vCPU, 8 GiB RAM, nạp model trước khi nhận ảnh và cho phép một ảnh đang xử lý cùng một ảnh chờ. Dành thêm tài nguyên cho hệ điều hành và quá trình build.

Trong thư mục `backend`, sao chép `.env.example` thành `.env`. Điền các giá trị sau.

- `WEB_ORIGIN` là địa chỉ giao diện chính xác, ví dụ `https://vietreceipt.example.com`. Chỉ cấu hình một origin. Các URL preview khác sẽ không được cấp CORS.
- `OCR_ACCESS_CODE` là mã ngẫu nhiên riêng do quản trị viên tạo, tối thiểu 16 ký tự ASCII không có khoảng trắng. Có thể tạo bằng `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Chia sẻ riêng cho người được phép dùng. Chỉ đặt mã trên máy chủ OCR. Giao diện yêu cầu nhập mã khi nhận diện.
- `OCR_DOCKERFILE` chọn một trong hai cách dưới đây.

**Nếu có sẵn image đã tối ưu** trên chính máy chủ, kiểm tra bằng `docker image inspect vietreceipt-full:cpu`, rồi đặt `OCR_DOCKERFILE=Dockerfile.existing`. Bản này thêm cổng web vào image đã có. Nếu chuyển image sang máy khác, dùng `docker save -o vietreceipt-cpu.tar vietreceipt-full:cpu`, chuyển file bằng kênh riêng rồi chạy `docker load -i vietreceipt-cpu.tar` trên máy đích.

**Nếu build mới** từ bộ VietReceipt_FullSystem_Web_CPU, giữ `OCR_DOCKERFILE=Dockerfile`. Chép thư mục `models/` và `deploy/` từ bộ đầy đủ vào `backend/`. Kiểm tra có `backend/deploy/vie.traineddata` và `backend/models/footer-integration/`. Thư mục models chứa cả mã thư viện nội bộ lẫn trọng số. Chỉ dùng tài nguyên tin cậy và lưu riêng.

Chạy từ thư mục backend.

```sh
docker compose up -d --build
docker compose ps
docker compose logs --tail 40 ocr
curl http://127.0.0.1:8000/health
```

Đặt reverse proxy HTTPS trên cùng máy chủ trỏ về `127.0.0.1:8000`. Chuyển tiếp Authorization, Content-Length và OPTIONS. Đặt giới hạn request 31 MiB, thời gian chờ ít nhất 180 giây và giới hạn tần suất. Không ghi ảnh hoặc mã vào log. Ví dụ Caddy cho tên miền đã trỏ DNS về máy chủ.

```
ocr.example.com {
    reverse_proxy 127.0.0.1:8000
}
```

Dùng địa chỉ này cho OCR_API_URL. Địa chỉ localhost chỉ phục vụ thử nghiệm trên cùng máy. Khi cần phục vụ nhiều người cùng lúc, cấp đủ CPU và RAM cho từng bản sao API. Mã dùng chung phù hợp cho nhóm nhỏ. Với dịch vụ công cộng, tích hợp đăng nhập và hạn mức theo tài khoản.

## 3. Thử trên localhost

Đặt `WEB_ORIGIN=http://127.0.0.1:8080` trong backend/.env, sau đó chạy lại Docker Compose. Tại thư mục gốc dùng Node.js 22+ và Python 3.

```powershell
$env:OCR_API_URL='http://127.0.0.1:8000'
node build.mjs
python -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Mở [giao diện](http://127.0.0.1:8080), chọn ảnh và nhập mã. Khi thấy thông báo nhận diện dự phòng, kiểm tra lại các trường chữ và phép đối soát. Bộ tích hợp hiện dùng Tesseract và phân vùng dự phòng khi thiếu Reader PP-OCRv3 và PP-DocLayoutV3.

## Thành phần

- `web/` và `build.mjs` tạo trang tĩnh và cấu hình kết nối. Build chỉ xuất các tệp giao diện được chỉ định.
- `backend/web_api.py` cung cấp GET /health và POST /predict, dùng Bearer và trường multipart file. JSON trả về gồm receipt và xlsx dạng base64.
- `backend/src/` chứa pipeline OCR tối ưu. `backend/api.py` và `backend/app.py` là các điểm vào nội bộ của bản gốc. Khi mở dịch vụ cho web, dùng web_api:app theo Dockerfile.
