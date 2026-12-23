# ridgesteer-lab

Census exact cho câu hỏi: khi lái activation (activation steering)
bằng vector `s`, đánh đổi giữa độ lợi hành vi, méo trên hướng lành
tính và méo xấu nhất thay đổi thế nào giữa ba cách — chỉnh cường độ
thủ công, chiếu cứng lên null-space của tham chiếu lành tính, và
regularize kiểu ridge?

Điểm xuất phát là abstract của Mingxu Zhang và cộng sự, *RidgeSteer:
Ridge-Regularized Activation Steering for Large Language Models*
(arXiv:2612.36331, nộp 22/12/2026): lái không ràng buộc phải dò
cường độ thủ công, chiếu null-space cứng cần nhiều ví dụ lành tính
theo miền và dồn méo xấu nhất vào hướng vắng mặt trong không gian
tham chiếu; RidgeSteer đưa đánh đổi về bài toán regularize có nghiệm
ma trận dạng đóng duy nhất, và estimator AlphaSteer cắt hạng k là
giới hạn suy biến của nó. Tác giả báo defense rate trên 94% mọi mô
hình, over-refusal không vượt mô hình gốc, GSM8K/MATH-500 giảm không
quá 1,8 điểm (khẳng định của tác giả).

Lab này **chỉ đọc abstract**, không tái lập ma trận lái, chứng minh
hay benchmark của tác giả. Thay vào đó lab tự định nghĩa mô hình
vector tường minh, tính exact bằng `Fraction`, thư viện chuẩn thuần:

- `Sigma` là hiệp phương sai tham chiếu lành tính (PSD, hữu tỉ),
  `v` là hướng hành vi, lái cộng vector `s`.
- Độ lợi `gain = v·s`; méo lành tính `s^T Sigma s`; méo xấu nhất
  `||s||^2` (max của `(u·s)^2` trên `u` đơn vị); năng lượng vắng mặt
  là bình phương chuẩn hình chiếu của `s` lên `null(Sigma)`.
- Ba cách: thủ công `s = v` (cường độ `alpha` chỉ co giãn), chiếu
  cứng `s = P_null v`, và ridge `s = (Sigma + lam I)^{-1} v` — nghiệm
  cực đại duy nhất của `v·s - (1/2)s^T Sigma s - (lam/2)||s||^2`.
- So sánh ở **cùng độ lợi**: tỉ số méo/`gain^2` không đổi khi co giãn
  `s`, nên cường độ thủ công không thể cải thiện tỉ số nào.
- Trường hợp chuẩn: `Sigma = diag(4,1,0)`, `v = (1,1,1)`.

## Phát hiện chính (benchmark 8 bảng, chạy ~0,5 giây)

- **Ridge là nội suy giữa hai cực đã biết, không phải phép màu.**
  `lam -> 0`: tỉ số (lành tính, xấu nhất) tiến về chiếu cứng
  `(0, 1)`; `lam -> vô cực`: tiến về thủ công `(5/9, 1/3)` từ phía
  lành tính tốt hơn và xấu nhất tệ hơn. Ở `lam = 1/2`:
  `(0,0769, 0,5385)`; `lam = 2`: `(0,2222, 0,3889)`. Tỉ số lành tính
  tăng đơn điệu theo `lam`, tỉ số xấu nhất giảm đơn điệu — `lam` là
  một núm duy nhất trượt dọc frontier, không có `lam` nào thắng cả
  hai cực cùng lúc. Giá trị mục tiêu tối ưu bằng đúng `gain/2`.
- **Census 124 hướng hành vi `v ∈ {-2..2}^3 \ {0}`: ridge thắng méo
  lành tính so với thủ công ở 112/124, bằng ở 12 (đúng các `v` dọc
  một trục riêng, nơi `s` song song `v`), và thắng méo xấu nhất ở
  0/124** — mọi `lam ∈ {1/8, 1/2, 2}` cho cùng kết quả đếm. Giảm méo
  lành tính luôn phải trả bằng méo xấu nhất cao hơn thủ công; câu
  hỏi thật là trả bao nhiêu, và đó là việc của `lam`.
- **Chiếu cứng hoặc hoàn hảo hoặc vô dụng.** Méo lành tính đúng 0,
  nhưng tỉ số xấu nhất = 1 (toàn bộ năng lượng dồn vào hướng vắng
  mặt), và khi `v` nằm trọn trong không gian lành tính
  (`v = (1,1,0)`) độ lợi đúng 0 — 24/124 hướng census. Thành phần
  vắng mặt nhỏ thì thảm họa theo tỉ số: `v = (1,1,1/4)` cho tỉ số xấu
  nhất 16, so với ridge `lam=1/2` là 0,7236 và thủ công 0,4848.
  Cắt hạng k cũng vậy: k=0 là thủ công, k=2 là chiếu cứng, k=3 độ
  lợi 0 — hạng cắt càng cao càng dồn méo vào phần bù trực giao.
- **Phổ `Sigma` càng lệch, ridge càng bị kéo về phía chiếu cứng.**
  Census `diag(a,b,0)`, `a,b ∈ {1/4,1,4,16}`, `lam=1/2`: tỉ số xấu
  nhất tăng từ 0,3469 (`a=b=1/4`) tới 0,8906 (`a=b=16`), trong khi
  tỉ số lành tính giảm 0,0408 → 0,0261. Hệ số lọc theo hướng riêng
  `1/(sigma_i + lam)` giải thích tất cả: hướng vắng mặt được khuếch
  đại `1/lam`, hướng lành tính mạnh bị nén `1/(sigma_i + lam)`.
- **Ước lượng sai `Sigma`: chiếu cứng sụp đổ, ridge chỉ xấu đi.**
  Hoán vị `diag(0,1,4)` (tưởng `e1` vắng mặt): chiếu cứng tỉ số lành
  tính 4,0000, ridge `lam=1/2` là 1,9704. Mọi hoán vị sai hướng null
  đều vậy (ridge 0,5030–1,9704 so với cứng 1,0000–4,0000); hoán vị
  `diag(1,4,0)` giữ đúng null nên cứng vẫn 0. Hướng "vắng mặt" thật
  ra có khối lượng lành tính `eps`: cứng tỉ số lành tính đúng `eps`,
  thắng ridge-ước-lượng khi `eps` nhỏ (0,0625 so 0,1069 tại
  `eps=1/16`) nhưng thua từ `eps=1/4` (0,2500 so 0,1967) và thảm họa
  tại `eps=4` (4,0000 so 1,9941; ridge biết đúng `Sigma` chỉ 0,6800).
- **Ít ví dụ lành tính: thêm ví dụ cứu chiếu cứng, hại tương đối
  ridge.** Mỗi ví dụ là `e1` với xác suất 4/5, `e2` với 1/5; bộ ước
  lượng chỉ thấy span đã lấy mẫu. `n=1`: ridge thắng cả hai kỳ vọng
  (lành tính 0,3394 so 0,4000; xấu nhất 0,4388 so 0,5000). Từ `n=2`
  chiếu cứng thắng kỳ vọng lành tính (0,2000 so 0,2055, tới 0,0419
  so 0,1035 ở `n=8`) nhưng kỳ vọng xấu nhất của nó *tăng* theo `n`
  (0,5000 → 0,9161) vì càng chắc chắn về null-space càng dồn hết vào
  hướng vắng mặt; ridge giữ xấu nhất quanh 0,44–0,52. Nhiều ví dụ
  lành tính hơn không làm chiếu cứng an toàn hơn theo nghĩa xấu
  nhất — nó làm nó tự tin hơn.
- **Nhiễu hướng hành vi và chọn `lam` trên validation.** Census
  `v_hat = v + delta`, `delta ∈ {-1/2,0,1/2}^3`: độ lợi trung bình
  không đổi theo nhiễu (tuyến tính), nhưng méo xấu nhất trung bình
  phình theo `1/lam^2` (75,6570 tại `lam=1/8` so 0,0407 tại
  `lam=8`). Chọn `lam` tối đa utility `gain - mu*(lành tính + xấu
  nhất)` trên validation nhiễu: `mu ∈ {1/4, 1/2}` chọn đúng oracle
  27/27; `mu = 1` lệch lên `lam=4` ở 8/27 (regret trung bình
  0,0102); `mu = 2` lệch xuống ở 6/27 (regret 0,0079). Chọn `lam`
  bền khi utility phạt méo vừa phải, mong manh khi phạt nặng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 -m benchmarks.bench             # 8 bảng exact
```

## Giới hạn

Mô hình vector 3 chiều với `Sigma` chéo trong hầu hết bảng; không có
ma trận lái theo từng activation, không phi tuyến, không dữ liệu mô
hình thật. Tỉ số ở cùng độ lợi là lựa chọn của lab — bài toán thật
còn có trần độ lợi tuyệt đối và méo đo bằng hành vi, không phải
chuẩn Euclid. Hướng v0.2: đọc toàn văn đối chiếu mục tiêu/estimator
thật, ma trận lái `W = (Sigma + lam I)^{-1} V` với méo xấu nhất là
giá trị kỳ dị lớn nhất, `Sigma` không chéo và ước lượng từ mẫu hữu
hạn có nhiễu, nhiều hướng hành vi tranh ngân sách, `lam` theo lớp.

## English summary

Exact rational toy census of activation steering trade-offs, prompted
by the RidgeSteer abstract (arXiv:2612.37331; abstract only, no
reproduction). Manual strength scaling, hard null-space projection,
and ridge steering `s = (Sigma + lam I)^{-1} v` are compared at
matched gain. Ridge interpolates between the hard projection
(`lam -> 0`) and manual steering (`lam -> inf`); across 124 behaviour
directions it always improves benign distortion over manual (112
strict, 12 axis-aligned ties) and never improves worst-case
distortion (0/124). Hard projection has zero benign distortion but
unit worst-case ratio, zero gain when `v` lies in the benign subspace
(24/124), and collapses under a misestimated null direction, while
ridge only degrades. More benign examples make hard projection more
confident, not safer: its expected worst-case ratio rises with sample
size. MIT licensed; standard library only.
