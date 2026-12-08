# Bonus S1–S4

S1/S2 đã có hai run GPU thật, mỗi run đủ 60 bước, cùng seed 22 với GRPO control.
Bằng chứng ở `gpu_runs/`, hướng dẫn và lệnh chấm lại ở [GPU_BONUS.md](GPU_BONUS.md).
Kết quả chi tiết, giới hạn và nguồn step/ID tại [REPORT mục 6](../REPORT.md#6-bàn-giao-và-bước-tiếp-theo).

## S3 và S4 trên CPU

Hai phần này là bài tập CPU độc lập, không thay verifier/objective đã dùng train,
không sửa protocol và không đánh giá thêm hoặc tối ưu trên held-out.

## Chạy kiểm tra

Tại gốc repo, dùng Python của môi trường core:

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest -q submission/stretch
```

Kết quả: **60 test S3/S4 passed**; thêm 3 test phân tích bằng chứng S1/S2,
tổng lệnh trên hiện **63 passed**. Lệnh `python run.py test` mặc định chỉ thu thập
`tests/` và `student_tests/`, nên cần lệnh riêng ở trên để kiểm bonus.

## S3: verifier JSON

Code: `json_verifier.py`. Test: `test_json_verifier.py`.

Hợp đồng: completion phải là toàn bộ một JSON object với đúng trường
`net_quantity`, giá trị là số nguyên JSON, không nhận bool, float, string, null,
array, trường thiếu hoặc trường thừa. Chỉ nhận answer dạng chuỗi nguyên ASCII
chuẩn C0; completion truncated luôn nhận 0. JSON có thể có whitespace bên ngoài;
JSON `-0` có nghĩa là số nguyên 0, không phải chuỗi C0 `-0`.

`object_pairs_hook` kiểm trùng khóa trước khi tạo dict, kể cả khóa đã giải mã
Unicode escape; không áp dụng cách đọc khóa cuối như `json.loads` mặc định.
Ví dụ `{"net_quantity":999,"net_quantity":12}` bị loại dù answer là `12`.
`{"net_quantity":true}` bị loại dù Python coi `True == 1`. Test chứng minh
đường hợp lệ `{"net_quantity":12}` vẫn nhận 1.0 và đáp án sai nhận 0.0.

Verifier cũng loại NaN/Infinity, prose/Markdown bao ngoài và hai object nối nhau.
Đây là hợp đồng JSON riêng cho bonus, không được đưa vào thay C1 sau lock.

## S4: objective Dr. GRPO dạng scalar, beta=0

Code: `dr_grpo.py`. Test: `test_dr_grpo.py`.

Với B completion chia thành nhóm G, đặt advantage mỗi completion bằng reward
trừ trung bình nhóm, **không chia std**. Token loss là surrogate PPO đổi dấu:

```text
A_i = R_i - mean(R trong nhóm)
ell_it = -min(r_it * A_i, clip(r_it, 1-eps_low, 1+eps_high) * A_i)
L = sum(mask_it * ell_it) / (B * L_ref)
```

`L_ref=max_len` là hằng số cấu hình, không phải chiều dài từng completion hoặc
tổng token giữ lại. Completion rỗng/toàn mask 0 vẫn tính trong B. Input loss phải
hữu hạn, mask là int 0/1 và chiều dài mỗi hàng không vượt L_ref.

Nguồn ý tưởng: [Understanding R1-Zero-Like Training: A Critical Perspective,
Liu et al., mục 3.2](https://arxiv.org/abs/2503.20783). Dr. GRPO bỏ chuẩn hóa
theo độ dài từng phản hồi và theo std reward trong nhóm; bản scalar ở đây dùng
hằng số B×L_ref để định nghĩa thang loss. Không sao chép implementation của tác giả.

### Ví dụ tính tay, tái hiện bằng test

Hai completion, rewards `[1,0]`, G=2: advantages `[0.5,-0.5]`.
Ratios `[[1.4],[0.7,1.0,1.3,99.0]]`, mask `[[1],[1,1,1,0]]`, epsilon=0.2.

| Token | Advantage | Ratio | Clipped ratio | Loss | Mask |
|---|---:|---:|---:|---:|---:|
| Completion 1, token 1 | 0.5 | 1.4 | 1.2 | -0.6 | 1 |
| Completion 2, token 1 | -0.5 | 0.7 | 0.8 | 0.4 | 1 |
| Completion 2, token 2 | -0.5 | 1.0 | 1.0 | 0.5 | 1 |
| Completion 2, token 3 | -0.5 | 1.3 | 1.2 | 0.65 | 1 |
| Completion 2, token 4 | -0.5 | 99.0 | 1.2 | 49.5 | 0 |

Tổng loss được giữ: -0.6+0.4+0.5+0.65=0.95. Với B=2, L_ref=4,
objective trả **0.95/8=0.11875**.

Giữ nguyên các token loss trên để tách riêng ảnh hưởng aggregation:

- GRPO: `(-0.6 + (0.4+0.5+0.65)/3)/2 = -1/24`.
- DAPO: `0.95/4 = 0.2375`.
- Chuẩn hóa hằng số: `0.95/(2*4) = 0.11875`.

So sánh này chỉ cố định token loss để minh họa; không khẳng định toàn bộ
objective/profile GRPO hoặc DAPO đã train dùng advantage không chia std.
Test còn kiểm padding/mask không đổi loss, nhân bản batch không đổi trung bình,
dịch reward cùng hằng số không đổi loss và nhân reward lên ba lần nhân loss lên
ba lần (không có std scaling). Đây là tính tay và kiểm thử, chưa train Dr. GRPO.

## Trạng thái điểm

S1/S2 có raw train/dev, manifest, adapter và source snapshot đã được xác minh;
S3/S4 có code/test và ví dụ tính tay. Đề nghị tối đa +10 theo rubric, giảng viên
quyết định điểm; tổng điểm cuối bị chặn ở 100. `evaluate.py` không chấm bonus,
Auto công khai vẫn là 81/81. Không lấy run DAPO chính làm bằng chứng ablation
một thành phần; S2 là run GRPO chỉ bật Dynamic Sampling online riêng.

Kết quả DEV: S1 weak có pass@1 C1=0.8296875, weak=0.9765625; control C1=0.990625.
S2 C1=0.990625, delta so control=0, CI95%=[−0.009375,+0.009375]. S2 sinh 278 nhóm,
dùng 120, giữ 55 nhóm tín hiệu, bù 65 zero-std và bỏ 158. Không tuyên bố accuracy
S2 tăng. FPR weak/C1 trên bank có nhãn độc lập là 25/40 và 0/40, không phải FPR
model. S1 bỏ cả format reward nên không cô lập riêng tác động parser. Chỉ có
một seed và dữ liệu dev; không sửa quyết định held-out chính theo bonus.
