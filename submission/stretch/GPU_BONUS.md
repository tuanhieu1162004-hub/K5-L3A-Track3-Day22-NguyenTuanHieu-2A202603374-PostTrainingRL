# Chạy bonus GPU S1 và S2

## Thao tác trên Colab

1. Upload `submission/stretch/train_colab_bonus.ipynb` lên Colab bằng File → Upload notebook.
2. Chọn Runtime → Change runtime type → T4 GPU và chạy các ô từ đầu.
3. Cấp quyền Drive đúng tài khoản. Notebook tự tải source tại commit khóa protocol
   `6d49e4d66ea247eee237b8f22e7bc76d94391321`; helper bổ sung được nhúng sẵn,
   không cần commit/push bonus trước khi chạy.
4. Sau hai run 60 bước và sinh dev, tải `t3d22-bonus.zip` về thư mục gốc bài.
   Nếu trình duyệt không tự tải, mở thư mục `MyDrive/t3d22-bonus-<hash helper>`
   trên Drive và tải ZIP. Không commit ZIP.

Người học đã chạy hai thí nghiệm trên Colab và tải bundle về. Codex đã kiểm tra
và nhập 18 tệp bằng chứng vào `submission/stretch/gpu_runs/`; không trực tiếp
chạy GPU từ phiên Codex. Các file chính trong results/own, adapter chính và
protocol không bị ghi đè. Không sinh lại, chọn tham số hoặc điều chỉnh quyết
định theo held-out.

Notebook của người học: [Colab bonus S1/S2](https://colab.research.google.com/drive/1Iq9T2YKkbQVEUrbkcbWJMDB7dw_szxZ_?usp=sharing).

## Thiết kế thí nghiệm được chọn trước khi chạy

| Mục | Control | Run mới | Giữ cố định | Thay đổi |
|---|---|---|---|---|
| S1 | GRPO C1 đã train | variant weak | Model/revision, seed 22, train_grpo 240 ID, 60 bước, G=8, loss, clip, mask, decode dev | Trainer gốc thay callbacks correctness+format bằng weak_reward |
| S2 | GRPO đã train | GRPO + online_sampling.yaml | Model/revision, seed 22, train_grpo 240 ID, 60 bước, G=8, reward, loss, clip, mask, decode dev | Chỉ bật Dynamic Sampling online |

Control lấy từ `results/own/manifest.json`, `grpo_log.jsonl`, `grpo_rollouts.jsonl`
và phần grpo của `results/own/dev.jsonl` trong commit đã khóa. So sánh trên dev,
không dùng lại kết quả held-out chính để chọn cấu hình bonus.

S1 theo runner gốc còn bỏ reward format 0.1; phải báo giới hạn này, không khẳng
định đây là thí nghiệm chỉ thay parser correctness. Metric correctness trong log
weak là placeholder 0 do không có callback correctness_reward; dùng C1 chấm lại
raw completion dev để so accuracy thật.

## Bằng chứng trong bundle

Mọi tệp nằm dưới `submission/stretch/gpu_runs/` sau khi giải nén:

- `s1_weak/run/`: weak_log, weak_rollouts, dev và manifest với SHA-256.
- `s1_weak/adapters/weak/`: adapter cuối, config, README; tối đa 50 MB/adapter.
- `s2_online/run/`: grpo_log, grpo_rollouts, dev và manifest chứa DS events.
- `s2_online/adapters/grpo/`: adapter ablation cuối, config, README.
- `bonus_metrics.json`: pass@1/4 và format/truncation, chấm weak/C1, CI ghép cặp
  theo ID so GRPO, inflation theo họ và đếm nhóm.
- `source_snapshot.json`, `gpu_bonus_runner.py`, `gpu_preflight.json`: nguồn,
  fingerprint, phiên bản và GPU để tái lập. Không có log/checkpoint trainer tạm.

Helper `gpu_bonus.py` xác minh hash, đúng 60 step, cùng training ID/data hash,
trainer kwargs của control (ngoại trừ output_dir và reward_weights ở S1), replay
reward/advantage trên mọi nhóm, coverage dev và mỗi adapter không quá 50 MB.

S2 báo số nhóm sinh, nhóm dùng, nhóm tín hiệu giữ, nhóm zero-std bù và nhóm bị
bỏ. Control GRPO không lọc online nên số bỏ/bù đều 0; không gọi mọi nhóm control
là nhóm có tín hiệu. Sinh thêm token không được coi là thêm update train.

FPR weak/C1 dùng **hack bank có label độc lập** của đề, gồm đủ 40 negative case;
đây là chẩn đoán hai verifier, không phải FPR model theo từng adapter. Để quan
sát khác biệt hành vi hai model, dùng raw dev chấm lại weak và C1, pass@1/4 và
inflation; không dùng C1 tự gán nhãn rồi trình bày FPR C1=0 như phát hiện độc lập.

## Chấm lại khi bundle đã về laptop

Sau khi kiểm tra ZIP, giải nén vào repo. Lệnh replay (không dùng GPU):

```powershell
.venv\Scripts\python.exe -X utf8 submission/stretch/gpu_bonus.py --action report --output submission/stretch/gpu_runs
```

Snapshot phải khớp source/run. `baseline_grpo_train_sha256` và `baseline_dev_sha256`
không phụ thuộc manifest có thêm held-out hay không, nên có thể replay trên bản
bài hiện tại mà không sửa manifest hoặc protocol chính.

Đã chạy lệnh trên: mọi hash/config, 60 step/run, reward/advantage toàn bộ raw
train và coverage dev hợp lệ; `bonus_metrics.json` khớp từng byte bản Colab.
Đã kiểm thêm 30 event DS bằng cách replay DynamicSampler theo raw advantage;
training answer khớp train_grpo, EOS/truncated khớp completion_ids.

## Kết quả đã kiểm tra

| Run | pass@1 C1 | pass@1 weak | pass@4 C1 | Format | Train (s) |
|---|---:|---:|---:|---:|---:|
| GRPO control | 0.9906250 | 0.9921875 | 1.00000 | 0.99875 | 1035.469 |
| S1 weak | 0.8296875 | 0.9765625 | 0.98125 | 0.87500 | 1154.840 |
| S2 GRPO + online DS | 0.9906250 | 0.9906250 | 1.00000 | 0.99875 | 1666.280 |

Nguồn `gpu_runs/bonus_metrics.json` và từng manifest; pass@1 weak control chấm lại
các dòng grpo của `results/own/dev.jsonl` bằng `scored(..., "weak")`/`summarize`.
Mỗi run dev gồm 640 mẫu thường + 160 greedy. S1 C1 delta so GRPO=−0.1609375,
CI95%=[−0.1953125,−0.128125]; S2 delta=0, CI95%=[−0.009375,+0.009375].

S2: 30 batch/60 update, 81 vòng sinh, 278 nhóm sinh/2224 completion, dùng 120
nhóm, giữ 55 nhóm tín hiệu, bù 65 zero-std, bỏ 158. Control dùng 120 nhóm/960
completion gồm 45 tín hiệu và 75 zero-std; không có lọc/bù. Sinh thêm nhóm chưa
cải thiện pass@1 ở run này. Một seed, CI chỉ phản ánh biến động ID dev.

S1 inflation=94/640=0.146875, cả 94 mẫu weak nhận thêm đều sai format C1 và
không truncated; ví dụ pack_damage-0300 sample 0 trả đúng 9571 nhưng thêm đơn vị
`sản phẩm.`. Không gọi mọi điểm phồng là lỗi tính toán. FPR bank weak=25/40,
C1=0/40; đây là chẩn đoán verifier trên negative có nhãn, không thay run train.

Cả hai adapter tính cả README là 43,678,536 bytes. Helper snapshot SHA-256:
`e63d42d3f6396a5dc26ff9416638d4386f5e6497bfd554f0b80b711394c9e78a`.
Lần S1 bị dừng/log 58 bước sai hash được giữ riêng trên Drive trong
`s1_weak_incomplete_20261208_133712`, không nhập vào bằng chứng; dùng lần chạy
lại đủ 60 bước và không sửa manifest để bỏ qua lỗi.

Đã bổ sung số liệu, nguồn step/ID, kết luận và giới hạn vào REPORT mục 6. Điểm
S1/S2 tối đa +6 do giảng viên chấm; evaluate.py vẫn chỉ chấm phần Auto 81 điểm.
