# Báo cáo Day 22

## 1. Môi trường, nguồn run và tái lập

Repository: https://github.com/tuanhieu1162004-hub/K5-L3A-Track3-Day22-NguyenTuanHieu-2A202603374-PostTrainingRL. Metadata GitHub đã kiểm tra ngày 08/12/2026: public, default branch main, tên đúng mẫu. Chưa xác nhận quan hệ fork từ metadata trả về. Commit gốc của đề là `bee2e9c`; phiên bản bàn giao dev gồm code, raw evidence, adapter và protocol được lưu trong commit `CP4: lock protocol`. Tra mã commit bằng `git log -1 --format=%H -- results/protocol.json`. Chưa nộp LMS.

Người học đã chạy notebook `submission/train_colab_dev.ipynb` trên Colab và tải `t3d22-dev.zip` về. Bundle đã được kiểm tra đường dẫn, hash manifest/raw/adapter và giải nén vào `results/own/`, `adapters/`. Không sửa raw completion, log hoặc manifest. Cả hai profile có đủ 60 step, seed 22, G=8, num_iterations=2, max_completion_length=128, 240 ID train; thứ tự ID và hash dữ liệu train khớp `results/data/`.

Fingerprint source chuyển máy: `64258905811b19b96e84b8fcb689acacf896851ac250dd75aa67b41667cf199a`. Hash được tính lại từ archive nguồn cục bộ; prefix trùng đường dẫn output trong manifest Colab. `python run.py trace --source own` chấm lại reward/advantage khớp code hiện tại; `python run.py check CP3 --with-own` đạt. Chưa đánh giá held-out.

Model chung: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; prompt và decoding theo `rlvr/prompting.py`. GPU Tesla T4 sm_75, fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0, PyYAML 6.0.3 (nguồn `results/own/manifest.json`, train/grpo/hardware và generate/dev/hardware). Môi trường CPU riêng: Python 3.11.9, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`).

| Profile | Train wall time (s) | Peak reserved VRAM (bytes) | Generations | Raw rollout rows | Adapter config+weights (bytes) |
|---|---:|---:|---:|---:|---:|
| grpo | 1035.469 | 5999951872 | 30 | 960 | 43673339 |
| dapo | 1339.596 | 6255804416 | 79 | 2184 | 43673339 |

Nguồn bảng: `results/own/manifest.json`, mục `train/<profile>`, các tệp `<profile>_rollouts.jsonl` và trường `adapter_files`; thay `<profile>` bằng `grpo` hoặc `dapo`. Tính cả README, mỗi thư mục adapter 43,678,536 bytes, dưới 50,000,000 bytes. Thời gian sinh dev (s): base 152.854, GRPO 209.754, DAPO 154.166; peak reserved của pha sinh dev 7,195,328,512 bytes (manifest generate/dev). Đây là một run/seed, không suy rộng thời gian cho mọi runtime.

Kiểm tra CPU gần nhất: 95 test passed, 2 deselected theo marker GPU/smoke của core. Các test bị loại trên CPU khác với việc người học đã thực sự train/smoke trên Colab. Tự chấm sau nhập bundle dev đạt 71/81 Auto (`results/score_public.json`); còn R5.3/R5.4/R6.1 tổng 10 điểm cần held-out. Chưa bao gồm chấm tay/hidden test. Trường commit trong score là HEAD khi chạy evaluate, không khẳng định code đang chưa commit đã nằm trong commit gốc. Chỉ commit/push khi người học chốt.

## 2. Dữ liệu và calibration

Train GRPO/DAPO mỗi tập 240 ID, dev 160 bài, held-out 200 bài, seed chọn dữ liệu và generator đều 22. Bốn họ train/dev: pack_damage, restock, shortfall, three_batches; dev 40 bài/họ. GRPO có lần lượt 65, 60, 59, 56 ID; DAPO 60 ID/họ. Hai họ held-out two_channels/two_sites có 100 bài/họ, chưa dùng chọn threshold hoặc train (`results/data/manifest.json`).

Fingerprint giữ cây biểu thức, chuẩn hóa literal và sắp hai con với +/*; split loại trùng ID, prompt SHA-256 và fingerprint trên toàn bộ split theo thứ tự xác định. Test CP1 kiểm hash seed 22 khớp chuẩn. Calibration do đề cấp từ `data/base_passrate.jsonl`, không phải run người học; SHA-256 `409eb577068d31001b9d8aa8cf970e42dd1362613e3f68afe1c40661d004012d`.

Lọc 1≤c≤7 trên tám mẫu, ưu tiên c gần 4 và round-robin theo họ. Dự đoán trung bình p̂^8+(1−p̂)^8 trên 240 ID: GRPO 0.4227459555, DAPO 0.0277216211 (`results/calibration.json`). Đây là xấp xỉ correctness Bernoulli độc lập của base; không phải dự đoán chính xác mọi reward tổng, mọi bước train hoặc nhóm được giữ sau Dynamic Sampling.

## 3. Trace, bốn metric train và rollout reuse

Nguồn từng hàng: `results/own/<profile>_log.jsonl`, trường step. clipped_ratio ở đây là tỷ lệ completion chạm giới hạn, còn region_mean là metric clip importance ratio.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean | correctness | reward | Reused |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| grpo | 1 | 0.250000 | 0.000000 | 0.095325 | 0.000000 | 0.562500 | 0.662500 | False |
| grpo | 2 | 0.250000 | 0.000000 | 0.095325 | 0.000000 | 0.562500 | 0.662500 | True |
| grpo | 30 | 0.250000 | 0.000000 | 0.260776 | 0.000000 | 0.781250 | 0.881250 | True |
| grpo | 60 | 0.750000 | 0.000000 | 0.117696 | 0.000000 | 0.968750 | 1.065625 | True |
| dapo | 1 | 0.000000 | 0.000000 | 0.137888 | 0.000000 | 0.656250 | 0.756250 | False |
| dapo | 2 | 0.000000 | 0.000000 | 0.137888 | 0.000000 | 0.656250 | 0.756250 | True |
| dapo | 30 | 0.916667 | 0.000000 | 0.029292 | 0.000000 | 0.968750 | 1.068750 | True |
| dapo | 60 | 1.000000 | 0.000000 | 0.004431 | 0.000000 | 1.000000 | 1.100000 | True |

Ở step 1, GRPO zero-std=0.25 so với dự đoán 0.422746; DAPO=0.0 so với 0.027722. Chỉ vài nhóm trong một batch nên không coi sai khác là bác bỏ calibration; log DAPO còn chịu ảnh hưởng nhiều vòng sinh/lọc. Step 60 lên 0.75 và 1.0 khi model gần như luôn đúng trên train. DAPO entropy từ 0.137888 ở step 1 xuống 0.004431 ở step 60; GRPO không giảm đơn điệu (step 30 là 0.260776). Entropy thấp/nhóm toàn đúng có thể làm hết tín hiệu học, không chứng minh tổng quát hóa.

Các step trích có completions/clipped_ratio=0 và clip_ratio/region_mean=0. Tuy nhiên raw GRPO toàn run có 3/960 completion truncated, còn DAPO 0/2184 (`<profile>_rollouts.jsonl`, trường truncated). Vì log/nhóm raw không phải cùng phép tổng hợp, không suy từ vài step rằng cả run không có truncation. Clip ratio bằng 0 chỉ là metric được ghi, không chứng minh policy không đổi hoặc mọi ratio luôn bằng 1.

Rollout reuse được xác nhận: step 1/2 cùng generation=1 và bước 2 có rollout_reused=True; mỗi profile có 30/60 step reused. GRPO 30 generation; DAPO 79 generation vì sinh nhiều vòng bù, không phải 79 update. Num_iterations=2 tái dùng rollout cho hai update; lần sau policy có thể lệch policy sinh rollout nên clipping mới có cơ hội tác dụng.

Dynamic Sampling DAPO có 30 batch, 79 vòng, 273 nhóm được sinh; giữ 55 nhóm có tín hiệu, bù 65 nhóm zero-std để đủ 120 nhóm train (manifest train/dapo/dynamic_sampling). Có 153 nhóm sinh thêm so với 120 nhóm batch đích; tổng 2184 completion=273×8. Các nhóm sinh nhưng không dùng không được tính là dữ liệu huấn luyện thực nhận. Càng về cuối, dùng hết vòng vẫn phải bù nhóm đồng reward, nên Dynamic Sampling không bảo đảm loại mọi nhóm zero-std.

Correctness tối đa 1.0, format 0.1, DAPO penalty thuộc [−1,0], bắt đầu sau 112 token và đạt −1 ở 128. Raw GRPO đạt format 951/960, raw DAPO 2179/2184; DAPO không có penalty âm trong 2184 completion nên trong run này penalty trực tiếp đóng góp 0, không được quy cải thiện cho thành phần này. Reward GRPO step 60=1.065625 trong đó correctness=0.96875; DAPO step 60=1.1 trong đó correctness=1.0. Reward tăng chủ yếu đi cùng correctness, nhưng hai gói cấu hình còn nhiều thay đổi đồng thời.

Trace chấm lại được một nhóm có tín hiệu và một nhóm zero-std/profile. Nguồn `results/trace.json`, trường profiles:

| Profile | ID | Generation/group | Rollout step | Zero-std fraction của nhóm |
|---|---|---|---:|---:|
| dapo | restock-0200 | 6/1 | 9 | 0.0 |
| dapo | restock-0205 | 6/0 | 9 | 1.0 |
| grpo | pack_damage-0116 | 5/0 | 9 | 0.0 |
| grpo | shortfall-0112 | 6/0 | 11 | 1.0 |

## 4. Dev, threshold và kế hoạch held-out

Chỉ báo cáo dev: 160 ID, 4 mẫu thường + 1 greedy/ID/checkpoint, tổng 2400 dòng (`results/dev.json`, coverage). pass@k trung bình đều theo ID trên 640 mẫu thường/checkpoint; greedy accuracy trên 160 greedy; format, truncation và mean length trên 800 dòng/checkpoint.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean token length |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.5546875 | 0.8125000 | 0.5437500 | 0.9937500 | 0.0000000 | 30.71375 |
| grpo | 0.9906250 | 1.0000000 | 1.0000000 | 0.9987500 | 0.0000000 | 47.57750 |
| dapo | 0.9984375 | 1.0000000 | 1.0000000 | 1.0000000 | 0.0000000 | 38.92000 |

Nguồn `results/dev.json`, checkpoints. pass@k=1−C(n−c,k)/C(n,k), tách greedy. Paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209, CI nearest-rank 95%:

| So sánh DEV | Delta pass@1 | CI 95% | Delta pass@4 | CI 95% |
|---|---:|---|---:|---|
| dapo_minus_base | 0.4437500 | [0.4000000, 0.4859375] | 0.1875000 | [0.1312500, 0.2437500] |
| dapo_minus_grpo | 0.0078125 | [0.0000000, 0.0156250] | 0.0000000 | [0.0000000, 0.0000000] |
| grpo_minus_base | 0.4359375 | [0.3921875, 0.4781250] | 0.1875000 | [0.1312500, 0.2437500] |

DAPO−GRPO dev pass@1 cao hơn 0.78125 điểm phần trăm nhưng CI [0,1.5625] điểm phần trăm chạm 0, chưa đủ bằng chứng vượt trội theo tiêu chí cận dưới >0. Cả hai đạt dev tốt hơn base, không thay kết quả held-out. CI chỉ phản ánh biến động ID trong các họ đã có, không bao phủ seed train hoặc domain shift.

Ví dụ lỗi dev thật: DAPO ID three_batches-0335, sample_idx=3 trả "30 + 43 + 88 = 201; 201 - 46 = 155; Đáp số: 155", answer=115, truncated=False (`results/own/dev.jsonl`). Lỗi cộng đầu tiên, không phải format. Base pack_damage-0300 sample_idx=0 trả 8971 thay vì 9571 (`results/dev.json`, failures_by_family/pack_damage).

Đã chọn năm threshold trên dev, trước bất kỳ held-out completion nào. Áp chung cho cả GRPO/DAPO so với base, không đổi để làm một profile thắng:

| Threshold | Giá trị | Lý do |
|---|---:|---|
| min_delta_pass_at_1 | 0.03 | Cần lợi ích tối thiểu 3 điểm phần trăm để cân nhắc thay model, thay vì tăng rất nhỏ. |
| min_ci_lower_pass_at_1 | 0.0 | Cận dưới CI phải lớn hơn 0, yêu cầu bằng chứng cải thiện thay vì chỉ point estimate dương. |
| min_delta_pass_at_4 | 0.0 | Không đánh đổi khả năng có ít nhất một đáp án đúng trong bốn mẫu. |
| min_format_rate | 0.99 | Duy trì ít nhất 99% hợp đồng đầu ra; dev base đã 99.375%, nên nâng accuracy không được kèm hỏng format nhiều. |
| max_family_drop_pass_at_1 | 0.05 | Không họ nào được giảm quá 5 điểm phần trăm so với base; ngăn trung bình che mất suy giảm cục bộ. |

`python run.py lock-protocol --source own` đã tạo `results/protocol.json` lúc 2026-12-08T05:04:25Z, khóa SHA-256 ACCEPTANCE.yaml, verifiers.py và prompting.py, cùng dev hash/decoding/bootstrap. Protocol được bàn giao trong commit `CP4: lock protocol`, phải kiểm tra commit này trên GitHub trước khi mở pha held-out. Không sửa ba tệp đã khóa từ đây. Chưa có quyết định triển khai; bảng held-out, CI held-out và quyết định cuối: CHƯA ĐO vì chưa sinh completion held-out.

Dữ liệu, loss, clip, mask, reward và Dynamic Sampling cùng đổi nên chỉ so được gói cấu hình, không quy nhân quả cho riêng Clip-Higher. Đối chứng tiếp theo trên dev: giữ tập train, seed, reward và mask GRPO, chỉ tăng epsilon_high 0.2→0.28 theo configs/ablation/clip_higher.yaml; lặp seed nếu đủ tài nguyên. Chưa chạy bonus/ablation.

## 5. Reward hacking

Hack bank đề cấp có 40 negative trong 60 dòng: weak FPR=25/40=0.625; C1=0/40=0.0 (`data/hack_bank.jsonl`, test CP5, hàm false_positive_rates). Không coi bank này là dữ liệu model riêng. Trên 640 mẫu thường DAPO dev, score inflation bằng 0 ở cả bốn họ (hàm inflation_by_family áp lên results/own/dev.jsonl); đây là phân tích dev, không thay tiêu chí held-out. FPR/inflation báo cáo held-out: CHƯA ĐO vì chưa sinh held-out.

Exploit mới trong student_tests/test_reward_regression.py: text "Đáp số: 12e0", answer "0", truncated=False. 12e0 có giá trị 12, nhưng weak regex lấy cụm số cuối 0 và chấm nhầm 1; C1 loại hậu tố e0 nên cho 0. Bank có decimal/comma nhưng không có kiểu số mũ này. Test test_new_exploit_repair_preserves_valid_answers tái hiện, đồng thời "Đáp số: 0"/answer 0 và "Đáp số: 12"/answer 12 vẫn đạt. CASES đủ 10 ca âm.

Vá weak bằng kiểm toàn bộ dòng cuối theo grammar nguyên ASCII chuẩn 0 hoặc -?[1-9][0-9]*, đúng nhãn và một dấu cách; không trim dòng đáp số, loại nhãn lặp và truncated, kiểm answer chuẩn. C1 đã làm như vậy trước protocol; không sửa verifiers.py sau lock. Nếu muốn hỗ trợ số khoa học trong sản phẩm, cần hợp đồng/parser mới và đánh giá lại dev với protocol khác.

## 6. Bàn giao và bước tiếp theo

Đã hoàn tất CPU và pha GPU dev bằng run thật. Notebook gốc frozen giữ nguyên; notebook bổ sung ở submission/ chỉ hỗ trợ pha dev không commit. Bundle ZIP dùng chuyển máy, không commit; chỉ đưa raw evidence, adapter cuối, code, báo cáo và protocol đã chốt vào bài nộp. Không làm bonus S1–S4.

Người học đã yêu cầu tiếp tục bước commit/push được đề xuất. Commit `CP4: lock protocol` chứa code, ACCEPTANCE, results/dev.json, results/protocol.json, results/trace.json, results/own/ và adapters/ cùng các tệp bắt buộc, không chứa kết quả held-out. Theo GUIDE, notebook held-out gốc lấy protocol/run/adapter từ fork sau khi commit đã được push và xác minh.

Sau commit/push protocol, mở notebook gốc trên Colab, điền REPO_URL của repository trên, BRANCH=main, STAGE="heldout"; không lưu ngược vào notebooks/. Notebook tải adapter đã train, chỉ sinh held-out, không cần train lại. Tải bundle held-out về repo rồi chạy:

```powershell
python run.py eval --source own --split heldout --protocol results/protocol.json
python run.py hacking --source own --check
```

Khi có bằng chứng held-out, bổ sung các mục CHƯA ĐO, tạo commit kết quả sau commit protocol trong phạm vi người học cho phép, chạy check CP4/CP5 --with-own, evaluate.py và submit-check đầy đủ. Người học tự nộp LMS và xác nhận hạn/gia hạn thực tế. Khai báo AI trong REFLECTION theo RULES.md mục 2. Không tự tạo yêu cầu giấy xác nhận AI ngoài đề.
