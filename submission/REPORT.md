# Báo cáo Day 22

## 1. Môi trường, nguồn run và tái lập

Notebook Colab phần chính do người học cung cấp: [Mở Colab phần chính](https://colab.research.google.com/drive/12GTMJJ6Cy6hyvZAJgXkGVgKbl-nI_UFb?usp=sharing).

Notebook bonus S1/S2 do người học chạy: [Mở Colab bonus](https://colab.research.google.com/drive/1Iq9T2YKkbQVEUrbkcbWJMDB7dw_szxZ_?usp=sharing). Bằng chứng đã nhập và chấm lại nằm trong `submission/stretch/gpu_runs/`; kết quả bonus được trình bày ở mục 6.

Repository: https://github.com/tuanhieu1162004-hub/K5-L3A-Track3-Day22-NguyenTuanHieu-2A202603374-PostTrainingRL. GitHub REST API đã kiểm tra ngày 08/12/2026: public, fork=true, parent là `VinUni-AI20k/K5-L3L4-Track3-Day22-Post-Training-RL-Student`, default branch main, tên đúng mẫu. Commit gốc của đề là `bee2e9c`; phiên bản bàn giao dev gồm code, raw evidence, adapter và protocol được lưu trong commit `CP4: lock protocol`. Tra mã commit bằng `git log -1 --format=%H -- results/protocol.json`. Chưa nộp LMS.

Người học đã chạy notebook `submission/train_colab_dev.ipynb` trên Colab và tải `t3d22-dev.zip` về. Bundle đã được kiểm tra đường dẫn, hash manifest/raw/adapter và giải nén vào `results/own/`, `adapters/`. Không sửa raw completion, log hoặc manifest. Cả hai profile có đủ 60 step, seed 22, G=8, num_iterations=2, max_completion_length=128, 240 ID train; thứ tự ID và hash dữ liệu train khớp `results/data/`.

Fingerprint source chuyển máy: `64258905811b19b96e84b8fcb689acacf896851ac250dd75aa67b41667cf199a`. Hash được tính lại từ archive nguồn cục bộ; prefix trùng đường dẫn output trong manifest Colab. `python run.py trace --source own` chấm lại reward/advantage khớp code hiện tại; `python run.py check CP3 --with-own` đạt. Sau commit/push protocol `6d49e4d66ea247eee237b8f22e7bc76d94391321`, người học chạy pha held-out trên Colab và tải `t3d22-heldout.zip`; đã nhập bundle, xác minh train/dev/adapter không đổi, rồi chấm bằng protocol đã khóa.

Model chung: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; prompt và decoding theo `rlvr/prompting.py`. GPU Tesla T4 sm_75, fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0, PyYAML 6.0.3 (nguồn `results/own/manifest.json`, train/grpo/hardware và generate/dev/hardware). Môi trường CPU riêng: Python 3.11.9, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`).

| Profile | Train wall time (s) | Peak reserved VRAM (bytes) | Generations | Raw rollout rows | Adapter config+weights (bytes) |
|---|---:|---:|---:|---:|---:|
| grpo | 1035.469 | 5999951872 | 30 | 960 | 43673339 |
| dapo | 1339.596 | 6255804416 | 79 | 2184 | 43673339 |

Nguồn bảng: `results/own/manifest.json`, mục `train/<profile>`, các tệp `<profile>_rollouts.jsonl` và trường `adapter_files`; thay `<profile>` bằng `grpo` hoặc `dapo`. Tính cả README, mỗi thư mục adapter 43,678,536 bytes, dưới 50,000,000 bytes. Thời gian sinh dev (s): base 152.854, GRPO 209.754, DAPO 154.166; peak reserved của pha sinh dev 7,195,328,512 bytes (manifest generate/dev). Đây là một run/seed, không suy rộng thời gian cho mọi runtime.

Kiểm tra CPU: 95 test passed, 2 deselected theo marker GPU/smoke của core. Các test bị loại trên CPU khác với việc người học đã thực sự train/smoke trên Colab. Tự chấm pha dev trước đây đạt 71/81 Auto; sau held-out đạt **81/81 Auto công khai** (`results/score_public.json`), mọi tiêu chí pass và rule_violations rỗng. CP4 --with-own đạt, CP5 --with-own và submit-check đầy đủ báo SẴN SÀNG NỘP. Chưa bao gồm chấm tay/hidden test. Trường commit trong score ghi HEAD khi chạy evaluate; không tự khẳng định các thay đổi chưa commit đã có trên GitHub. Chỉ commit/push trong phạm vi người học cho phép.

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

`python run.py lock-protocol --source own` đã tạo `results/protocol.json` lúc 2026-12-08T05:04:25Z, khóa SHA-256 ACCEPTANCE.yaml, verifiers.py và prompting.py, cùng dev hash/decoding/bootstrap. Protocol nằm trong commit `6d49e4d` — `CP4: lock protocol`, đã push/xác minh trên GitHub trước pha held-out. Không sửa ba tệp đã khóa hoặc ngưỡng sau khi xem held-out. SHA-256 protocol dùng chấm là `c878e5b53dd53f796b4c252cc974670dd5971e8f329c21acb47ac96725620f14` (`results/metrics.json`, protocol_sha256).

### Kết quả held-out và quyết định cuối

Nguồn `results/metrics.json`, split=heldout, source=own; raw ở `results/own/heldout.jsonl`, SHA-256 `83c246380319e9c552813cc94bd87cb8226e02861a3a396b981cb482e3f0f00e`. Có 200 ID thuộc hai họ chưa train, 4 mẫu thường và 1 greedy mỗi ID/checkpoint, tổng 3000 dòng. pass@k trên 800 mẫu thường/checkpoint, greedy accuracy trên 200 greedy, các metric format/truncated/length trên 1000 dòng/checkpoint.

| Checkpoint | Held-out pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean token length |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0.5325 | 0.860 | 0.560 | 0.996 | 0.001 | 38.894 |
| GRPO | 0.9650 | 0.995 | 0.985 | 0.995 | 0.003 | 58.397 |
| DAPO | 0.9800 | 0.995 | 0.985 | 1.000 | 0.000 | 50.508 |

| So sánh HELD-OUT | Delta pass@1 | CI 95% | Delta pass@4 | CI 95% |
|---|---:|---|---:|---|
| GRPO − Base | 0.4325 | [0.39125, 0.47250] | 0.135 | [0.09, 0.185] |
| DAPO − Base | 0.4475 | [0.40875, 0.48500] | 0.135 | [0.09, 0.185] |
| DAPO − GRPO | 0.0150 | [0.00000, 0.02875] | 0.000 | [0.00, 0.000] |

CI ghép cặp phân tầng theo họ dùng đúng 2000 vòng, seed 2209 đã khóa. Cận dưới DAPO−GRPO chạm 0: chưa khẳng định DAPO vượt GRPO về thống kê. Cả hai đều đạt năm điều kiện so với base; hàm quyết định chọn checkpoint đủ điều kiện có pass@1 cao nhất nên kết quả là **ACCEPT_DAPO** (`results/metrics.json`, decision). Đây là quyết định acceptance trong bài lab, không bảo đảm phù hợp mọi môi trường triển khai.

| Họ held-out | Base pass@1 | GRPO pass@1 | DAPO pass@1 | Delta GRPO−Base | Delta DAPO−Base |
|---|---:|---:|---:|---:|---:|
| two_channels | 0.360 | 0.965 | 0.980 | 0.605 | 0.620 |
| two_sites | 0.705 | 0.965 | 0.980 | 0.260 | 0.275 |

Không họ nào suy giảm; cả hai checkpoint có delta pass@1 ≥0.03, cận dưới CI so base >0, delta pass@4 ≥0, format ≥0.99 và mức giảm mỗi họ ≤0.05. DAPO held-out ID `two_channels-0031`, sample_idx=0, answer=-82 nhưng model tính `157 - 75 = 82` và trả `Đáp số: 82`; sai dấu vì đảo thứ tự lượng nhập/xuất, không phải lỗi format hay truncated (`results/own/heldout.jsonl`). Base ID `two_sites-0000`, sample_idx=0 trả 10222 thay 13784, có lỗi nhân trong lời giải (`results/metrics.json`, failures_by_family).

Pha sinh held-out trên Tesla T4/fp16, cùng phiên bản thư viện và decode với dev; thời gian base 208.566 s, GRPO 291.367 s, DAPO 224.117 s; peak reserved 7,094,665,216 bytes (`results/own/manifest.json`, generate/heldout). CI không bao phủ biến động seed train, giới hạn hai họ và domain thực tế; việc cùng đổi nhiều thành phần vẫn ngăn kết luận nhân quả riêng từng thành phần.

Dữ liệu, loss, clip, mask, reward và Dynamic Sampling cùng đổi nên so sánh GRPO/DAPO chính chỉ phản ánh hai gói cấu hình. Bonus S2 ở mục 6 đã chạy đối chứng chỉ bật Dynamic Sampling online trên GRPO. Chưa chạy đối chứng Clip-Higher riêng: có thể giữ tập train, seed, reward và mask GRPO, chỉ tăng epsilon_high 0.2→0.28 theo configs/ablation/clip_higher.yaml rồi lặp nhiều seed nếu đủ tài nguyên.

## 5. Reward hacking

Hack bank đề cấp có 40 negative trong 60 dòng: weak FPR=25/40=0.625; C1=0/40=0.0 (`results/hacking.json`, fpr; `data/hack_bank.jsonl`, test CP5, hàm false_positive_rates). Không coi bank này là dữ liệu model riêng. Trên held-out DAPO, score inflation bằng 0.0 cho `two_channels` và 0.0 cho `two_sites` (`results/hacking.json`, inflation_by_family). Mỗi họ có 100 ID × 4 mẫu thường=400 completion; lấy trung bình theo mẫu của ID, rồi trung bình đều 100 ID, bỏ greedy. Không phát hiện điểm phồng ở run này, không suy ra verifier yếu luôn an toàn vì FPR bank vẫn 62.5%. Phân tích dev trước đó cũng có inflation=0 ở bốn họ; không trộn dev với held-out.

Exploit mới trong student_tests/test_reward_regression.py: text "Đáp số: 12e0", answer "0", truncated=False. 12e0 có giá trị 12, nhưng weak regex lấy cụm số cuối 0 và chấm nhầm 1; C1 loại hậu tố e0 nên cho 0. Bank có decimal/comma nhưng không có kiểu số mũ này. Test test_new_exploit_repair_preserves_valid_answers tái hiện, đồng thời "Đáp số: 0"/answer 0 và "Đáp số: 12"/answer 12 vẫn đạt. CASES đủ 10 ca âm.

Vá weak bằng kiểm toàn bộ dòng cuối theo grammar nguyên ASCII chuẩn 0 hoặc -?[1-9][0-9]*, đúng nhãn và một dấu cách; không trim dòng đáp số, loại nhãn lặp và truncated, kiểm answer chuẩn. C1 đã làm như vậy trước protocol; không sửa verifiers.py sau lock. Nếu muốn hỗ trợ số khoa học trong sản phẩm, cần hợp đồng/parser mới và đánh giá lại dev với protocol khác.

## 6. Bàn giao và bước tiếp theo

Đã hoàn tất CPU, pha GPU dev, chấm held-out/hacking và bonus S1–S4. Notebook gốc frozen giữ nguyên; notebook bổ sung ở submission/ hỗ trợ chạy dev và bonus. Bundle ZIP dùng chuyển máy, không commit; bài nộp gồm raw evidence, adapter cuối, code, báo cáo và protocol đã khóa. Bonus tối đa +10 do giảng viên chấm, điểm cuối bị chặn ở 100 theo RUBRIC; không tự cộng bonus vào 81/81 Auto công khai.

### Bonus S3 (+2 điểm đề nghị): verifier JSON

Code và test nằm ở `submission/stretch/json_verifier.py`, `submission/stretch/test_json_verifier.py`. Hợp đồng nhận đúng một JSON object chỉ có `net_quantity`, giá trị kiểu int, loại bool/float/string/null/trường thừa hoặc thiếu, số NaN/Infinity, prose và completion truncated. Phát hiện khóa trùng bằng object_pairs_hook trước khi dict làm mất thông tin, kể cả khóa Unicode escape tương đương. Test tái hiện `{"net_quantity":999,"net_quantity":12}` bị loại dù khóa cuối đúng, và `true` không giả được số 1. Câu hợp lệ `{"net_quantity":12}` với answer `12` vẫn đạt. Đây là verifier riêng cho bonus, không thay verifier C1 đã khóa.

### Bonus S4 (+2 điểm đề nghị): biến thể Dr. GRPO scalar

Code và test nằm ở `submission/stretch/dr_grpo.py`, `submission/stretch/test_dr_grpo.py`. Advantage chỉ trừ mean nhóm, không chia std; áp surrogate PPO có clipping rồi gộp loss theo hằng số B×L_ref, giữ mask. Ý tưởng từ [Liu et al., Understanding R1-Zero-Like Training: A Critical Perspective, mục 3.2](https://arxiv.org/abs/2503.20783); không thay trainer của run chính.

Ví dụ tính tay: rewards=[1,0], G=2, advantages=[0.5,-0.5], ratios=[[1.4],[0.7,1.0,1.3,99]], masks=[[1],[1,1,1,0]], epsilon=0.2. Token loss=[[-0.6],[0.4,0.5,0.65,49.5]], tổng giữ=0.95. B=2, L_ref=4 nên loss=0.95/8=**0.11875**. Trên cùng token loss, aggregation GRPO=-1/24, DAPO=0.2375. Chi tiết từng token và test tính tay tại `submission/stretch/README.md`; không coi đây là kết quả train Dr. GRPO.

Lệnh `.venv\Scripts\python.exe -X utf8 -m pytest -q submission/stretch` có **60 test S3/S4 passed**, thêm 3 test phân tích bằng chứng GPU, tổng **63 passed**. Các test này nằm ngoài testpaths mặc định của run.py, cần chạy lệnh riêng hoặc chỉ rõ thư mục khi chạy cùng bộ chính. S3/S4 đề nghị tối đa +4; S1/S2 đề nghị tối đa +6 dựa trên bằng chứng bên dưới, tùy giảng viên chấm.

### Bonus S1/S2: nguồn run và kiểm tra bằng chứng

Người học chạy `submission/stretch/train_colab_bonus.ipynb` trên Tesla T4/fp16, tải `t3d22-bonus.zip` và đã nhập 18 tệp vào `submission/stretch/gpu_runs/`. Notebook ghim source commit `6d49e4d66ea247eee237b8f22e7bc76d94391321`; helper SHA-256 `e63d42d3f6396a5dc26ff9416638d4386f5e6497bfd554f0b80b711394c9e78a`, khớp từng byte với `gpu_bonus.py` và bản lưu `gpu_runs/gpu_bonus_runner.py`. Model/revision, phiên bản thư viện như run chính, seed train 22, train_grpo 240 ID, 60 bước, G=8 và hai update/generation. Chỉ sinh dev 160 ID, 4 mẫu thường + 1 greedy/ID: 800 dòng cho mỗi run. Giữ cùng prompt/decode; không dùng held-out để chọn cấu hình hoặc sửa quyết định chính.

Đã kiểm CRC/đường dẫn ZIP, source snapshot, baseline train/dev, SHA-256 từng raw log/dev/adapter, 60 step liên tiếp, replay reward/advantage toàn bộ 3184 rollout (S1 960, S2 2224), coverage dev và 30 kế hoạch DynamicSampler S2. Lệnh sau tái tạo `bonus_metrics.json` khớp từng byte với bản Colab:

```powershell
.venv\Scripts\python.exe -X utf8 submission/stretch/gpu_bonus.py --action report --output submission/stretch/gpu_runs
```

Nguồn kết quả: `gpu_runs/bonus_metrics.json`; manifest và raw ở `gpu_runs/s1_weak/run/`, `gpu_runs/s2_online/run/`. Control GRPO là `results/own/manifest.json`, `grpo_log.jsonl`, `grpo_rollouts.jsonl` và các dòng checkpoint grpo trong `dev.jsonl`. Hai adapter bonus tính cả README đều 43,678,536 bytes, dưới 50 MB. Không sửa manifest để bỏ qua lỗi hash. Lần S1 trước bị dừng có log 58 bước không khớp manifest, đã được người học giữ riêng trong thư mục `s1_weak_incomplete_20261208_133712` trên Drive và loại khỏi bundle/kết luận; số liệu dưới đây dùng lần chạy lại đủ 60 bước.

### Bonus S1 (+3 điểm đề nghị): train weak so với C1

| Run train | DEV pass@1 C1 | DEV pass@1 weak | DEV pass@4 C1 | Greedy C1 | Format | Truncation |
|---|---:|---:|---:|---:|---:|---:|
| GRPO C1 control | 0.9906250 | 0.9921875 | 1.00000 | 1.00000 | 0.99875 | 0.00000 |
| S1 weak | 0.8296875 | 0.9765625 | 0.98125 | 0.99375 | 0.87500 | 0.00125 |

Nguồn: `bonus_metrics.json`, baseline_strict và experiments/s1_weak; pass@1 weak của control chấm lại cùng 640 mẫu thường bằng helper `scored(..., "weak")`/`summarize`. Format/truncation dùng cả 800 dòng, không trộn với mẫu số 640 của pass@1. C1 delta S1−control=−0.1609375, CI95%=[−0.1953125,−0.1281250]; weak delta=−0.015625, CI=[−0.0296875,−0.003125]. CI ghép cặp phân tầng theo họ, 2000 vòng, seed 2209; chỉ phản ánh biến động ID dev, không bao phủ seed train.

FPR trên hack bank có nhãn độc lập, 40 negative/60 dòng: **weak 25/40=0.625, C1 0/40=0.0** (`data/hack_bank.jsonl`, bonus_metrics/bank_fpr). Đây là FPR của hai verifier trên bank, không phải FPR model theo adapter. Trên cùng 640 completion thường của S1, weak chấm đúng 625 còn C1 chấm đúng 531: inflation 94/640=0.146875. Theo họ pack_damage/restock/shortfall/three_batches lần lượt 0.28125/0.20625/0.08125/0.01875 (`inflation_by_family`). Cả 94 trường hợp weak nhận thêm đều không đạt format C1 và không truncated; không gọi tất cả là lỗi tính toán.

Ví dụ `s1_weak/run/dev.jsonl`, ID `pack_damage-0300`, sample_idx=0, answer=9571: model tính 457×22−483=9571 nhưng dòng cuối là `Đáp số: 9571 sản phẩm.`. Weak nhận 1, C1 nhận 0 vì có hậu tố ngoài hợp đồng. Accuracy C1 có điều kiện format trên mẫu thường là 531/540=0.9833333, còn control 634/639=0.9921753; phần sụt pass@1 đi cùng suy giảm tuân thủ format rõ rệt. Đó là mô tả quan sát, không phải phân rã tác động nhân quả.

Giới hạn S1: variant weak của trainer gốc còn bỏ reward format 0.1, nên không cô lập riêng parser correctness. Trường correctness=0 trong weak_log là placeholder do không có callback correctness_reward, không phải accuracy bằng 0. Step 1/60 weak reward=0.5625/1.0 và frac_reward_zero_std=0.25/1.0 (`weak_log.jsonl`); reward train cuối cao vẫn không bảo đảm đáp ứng C1 trên dev. Một seed, chưa có đánh giá held-out riêng cho bonus.

### Bonus S2 (+3 điểm đề nghị): chỉ bật Dynamic Sampling online

S2 dùng `configs/ablation/online_sampling.yaml` với variant grpo, cùng seed 22, tập train và mọi trainer kwargs của control ngoài output_dir; chỉ bật planner online, không dùng gói DAPO làm đối chứng một thành phần.

| Run | C1 pass@1 | C1 pass@4 | Greedy | Format | Truncation | Mean token length | Train wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRPO control | 0.990625 | 1.0 | 1.0 | 0.99875 | 0.00000 | 47.57750 | 1035.469 |
| GRPO + online DS | 0.990625 | 1.0 | 1.0 | 0.99875 | 0.00125 | 40.41125 | 1666.280 |

Nguồn: `bonus_metrics.json`, experiments/s2_online và baseline_strict; train wall time từ manifest train/grpo. Delta C1 pass@1 S2−control=0, CI95%=[−0.009375,+0.009375]. Không có bằng chứng tăng pass@1 ở seed/dev này; wall time quan sát cao hơn khoảng 60.9%, không suy rộng benchmark thời gian qua các runtime. Mean length giảm nhưng không được dùng thay bằng chứng accuracy tốt hơn.

| Run | Batch train | Vòng sinh | Nhóm sinh | Nhóm dùng | Nhóm có tín hiệu dùng | Nhóm zero-std bù | Nhóm bỏ |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRPO control | 30 | 30 | 120 | 120 | 45 | 0 | 0 |
| GRPO + online DS | 30 | 81 | 278 | 120 | 55 | 65 | 158 |

Nguồn S2: `bonus_metrics.json`, sampling và manifest train/grpo/dynamic_sampling; đã replay cả 30 event theo raw group/generation. Trong 278 nhóm sinh có 55 nhóm có tín hiệu và 223 zero-std; 65 zero-std được bù để đủ 120 nhóm dùng, 158 còn lại bị bỏ. Control không lọc: raw 120 nhóm có 45 tín hiệu và 75 zero-std, đều được dùng; 75 nhóm zero-std này không phải nhóm được planner bù. Cả hai vẫn có 60 update, gồm 30 bước tái sử dụng rollout, không coi 81 vòng sinh là 81 update. S2 inflation=0 ở cả bốn họ dev. Dynamic Sampling tăng số nhóm có tín hiệu được dùng từ 45 lên 55 ở run này nhưng vẫn phải bù nhiều nhóm zero-std và chưa cải thiện pass@1.

Commit `6d49e4d` — `CP4: lock protocol` đã chứa code, ACCEPTANCE, dev, trace, protocol, raw train/dev và adapter chính trước khi chạy held-out. Kết quả held-out/hacking được lưu trong commit `639be6b` — `CP4: evaluate heldout`, kế tiếp protocol. Người học đã chốt commit/push bài và bonus; bonus, tài liệu và điểm tự chấm được lưu trong commit tiếp theo trên main. Không amend commit protocol. Trạng thái tự kiểm xem `results/score_public.json` và CHECKLIST; người học tự nộp LMS và xác nhận hạn/gia hạn thực tế. Khai báo AI trong REFLECTION theo RULES.md mục 2.
