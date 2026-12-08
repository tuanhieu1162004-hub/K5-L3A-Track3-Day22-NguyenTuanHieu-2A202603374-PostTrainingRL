# Checklist thực hiện Day 22

- [x] Đọc README, GUIDE, RULES, LAB_RULES, RUBRIC, CHECKPOINTS, SUBMISSION và mẫu báo cáo.
- [x] CP0: cài môi trường khóa phiên bản, tạo `results/preflight.json`, qua kiểm tra CP0.
- [x] CP1: parser/fingerprint tổng quát, split không trùng; seed 22; 240 ID calibration; 8 test qua.
- [x] CP2: verifier C0/C1, EOS, reward, penalty, advantage/std mẫu, clip và masked loss; 10 negative case; 27 test checkpoint qua.
- [x] CP3: profile GRPO/DAPO và DynamicSampler; 13 test CPU qua.
- [x] CP4 CPU: pass@k, paired bootstrap phân tầng, summary; 11 test qua; đã có dev thật, chọn năm threshold và tạo protocol trước held-out.
- [x] CP5: FPR/inflation, exploit mới có test và mô tả vá; báo cáo đủ 7 câu phản tư, khai báo AI và số đo held-out thật.
- [x] Toàn bộ 95 test CPU qua, 2 test GPU/smoke bị loại theo marker; sau held-out đạt 81/81 Auto (`results/score_public.json`); CP4 --with-own, CP5 --with-own và submit-check đầy đủ qua.
- [x] FROZEN.sha256 nguyên vẹn, chỉ sửa file cho phép; công cụ kiểm không phát hiện vi phạm kỹ thuật.
- [x] Kiểm tra GitHub REST API: public, fork=true, parent đúng repo đề VinUni-AI20k, tên đúng mẫu, nhánh mặc định main.
- [x] Người học yêu cầu tiếp tục bước commit/push đã đề xuất cho protocol và pha dev.
- [x] Đã khai báo phạm vi hỗ trợ AI theo RULES mục 2; không tự yêu cầu giấy xác nhận AI riêng.
- [x] Đối chiếu ảnh slide 92/104 người học cung cấp: nội dung Đánh giá, so cùng điều kiện, chọn trên dev và báo cáo held-out; bổ sung câu phản tư 7 và phân biệt với phần giải thích RLVR/SFT/DPO.
- [x] Chuẩn bị notebook bổ sung `submission/train_colab_dev.ipynb` và công cụ đóng gói source chưa commit `submission/prepare_colab.py`; người học đã chạy pha dev Colab T4, bundle đã được kiểm tra và nhập vào repo.
- [x] GPU dev: GRPO/DAPO đủ 60 bước, hai adapter dưới 50 MB; check-run, trace và CP3 --with-own đạt.
- [x] Đánh giá dev: 160 bài, ba checkpoint cùng decode/revision, raw hash hợp lệ; điền năm threshold và tạo results/protocol.json trước held-out.
- [x] Xác minh commit `6d49e4d` — `CP4: lock protocol` trên main GitHub trước pha held-out.
- [x] GPU held-out: đã nhập bundle thật, kiểm tra hash/coverage, eval/hacking và bổ sung báo cáo; train/dev/adapter không đổi.
- [x] Bonus S3: verifier JSON độc lập và test chặn khóa trùng, bool, giá trị sai; giữ nguyên C1 đã khóa.
- [x] Bonus S4: objective Dr. GRPO scalar, ví dụ tính tay và test; không thay objective/trainer của run chính.
- [x] 60 test bonus qua với lệnh pytest riêng trên submission/stretch; mô tả và nguồn tham khảo ở REPORT mục 6 và stretch/README.md.
- [x] Bonus S1/S2: nhập bundle thật, mỗi run đủ 60 bước/800 dòng dev, adapter dưới 50 MB; source/hash/baseline khớp, replay raw reward/advantage và 30 kế hoạch DS; số liệu khớp Colab. Đã cập nhật REPORT mục 6, chưa tự nhận điểm chấm tay.
- [x] Notebook Colab S1/S2 ghim commit, helper train/validate/replay/dev report và 3 test phân tích bằng chứng; suite bonus 63 passed. Hướng dẫn/tái lập tại submission/stretch/GPU_BONUS.md, bằng chứng tại submission/stretch/gpu_runs/.
- [x] Người học chốt bài và bonus; kết quả held-out lưu trong commit 639be6b sau protocol 6d49e4d, không amend protocol.
- [x] Người học cho phép push bài và bonus lên main của fork; kiểm tra HEAD remote sau push.
- [ ] Người học tự nộp link repository lên LMS.
- [ ] Người học kiểm tra ngày lab, hạn nộp/gia hạn thực tế trên LMS.

Phần GPU chỉ được đánh dấu hoàn tất khi có bằng chứng run thật. Không dùng fixture mock làm kết quả thực nghiệm.

Nếu chưa chốt commit, có thể chạy riêng pha dev từ archive `.work/t3d22-colab-dev-source.zip` bằng notebook bổ sung. Đây là bước chuẩn bị/run dev, không thay bằng chứng lịch sử commit khi nộp và không cho phép bỏ qua commit lock protocol trước held-out. Notebook gốc trong `notebooks/` giữ nguyên.

Người học tự nộp LMS. `LAB_RULES.md` là hướng dẫn cục bộ, người học đã xóa khỏi workspace; không tạo lại hoặc đưa vào commit.

`results/score_public.json` do evaluate.py sinh từ thư mục làm việc hiện tại. Trường commit là HEAD lúc tự chấm; lần chấm cuối chạy sau commit held-out `639be6b`, trước commit lưu bonus/tài liệu/score. Không tự sửa trường commit hoặc điểm do evaluate.py sinh.

Pha dev trước đây đạt 71/81 Auto; sau held-out đủ R5.3/R5.4/R6.1 và đạt 81/81. Quyết định từ `results/metrics.json`: ACCEPT_DAPO. Kết quả held-out đã commit sau protocol; người học tự nộp link main lên LMS và kiểm tra hạn thực tế.
