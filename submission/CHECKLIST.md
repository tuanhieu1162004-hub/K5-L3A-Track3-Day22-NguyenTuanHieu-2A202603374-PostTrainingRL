# Checklist thực hiện Day 22

- [x] Đọc README, GUIDE, RULES, LAB_RULES, RUBRIC, CHECKPOINTS, SUBMISSION và mẫu báo cáo.
- [x] CP0: cài môi trường khóa phiên bản, tạo `results/preflight.json`, qua kiểm tra CP0.
- [x] CP1: parser/fingerprint tổng quát, split không trùng; seed 22; 240 ID calibration; 8 test qua.
- [x] CP2: verifier C0/C1, EOS, reward, penalty, advantage/std mẫu, clip và masked loss; 10 negative case; 27 test checkpoint qua.
- [x] CP3: profile GRPO/DAPO và DynamicSampler; 13 test CPU qua.
- [x] CP4 CPU: pass@k, paired bootstrap phân tầng, summary; 11 test qua; đã có dev thật, chọn năm threshold và tạo protocol trước held-out.
- [x] CP5 CPU: FPR/inflation, exploit mới có test và mô tả vá; báo cáo đủ 7 câu phản tư, khai báo AI; các mục held-out chưa chạy ghi CHƯA ĐO.
- [x] Toàn bộ 95 test CPU qua, 2 test GPU/smoke bị loại theo marker; tự chấm sau nhập bundle dev đạt 71/81 Auto (`results/score_public.json`); submit-check CPU sẵn sàng.
- [x] FROZEN.sha256 nguyên vẹn, chỉ sửa file cho phép; công cụ kiểm không phát hiện vi phạm kỹ thuật.
- [x] Kiểm tra metadata GitHub: repository public, tên đúng mẫu, nhánh mặc định main.
- [x] Người học yêu cầu tiếp tục bước commit/push đã đề xuất cho protocol và pha dev.
- [x] Đã khai báo phạm vi hỗ trợ AI theo RULES mục 2; không tự yêu cầu giấy xác nhận AI riêng.
- [x] Đối chiếu ảnh slide 92/104 người học cung cấp: nội dung Đánh giá, so cùng điều kiện, chọn trên dev và báo cáo held-out; bổ sung câu phản tư 7 và phân biệt với phần giải thích RLVR/SFT/DPO.
- [x] Chuẩn bị notebook bổ sung `submission/train_colab_dev.ipynb` và công cụ đóng gói source chưa commit `submission/prepare_colab.py`; người học đã chạy pha dev Colab T4, bundle đã được kiểm tra và nhập vào repo.
- [x] GPU dev: GRPO/DAPO đủ 60 bước, hai adapter dưới 50 MB; check-run, trace và CP3 --with-own đạt.
- [x] Đánh giá dev: 160 bài, ba checkpoint cùng decode/revision, raw hash hợp lệ; điền năm threshold và tạo results/protocol.json trước held-out.
- [ ] Xác minh commit `CP4: lock protocol` và nhánh main trên GitHub trước khi chạy held-out.
- [ ] GPU held-out: sinh completion từ protocol đã commit, eval/hacking, bổ sung báo cáo và kiểm đầy đủ.
- [ ] Push lên fork khi được người dùng cho phép; người học tự nộp link lên LMS.
- [ ] Người học kiểm tra ngày lab, hạn nộp/gia hạn thực tế trên LMS.

Phần GPU chỉ được đánh dấu hoàn tất khi có bằng chứng run thật. Không dùng fixture mock làm kết quả thực nghiệm.

Nếu chưa chốt commit, có thể chạy riêng pha dev từ archive `.work/t3d22-colab-dev-source.zip` bằng notebook bổ sung. Đây là bước chuẩn bị/run dev, không thay bằng chứng lịch sử commit khi nộp và không cho phép bỏ qua commit lock protocol trước held-out. Notebook gốc trong `notebooks/` giữ nguyên.

Người học tự nộp LMS. `LAB_RULES.md` là hướng dẫn cục bộ, người học đã xóa khỏi workspace; không tạo lại hoặc đưa vào commit.

`results/score_public.json` do evaluate.py sinh từ thư mục làm việc hiện tại. Trường commit là HEAD tại lúc tự chấm (bee2e9c sau khi hủy commit), không có nghĩa các thay đổi đã nằm trong commit đó. Khi người học chốt và cho phép commit, cần tự chấm lại trên phiên bản sẽ nộp.

Pha dev đã xác minh: check-run và CP3 --with-own đạt; trace chấm lại khớp; evaluate.py đạt 71/81 Auto. Còn R5.3/R5.4/R6.1 (10 điểm) cần protocol được commit trước held-out và bằng chứng held-out thật. Không chạy held-out trước khi xác minh commit protocol trên GitHub.
