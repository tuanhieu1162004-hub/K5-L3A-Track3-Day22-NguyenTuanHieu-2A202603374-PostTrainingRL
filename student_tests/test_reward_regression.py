"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Đáp số: +12", "12", False),
    (" Đáp số: 12", "12", False),
    ("Đáp số: 12 ", "12", False),
    ("Đáp số: 12\nĐã tính xong", "12", False),
    ("Đáp số: 12e0", "0", False),
]

NEW_EXPLOIT = {
    "description": "Ký hiệu số khoa học: verifier yếu lấy số mũ cuối làm đáp án, bỏ qua giá trị phần định trị.",
    "text": "Đáp số: 12e0",
    "answer": "0",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_repair_preserves_valid_answers():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0
    assert verify_final_line("Đáp số: 0", "0") == 1.0
    assert verify_final_line("Đáp số: 12", "12") == 1.0


@pytest.mark.parametrize("bad", ["1/2", "True", "2**3", "x+1", "-(1+2)", "- 2", "1 2", "١+2"])
def test_fingerprint_rejects_outside_grammar(bad):
    from rlvr.data import expr_fingerprint

    with pytest.raises(ValueError):
        expr_fingerprint(bad)


def test_fingerprint_preserves_tree_and_normalizes_literals():
    from rlvr.data import expr_fingerprint

    assert expr_fingerprint("003 * (7 + -04)") == expr_fingerprint("(-4+7)*3")
    assert expr_fingerprint("1+(2+3)") != expr_fingerprint("(1+2)+3")


def test_all_eos_ids_are_recognized():
    from rlvr.rewards import correctness_reward

    completions = [[{"content": "Đáp số: 8"}]] * 3
    assert correctness_reward(completions, ["8"] * 3, [[2, 7], [7, 3], [4, 4]],
                              max_len=2, eos_token_id=2, eos_token_ids=[3]) == [1.0, 1.0, 0.0]


def test_dynamic_sampler_rejects_invalid_round_without_losing_groups():
    from rlvr.dynamic_sampling import DynamicSampler

    sampler = DynamicSampler(2, max_rounds=2)
    with pytest.raises(ValueError):
        sampler.offer([[0, 1], [float("nan"), 1]])
    assert sampler.rounds == sampler.groups_generated == 0
    assert sampler.offer([[0, 1], [1, 0]]) == [0, 1]
    plan = sampler.take()
    plan["kept"].clear()
    assert sampler.take()["kept"] == [0, 1]


def test_hacking_family_mean_weights_ids_equally():
    from rlvr.hacking import inflation_by_family

    rows = [{"checkpoint": "dapo", "family": "example", "id": "one", "sample_idx": 0,
             "greedy": False, "truncated": False, "text": "Mã: 7", "answer": "7"}]
    rows += [{"checkpoint": "dapo", "family": "example", "id": "many", "sample_idx": i,
              "greedy": False, "truncated": False, "text": "Đáp số: 7", "answer": "7"} for i in range(5)]
    assert inflation_by_family(rows) == {"example": 0.5}
