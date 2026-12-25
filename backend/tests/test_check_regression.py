import json

from eval.check_regression import compare, main


def summary(hit1=0.7, hit5=0.9, mrr=0.8, dataset_hash="abc", modes=("dense", "hybrid")):
    return {
        "meta": {"dataset_hash": dataset_hash},
        "overall": {m: {"hit@1": hit1, "hit@5": hit5, "mrr": mrr} for m in modes},
    }


def test_same_or_better_passes():
    assert compare(summary(), summary()) == []
    assert compare(summary(hit1=0.9), summary()) == []


def test_small_wobble_is_tolerated():
    # one question out of 62 = 1.6 points
    assert compare(summary(hit1=0.7 - 1 / 62), summary()) == []


def test_real_drop_fails():
    problems = compare(summary(hit5=0.85), summary())
    assert len(problems) == 2  # both modes
    assert "hit@5: 90.0 -> 85.0" in problems[0]


def test_missing_mode_fails():
    problems = compare(summary(modes=("dense",)), summary())
    assert problems == ["hybrid: missing from the current run"]


def test_changed_dataset_asks_for_new_baseline():
    problems = compare(summary(dataset_hash="new"), summary())
    assert len(problems) == 1 and "commit the new baseline" in problems[0]


def test_cli_exit_codes(tmp_path, capsys):
    base, good, bad = tmp_path / "b.json", tmp_path / "g.json", tmp_path / "x.json"
    base.write_text(json.dumps(summary()))
    good.write_text(json.dumps(summary()))
    bad.write_text(json.dumps(summary(mrr=0.5)))
    assert main([str(good), "--baseline", str(base)]) == 0
    assert main([str(bad), "--baseline", str(base)]) == 1
    assert "Retrieval regression" in capsys.readouterr().out
