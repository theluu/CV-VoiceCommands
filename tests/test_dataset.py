import pytest

from app.core.dataset import BACKGROUND, UNKNOWN, DatasetError, DatasetStore, slugify


def test_slugify_vietnamese():
    assert slugify("Bắt đầu") == "bat_dau"
    assert slugify("Đèn  phòng khách!") == "den_phong_khach"


def test_default_labels_and_order(tmp_path):
    s = DatasetStore(tmp_path)
    assert s.class_ids()[:2] == [BACKGROUND, UNKNOWN]
    assert "bat_dau" in s.command_ids()


def test_add_delete_label_and_samples(tmp_path):
    s = DatasetStore(tmp_path)
    lb = s.add_label("Bật đèn")
    assert lb["id"] == "bat_den"
    with pytest.raises(DatasetError):
        s.add_label("bật đèn")                 # trùng
    smp = s.add_sample("bat_den", b"RIFF....", source="record", session="a", dbfs=-20, peak_dbfs=-10)
    assert s.sample_path(smp["id"]).exists()
    assert s.stats()["labels"]["bat_den"]["total"] == 1
    assert s.delete_label("bat_den") == 1
    assert s.samples("bat_den") == []
    with pytest.raises(DatasetError):
        s.delete_label(UNKNOWN)                # nhãn hệ thống


def test_delete_by_source(tmp_path):
    s = DatasetStore(tmp_path)
    for src in ("synth", "synth", "record"):
        s.add_sample("bat_dau", b"x", source=src, session="s", dbfs=0, peak_dbfs=0)
    assert s.delete_by_source("synth") == 2
    assert [x["source"] for x in s.samples()] == ["record"]
