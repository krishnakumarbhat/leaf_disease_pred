"""The web page answers with a disease, and the training never sees another photo of a test leaf."""
import io
import json
import pathlib
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = ROOT / "leafdiesease web"
sys.path.insert(0, str(APP))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.chdir(APP)
    from website import create_app

    return create_app().test_client()


@pytest.mark.parametrize("name", ["black rot", "leaf blight", "healthy", "measles (esca)"])
def test_the_page_names_the_disease(client, name):
    photo = (ROOT / "tests" / "photos" / f"{name}.jpg").read_bytes()
    answer = client.post("/", data={"file": (io.BytesIO(photo), "leaf.jpg")}, content_type="multipart/form-data")
    assert answer.status_code == 200
    assert f"Result: {name}" in answer.get_data(as_text=True)


@pytest.mark.parametrize("data", [{}, {"file": (io.BytesIO(b"no picture"), "leaf.jpg")}, {"file": (io.BytesIO(b""), "")}])
def test_a_file_that_is_no_photo_gives_a_message(client, data):
    answer = client.post("/", data=data, content_type="multipart/form-data")
    assert answer.status_code == 400
    assert "Please choose a photo" in answer.get_data(as_text=True)


def test_two_photos_of_one_leaf_stay_together(tmp_path):
    import leaf_model

    same = {}
    for folder in leaf_model.CLASSES:
        (tmp_path / "raw" / "color" / folder).mkdir(parents=True)
        for i in range(20):
            Image.fromarray(np.full((8, 8, 3), i, np.uint8)).save(tmp_path / "raw" / "color" / folder / f"id{i}___FAM_X {i}.JPG")
            same[f"fam_x {i}"] = [f"leaf:::{i // 2}"]
    (tmp_path / "leaf_grouping").mkdir()
    (tmp_path / "leaf_grouping" / "leaf-map.json").write_text(json.dumps(same))
    images, y, leaf = leaf_model.read(tmp_path)
    assert (len(images), len(set(leaf))) == (80, 40)
    for fit, test in leaf_model.folds(np.zeros((80, 1)), y, leaf):
        assert not set(leaf[fit]) & set(leaf[test])
