from unittest import mock

import pytest

from DashAI.back.dependencies.downloads import downloadable

from dashai_tabicl.tabicl_models import TabICLClassifier, TabICLRegression

EXPECTED = [
    (TabICLClassifier, "tabicl-classifier-v2-20260212.ckpt", 110368038),
    (TabICLRegression, "tabicl-regressor-v2-20260212.ckpt", 114324594),
]


@pytest.mark.parametrize(("cls", "checkpoint", "size"), EXPECTED)
def test_download_declares_one_checkpoint_of_the_open_repo(cls, checkpoint, size):
    assert cls.REQUIRES_DOWNLOAD is True
    assert cls.CHECKPOINT == checkpoint
    assert cls.hf_repos() == [("jingang/TabICL", "model", [checkpoint])]
    assert cls.get_metadata()["requires_download"] is True
    assert cls.get_metadata()["download_size_bytes"] == size
    assert not getattr(cls, "REQUIRED_CREDENTIALS", [])


@pytest.mark.parametrize(("cls", "checkpoint", "size"), EXPECTED)
def test_checkpoint_file_marks_the_component_downloaded(
    components_root, cls, checkpoint, size
):
    path = cls.checkpoint_path()
    assert path == components_root / cls.__name__ / "TabICL" / checkpoint
    assert cls.is_downloaded() is False

    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")

    assert cls.is_downloaded() is True
    cls.delete()
    assert cls.is_downloaded() is False


@pytest.mark.parametrize(("cls", "checkpoint", "size"), EXPECTED)
def test_download_fetches_only_its_checkpoint_into_the_component_folder(
    components_root, cls, checkpoint, size
):
    with mock.patch.object(downloadable, "snapshot_download") as snapshot:
        cls.download()

    snapshot.assert_called_once()
    kwargs = snapshot.call_args.kwargs
    assert kwargs["repo_id"] == "jingang/TabICL"
    assert kwargs["repo_type"] == "model"
    assert kwargs["local_dir"] == str(components_root / cls.__name__ / "TabICL")
    assert kwargs["allow_patterns"] == [checkpoint]
