import pytest

from utils.data_loader import get_dataset


@pytest.mark.parametrize("name,n_classes", [("iris", 3), ("wine", 3), ("breast_cancer", 2),
                                            ("digits", 10)])
def test_known_datasets_load(name, n_classes):
    X, y, class_names = get_dataset(name)
    assert X.shape[0] == y.shape[0]
    assert len(class_names) == n_classes


def test_unknown_dataset_raises():
    with pytest.raises(ValueError, match="Unknown dataset"):
        get_dataset("titanic")
