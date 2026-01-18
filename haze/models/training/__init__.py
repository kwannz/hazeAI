from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dataset import SupervisedDataset, build_supervised_dataset


def __getattr__(name: str):
    if name in {"SupervisedDataset", "build_supervised_dataset"}:
        from .dataset import SupervisedDataset, build_supervised_dataset

        return {"SupervisedDataset": SupervisedDataset, "build_supervised_dataset": build_supervised_dataset}[
            name
        ]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["SupervisedDataset", "build_supervised_dataset"]
