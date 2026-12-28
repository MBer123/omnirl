import numpy as np


def batch_dicts(items):
    """Batch corresponding fields from a sequence of dictionaries."""
    batch = {}
    for key in items[0]:
        batch[key] = np.asarray([item[key] for item in items])
    return batch


def tree_map(fn, tree, *others):
    """Apply fn to corresponding leaves, handling NumPy arrays directly."""
    if isinstance(tree, np.ndarray):
        return fn(tree, *others)

    from torch.utils._pytree import tree_map as torch_tree_map

    return torch_tree_map(fn, tree, *others)
