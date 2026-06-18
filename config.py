"""Default configuration for FedSKD training.

This file is intentionally lightweight: ``train_kd.py`` exposes most options as
command-line arguments and uses this ``cfg`` dictionary only for defaults and
backward compatibility with the original project style.

You can either edit values here, or override them from the command line, e.g.::

    python train_kd.py --gpu 0 --batch-size 8 --commu-times 40
"""

cfg = {
    # Runtime
    "gpu": "0",
    "seed": None,

    # Paths
    "store_dir": "checkpoint/model_hetero/",
    "data_splits": "data_splits_geo_location.json",
    "atlas_path": "./atlas/aal_roi_atlas_resampled.nii.gz",

    # Data / cross validation
    "num_folds": 5,
    "num_clients": 4,
    "spatial_size": 48,
    "batch_size": 8,
    "num_workers_train": 4,
    "num_workers_test": 2,

    # Federated training schedule
    "commu_times": 40,
    "epoch_per_commu": 20,
    "validation_interval": 5,
    "kd_start_epoch": 0,
    "shuffle_train_record": False,

    # Knowledge distillation
    "kd_weight": 1.0,
    # Order: [batch_layers, spatial_layers, atlas_layers]
    "kd_layers": [[0, 1, 2, 3], [2, 3], [0, 1, 2, 3]],
    "kd_types": ["atlas", "spatial", "batch"],

    # Optimizer
    "lr": 1e-4,

    # Model
    "model_depth": 10,
    "base_channel": 64,
    "client_channels": [64, 62, 60, 58],
    "input_channels": 4,
    "n_classes": 1,
    "conv1_t_size": 5,
    "no_max_pool": True,
    "dropout": 0.2,
    "amp": True,
}
