# Two-minute CPU smoke run: same model as the best experiment (DeepLabV3+ R50 d8),
# but on the synthetic samples in demo_data/, without ClearML and without a GPU.
#   python tools/train.py configs/experiments/demo_cpu_no_clearml.py \
#       --work-dir work_dirs/demo_cpu
_base_ = ['./deeplabv3plus_r50_d8_20k_coco_animals.py']

data_root = 'demo_data'
crop_size = (64, 64)

# SyncBN needs a distributed GPU run; plain BN works on a single CPU process.
norm_cfg = dict(type='BN', requires_grad=True)
model = dict(
    data_preprocessor=dict(size=crop_size),
    pretrained=None,
    backbone=dict(norm_cfg=norm_cfg),
    decode_head=dict(norm_cfg=norm_cfg),
    auxiliary_head=dict(norm_cfg=norm_cfg))

# Local logs only: no ClearML account or key is needed.
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')

train_dataloader = dict(
    batch_size=2,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(data_root=data_root))
val_dataloader = dict(
    num_workers=0, persistent_workers=False, dataset=dict(data_root=data_root))
test_dataloader = val_dataloader

train_cfg = dict(type='IterBasedTrainLoop', max_iters=20, val_interval=20)
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=5, log_metric_by_epoch=False),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=20))
