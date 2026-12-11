# ADAE classifier

```bash
python scripts/run_cnn.py --images datasets/images --out work/cnn.jsonl
```

Run from the repository root after following [setup](../../../../README.md)
and [checkpoint acquisition](../../../../docs/DATA_ACQUISITION.md).
The classifier uses the 70 image-only ADAE checkpoints with eight-view TTA.
Upstream source and license are listed in
[third-party notices](../../../../THIRD_PARTY_NOTICES.md).
