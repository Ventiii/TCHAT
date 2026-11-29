#!/usr/bin/env bash
set -euo pipefail

TCHAT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$TCHAT_DIR"
CONFIG="${1:-options/train/train_TCHAT.yml}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONPATH="$TCHAT_DIR:$TCHAT_DIR/../BasicSR${PYTHONPATH:+:$PYTHONPATH}"

python - "$CONFIG" <<'PY_CHECK'
from pathlib import Path
import sys
import yaml

config = Path(sys.argv[1])
if not config.is_file():
    raise SystemExit(f"配置文件不存在: {config}")
options = yaml.safe_load(config.read_text(encoding="utf-8"))
for dataset in options["datasets"].values():
    for key in ("dataroot_lq", "dataroot_gt", "meta_info_file"):
        value = dataset.get(key)
        if value and not Path(value).exists():
            raise SystemExit(f"{dataset['name']} 的 {key} 不存在: {value}")
weight = options.get("path", {}).get("pretrain_network_g")
if weight and not Path(weight).is_file():
    raise SystemExit(f"模型权重不存在: {weight}")
PY_CHECK

python "hat/train.py" -opt "$CONFIG" --launcher none "$@"
