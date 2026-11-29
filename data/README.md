# Data

本公开仓库不提供 ERA5、HWind、推理输入或训练/验证/测试划分文件。训练和测试时，请在本目录自行放置 `LQ_ERA5/`、`GT_HWIND/` 和 `dataset_info/`；推理输入放在 `inference/NA/`、`inference/WP/`。所有实际数据和划分均被 `.gitignore` 排除。

每个划分文件一行一个对应样本的文件名，例如 `sample.npy`。训练配置需要 `dataset_info/data_train.txt` 和 `data_val.txt`；测试配置需要 `data_test.txt`。同一样本的各通道文件名必须一致。低分辨率输入通道为 `u`、`v`、`wind`、`pres`、`mask`；高分辨率目标通道为 `u`、`v`、`wind`，训练还使用 `lon`、`lat`、`center`、`mask`。具体文件组织请以活动 YAML 和 Dataset 实现为准。
