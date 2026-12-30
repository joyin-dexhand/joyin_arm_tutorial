# Zeroth CAN FD Motor Demo Pack

独立 demo 使用包（由 `example/build_zeroth_jm_zip.py` 生成）。
解压后即可运行，不依赖完整 plotGUI 仓库。

## 快速开始

```bash
cd zeroth_JM
pip install -r requirements.txt
cd example
python demo_current.py          # 默认通道全部电机
python demo_current.py m1       # 指定电机
python demo_zero.py m1          # 自动写零（EEPROM[36]）
python diag_hardware.py         # 硬件诊断
```

## 目录

```
zeroth_JM/
  requirements.txt
  README.md                 # 本文件
  example/                  # demo 与硬件配置
    hardware_config.json
    hardware_presets/
    demo_*.py
  core/                     # 最小可运行 SDK / 传输 / 协议
```

## 硬件

- 默认配置：`example/hardware_config.json`（ZerothCan / USB2CAN）
- 切换预设：编辑配置，或在代码里 `use_preset("single_zeroth_usb2can")`
- ZerothCan 需安装：`pyusb` + `libusb-package`（见 requirements.txt）
- Windows 上 ZerothCan 需绑定 WinUSB（可用 Zadig）

## 常用 demo

| 脚本 | 说明 |
|------|------|
| `demo_current.py` | 电流（转矩）模式 |
| `demo_velocity.py` | 轮廓速度 |
| `demo_position.py` | 轮廓位置 |
| `demo_mit.py` | MIT 模式 |
| `demo_batch.py` | 多电机批量 API |
| `demo_params_offline.py` | EEPROM 离线参数 |
| `demo_params_online.py` | RAM 在线参数 |
| `demo_protection.py` | 保护参数 |
| `demo_ota.py` | OTA 升级 |
| `demo_zero.py` | 多电机自动写零 |
| `demo_zero_set.py` | 单电机一键标零 |
| `diag_hardware.py` | 链路诊断 |
