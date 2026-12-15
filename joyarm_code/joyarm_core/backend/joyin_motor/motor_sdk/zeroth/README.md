# CAN FD Motor Control Demo

简化版 CAN FD 协议 demo，架构与 `core/` 一致：**CAN 协议** 与 **USB/硬件传输** 分离。

## 架构

```
┌─────────────────────────────────────────────────────────┐
│  demo_*.py                                              │
│    CanTransport (USB/串口读写 + 适配器封包)              │
│    ZerothCanFdProtocol (CAN ID / payload 编解码)         │
│    UnitConverter (10mA→Nm, RPM→rad/s, cnt→rad)          │
└─────────────────────────────────────────────────────────┘
         │                              │
         ▼                              ▼
 core.zerth_can_adapter          core.zerth_canfd_protocol
 (SerialBridgeAdapter, …)         (build_* / parse_feedback)
```

- **协议层** `build_*` / `parse_feedback` 只处理 CAN **raw** 整数
- **传输层** `CanTransport` 通过 `BaseHardwareAdapter` 封装线格式，默认 `serial_bridge`
- **单位层** `J1_unit_profile`：10mA→Nm、RPM→rad/s、cnt→rad（`core/signal_mapping_config.json`）

新增 USB2CAN 工具：实现 `BaseHardwareAdapter` 子类并注册到 `can_transport.ADAPTER_REGISTRY`。

## 文件结构

```
example/
├── can_transport.py            - USB/串口传输 + 适配器注册
├── zeroth_canfd_protocol.py    - 复用 core 协议（Zeroth 命名别名）
├── demo_common.py              - 单位换算、EEPROM/RAM 读写辅助
├── gen_spec.py                 - 协议规范 HTML 生成器
├── protocol_spec.yaml / .html  - 协议规范文档
│
├── demo_current_mode.py        - 电流模式（力矩 Nm）
├── demo_profile_velocity.py    - 轮廓速度（rad/s）
├── demo_profile_position.py    - 轮廓位置（rad）
├── demo_mit_mode.py            - MIT 模式
├── demo_protection_params.py   - 保护参数 (EEPROM)
├── demo_offline_params.py      - 离线参数 (EEPROM)
├── demo_online_params.py       - 在线参数 (RAM)
├── demo_ota_upgrade.py         - OTA 固件升级
├── demo_zero_set.py            - 一键标零
│
└── README.md
```

## 使用

```bash
pip install -r requirements.txt

# 运动模式 demo（可选第3参数指定适配器，默认 serial_bridge）
python demo_current_mode.py COM3
python demo_current_mode.py COM3 1 serial_bridge

python demo_profile_velocity.py COM3
python demo_profile_position.py COM3
python demo_mit_mode.py COM3

# 参数读写
python demo_protection_params.py COM3
python demo_offline_params.py COM3
python demo_online_params.py COM3

# OTA / 标零
python demo_ota_upgrade.py --com COM9 --bin firmware.bin --motors 0 1
python demo_zero_set.py COM13 1
```

## API 快速参考

```python
from example.can_transport import CanTransport
from example.zeroth_canfd_protocol import ZerothCanFdProtocol as P, RunningMode
from example.demo_common import setup_unit_profile, format_feedback_line

transport = CanTransport("COM3", adapter="serial_bridge", motor_id=1)
transport.connect()
uc = setup_unit_profile("J1_unit_profile")  # Nm / rad/s / rad

# 下发：物理量 → to_raw → build（协议 raw）
raw_t = uc.to_raw("current", 1.0)
transport.send_protocol(P.build_current_cmd(1, target_current=raw_t))

# 接收：parse_feedback 得 raw → to_physical 显示
fb = transport.read_feedback()
print(format_feedback_line(fb, uc))

transport.close()
```

## 对比 core

| 模块 | core | example |
|------|------|---------|
| 协议类名 | `ZerthCanFdProtocol` | `ZerothCanFdProtocol`（别名） |
| 硬件适配器 | `zerth_can_adapter.py` | 复用 core，经 `CanTransport` |
| Chirp/Stream60 | 支持 | 不包含 |
| 单位 profile 默认 | `protocol_raw` | demo 默认 `J1_unit_profile` |
