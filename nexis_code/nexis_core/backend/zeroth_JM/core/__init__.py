"""core — Zeroth CAN FD 电机控制 SDK 共享库

分层架构（自下而上）:

┌──────────────────────────────────────────────────────────┐
│                   外部应用 (host/)                        │
├──────────────────────────────────────────────────────────┤
│  core.api             对外统一接口（推荐入口）              │
│  ├── motor.py         SingleMotorAPI                     │
│  ├── batch.py         MultiMotorAPI                      │
│  └── interface.py     MotorState / ReadWriteInterface    │
│    阻塞读: read_state(timeout_s) — 确保硬件刷新            │
│    立即读: read_state_immediate() — 仅返回历史缓存         │
│    后台IO: start_background_io() — 持续刷新 latest 缓存    │
├──────────────────────────────────────────────────────────┤
│  core.sdk             SDK 封装（SI 物理量 API）            │
│  ├── bus.py           ZerothBus                          │
│  └── motor.py         ZerothMotor                        │
├──────────────────────────────────────────────────────────┤
│  core.protocol        协议编解码                          │
│  ├── adapter.py       CAN 帧线格式 (SerialBridgeAdapter)  │
│  └── canfd.py         ZerthCanFdProtocol (build/parse)    │
├──────────────────────────────────────────────────────────┤
│  core.transport       传输层（硬件后端 + 线格式）           │
│  ├── backend.py       SerialBackend / Usb2CanBackend / .. │
│  ├── can_transport.py CanTransport 传输门面               │
│  └── config.py        TransportConfig                    │
├──────────────────────────────────────────────────────────┤
│  core.drivers         底层硬件驱动                         │
│  ├── usb2can_gsusb.py N32 USB2CAN / ZerothCan (gs_usb)   │
│  └── controlcanfd.py  周立功 ControlCANFD                 │
├──────────────────────────────────────────────────────────┤
│  core.config          配置加载                             │
│  └── hardware_config.py  HardwareConfigStore + 预设解析    │
├──────────────────────────────────────────────────────────┤
│  core.analysis        数据分析                             │
│  ├── data_analysis.py                                    │
│  └── chirp_excitation.py                                  │
├──────────────────────────────────────────────────────────┤
│  core.zerth_acquisition   Stream60 高速采集                │
│  core.zerth_param_io      EEPROM / RAM 参数读写           │
│  core.zerth_can_adapter   信号映射 scaler                 │
│  core.data_table          CSV / Excel 读取                │
│  core.multi_channel       多通道协调                       │
│  core.wps605h_modbus      程控电源                         │
└──────────────────────────────────────────────────────────┘

硬件后端支持:
  backend="serial"       泥人等串口桥接器
  backend="usb2can"      N32 USB2CAN / ZerothCan (gs_usb/candleLight)，默认 auto_detect
  backend="zerothcan"    与 usb2can 同义
  backend="controlcanfd" 周立功 ControlCANFD

配置驱动：
  通过 ``example/hardware_presets/*.json`` 预设文件指定硬件拓扑，
  经 ``HardwareConfigStore`` 加载后驱动各层初始化。

建议：
  新代码优先使用 ``from core.api import SingleMotorAPI, MultiMotorAPI``。
  ZerothCan 发现：``from core.zeroth_device import list_zerothcan_devices, open_zerothcan``。
  Filez 网盘上传：``from core.filez_client import FilezClient, upload_to_filez``。
"""

try:
    from core.filez_client import FilezClient, upload_to_filez
except ImportError:
    FilezClient = None  # type: ignore
    upload_to_filez = None  # type: ignore

__all__ = [
    "FilezClient",
    "upload_to_filez",
]
