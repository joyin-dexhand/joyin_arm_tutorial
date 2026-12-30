"""core.filez_client — 联想 Filez (Lenovo Filez) 企业网盘公共上传与管理客户端。

提供通用的文件/目录上传、RSA PKCS#1 v1.5 加密认证、会话维护以及递归多级目录同步能力。

典型用法:
    from core.filez_client import FilezClient, upload_to_filez

    # 1. 快速上传整个数据文件夹
    upload_to_filez(
        path="autocheck/20260727-1-10Nm",
        username="congyue",
        password="ZHUxj123",
        target_neid="1301212266439380993",  # 对应企业空间 /项目/data
    )

    # 2. 细粒度控制
    client = FilezClient()
    client.login()
    client.upload_single_file("report.csv", "20260727-1/report.csv")
"""

from __future__ import annotations

import base64
import os
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Tuple

import requests
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.serialization import load_der_public_key

# 默认配置（针对当前内网联想 Filez 环境）
DEFAULT_BASE_URL = "http://192.168.150.100"
DEFAULT_USER = "congyue"
DEFAULT_PASS = "ZHUxj123"
DEFAULT_TARGET_NEID = "1301212266439380993"  # 对应企业空间 /项目/data


class FilezClient:
    """联想 Filez 企业网盘 API 客户端。"""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        username: str = DEFAULT_USER,
        password: str = DEFAULT_PASS,
        target_neid: str = DEFAULT_TARGET_NEID,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.target_neid = str(target_neid)
        self.timeout = float(timeout)

        self.session = requests.Session()
        self.session_id: Optional[str] = None
        self.uid: Optional[int] = None
        self.account_id: Optional[int] = None
        self._target_meta: Optional[dict[str, Any]] = None

    def check_connection(self) -> bool:
        """快速探测 Filez 服务是否可连通。"""
        try:
            r = self.session.get(f"{self.base_url}/user/login/", timeout=max(3.0, self.timeout / 3))
            return r.status_code == 200
        except Exception:
            return False

    def login(self) -> bool:
        """执行 RSA 密码加密登录，获取并在 Session 中设置 X-LENOVO-SESS-ID。"""
        # 1. 获取登录公钥 (RSA)
        url_pk = f"{self.base_url}/v2/config/noAuth/get_publickey"
        resp_pk = self.session.get(url_pk, timeout=self.timeout)
        if resp_pk.status_code != 200:
            raise ConnectionError(f"获取 Filez 登录公钥失败: HTTP {resp_pk.status_code}")

        pub_key_b64 = resp_pk.json().get("public_key")
        if not pub_key_b64:
            raise ValueError("未从 Filez 响应中解析到有效公钥")

        # 2. RSA PKCS#1 v1.5 规范加密密码 (与前端 JSEncrypt 一致)
        pub_der = base64.b64decode(pub_key_b64)
        pub_key = load_der_public_key(pub_der)
        encrypted_bytes = pub_key.encrypt(
            self.password.encode("utf-8"),
            padding.PKCS1v15(),
        )
        encrypted_b64 = base64.b64encode(encrypted_bytes).decode("ascii")

        # 3. 提交加密登录请求
        post_data = {
            "loginType": 0,
            "loginkey": self.username,
            "password": encrypted_b64,
            "captcha": "",
            "auto_login": False,
            "rem_pwd": False,
            "uuid": "",
            "device_name": "",
            "h5_login": False,
        }
        url_login = f"{self.base_url}/v2/user/login_new_encrypt"
        resp_login = self.session.post(url_login, data=post_data, timeout=self.timeout)
        if resp_login.status_code != 200:
            raise PermissionError(f"登录 Filez 失败: {resp_login.text}")

        login_info = resp_login.json()
        self.session_id = login_info.get("X-LENOVO-SESS-ID")
        self.uid = login_info.get("uid", 1000018)
        self.account_id = login_info.get("account_id", 1)

        if not self.session_id:
            raise ValueError("登录成功但未获取到 X-LENOVO-SESS-ID 会话凭证")

        self.session.headers.update({"X-LENOVO-SESS-ID": self.session_id})
        return True

    def get_folder_meta(self, neid: Optional[str] = None) -> dict[str, Any]:
        """获取目标目录的元数据信息（包括 nsid、path_type、路径等）。"""
        neid = str(neid or self.target_neid)
        url = f"{self.base_url}/v2/metadata/databox?neid={neid}"
        resp = self.session.get(url, timeout=self.timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"获取目标目录元数据失败 (neid={neid}): {resp.text}")
        meta = resp.json()
        if neid == self.target_neid:
            self._target_meta = meta
        return meta

    def list_folder_contents(self, neid: Optional[str] = None) -> list[dict[str, Any]]:
        """获取目录下直接包含的文件与子目录列表。"""
        meta = self.get_folder_meta(neid)
        return meta.get("content", [])

    def upload_single_file(
        self,
        local_path: Path | str,
        remote_rel_path: str,
        target_neid: Optional[str] = None,
        op_type: str = "overwrite",
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> dict[str, Any]:
        """上传单个本地文件至 Filez 指定目录。
        
        :param local_path: 本地文件路径
        :param remote_rel_path: 在目标目录下的相对路径，例如 "20260727-1/report.csv"
        :param target_neid: 目标目录 neid（默认使用初始化时的 target_neid）
        :param op_type: 冲突策略："overwrite" 覆盖更新版本 / "forceRename" 自动重命名
        :param progress_cb: 进度回调 (rel_path, current_bytes, total_bytes)
        """
        local_path = Path(local_path).resolve()
        if not local_path.is_file():
            raise FileNotFoundError(f"本地文件不存在: {local_path}")

        neid = str(target_neid or self.target_neid)
        if self._target_meta is None or str(self._target_meta.get("neid")) != neid:
            self.get_folder_meta(neid)

        assert self._target_meta is not None
        nsid = self._target_meta.get("nsid", 1)
        path_type = self._target_meta.get("path_type", "ent")
        from_val = self._target_meta.get("from", "")

        # 统一正斜杠
        norm_rel_path = remote_rel_path.replace("\\", "/").lstrip("/")

        params = {
            "X-LENOVO-SESS-ID": self.session_id,
            "neid": neid,
            "nsid": nsid,
            "utime": int(local_path.stat().st_mtime * 1000),
            "account_id": self.account_id,
            "uid": self.uid,
            "path_type": path_type,
            "from": from_val,
            "op_type": op_type,
        }
        query_str = urllib.parse.urlencode(params)
        upload_url = f"{self.base_url}/v2/files/databox/{urllib.parse.quote(norm_rel_path)}?{query_str}"

        file_size = local_path.stat().st_size
        if progress_cb:
            progress_cb(norm_rel_path, 0, file_size)

        with open(local_path, "rb") as fp:
            files = {"file": (local_path.name, fp, "application/octet-stream")}
            data = {
                "pid": neid,
                "relative_path": urllib.parse.quote(norm_rel_path),
            }
            resp = self.session.post(upload_url, data=data, files=files, timeout=max(60.0, self.timeout))

        if resp.status_code != 200:
            raise RuntimeError(f"文件上传失败 ({norm_rel_path}): HTTP {resp.status_code} - {resp.text}")

        if progress_cb:
            progress_cb(norm_rel_path, file_size, file_size)

        return resp.json()

    def upload_folder(
        self,
        folder_path: Path | str,
        remote_prefix: Optional[str] = None,
        target_neid: Optional[str] = None,
        op_type: str = "overwrite",
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Tuple[int, int]:
        """递归上传整个文件夹内的所有文件，并在 Filez 远端自动创建层级目录。
        
        :param folder_path: 本地待上传的文件夹路径
        :param remote_prefix: 远端根目录名（留空则默认使用本地文件夹名）
        :param target_neid: 目标目录 neid
        :param op_type: 冲突策略
        :param log_fn: 日志输出函数
        :return: (成功文件数, 失败文件数)
        """
        folder = Path(folder_path).resolve()
        if not folder.is_dir():
            raise NotADirectoryError(f"指定路径不是有效文件夹: {folder}")

        prefix = remote_prefix if remote_prefix is not None else folder.name
        log = log_fn or print

        all_files = [p for p in folder.rglob("*") if p.is_file()]
        if not all_files:
            log(f"目录为空，无需上传: {folder}")
            return (0, 0)

        log(f"开始上传文件夹: [{folder.name}] 共 {len(all_files)} 个文件 -> Filez ({self.target_neid})")

        success_count = 0
        fail_count = 0

        for i, file_p in enumerate(all_files, 1):
            rel_to_folder = file_p.relative_to(folder)
            remote_path = f"{prefix}/{rel_to_folder}".replace("\\", "/")
            size_kb = file_p.stat().st_size / 1024.0

            try:
                self.upload_single_file(file_p, remote_path, target_neid=target_neid, op_type=op_type)
                log(f"[{i}/{len(all_files)}] 上传成功 ({size_kb:.1f} KB): {remote_path}")
                success_count += 1
            except Exception as exc:
                log(f"[{i}/{len(all_files)}] 上传失败: {remote_path} | 错误: {exc}")
                fail_count += 1

        log(f"文件夹 [{folder.name}] 上传完成: 成功 {success_count} 个, 失败 {fail_count} 个")
        return (success_count, fail_count)


def upload_to_filez(
    path: str | Path,
    base_url: str = DEFAULT_BASE_URL,
    username: str = DEFAULT_USER,
    password: str = DEFAULT_PASS,
    target_neid: str = DEFAULT_TARGET_NEID,
    op_type: str = "overwrite",
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[int, int]:
    """通用便捷上传函数：支持单个文件或整个文件夹上传。"""
    client = FilezClient(base_url=base_url, username=username, password=password, target_neid=target_neid)
    if log_fn:
        log_fn(f"正在连接并登录 Filez ({username} @ {base_url})...")
    client.login()
    if log_fn:
        log_fn("Filez 登录成功，开始数据传输...")

    p = Path(path).resolve()
    if p.is_file():
        client.upload_single_file(p, p.name, op_type=op_type)
        if log_fn:
            log_fn(f"文件上传成功: {p.name}")
        return (1, 0)
    else:
        return client.upload_folder(p, op_type=op_type, log_fn=log_fn)


# 兼容旧命名
upload_autocheck_data = upload_to_filez
