#!/usr/bin/env bash
# 启动 SocketCAN 接口（LinkerHand 默认 1 Mbps）
set -euo pipefail

BITRATE="${BITRATE:-1000000}"
IFACES=("${@:-can0}")

for iface in "${IFACES[@]}"; do
  echo "==> ${iface}"
  if ! ip link show "$iface" &>/dev/null; then
    echo "错误: 接口 ${iface} 不存在。请确认 PCAN-USB 已插入，并执行: sudo modprobe peak_usb"
    exit 1
  fi
  sudo ip link set "$iface" down 2>/dev/null || true
  sudo ip link set "$iface" type can bitrate "$BITRATE"
  sudo ip link set "$iface" up
  ip -details link show "$iface" | grep -E 'state|bitrate|can '
done

echo "CAN 接口已就绪。"
