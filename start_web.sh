#!/bin/bash
# 启动 PiPER 左臂任意抓取 Web 控制台（默认端口 8792）
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8792}"
mkdir -p runs

# 如果旧实例已经在跑，直接提示地址
if [ -f runs/web.pid ]; then
  old_pid=$(cat runs/web.pid 2>/dev/null || true)
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null && grep -qa "anygrasp_real.web.server" "/proc/$old_pid/cmdline" 2>/dev/null; then
    echo "Web 控制台已在运行 (PID $old_pid): http://127.0.0.1:$PORT/"
    exit 0
  fi
fi

# 上一次的日志留着：真机抓过什么都记在里面
if [ -s runs/web.log ]; then mv runs/web.log "runs/web_$(date -r runs/web.log +%m%d_%H%M%S).log"; fi

PYTHONPATH="$PWD/third_party:$PWD/src" setsid nohup .venv/bin/python -u -m anygrasp_real.web.server --port "$PORT" > runs/web.log 2>&1 < /dev/null &
echo $! > runs/web.pid

for _ in $(seq 30); do
  sleep 0.4
  if curl -s -m 2 "http://127.0.0.1:$PORT/api/state" > /dev/null 2>&1; then
    echo "Web 控制台已启动 (PID $(cat runs/web.pid))："
    echo "  本机：     http://127.0.0.1:$PORT/"
    for ip in $(hostname -I); do
      case "$ip" in
        192.168.*|10.*) echo "  局域网：   http://$ip:$PORT/" ;;
        100.*) echo "  Tailscale: http://$ip:$PORT/" ;;
      esac
    done
    exit 0
  fi
  kill -0 "$(cat runs/web.pid)" 2>/dev/null || break
done

echo "启动失败，最近日志："
tail -n 20 runs/web.log || true
exit 1
