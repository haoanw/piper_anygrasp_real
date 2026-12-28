#!/bin/bash
cd "$(dirname "$0")" || exit 1
pid=$(cat runs/web.pid 2>/dev/null || true)
if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
  echo "Web 控制台未在运行"
  rm -f runs/web.pid
  exit 0
fi
kill "$pid"
for _ in $(seq 30); do
  kill -0 "$pid" 2>/dev/null || { rm -f runs/web.pid; echo "Web 控制台已停止"; exit 0; }
  sleep 0.25
done
echo "停止超时，请检查 PID $pid"
exit 1
