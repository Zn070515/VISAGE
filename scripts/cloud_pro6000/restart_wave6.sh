#!/bin/bash
set -e
for p in $(ps -eo pid,cmd | grep -E "pro6000_wave6|audit_p0_res|diag_v26_multi|eval_visage_v26" | grep -v grep | grep -v restart_wave6 | awk '{print $1}'); do
  kill -9 $p 2>/dev/null || true
done
sleep 3
rm -rf /root/autodl-tmp/wave6_logs/*
nohup /root/miniconda3/bin/python -u /root/autodl-tmp/pro6000_wave6_v26_suite.py > /root/autodl-tmp/wave6_nohup.log 2>&1 </dev/null &
echo "RELAUNCHED PID=$!"