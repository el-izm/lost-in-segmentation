#!/usr/bin/env bash
# shared flock job runner and explicit PID-tracked multi-GPU worker launcher
set -u

job() {
	local log=$1 done_pat=$2 fd
	shift 2
	[ -f exp/STOP ] && return 1
	grep -q "$done_pat" "$log" 2>/dev/null && return 0
	mkdir -p "$(dirname "$log")"
	touch "$log"
	exec {fd}> "${log}.lock"
	if flock -n "$fd" && ! grep -q "$done_pat" "$log" 2>/dev/null; then
		"$@" > "$log" 2>&1 || echo "error: $log" >> "$log"
		echo "finished: $log"
	fi
	exec {fd}>&-
}

wait_done() {
	local log=$1 done_pat=$2
	while :; do
		[ -f exp/STOP ] && exit 0
		grep -q "$done_pat" "$log" 2>/dev/null && return 0
		if [ -f "${log}.lock" ] && flock -n "${log}.lock" true 2>/dev/null; then
			grep -q "$done_pat" "$log" 2>/dev/null && return 0
			if [ -s "$log" ]; then
				echo "failed: $log" >&2
				return 1
			fi
		fi
		sleep "${WAIT_SEC:-20}"
	done
}

launch_workers() {
	local script=$1 gpus=${GPUS:-0} per_gpu=${PER_GPU:-2} n=0 pid
	rm -f exp/STOP
	mkdir -p exp/workers
	for g in $gpus; do
		for i in $(seq 1 "$per_gpu"); do
			GPU=$g nohup bash "$script" > "exp/workers/gpu${g}_$$_${i}.out" 2>&1 &
			pid=$!
			echo "$pid" >> exp/workers/pids.txt
			n=$((n + 1))
		done
	done
	echo "started $n workers on gpus [$gpus] (pids recorded in exp/workers/pids.txt)"
}

stop_workers() {
	touch exp/STOP
	if [ -f exp/workers/pids.txt ]; then
		while read -r pid; do
			[ -n "$pid" ] && kill -TERM -- "-$pid" "$pid" 2>/dev/null || true
		done < exp/workers/pids.txt
		rm -f exp/workers/pids.txt
	fi
	sleep 1
	rm -f exp/STOP
	echo "stopped recorded workers"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
	case "${1:-}" in
		start) shift; launch_workers "${1:?usage: common.sh start <script.sh>}" ;;
		stop) stop_workers ;;
		*) echo "usage: GPUS='0 1' PER_GPU=3 bash scripts/common.sh start <script.sh> | bash scripts/common.sh stop"; exit 1 ;;
	esac
fi
