#!/bin/bash
# Single snapshot of vLLM server state. For continuous view: watch -n 1 ./run.sh
# Override the server URL with the VLLM_URL env var.

VLLM_URL="${VLLM_URL:-http://localhost:8000}"
METRICS=$(curl -s "$VLLM_URL/metrics")

if [ -z "$METRICS" ]; then
    echo "ERROR: Could not fetch metrics from $VLLM_URL/metrics"
    exit 1
fi

get_metric() {
    echo "$METRICS" | awk -v name="$1" '
        $0 ~ "^" name "{" {
            print $NF
            exit
        }
    '
}

fmt() {
    local val="$1"
    if [ -z "$val" ]; then echo "n/a"; return; fi
    awk -v v="$val" 'BEGIN { printf "%.0f", v }' 2>/dev/null || echo "$val"
}

fmt_pct() {
    local val="$1"
    if [ -z "$val" ]; then echo "n/a"; return; fi
    awk -v v="$val" 'BEGIN { printf "%.1f%%", v * 100 }'
}

get_hist_mean() {
    local name="$1"
    local unit="${2:-s}"
    local sum_val count_val
    sum_val=$(echo "$METRICS" | awk -v n="${name}_sum" '$0 ~ "^" n "{" { print $NF; exit }')
    count_val=$(echo "$METRICS" | awk -v n="${name}_count" '$0 ~ "^" n "{" { print $NF; exit }')
    if [ -z "$sum_val" ] || [ -z "$count_val" ]; then
        echo "n/a"
        return
    fi
    awk -v s="$sum_val" -v c="$count_val" -v u="$unit" '
        BEGIN {
            if (c+0 <= 0) { printf "no samples yet"; exit }
            mean = s / c
            if (u == "ms") printf "%7.1f ms  (n=%d)", mean * 1000, c
            else           printf "%7.3f s   (n=%d)", mean, c
        }'
}

RUNNING=$(get_metric "vllm:num_requests_running")
WAITING=$(get_metric "vllm:num_requests_waiting")
PREEMPTIONS=$(get_metric "vllm:num_preemptions_total")
CACHE_USAGE=$(get_metric "vllm:kv_cache_usage_perc")
PROMPT_TOKENS=$(get_metric "vllm:prompt_tokens_total")
GEN_TOKENS=$(get_metric "vllm:generation_tokens_total")
PREFIX_QUERIES=$(get_metric "vllm:prefix_cache_queries_total")
PREFIX_HITS=$(get_metric "vllm:prefix_cache_hits_total")

HIT_RATE="n/a"
if [ -n "$PREFIX_QUERIES" ] && [ -n "$PREFIX_HITS" ]; then
    HIT_RATE=$(awk -v q="$PREFIX_QUERIES" -v h="$PREFIX_HITS" '
        BEGIN {
            if (q > 0) printf "%.1f%%", (h / q) * 100
            else printf "n/a"
        }')
fi

# Lifetime histogram means (cumulative since vLLM startup, not "right now")
TTFT_MEAN=$(get_hist_mean "vllm:time_to_first_token_seconds" "ms")
ITL_MEAN=$(get_hist_mean "vllm:inter_token_latency_seconds" "ms")
QUEUE_MEAN=$(get_hist_mean "vllm:request_queue_time_seconds" "s")
PREFILL_MEAN=$(get_hist_mean "vllm:request_prefill_time_seconds" "s")
DECODE_MEAN=$(get_hist_mean "vllm:request_decode_time_seconds" "s")
E2E_MEAN=$(get_hist_mean "vllm:e2e_request_latency_seconds" "s")

echo "==============================================================="
echo " vLLM Dashboard - $(date '+%H:%M:%S')   ($VLLM_URL)"
echo "==============================================================="
echo ""
echo " REQUESTS"
echo "   Running:           $(fmt "$RUNNING")"
echo "   Waiting in queue:  $(fmt "$WAITING")"
echo "   Preemptions:       $(fmt "$PREEMPTIONS")"
echo ""
echo " KV CACHE"
echo "   GPU cache usage:   $(fmt_pct "$CACHE_USAGE")"
echo ""
echo " PREFIX CACHE"
echo "   Queries (tokens):  $(fmt "$PREFIX_QUERIES")"
echo "   Hits (tokens):     $(fmt "$PREFIX_HITS")"
echo "   Hit rate:          $HIT_RATE"
echo ""
echo " LATENCY (lifetime mean since vLLM startup)"
echo "   Time to first tok: $TTFT_MEAN"
echo "   Inter-token:       $ITL_MEAN"
echo "   Queue time:        $QUEUE_MEAN"
echo "   Prefill time:      $PREFILL_MEAN"
echo "   Decode time:       $DECODE_MEAN"
echo "   End-to-end:        $E2E_MEAN"
echo ""
echo " TOTAL TOKENS PROCESSED"
echo "   Prompt:            $(fmt "$PROMPT_TOKENS")"
echo "   Generation:        $(fmt "$GEN_TOKENS")"
echo ""
echo "==============================================================="
