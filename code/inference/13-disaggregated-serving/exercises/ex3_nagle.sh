# Exercise 3: s05 with and without TCP_NODELAY on the prefill worker's socket. Run from anywhere.
set -e
cd "$(dirname "$0")/.."
ENGINE=../../../.lab-cache/engine
echo "== with TCP_NODELAY (s05 as printed)"
bash steps/s05_transfer_time.sh
echo "== without it"
sed '/TCP_NODELAY/d' steps/s05_transfer_time.sh > "$ENGINE/ex3_nagle.sh"
bash "$ENGINE/ex3_nagle.sh"
