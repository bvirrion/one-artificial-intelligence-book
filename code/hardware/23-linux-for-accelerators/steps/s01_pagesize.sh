# What the kernel says about pages: the base page size, the huge-page lines of /proc/meminfo,
# and the transparent-huge-page mode, the bracketed word being the one in force.
echo "base page: $(getconf PAGESIZE) bytes"
grep -E "^(HugePages_Total|Hugepagesize)" /proc/meminfo
echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
echo "THP defrag:  $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
