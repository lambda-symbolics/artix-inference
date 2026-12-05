# Tuning the deployed Qwen backend

## Router and storage

The supervised router answered on its WireGuard address after the switch to the sparse backend. Qwen, Inkling and then Qwen each returned `maple`. The final Qwen process had the versioned Vulkan library mapped, the sparse option set, one slot and a 176,128-token window. The router passes its environment to both workers. The dispatch change applies only to matching RDNA3 sparse attention shapes.

With a fresh Qwen slot, the deployed router processed 172,016 uncached tokens in 127.27s. In the 172k/78k alternating run, each return processed 23 new tokens. HTTP times were 3.67s for A and 1.96s for B. These are service times, not the isolated worker times in [MEASUREMENTS.md](MEASUREMENTS.md). See the [live response timings](results/vulkan-live.json).

The NVMe read 57.49 MB during A, of which the Qwen worker accounted for 56.38 MB of storage reads. The PLE table is 11.52 GB. A cold prompt-cache miss did not require a disk read of the whole table in this trial. The filesystem page cache had not been dropped. The result says little about a newly booted machine or a prompt with a different token distribution.
