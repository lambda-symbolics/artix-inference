# Inference host

Hardware used for the [benchmarks](MEASUREMENTS.md), as of December 5, 2026:

| Component | Installed hardware or observed setting |
| --- | --- |
| CPU | AMD Ryzen 5 5500GT, 6 cores, 12 threads, 16 MiB L3 |
| Motherboard | ASRock A520M-ITX/ac, UEFI P2.20 (2022-12-27) |
| System memory | 2 × 8 GiB DDR4, both configured at 3,200 MT/s |
| Inference GPU | Sapphire Radeon RX 7800 XT, Navi 32 (`gfx1101`), nominal 16 GiB VRAM. The driver reports 16,368 MiB. |
| PCIe | Host root port: 8 GT/s ×16 (PCIe 3.0). GPU endpoint behind the bridge: 16 GT/s ×16 (PCIe 4.0). Host transfers traverse the slower link. |
| Resizable BAR | Originally a 256 MiB CPU-visible aperture. With Above 4G decoding and ReBAR enabled, the BAR is 16 GiB and the driver reports all 16,368 MiB visible. The desktop uses the 5500GT iGPU in the [full-BAR control](results/full-bar-control.json). |
| Model storage | Patriot P300 256 GB NVMe SSD, local ext4 filesystem |
| Other drives | SPCC 256 GB SATA SSD and WD Red Plus 2 TB SATA HDD (`WD20EFPX`). Neither holds the models. |
| OS and swap | Artix Linux x86-64, s6, kernel `7.3.6-artix1-1`, 8 GiB swap |

We used the discrete GPU for both Vulkan and HIP. Package versions for the CPU compiler, GPU drivers and runtime are in [artix-packages.txt](configs/artix-packages.txt). The 5 GiB prompt cache uses system RAM. It does not expand the GPU's VRAM or the 176,128-token context window.
