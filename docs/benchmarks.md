# Experimental Validation Benchmarks

All four presets derive intrinsic optical depolarization in closed form from
published state characterizations (`werner_depol_from_visibility`,
`werner_depol_from_fidelity`, `werner_depol_from_negativity`,
`plc_dmzi_chain_visibility`) with `optical_misalignment_error = 0.0`.

| Preset | Publication | Medium & Loss | Key Simulated vs. Published Agreement |
| :--- | :--- | :--- | :--- |
| `hubel_2007_100km_fiber` | Hübel et al., *Opt. Express* **15**, 7853 (2007) | 100 km asymmetric fiber (26 dB) | Raw $V = 89.97\% \pm 0.24\%$ vs. $89\%$ |
| `inagaki_2013_300km_fiber` | Inagaki et al., *Opt. Express* **21**, 23241 (2013) | 300 km symmetric DSF fiber (64 dB) | $V = 85.39\% \pm 2.87\%$ vs. $84\%$; $S = 2.415 \pm 0.081$ vs. $2.41 \pm 0.14$ |
| `fedrizzi_2009_tenerife_144km` | Fedrizzi et al., *Nat. Phys.* **5**, 389 (2009) | 144 km Canary Islands FSO (64 dB) | $S = 2.627 \pm 0.027$ vs. $2.612 \pm 0.114$ |
| `yin_2017_micius_1203km` | Yin et al., *Science* **356**, 1140 (2017) | 1,203 km LEO satellite downlink (64–82 dB) | $R_c = 1.096 \pm 0.022\text{ Hz}$ vs. $1.1\text{ Hz}$; $F = 0.894 \pm 0.020$ vs. $0.869 \pm 0.085$; $S = 2.429 \pm 0.074$ vs. $2.37 \pm 0.09$ |

Run the 10-seed validation suite via CLI:

```bash
qiskit-qlink validate
```
