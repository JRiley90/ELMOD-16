# ELMOD-16 v1.0  
## Evolutionary Light Modulation Discovery Framework (16-Point)

**Author:** Jake Harry Riley  
**Independent Researcher (UK)**  
**Created:** 25 November 2025  

---

## Overview
**Licensing:** ELMOD-16 is dual-licensed: free for research and academic use under CC BY-NC 4.0, and available for commercial licensing upon request.

ELMOD-16 is an evolutionary research framework for discovering novel digital modulation formats using AI-assisted optimisation.

It includes:

- **V1:** AWGN evolutionary engine  
- **V2:** FTN/ISI + MLSE-lite evolutionary engine  
- **Minimal example scripts for reproducible results**  
- **SNR sweep and constellation analysis tools**  
- **A full v1.0 research specification document (PDF)**  

The framework explores orthogonal and non-orthogonal signalling regimes and is designed for scientific reproducibility and extension.

---

## Key Features

### **V1 – AWGN Engine**
- Evolutionary search over amplitude, phase, roll-off, packing  
- RRC pulse shaping  
- Matched filter + symbol-by-symbol detection  
- Metrics: spectral efficiency, BER, PAPR  
- Evolutionary loop with elitism + mutation  

### **V2 – FTN/ISI + MLSE-Lite Engine**
- Sub-Nyquist packing (ρ < 1.0)  
- Controlled ISI via reduced symbol spacing  
- Approximate channel taps from pulses  
- Light Viterbi detector for ISI regime  
- Complexity-aware fitness penalties  

### **Analysis Tools**
- BER vs SNR curves (via example scripts)  
- Constellation clustering / classifier  
- PAPR and spectral efficiency tools  

---

## Repository Structure

ELMOD-16/ │ ├── README.md ├── LICENSE ├── requirements.txt │ ├── docs/ │   └── ELMOD-16_v1.0_Spec.pdf │ ├── elmod16/ │   ├── init.py │   ├── config.py │   ├── utils.py │   ├── v1_engine.py │   ├── v2_engine.py │   └── analysis.py │ └── examples/ ├── init.py ├── run_v1_demo.py ├── run_v2_demo.py └── snr_sweep.py

---

## How to Run

```bash
pip install -r requirements.txt
python examples/run_v1_demo.py
python examples/run_v2_demo.py
```

---

## Citation

Riley, J.H. (2025). ELMOD-16 v1.0: Evolutionary Light Modulation Discovery Framework (16-Point).
Independent Researcher (UK).
GitHub: https://github.com/JRiley90/ELMOD-16


---

License

Code License (MIT):
The source code of ELMOD-16 v1.0 is released under the MIT License, permitting reuse, modification, and distribution with attribution.

Documentation & Research Specification (CC BY-NC 4.0):
The documentation, research specification PDF, and descriptive materials are available for non-commercial use with attribution.

Commercial Licensing:
Commercial use of any part of ELMOD-16 (code, documentation, research outputs, or derivative works) requires a commercial license agreement.
Contact: jakeriley407@gmail.com

---

## Experimental, known issues

ELMOD-16 is experimental. Known issues found in a local check on 29 Dec 2026:

- **Nested package.** The modules are in `elmod16/elmod16/`, one level deeper than `import elmod16` expects. From the repository root, `import elmod16` loads the outer `elmod16/__init__.py`, and the examples fail with `ModuleNotFoundError: No module named 'elmod16'`.
- **Broken example imports.** With `PYTHONPATH=elmod16`, `elmod16/examples/run_v1_demo.py` fails with `cannot import name 'run_v1_demo' from 'elmod16.v1_engine'`, and `elmod16/examples/examples/snr_sweep.py` fails with `cannot import name 'evolutionary_engine_v1'`. `elmod16/examples/examples/run_v1_demo.py` ran. `elmod16/examples/examples/run_v2_demo.py` gave no output and was stopped after 300 seconds, so it is not confirmed working.
- **Spec stub.** `docs/ELMOD-16_v1.0_Spec.pdf` is a 24-byte text stub ("# ELMOD-16 core package"), not a PDF. The real 2-page specification PDF is attached to release v1.0.0.
- The folder tree and run commands in "Repository Structure" and "How to Run" above do not match the files in the repository.
- The code has no fixed random seeds, so runs are not reproducible as the README says.
