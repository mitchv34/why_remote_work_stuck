# Documentation Overview

This directory contains comprehensive documentation for the "Why Remote Work Stuck" project.

## Structure

### [technical/](technical/)

Complete technical documentation of the empirical pipeline and data processing:

- **[EMPIRICAL_PIPELINE.md](technical/EMPIRICAL_PIPELINE.md)**: End-to-end data processing workflow
  - Data acquisition from SIPP, IPUMS (CPS, ATUS, ACS), O*NET, FRED
  - Processing and harmonization steps
  - Statistical matching methodology
  - Moments estimation

- **[DATA_DICTIONARY.md](technical/DATA_DICTIONARY.md)**: Variable definitions and data sources
  - Key variables (ALPHA, ψ, z, wages)
  - Data source documentation
  - Harmonization mappings

- **[STRUCTURAL_MODEL.md](technical/STRUCTURAL_MODEL.md)**: Structural model specification
  - Theoretical framework
  - Parameter definitions
  - Estimation methodology
  - Model validation

### [development_logs/](development_logs/)

Session notes and development history:

- **[optimization_oct2025.md](development_logs/optimization_oct2025.md)**: October 2025 GA optimization session
  - Parameter estimation refinements
  - Bug fixes (σ_z transformation)
  - Moment fit improvements
  - Technical diagnostics

### [outputs/](outputs/)

Quick links to final research outputs (symlinks):

- **[main.pdf](outputs/main.pdf)** → [../../manuscript/final_document/main.pdf](../manuscript/final_document/main.pdf)
- **[slides.pdf](outputs/slides.pdf)** → [../../presentations/QMW_10202025/slides.pdf](../presentations/QMW_10202025/slides.pdf)

## Quick Navigation

### For Understanding the Data Pipeline

1. Start with [EMPIRICAL_PIPELINE.md](technical/EMPIRICAL_PIPELINE.md) for overview
2. Consult [DATA_DICTIONARY.md](technical/DATA_DICTIONARY.md) for variable definitions
3. Check [development_logs/](development_logs/) for recent changes

### For Understanding the Model

1. Read [STRUCTURAL_MODEL.md](technical/STRUCTURAL_MODEL.md) for model specification
2. See main paper ([outputs/main.pdf](outputs/main.pdf)) for complete exposition
3. Check optimization logs for estimation details

### For Reproducibility

- All processed data is in `/data/processed/`
- Estimation results are in `/results/global_optimization/final/`
- Code is organized in `/src/` with language-specific subdirectories

## Additional Resources

- **Main README**: [../README.md](../README.md) - Project overview and quick start
- **Source Code**: [../src/](../src/) - Implementation details with inline documentation
- **Requirements**: [../requirements/](../requirements/) - Software dependencies

---

**Last Updated**: November 2, 2025
