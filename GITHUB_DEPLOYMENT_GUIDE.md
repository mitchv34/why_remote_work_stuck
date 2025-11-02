# GitHub Deployment Guide

This guide explains how to deploy this repository to GitHub, with or without the large data files.

---

## Pre-Deployment Checklist

✅ Repository cleaned and organized
✅ Scripts moved to `scripts/` directory
✅ Documentation complete
✅ `.gitignore` configured for large files
✅ Data availability statement created
✅ LICENSE and CITATION.cff added

---

## Repository Size Summary

### What's Tracked by Git (Recommended for GitHub)

| Directory | Size | Tracked? | Notes |
|-----------|------|----------|-------|
| `src/` | 2.9 MB | ✅ Yes | All source code |
| `manuscript/` | 12 MB | ✅ Yes | Paper + figures |
| `presentations/` | 5.9 MB | ✅ Yes | Slides + figures |
| `docs/` | 52 KB | ✅ Yes | Documentation |
| `scripts/` | 132 KB | ✅ Yes | Estimation scripts |
| `requirements/` | 12 KB | ✅ Yes | Dependencies |
| Root files | 42 KB | ✅ Yes | README, LICENSE, etc. |
| **Subtotal** | **~21 MB** | ✅ | **GitHub-ready** |

### What's Excluded (via .gitignore)

| Directory | Size | Tracked? | Reason |
|-----------|------|----------|--------|
| `data/processed/` | 73 GB | ❌ No | Too large for GitHub |
| `results/*.json` | 94 MB | ❌ No | Large optimization history |
| `logs/` | 212 KB | ❌ No | Runtime logs (temporary) |
| **Subtotal** | **~73 GB** | ❌ | **See DATA_AVAILABILITY.md** |

### What's Partially Tracked

| Directory | Total | Tracked | Excluded |
|-----------|-------|---------|----------|
| `results/` | 95 MB | ~1 MB | 94 MB (YAML only, JSON excluded) |
| `data/aux/` | 2.7 MB | 2.7 MB | None (small crosswalks kept) |

---

## Deployment Option 1: Code Only (Recommended for Public GitHub)

**Best for**: Public repositories, job applications, portfolio

**Total size**: ~21 MB (fits easily in GitHub)

### Steps

```bash
# 1. Navigate to repository
cd /project/high_tech_ind/why_remote_work_stuck

# 2. Initialize git (if not already)
git init

# 3. Add remote
git remote add origin https://github.com/YOUR_USERNAME/why_remote_work_stuck.git

# 4. Stage files (respects .gitignore)
git add .

# 5. Check what will be committed
git status

# 6. Verify large files are excluded
git ls-files | xargs du -h | sort -h | tail -20

# 7. Commit
git commit -m "Initial commit: Research code and documentation

- Complete source code (Julia, Python, Stata)
- Structural model implementation
- Comprehensive documentation
- Final paper and presentation PDFs
- Parameter estimates from optimization

Data files (73GB) available on request - see DATA_AVAILABILITY.md"

# 8. Push to GitHub
git branch -M main
git push -u origin main
```

### What Users Will See

✅ All code and documentation
✅ Paper and slides
✅ Parameter estimates (YAML files)
✅ Instructions to request data (DATA_AVAILABILITY.md)

❌ Large data files (73GB)
❌ Full optimization history

---

## Deployment Option 2: With Git LFS (For Institutional Repositories)

**Best for**: Institutional Git servers with LFS support, private repositories with data access

**Total size**: ~73 GB (requires Git LFS)

### Prerequisites

```bash
# Install Git LFS
# Ubuntu/Debian:
sudo apt-get install git-lfs

# macOS:
brew install git-lfs

# Initialize in your account
git lfs install
```

### Steps

```bash
# 1. Navigate to repository
cd /project/high_tech_ind/why_remote_work_stuck

# 2. Track large files with LFS
git lfs track "data/processed/**/*.csv"
git lfs track "data/processed/**/*.csv.gz"
git lfs track "data/processed/**/*.dta"
git lfs track "data/processed/**/*.feather"
git lfs track "results/global_optimization/final/*.json"

# 3. Add .gitattributes
git add .gitattributes

# 4. Add all files
git add .

# 5. Commit
git commit -m "Initial commit: Complete repository with data

All processed data included via Git LFS (73GB)"

# 6. Push (may take time for large files)
git push -u origin main
```

### Important Notes

⚠️ **GitHub LFS limits**:
- Free tier: 1 GB storage, 1 GB bandwidth/month
- Pro tier: 50 GB storage, 50 GB bandwidth/month
- This repo needs ~73 GB

💡 **Alternatives to GitHub**:
- GitLab: 10 GB free LFS storage
- Institutional Git server: Often unlimited
- BitBucket: 1 GB free LFS storage

---

## Deployment Option 3: Hybrid (Small Sample Data)

**Best for**: Demonstrating code with working example

### Create Sample Data

```bash
# Extract 2019 only (~500 MB)
mkdir -p data/processed/sample
cp data/processed/simulation_scaffolding_2019.feather data/processed/sample/

# Update .gitignore to include sample
echo "!data/processed/sample/*.feather" >> .gitignore

# Commit with sample
git add data/processed/sample/
git commit -m "Add 2019 sample data for demonstration"
```

---

## Post-Deployment: GitHub Setup

### 1. Repository Description

```
Structural analysis of remote work persistence using search-and-matching
model with worker and job heterogeneity. Includes data pipeline (73GB),
ML imputation, genetic algorithm estimation, and counterfactual decomposition.
```

### 2. Topics/Tags

```
labor-economics
remote-work
structural-estimation
julia
python
stata
simulated-method-of-moments
genetic-algorithm
```

### 3. Website

Link to paper or personal website

### 4. Add README Badges (Optional)

```markdown
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Status](https://img.shields.io/badge/status-working%20paper-yellow)
![Julia](https://img.shields.io/badge/julia-1.8%2B-blue)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
```

### 5. Enable GitHub Pages (Optional)

- Settings → Pages
- Source: Deploy from branch (main)
- Serve documentation from `docs/`

---

## Verification Checklist

Before pushing, verify:

```bash
# Check repo size
du -sh .git

# List largest files that will be committed
git ls-files | xargs ls -lh | sort -k5 -h | tail -20

# Verify .gitignore is working
git status --ignored

# Check for sensitive information
git log --all --pretty=format: --name-only --diff-filter=A | sort -u | grep -i "password\|secret\|key\|token"

# Test clone (in separate directory)
git clone /path/to/repo test_clone
cd test_clone
# Verify structure is correct
```

---

## Common Issues

### Issue: Repository too large for GitHub

**Solution**: Use Option 1 (code only) or host data elsewhere

### Issue: Git LFS bandwidth exceeded

**Solution**:
- Host data on Zenodo/Dataverse instead
- Link to data in README
- Only push LFS files when necessary

### Issue: IPUMS data redistribution concerns

**Solution**:
- Do NOT commit raw IPUMS microdata
- Processed data requires IPUMS citation
- Direct users to DATA_AVAILABILITY.md

### Issue: Accidentally committed large file

**Solution**:
```bash
# Remove from history (before pushing)
git rm --cached path/to/large/file
git commit --amend

# If already pushed, use BFG Repo Cleaner:
bfg --delete-files large_file.csv
git reflog expire --expire=now --all
git gc --prune=now --aggressive
```

---

## Updating After Deployment

```bash
# Make changes
# ...

# Stage and commit
git add .
git commit -m "Update: description of changes"

# Push
git push
```

### Creating Releases

For paper versions:

```bash
# Tag a release
git tag -a v1.0 -m "Version 1.0: Initial submission"
git push origin v1.0

# Create release on GitHub
# Go to Releases → Draft new release
# Select tag v1.0
# Add release notes
```

---

## Alternative Data Hosting Options

If not using Git LFS, consider:

1. **Zenodo** (recommended for academic data)
   - Free, permanent DOI
   - Up to 50 GB per dataset
   - Citable, version-controlled
   - URL: https://zenodo.org

2. **OSF (Open Science Framework)**
   - Free, unlimited storage
   - Good for research projects
   - URL: https://osf.io

3. **Dataverse**
   - Academic data repository
   - Institutional hosting
   - URL: https://dataverse.org

4. **Institutional Storage**
   - Box, Dropbox, OneDrive
   - Google Drive (UW account)
   - Request-based access

5. **Figshare**
   - Free up to 20 GB
   - DOI for datasets
   - URL: https://figshare.com

---

## Maintenance

### Regular Updates

- Keep dependencies up to date
- Update results as paper evolves
- Respond to issues/questions
- Add new documentation as needed

### Archive on Publication

When paper is published:
1. Tag final version: `git tag -a v1.0-published`
2. Create Zenodo DOI for code
3. Deposit data to permanent repository
4. Update README with publication info
5. Update CITATION.cff with DOI

---

## Questions?

See:
- [README.md](README.md) - Main documentation
- [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) - Data access
- [REPOSITORY_CLEANUP_SUMMARY.md](REPOSITORY_CLEANUP_SUMMARY.md) - What changed

---

**Last Updated**: November 2, 2025
**Status**: Ready for deployment
**Recommended**: Option 1 (code only) for public GitHub
