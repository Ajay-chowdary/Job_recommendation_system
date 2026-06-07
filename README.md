# Job Recommendation with Graph Neural Networks

A heterogeneous Graph Neural Network (GNN) system that recommends jobs to candidates based on skill matching and application history.

## Overview

This project builds a bipartite recommendation graph connecting candidates, jobs, companies, and skills. A GNN learns embeddings over this graph to rank and recommend relevant job postings for each candidate.

The notebook supports two data modes:
- Synthetic data — auto-generated ~500 candidates, ~200 jobs, ~50 skills
- Real data — adapter for a Kaggle-format CSV (`real_job_data.csv`) with `User_ID`, `User_Skills`, `Job_ID`, `Job_Requirements` columns

## Graph Structure

| Node type | Description |
|-----------|-------------|
| candidate | Job seekers with skill lists |
| job | Job postings with required skills |
| company | Employer entities |
| skill | Shared vocabulary of skills |

| Edge type | Meaning |
|-----------|---------|
| candidate → has → skill | Skills a candidate possesses |
| job → requires → skill | Skills a job requires |
| job → at → company | Which company posts the job |
| candidate → applied_to → job | Historical application (supervision signal) |

## Project Structure

```
jobrec_project/
  data/
    raw/
      candidates.csv
      jobs.csv
      companies.csv
      applications.csv
    processed/
  src/
    models/
    utils/
  artifacts/
```

## Setup

This notebook is designed to run on Google Colab (free GPU recommended). Dependencies are installed automatically in the first cells.

Required packages (auto-installed):
- `torch` / `torch_geometric`
- `scikit-learn`
- `numpy`, `pandas`
- `networkx`, `tqdm`

## Usage

1. Open the notebook in Google Colab:
   `File → Open notebook → Upload` or use the GitHub link if saved there.

2. To use real data, upload your `real_job_data.csv` to the Colab session before running Section 3. The CSV must contain columns: `User_ID`, `User_Skills`, `Job_ID`, `Job_Requirements`.

3. Run all cells in order. The notebook will:
   - Install dependencies
   - Create project folders
   - Load or generate data
   - Build the heterogeneous graph (`HeteroData`)
   - Run a content-similarity baseline
   - Train the GNN model
   - Evaluate and output Top-10 job recommendations per candidate

## Saving to GitHub

From Colab, use `File → Save a copy in GitHub` to commit the notebook directly to any repository you have write access to.

## Notes

- Node features are bag-of-skills binary vectors derived from the shared skill vocabulary.
- Company metadata is synthetically generated when using the Kaggle adapter, since that dataset does not include company information.
- The supervision signal is derived from the `applications` edges (positive interactions only).
