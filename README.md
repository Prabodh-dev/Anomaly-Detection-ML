# Unsupervised Anomaly Detection System

This project implements an **unsupervised anomaly detection pipeline** designed to identify unusual or suspicious patterns in structured data such as transactions, logs, or system metrics. The system learns normal behavior from data and ranks records based on how anomalous they appear, without requiring labeled examples.

---

## Problem Statement

In many real-world scenarios, especially in domains like finance, cybersecurity, and system monitoring, labeled anomaly data is either scarce or unavailable. Traditional supervised models are not suitable in such cases.

This project addresses that challenge by:

- Learning normal behavior directly from data
- Detecting deviations without prior labels
- Producing a ranked list of the most suspicious records for investigation

---

## Approach

The system uses a **multi-model anomaly detection strategy** to improve robustness and reliability:

### 1. Statistical Baseline (Z-Score)

Measures how far individual feature values deviate from normal behavior after scaling. Extreme deviations are treated as potential anomalies.

### 2. Isolation Forest

An ensemble-based unsupervised model that isolates rare and unusual observations using random partitioning. Points that are isolated quickly are considered anomalous.

### 3. One-Class SVM

A boundary-based method that learns the region containing normal data and flags observations that fall outside this region.

Each model produces an anomaly score. These scores are normalized and combined into a single **final anomaly score**, reducing dependence on any one method.

---

## Output

The final output of the system is:

- An **anomaly score** for each record
- A **Top-K anomaly report**, ranking the most suspicious records for manual review

This aligns with real-world workflows where anomaly detection systems assist human analysts rather than making absolute decisions.

---

## Evaluation Strategy

In unlabeled environments, traditional accuracy metrics are not meaningful. The project therefore focuses on:

- Ranking-based evaluation
- Precision@K when labels are available
- Practical usefulness of Top-K results

For demonstration purposes, synthetic data with known anomalies is used to validate the approach.

---

## Project Structure

anomaly-detection/
├── anomaly_detection.ipynb # End-to-end notebook implementation
├── anomaly_report.csv # Generated Top-K anomaly report
├── README.md
