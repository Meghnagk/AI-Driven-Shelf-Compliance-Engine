# AI Shelf Compliance Engine

An end-to-end Computer Vision system designed to automate retail shelf auditing. This project identifies **Out-of-Stock**, **Low Stock**, and **Misplaced Items** by comparing real-time shelf photos against a "Master Planogram."

---

## Quick Start Guide

### 1. Environment Setup
Install the required dependencies using the provided requirements file:
pip install -r requirements.txt


### 2. File Organization
Ensure the following files are in your working directory:

- `shelf_audit_best_weights.pt` (Trained YOLOv8 model)  
- `planogram.db` (SQLite database for spatial storage)  
- `app.py` (The Streamlit interface)

### 3. Execution Order
Follow the notebooks in sequence to understand the full pipeline:

1. **`1_Data_Download`** – Environment setup and asset fetching  
2. **`2_EDA_and_Database_Setup`** – Data visualization and SQL initialization  
3. **`3_Model_Training`** – Training the YOLOv8 weights on SKU-110K  
4. **`4_Development&Testing`** – Prototyping the RANSAC/IOU math  
5. **`5_Application`** – Launching the interactive Audit Dashboard  

---

## Core Features

### SAHI (Slicing Aided Hyper Inference)
To solve the "Small Object Problem" in dense retail scenes, we use SAHI. The system slices 4K images into **640x640 windows** to ensure even the smallest products are detected with high confidence.

### Perspective Alignment (RANSAC)
The engine corrects for camera tilt and angles automatically. Using **RANSAC Homography**, it warps the audit image to perfectly overlay the master planogram for exact coordinate comparison.

### Multi-Layer Verification
- **Spatial IOU (0.45)** – Confirms the item is in its assigned coordinate  
- **HSV Similarity (0.45)** – Confirms the item's color signature matches the master, preventing SKU-swapping errors  

---

## Important Note: The Seeding Tradeoff

The system operates on a **"Master-Slave"** logic. The AI treats the **Master Image** uploaded in Tab 1 as absolute truth.

**Recommendation:**  
Ensure the shelf is perfectly stocked and organized before "Seeding" the planogram. Any errors present during seeding will be treated as "correct" by the audit engine.

---

## Troubleshooting

**App Flashing / Loading**  
Ensure you have entered the correct Tunnel Password (IP Address) provided in the Colab output.

**504 Gateway Error**  
This usually means the Streamlit process has timed out. Restart the cell in Notebook 5.