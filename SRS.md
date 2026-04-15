# SOFTWARE REQUIREMENTS SPECIFICATION (SRS)

## Project Title

**Adaptive Preprocessing for Robust YOLO-based Object Detection in Degraded Images**

---

# 1. INTRODUCTION

## 1.1 Purpose

The purpose of this project is to design an **intelligent object detection system** that not only enhances images but also **automatically selects the most appropriate preprocessing technique** based on the type of degradation present.

Unlike traditional pipelines that apply all filters, this system introduces a **Decision Module** that:

* Detects image degradation type (low-light, blur, haze, noise)
* Selects optimal preprocessing technique(s)
* Applies only necessary transformations before YOLO

---

## 1.2 Scope

The system will:

* Use degraded datasets:

  * ExDark (low-light)
  * RESIDE (haze/fog)
  * GoPro (blur)
* Detect degradation type automatically
* Apply selective preprocessing
* Improve YOLO detection accuracy
* Compare:

  * No preprocessing
  * Full preprocessing
  * Adaptive preprocessing (**proposed system**)

---

## 1.3 Definitions

| Term                       | Definition                                |
| -------------------------- | ----------------------------------------- |
| Adaptive Preprocessing     | Dynamically selecting enhancement methods |
| Degradation Classification | Identifying type of image distortion      |
| YOLO                       | Real-time object detection algorithm      |
| mAP                        | Mean Average Precision                    |

---

# 2. OVERALL DESCRIPTION

## 2.1 Product Perspective

The system introduces a **Decision-Based Adaptive Pipeline**:

```
Input Image
     ↓
Degradation Detection Module
     ↓
Technique Selection Engine
     ↓
Selective Preprocessing
     ↓
YOLO Detection
     ↓
Post-processing
     ↓
Output
```

---

## 2.2 Product Functions

1. Dataset Loading
2. Degradation Detection
3. Adaptive Preprocessing Selection
4. Image Enhancement
5. YOLO Detection
6. Post-processing
7. Performance Evaluation

---

## 2.3 User Classes

* AI Developers
* Researchers
* Students

---

## 2.4 Constraints

* Real-time inference requirement
* Limited GPU availability
* Dataset labeling for degradation types

---

# 3. DATASET REQUIREMENTS

## 3.1 Datasets Used

### 1. ExDark Dataset (Low-Light)

```python
import kagglehub
path = kagglehub.dataset_download("washingtongold/exdark-dataset")
```

### 2. RESIDE Dataset (Haze/Fog)

```python
import kagglehub
path = kagglehub.dataset_download("kmljts/reside-6k")
```

### 3. GoPro Dataset (Blur)

```python
import kagglehub
path = kagglehub.dataset_download("adwythdarsanr/gopro-image-deblurring-dataset")
```

---

## 3.2 Dataset Labeling Requirements

Each image shall be annotated with:

* Object labels (for YOLO)
* Degradation labels:

  * Low-light
  * Blur
  * Noise
  * Haze

---

## 3.3 Synthetic Data Generation

The system shall generate additional degraded samples:

* Gaussian blur
* Motion blur
* Noise injection
* Brightness reduction

---

# 4. SYSTEM FEATURES

---

## 🔷 4.1 Degradation Detection Module (NEW CORE FEATURE)

### Description:

This module identifies the type of degradation present in an image.

### Methods:

#### Rule-Based (Baseline):

* Brightness threshold → Low-light detection
* Variance of Laplacian → Blur detection
* Histogram spread → Contrast detection
* Noise estimation → Noise detection

#### ML-Based (Advanced):

* CNN classifier to classify degradation type

---

## 🔷 4.2 Technique Selection Engine (CORE INNOVATION)

### Description:

Maps detected degradation → optimal preprocessing technique

### Example Mapping:

| Degradation | Technique               |
| ----------- | ----------------------- |
| Low-light   | Histogram Equalization  |
| Blur        | Sharpening / Deblurring |
| Noise       | Gaussian Filter         |
| Haze        | Homomorphic Filtering   |

### Requirement:

* System shall NOT apply all techniques
* System shall apply ONLY selected techniques

---

## 🔷 4.3 Image Preprocessing Module (Module 2)

* Histogram Equalization
* Gaussian Filtering
* Low-pass Filtering
* Homomorphic Filtering

---

## 🔷 4.4 Image Enhancement Module

* Contrast stretching
* Sharpening filters
* Edge enhancement

---

## 🔷 4.5 Segmentation Module (Module 3)

* Edge-based segmentation
* Region-based segmentation

---

## 🔷 4.6 Feature Extraction Module (Module 4)

* Local Binary Patterns
* Co-occurrence matrices
* Morphological operations

---

## 🔷 4.7 Image Transform Module (Module 5)

* Fourier Transform
* Haar Wavelet Transform

---

## 🔷 4.8 YOLO Detection Module

* Object detection
* Bounding box prediction
* Confidence scoring

---

## 🔷 4.9 Post-processing Module

* Non-Maximum Suppression
* Confidence thresholding

---

# 5. FUNCTIONAL REQUIREMENTS

### FR1: Dataset Handling

System shall load ExDark, RESIDE, and GoPro datasets.

### FR2: Degradation Detection

System shall identify image degradation type.

### FR3: Adaptive Processing

System shall select preprocessing techniques dynamically.

### FR4: Selective Execution

System shall apply only required preprocessing methods.

### FR5: Object Detection

System shall perform YOLO-based detection.

### FR6: Evaluation

System shall compare:

* Baseline YOLO
* Full preprocessing
* Adaptive preprocessing

---

# 6. NON-FUNCTIONAL REQUIREMENTS

## 6.1 Performance

* Real-time capable (<100 ms per frame)

## 6.2 Accuracy

* Adaptive system should outperform baseline

## 6.3 Scalability

* CPU + GPU compatibility

## 6.4 Reliability

* Robust across different degradation types

---

# 7. SYSTEM ARCHITECTURE

```
Input Image
     ↓
Degradation Detection
     ↓
Decision Engine
     ↓
Selective Preprocessing
     ↓
YOLO Detection
     ↓
Post-processing
     ↓
Output
```

---

# 8. USE CASES

### UC1: Low-Light Image

→ Detect low light → Apply histogram equalization → YOLO

### UC2: Blurry Image

→ Detect blur → Apply sharpening → YOLO

### UC3: Noisy Image

→ Detect noise → Apply filtering → YOLO

---

# 9. EVALUATION METRICS

* mAP
* Precision
* Recall
* F1 Score
* Processing Time

---

# 10. FUTURE SCOPE

* Reinforcement learning for technique selection
* End-to-end trainable adaptive pipeline
* Edge deployment
* Multi-condition detection

---

# 11. CONCLUSION

This system introduces a **novel adaptive preprocessing approach** that:

* Mimics human visual correction
* Avoids unnecessary transformations
* Improves YOLO performance efficiently

This makes the system:

✅ Faster
✅ More accurate
✅ More intelligent

---
