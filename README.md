# Handling-Imbalance-Dataset
# ⚖️ Strategies for Handling Imbalanced Datasets

In many real-world scenarios—like fraud detection or customer churn—the classes we want to predict are rare. This repository explores various techniques to handle imbalanced data, ensuring that a Machine Learning model doesn't just "guess" the majority class to achieve high accuracy.

---

## 🛠️ The Tech Stack
* **Language:** Python
* **Libraries:** `imbalanced-learn` (SMOTE), Scikit-Learn, Pandas, NumPy.
* **Visualization:** Matplotlib, Seaborn.
* **Algorithms:** Logistic Regression, Random Forest, ANN.

---

## 🧠 Key Techniques Implemented

### 1. The Imbalance Problem
* Demonstrated how a model can have 80% accuracy but 0% recall for the minority class, making it useless for business decisions.

### 2. Undersampling
* Reduced the size of the majority class to match the minority class. 
* **Pros:** Fast and simple.
* **Cons:** Risks losing potentially valuable information from the deleted majority samples.

### 3. Oversampling (SMOTE)
* **Synthetic Minority Over-sampling Technique (SMOTE):** Instead of just duplicating data, SMOTE creates *new* synthetic examples by interpolating between existing minority points.
* **Result:** Successfully balanced the training set without losing majority class data.



### 4. Ensemble Methods with Subsampling
* Implemented a custom ensemble approach: 
    * Divided the majority class into multiple batches.
    * Trained a separate model for each batch combined with the full minority class.
    * Used a **Majority Vote** system to provide the final prediction.

---

## 📊 Performance Metrics
Since Accuracy is misleading for imbalanced data, this project focuses on:
* **Recall (Sensitivity):** How many actual churners did we catch?
* **Precision:** How many of our "churn" predictions were actually correct?
* **F1-Score:** The balance between Precision and Recall.
* **Confusion Matrix:** To visualize Type I and Type II errors.
---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Manaswi9123/Python-DataScience-Fundamentals.git](https://github.com/Manaswi9123/Python-DataScience-Fundamentals.git)

2. **Install Dependencies:**
     pip install imbalanced-learn pandas scikit-learn matplotlib seaborn
   
3. **Execute:**
      Open Handling Imbalance Dataset.ipynb to compare the "before and after" results of these balancing techniques.
