# Dimensionality Reduction of the Higgs Dataset: Scalable PCA Implementation with Spark MLlib

## Overview

This project demonstrates a comprehensive analysis of the Higgs dataset using Apache Spark MLlib for scalable Principal Component Analysis (PCA). The notebook implements a complete machine learning pipeline including data preprocessing, feature engineering, dimensionality reduction, visualization, and model evaluation.

## Dataset

The project uses the **HIGGS dataset** from the UCI Machine Learning Repository, which contains:
- **11 million instances** of simulated particle collision events
- **28 features** representing detector measurements
- **Binary classification target**: 0 (background) or 1 (Higgs boson signal)
- **File size**: ~7.4 GB (compressed)

## Key Features

### 🔧 **Data Processing Pipeline**
- Automated dataset download and decompression
- Data cleaning and duplicate removal
- Feature assembly and standardization
- Scalable processing with Apache Spark

### 📊 **Dimensionality Reduction**
- Principal Component Analysis (PCA) implementation
- Configurable number of principal components (default: 5)
- Explained variance analysis and visualization

### 📈 **Visualization & Analysis**
- Scree plots for variance explanation
- Scatter plots of principal components
- Cumulative explained variance plots
- Scalability analysis across different data sizes

### 🤖 **Machine Learning**
- Logistic Regression model training
- Performance evaluation (Accuracy, F1-Score)
- Model evaluation on reduced-dimensionality features

## Installation & Requirements

### Prerequisites
- Python 3.7+
- Apache Spark
- Jupyter Notebook

### Dependencies
```bash
pip install pyspark
```

### Running the Notebook
1. Ensure Apache Spark is installed and configured
2. Start Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open `Open_ended_lab_experiment.ipynb`
4. Run cells sequentially

## Project Structure

```
openendedbigdata/
├── Open_ended_lab_experiment.ipynb  # Main analysis notebook
└── README.md                        # Project documentation
```

## Analysis Workflow

### 1. **Environment Setup**
- Initialize SparkSession
- Configure local execution environment

### 2. **Data Acquisition**
- Download HIGGS dataset from UCI repository
- Decompress and load into Spark DataFrame
- Apply meaningful column names

### 3. **Data Quality Assessment**
- Null value detection and handling
- Duplicate row identification and removal
- Data schema verification

### 4. **Feature Engineering**
- Vector assembly of 28 features
- Standard scaling (zero mean, unit variance)
- Feature standardization for PCA

### 5. **Principal Component Analysis**
- PCA model training with configurable components
- Feature transformation and dimensionality reduction
- Explained variance calculation

### 6. **Visualization & Evaluation**
- Scree plots for component analysis
- 2D scatter plots of principal components
- Cumulative variance visualization
- Scalability testing across data fractions

### 7. **Machine Learning Pipeline**
- Train-test split (80/20)
- Logistic Regression model training
- Performance evaluation metrics

## Results & Performance

### PCA Results
- **5 Principal Components** capture significant variance
- **Model Performance**: High accuracy on reduced-dimensionality features
- **Scalability**: Linear performance scaling with data size
- **Memory Efficiency**: Optimized for large-scale datasets

### Key Findings
- Effective dimensionality reduction from 28 to 5 features
- Maintained predictive performance with reduced features
- Scalable implementation suitable for big data processing
- Clear separation between signal and background events in reduced space

## Usage Example

```python
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler, PCA

# Initialize Spark
spark = SparkSession.builder \
    .appName("ScalablePCA") \
    .master("local[*]") \
    .getOrCreate()

# Load and preprocess data
df = spark.read.csv("HIGGS.csv", header=False, inferSchema=True)

# Feature engineering and PCA pipeline
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
scaler = StandardScaler(inputCol="features", outputCol="scaled_features")
pca = PCA(k=5, inputCol="scaled_features", outputCol="pca_features")
```

## Technical Details

- **Framework**: Apache Spark MLlib
- **Language**: Python/PySpark
- **Dataset Size**: 11M rows × 28 features
- **Processing**: Distributed computing with Spark
- **Visualization**: Matplotlib, Seaborn
- **Evaluation**: Multiclass classification metrics

## Future Enhancements

- GPU acceleration support
- Additional dimensionality reduction techniques
- Hyperparameter optimization
- Cross-validation implementation
- Real-time streaming data support

## References

- [HIGGS Dataset - UCI Machine Learning Repository](http://archive.ics.uci.edu/ml/datasets/HIGGS)
- [Apache Spark MLlib Documentation](https://spark.apache.org/mllib/)
- [Principal Component Analysis](https://en.wikipedia.org/wiki/Principal_component_analysis)

---

**Note**: This implementation is designed for educational purposes and demonstrates scalable machine learning techniques for large-scale datasets using distributed computing frameworks.
