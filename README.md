# 🛍️ Customer Segmentation with K-Means Clustering

This project groups customers of a retail store into distinct segments based on their income and spending behavior using K-Means clustering.

## Dataset
This project uses a **synthetic customer dataset** modeled after the original Kaggle dataset for safe redistribution.  
The dataset is already included in the `data/` folder as `Mall_Customers.csv`.

## Features Used
- Annual Income (k$)
- Spending Score (1-100)

## Output
- Elbow plot to choose number of clusters
- Clustered scatter plot of customer groups
- Updated dataset with cluster labels

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python src/customer_segmentation.py
```

## License
Open for educational use.
