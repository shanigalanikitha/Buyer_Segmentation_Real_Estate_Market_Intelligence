# Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

## Project Overview
This project uses machine learning clustering techniques to identify meaningful buyer segments in the real estate market.

The objective is to help real estate companies understand buyer behaviour, investment patterns, financing behaviour, and customer characteristics for better targeting and property recommendations.

## Problem Statement
Real estate companies often treat all buyers similarly even though buyer behaviour differs across individuals, companies, investors, and home buyers.

This project develops a data-driven buyer segmentation system using machine learning clustering techniques.

## Dataset
Two datasets were used:

- `clients.csv` – 2,000 client records
- `properties.csv` – 10,000 property records

After preprocessing and matching buyer-property transactions, 7,305 valid property transactions were used.

A final buyer-level dataset containing 2,000 buyers was created.

## Data Preprocessing
The following preprocessing steps were performed:

- Checked missing values
- Removed duplicate records
- Converted date columns to datetime
- Converted sale price to numeric format
- Removed property records without client references
- Created buyer age from date of birth
- Standardized categorical values
- Aggregated property transactions at buyer level

## Feature Engineering
Buyer-level features created:

- Age
- Property Count
- Total Investment
- Average Property Price
- Average Floor Area

## Exploratory Data Analysis
EDA was performed to analyse:

- Client type distribution
- Acquisition purpose
- Loan behaviour
- Age distribution
- Investment distribution
- Geographic distribution
- Satisfaction score
- Property ownership patterns

## Clustering Methodology

### K-Means Clustering
The clustering features used were:

- Satisfaction Score
- Age
- Property Count
- Total Investment
- Average Property Price
- Average Floor Area

StandardScaler was applied before clustering.

The optimal cluster count was selected using:

- Elbow Method
- Silhouette Score

The best result was:

- Optimal K = 3
- Silhouette Score = 0.2674

### Hierarchical Clustering
Agglomerative Hierarchical Clustering was also implemented.

- Hierarchical Silhouette Score = 0.2308

K-Means achieved the better clustering score and was selected as the final model.

## Final Buyer Segments

### 1. Portfolio Investors
- 50 buyers
- Average age: 64.28
- Average property count: 7.32
- Average total investment: 2,416,603
- Highest multi-property ownership

### 2. Standard Buyers
- 1,105 buyers
- Average age: 56.08
- Average property count: 3.54
- Average total investment: 1,055,931
- Average property price: 299,020

### 3. Premium Property Buyers
- 845 buyers
- Average age: 55.64
- Average property count: 3.58
- Average total investment: 1,459,310
- Average property price: 410,800
- Average floor area: 1,349 sq ft

## Streamlit Dashboard
The dashboard includes:

- Buyer Segmentation Overview
- Buyer Segment Distribution
- Investor Behaviour Analysis
- Geographic Buyer Analysis
- Segment Insights
- Business Recommendations
- Buyer-Level Data Table

Users can filter by:

- Country
- Region
- Acquisition Purpose
- Client Type

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

## Project Structure

```text
Buyer_Segmentation_Real_Estate_Market_Intelligence/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── outputs/
│   ├── plots/
│   └── clustered_data/
│
├── reports/
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── clustering.py
│   └── cluster_interpretation.py
│
├── app.py
├── README.md
└── requirements.txt

```

## How to Run the Project

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Data Preprocessing

```bash
python src/data_preprocessing.py
```

### 3. Run Exploratory Data Analysis

```bash
python src/eda.py
```

### 4. Run Clustering

```bash
python src/clustering.py
```

### 5. Run Cluster Interpretation

```bash
python src/cluster_interpretation.py
```

### 6. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

## Business Recommendations

- Target **Portfolio Investors** with portfolio expansion opportunities, premium investment options, and loyalty programmes.
- Target **Premium Property Buyers** with luxury, spacious, and high-value property recommendations.
- Target **Standard Buyers** with mainstream residential properties and personalised property recommendations.
- Use geographic and acquisition-purpose insights to improve customer targeting and marketing campaigns.

## Model Results

| Clustering Method | Silhouette Score |
|---|---:|
| K-Means | 0.2674 |
| Hierarchical Clustering | 0.2308 |

K-Means achieved the higher silhouette score and was selected as the final clustering approach with **3 buyer segments**.

## Conclusion

This project successfully applies machine learning-based clustering to identify meaningful buyer segments in the real estate market.

Three major buyer segments were identified: **Portfolio Investors, Standard Buyers, and Premium Property Buyers**. The analysis provides insights into property ownership, investment value, property preferences, and customer characteristics.

The interactive Streamlit dashboard enables users to explore these segments using country, region, acquisition purpose, and client type filters, supporting more informed real estate marketing and investment decisions.