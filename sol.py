

# %% [code] {"execution":{"iopub.status.busy":"2025-10-11T17:16:21.205667Z","iopub.execute_input":"2025-10-11T17:16:21.205884Z","iopub.status.idle":"2025-10-11T17:16:21.211230Z","shell.execute_reply.started":"2025-10-11T17:16:21.205866Z","shell.execute_reply":"2025-10-11T17:16:21.210567Z"},"papermill":{"duration":70.881142,"end_time":"2023-04-29T16:39:38.467404","exception":false,"start_time":"2023-04-29T16:38:27.586262","status":"completed"},"tags":[],"jupyter":{"outputs_hidden":false}}
import os
import pandas as pd 
import numpy as np
from tqdm.auto import tqdm
import torch
from sentence_transformers import SentenceTransformer, util
import lightgbm as lgb
import hnswlib
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

# %% [code] {"execution":{"iopub.status.busy":"2025-10-11T17:16:21.211956Z","iopub.execute_input":"2025-10-11T17:16:21.212198Z","iopub.status.idle":"2025-10-11T17:16:23.310321Z","shell.execute_reply.started":"2025-10-11T17:16:21.212174Z","shell.execute_reply":"2025-10-11T17:16:23.309507Z"},"papermill":{"duration":0.161237,"end_time":"2023-04-29T16:39:38.681987","exception":false,"start_time":"2023-04-29T16:39:38.52075","status":"completed"},"tags":[],"jupyter":{"outputs_hidden":false}}
train = pd.read_csv('/dataset/train.csv').fillna(' ')
test = pd.read_csv('/dataset/test.csv').fillna(' ')
# sample_submission = pd.read_csv('/kaggle/input/amazon-ml-challenge-2023/dataset/sample_submission.csv', nrows = 1000).fillna(' ')
# sample_test = pd.read_csv(os.path.join(DATASET_FOLDER, 'sample_test.csv'))
# sample_test_out = pd.read_csv(os.path.join(DATASET_FOLDER, 'sample_test_out.csv'))

# %% [code] {"execution":{"iopub.status.busy":"2025-10-11T17:16:23.312089Z","iopub.execute_input":"2025-10-11T17:16:23.312311Z","iopub.status.idle":"2025-10-11T17:16:23.347845Z","shell.execute_reply.started":"2025-10-11T17:16:23.312293Z","shell.execute_reply":"2025-10-11T17:16:23.347077Z"},"jupyter":{"outputs_hidden":false}}
# Basic data exploration
print("Training Data Shape:", train.shape)
print("Test Data Shape:", test.shape)
print("\nTraining Data Info:")
print(train.info())
print("\nPrice Statistics:")
print(train['price'].describe())
print("\nSample Data:")
train.head()

# %% [code] {"execution":{"iopub.status.busy":"2025-10-11T17:16:23.348696Z","iopub.execute_input":"2025-10-11T17:16:23.349048Z","iopub.status.idle":"2025-10-11T17:16:23.531908Z","shell.execute_reply.started":"2025-10-11T17:16:23.349025Z","shell.execute_reply":"2025-10-11T17:16:23.531221Z"},"jupyter":{"outputs_hidden":false}}
# Clean and normalize price data
train['price'] = (
    train['price']
    .astype(str)
    .str.extract(r'(\d+\.?\d*)')
    .astype(float)
)

# Handle missing values in catalog_content
train['catalog_content'] = train['catalog_content'].fillna('')
test['catalog_content'] = test['catalog_content'].fillna('')

# Log transform prices for better distribution
train['log_price'] = np.log1p(train['price'])

print(f"Price range: ${train['price'].min():.2f} - ${train['price'].max():.2f}")
print(f"Log price range: {train['log_price'].min():.2f} - {train['log_price'].max():.2f}")
print(f"\nMissing values in train: {train.isnull().sum().sum()}")
print(f"Missing values in test: {test.isnull().sum().sum()}")

# %% [code] {"execution":{"iopub.status.busy":"2025-10-11T17:16:23.532651Z","iopub.execute_input":"2025-10-11T17:16:23.532981Z","iopub.status.idle":"2025-10-11T17:16:29.267764Z","shell.execute_reply.started":"2025-10-11T17:16:23.532963Z","shell.execute_reply":"2025-10-11T17:16:29.266965Z"},"jupyter":{"outputs_hidden":false}}
print("Loading sentence transformer models...")

# Load multiple models for ensemble approach (inspired by 2023 winner)
models = {
    'all_MiniLM_L6': SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'),
    'all_MiniLM_L12': SentenceTransformer('sentence-transformers/all-MiniLM-L12-v2'),
    'paraphrase_MiniLM': SentenceTransformer('sentence-transformers/paraphrase-MiniLM-L6-v2'),
    'distiluse_base': SentenceTransformer('sentence-transformers/distiluse-base-multilingual-cased-v2')
}

print(f"✓ Loaded {len(models)} models successfully")

# %% [code] {"execution":{"iopub.status.busy":"2025-10-11T17:16:29.268722Z","iopub.execute_input":"2025-10-11T17:16:29.269092Z"},"jupyter":{"outputs_hidden":false}}
embeddings = {}

print("Generating embeddings for train and test data...")
for model_name, model in models.items():
    print(f"\nProcessing with {model_name}...")
    
    # Generate embeddings for training data
    train_embeddings = model.encode(
        train['catalog_content'].tolist(), 
        convert_to_tensor=True, 
        batch_size=32,
        show_progress_bar=True
    )
    
    # Generate embeddings for test data
    test_embeddings = model.encode(
        test['catalog_content'].tolist(), 
        convert_to_tensor=True, 
        batch_size=32,
        show_progress_bar=True
    )
    
    embeddings[model_name] = {
        'train': train_embeddings,
        'test': test_embeddings
    }
    
    print(f"✓ Train embeddings shape: {train_embeddings.shape}")
    print(f"✓ Test embeddings shape: {test_embeddings.shape}")

print("\n✓ All embeddings generated successfully!")

# %% [code] {"jupyter":{"outputs_hidden":false}}
def generate_knn_features(model_name, k=10):
    """
    Generate KNN-based features following 2023 winner's approach:
    1. Split train into 80-20 for validation
    2. Find K nearest neighbors using cosine similarity
    3. Extract price statistics from neighbors
    """
    print(f"\nGenerating KNN features for {model_name} (k={k})...")
    
    train_emb = embeddings[model_name]['train']
    test_emb = embeddings[model_name]['test']
    
    # Split for validation set
    split_idx = int(len(train_emb) * 0.8)
    corpus_emb = train_emb[:split_idx]
    query_emb_val = train_emb[split_idx:]
    
    # Find KNN for validation set
    print("Finding KNN for validation set...")
    knn_val = util.semantic_search(
        query_emb_val, 
        corpus_emb, 
        top_k=k, 
        score_function=util.dot_score
    )
    
    # Extract neighbor indices and get corresponding prices
    val_neighbor_indices = [[item['corpus_id'] for item in neighbors] for neighbors in knn_val]
    val_neighbor_prices = np.array([train['price'].iloc[:split_idx].iloc[indices].values for indices in val_neighbor_indices])
    
    # Find KNN for test set using full training data
    print("Finding KNN for test set...")
    knn_test = util.semantic_search(
        test_emb, 
        train_emb, 
        top_k=k, 
        score_function=util.dot_score
    )
    
    test_neighbor_indices = [[item['corpus_id'] for item in neighbors] for neighbors in knn_test]
    test_neighbor_prices = np.array([train['price'].iloc[indices].values for indices in test_neighbor_indices])
    
    return val_neighbor_prices, test_neighbor_prices

# Generate KNN features for each model
knn_features_val = {}
knn_features_test = {}

for model_name in ['all_MiniLM_L6', 'all_MiniLM_L12', 'paraphrase_MiniLM']:
    val_prices, test_prices = generate_knn_features(model_name, k=10)
    knn_features_val[model_name] = val_prices
    knn_features_test[model_name] = test_prices

print("\n✓ KNN features generated for all models!")

# %% [code] {"jupyter":{"outputs_hidden":false}}
def generate_ann_features(model_name='distiluse_base', k=100):
    """
    Generate ANN features using HNSW index for efficient large-scale search
    """
    print(f"\nGenerating ANN features using {model_name} (k={k})...")
    
    train_emb = embeddings[model_name]['train'].cpu().numpy()
    test_emb = embeddings[model_name]['test'].cpu().numpy()
    
    # Initialize HNSW index
    dim = train_emb.shape[1]
    index = hnswlib.Index(space='cosine', dim=dim)
    index.init_index(max_elements=len(train_emb), ef_construction=200, M=64)
    
    print("Building HNSW index...")
    index.add_items(train_emb)
    index.set_ef(100)
    
    # Split for validation
    split_idx = int(len(train_emb) * 0.8)
    
    # Query for validation set
    print("Querying validation set...")
    val_indices, val_distances = index.knn_query(train_emb[split_idx:], k=k)
    val_neighbor_prices = np.array([train['price'].iloc[indices].values for indices in val_indices])
    
    # Query for test set
    print("Querying test set...")
    test_indices, test_distances = index.knn_query(test_emb, k=k)
    test_neighbor_prices = np.array([train['price'].iloc[indices].values for indices in test_indices])
    
    return val_neighbor_prices, test_neighbor_prices

# Generate ANN features
ann_val, ann_test = generate_ann_features('distiluse_base', k=100)

print("\n✓ ANN features generated successfully!")

# %% [code] {"jupyter":{"outputs_hidden":false}}
# Concatenate all KNN features into dataframes
knn_dfs_val = [pd.DataFrame(knn_features_val[model]) for model in ['all_MiniLM_L6', 'all_MiniLM_L12', 'paraphrase_MiniLM']]
knn_dfs_test = [pd.DataFrame(knn_features_test[model]) for model in ['all_MiniLM_L6', 'all_MiniLM_L12', 'paraphrase_MiniLM']]

# Add ANN features
ann_df_val = pd.DataFrame(ann_val)
ann_df_test = pd.DataFrame(ann_test)

# Combine all features
X_val = pd.concat(knn_dfs_val + [ann_df_val], axis=1)
X_test = pd.concat(knn_dfs_test + [ann_df_test], axis=1)

# Create column names
X_val.columns = [f'feature_{i}' for i in range(X_val.shape[1])]
X_test.columns = [f'feature_{i}' for i in range(X_test.shape[1])]

# Get target variable for validation set
split_idx = int(len(train) * 0.8)
y_val = train['price'].iloc[split_idx:].reset_index(drop=True)

print(f"Validation features shape: {X_val.shape}")
print(f"Test features shape: {X_test.shape}")
print(f"Validation target shape: {y_val.shape}")
print(f"\nTotal features created: {X_val.shape[1]}")
print(f"  - KNN features (3 models × 10 neighbors): 30")
print(f"  - ANN features (1 model × 100 neighbors): 100")
print(f"  - Total: 130 features")

# %% [code] {"jupyter":{"outputs_hidden":false}}
def smape(y_true, y_pred):
    """Calculate SMAPE metric"""
    epsilon = 1e-8
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred)
    return np.mean(diff / (denominator + epsilon)) * 100

def custom_loss_for_smape(y_true, y_pred):
    """
    Custom objective function for LightGBM optimized for SMAPE
    Similar to 2023 winner's approach using log-based loss
    """
    epsilon = 1e-8
    y_pred = np.maximum(y_pred, epsilon)
    y_true = np.maximum(y_true, epsilon)
    
    # Gradient and Hessian for log-based loss
    grad = (np.log(y_pred + epsilon) - np.log(y_true + epsilon)) / (y_pred + epsilon)
    hess = 1 / ((y_pred + epsilon) ** 2)
    
    return grad, hess

print("✓ Custom loss function defined")
print("  This loss function optimizes for SMAPE metric by using log-space")

# %% [code] {"jupyter":{"outputs_hidden":false}}
print("Training LightGBM model...")

# Initialize model with hyperparameters inspired by 2023 winner
model = lgb.LGBMRegressor(
    objective=custom_loss_for_smape,
    n_estimators=3000,
    learning_rate=0.05,
    max_depth=12,
    num_leaves=2**10,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

# Train the model
model.fit(
    X_val, 
    y_val,
    eval_set=[(X_val, y_val)],
    eval_metric='mae',
    callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
)

# Make predictions on validation set
y_pred_val = model.predict(X_val)
y_pred_val = np.maximum(y_pred_val, 0)  # Ensure non-negative predictions

# Calculate SMAPE
val_smape = smape(y_val, y_pred_val)

print(f"\n✓ Model trained successfully!")
print(f"Validation SMAPE: {val_smape:.4f}%")
print(f"Best iteration: {model.best_iteration_}")

# %% [code] {"jupyter":{"outputs_hidden":false}}
import matplotlib.pyplot as plt

# Get feature importance
feature_importance = pd.DataFrame({
    'feature': X_val.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("Top 20 Most Important Features:")
print(feature_importance.head(20))

# Plot feature importance
plt.figure(figsize=(10, 8))
plt.barh(range(20), feature_importance['importance'].head(20))
plt.yticks(range(20), feature_importance['feature'].head(20))
plt.xlabel('Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# %% [code] {"jupyter":{"outputs_hidden":false}}
print("Generating predictions for test set...")

# Predict on test set
test_predictions = model.predict(X_test)

# Ensure non-negative predictions
test_predictions = np.maximum(test_predictions, 0.01)

print(f"\n✓ Predictions generated!")
print(f"Prediction statistics:")
print(f"  - Min: ${test_predictions.min():.2f}")
print(f"  - Max: ${test_predictions.max():.2f}")
print(f"  - Mean: ${test_predictions.mean():.2f}")
print(f"  - Median: ${np.median(test_predictions):.2f}")

# Compare with training data distribution
print(f"\nTraining data price statistics:")
print(f"  - Min: ${train['price'].min():.2f}")
print(f"  - Max: ${train['price'].max():.2f}")
print(f"  - Mean: ${train['price'].mean():.2f}")
print(f"  - Median: ${train['price'].median():.2f}")

# %% [code] {"jupyter":{"outputs_hidden":false}}
# Create submission dataframe
submission = pd.DataFrame({
    'sample_id': test['sample_id'],
    'price': test_predictions
})

# Verify format matches sample_test_out.csv
print("Submission file format:")
print(submission.head())
print(f"\nShape: {submission.shape}")
print(f"Columns: {list(submission.columns)}")

# Check for any issues
print(f"\nData quality checks:")
print(f"  - Missing values: {submission.isnull().sum().sum()}")
print(f"  - Negative prices: {(submission['price'] < 0).sum()}")
print(f"  - Zero prices: {(submission['price'] == 0).sum()}")

# Save to CSV
output_file = 'test_out.csv'
submission.to_csv(output_file, index=False)

print(f"\n✓ Submission file saved as '{output_file}'")
print(f"Ready for submission!")

# %% [code] {"jupyter":{"outputs_hidden":false}}
submission.shape
