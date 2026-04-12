# main.py

from bilstm import train_bilstm
from merge_data import get_merged_data
from sentiment import get_sentiment

# STEP 1: Get data
sentiment_df = get_sentiment()
merged_df = get_merged_data()

# STEP 2: Train models
model_price, pred_price = train_bilstm(merged_df[['Close']])
model_merged, pred_merged = train_bilstm(merged_df)

# STEP 3: Combine predictions
final_pred = 0.5 * pred_price + 0.5 * pred_merged

print("Pipeline executed successfully")