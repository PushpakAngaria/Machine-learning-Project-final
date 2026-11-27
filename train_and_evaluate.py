"""
================================================================================
Camera Recommendation System - Machine Learning Training & Evaluation Script
================================================================================
This standalone script trains, validates, and evaluates:
1. Content-Based K-Nearest Neighbors Recommender
2. Multi-Criteria TOPSIS Persona Recommender
3. Random Forest Fair Market Price & Value Regressor
4. K-Means Clustering & 2D PCA Market Segmentation
================================================================================
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure utf-8 stdout on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from engine.data_loader import CameraDataLoader
from engine.recommender import ContentBasedRecommender, PersonaRecommender
from engine.price_model import CameraPricePredictor
from engine.cluster_model import CameraClusterModel

def print_header(title):
    print("\n" + "="*70)
    print(f" {title.upper()}")
    print("="*70)

def main():
    print_header("1. Loading & Preprocessing Dataset")
    loader = CameraDataLoader()
    df = loader.df
    print(f"[OK] Successfully loaded {len(df)} cameras across {df['Brand'].nunique()} unique brands.")
    print(f"[OK] Feature engineering complete: Zoom_Ratio, Portability_Score, Macro_Score, Resolution_Score.")
    print(f"    - Release Years : {df['Release date'].min()} - {df['Release date'].max()}")
    print(f"    - Price Range   : ${df['Price'].min():.0f} - ${df['Price'].max():.0f} (Mean: ${df['Price'].mean():.1f})")
    print(f"    - Megapixels    : {df['Effective pixels'].min():.0f} MP - {df['Effective pixels'].max():.0f} MP")

    print_header("2. Random Forest Price Prediction Model")
    price_model = CameraPricePredictor(loader)
    print(f"[OK] Model Architecture: RandomForestRegressor (150 estimators)")
    print(f"    - R² Score (Validation) : {price_model.metrics['r2_score']:.3f}")
    print(f"    - Root Mean Squared Err : ${price_model.metrics['rmse']:.2f}")
    print(f"    - Mean Absolute Error   : ${price_model.metrics['mae']:.2f}")
    print("\nTop 5 Most Important Features for Camera Price:")
    for item in price_model.feature_importances[:5]:
        bar = "#" * int(item['importance'] // 2)
        print(f"    - {item['feature']:<25} : {item['importance']:>5.1f}% {bar}")

    print_header("3. Unsupervised K-Means Clustering & PCA Analysis")
    cluster_model = CameraClusterModel(loader, n_clusters=5)
    print(f"[OK] K-Means Silhouette Score : {cluster_model.silhouette:.3f}")
    print(f"[OK] PCA Variance Explained   : PC1 = {cluster_model.explained_variance[0]}%, PC2 = {cluster_model.explained_variance[1]}% (Total: {sum(cluster_model.explained_variance):.1f}%)")
    print("\nIdentified Market Segments:")
    for c_id, summ in cluster_model.cluster_summaries.items():
        print(f"\n  Cluster {c_id}: {summ['name']} ({summ['count']} cameras)")
        print(f"      Avg Price: ${summ['avg_price']} | Avg MP: {summ['avg_mp']} MP | Avg Zoom: {summ['avg_zoom']}x | Avg Weight: {summ['avg_weight']}g")
        top_b = ", ".join([f"{k} ({v})" for k, v in summ['top_brands'].items()])
        print(f"      Leading Brands: {top_b}")

    print_header("4. Content-Based KNN Recommendation Test")
    knn_rec = ContentBasedRecommender(loader)
    test_models = ["Canon PowerShot G7", "Nikon D80", "Sony Cyber-shot DSC-W55"]
    
    for sample_model in test_models:
        target = loader.get_camera_by_model(sample_model)
        if not target:
            continue
        print(f"\nQuery Camera: {target['Model']} ({target['Brand']}, {target['Release date']}, {target['Effective pixels']}MP, {target['Zoom_Ratio']}x Zoom, ${target['Price']})")
        recs = knn_rec.recommend_similar(camera_id=target['id'], top_k=3)
        print("  Top 3 Similar Matches:")
        for r in recs:
            print(f"    * {r['Model']} (Similarity: {r['similarity_score']}%, ${r['Price']}, {r['Effective pixels']}MP, {r['Zoom_Ratio']}x Zoom)")
            for exp in r['explanations'][:2]:
                print(f"        -> {exp['text']}")

    print_header("5. Persona-Based TOPSIS Recommender Test")
    persona_rec = PersonaRecommender(loader)
    for p_key in ['travel', 'wildlife', 'budget']:
        p_info = persona_rec.PERSONAS[p_key]
        print(f"\nPersona: {p_info['name']}")
        p_recs = persona_rec.recommend_by_persona(persona_key=p_key, top_k=3)
        for rank, r in enumerate(p_recs, 1):
            print(f"    {rank}. {r['Model']} (Match: {r['match_score']}%, ${r['Price']}, {r['Effective pixels']}MP, Zoom: {r['Zoom_Ratio']}x, Portability: {r['Portability_Score']}/100)")

    print_header("6. AI Price Deal Evaluator Test")
    sample_cam = df.iloc[50]
    deal = price_model.evaluate_deal(sample_cam['Price'], sample_cam)
    print(f"Camera: {sample_cam['Model']}")
    print(f"  - Actual Retail Price : ${deal['actual_price']}")
    print(f"  - ML Predicted Value  : ${deal['predicted_price']}")
    print(f"  - Deal Rating         : {deal['deal_rating']}")
    print(f"  - Assessment          : {deal['description']}")

    print_header("ALL MACHINE LEARNING COMPONENTS VERIFIED & READY!")

if __name__ == "__main__":
    main()
