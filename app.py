import os
import sys
from flask import Flask, render_template, request, jsonify

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure utf-8 stdout on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from engine.data_loader import CameraDataLoader
from engine.recommender import ContentBasedRecommender, PersonaRecommender
from engine.price_model import CameraPricePredictor
from engine.cluster_model import CameraClusterModel
from engine.media_service import CameraMediaService
from engine.review_store import CameraReviewStore

app = Flask(__name__)

# Initialize ML engines on startup
print("[*] Initializing Camera ML Recommendation Engines...")
data_loader = CameraDataLoader()
content_recommender = ContentBasedRecommender(data_loader)
persona_recommender = PersonaRecommender(data_loader)
price_predictor = CameraPricePredictor(data_loader)
cluster_model = CameraClusterModel(data_loader)
media_service = CameraMediaService()
review_store = CameraReviewStore()
print("[OK] All ML Engines Initialized Successfully!")


def _enrich_cameras(cameras):
    """Attaches model-specific official links, cached media URLs, and review summaries."""
    if not cameras:
        return cameras
    cam_ids = [int(c['id']) for c in cameras]
    cached_media = media_service.get_cached_map(cam_ids)
    review_summaries = review_store.get_summaries_batch(cam_ids)

    for cam in cameras:
        cid = int(cam['id'])
        cached = cached_media.get(cid)
        if cached:
            cam['image_url'] = cached.get('image_url')
            cam['backup_image_url'] = cached.get('backup_image_url')
            cam['wiki_url'] = cached.get('wiki_url')
            cam['official_url'] = cached.get('official_url')
            cam['official_label'] = cached.get('official_label')
        else:
            # Instant lookup (Canon museum index / template URL, no network)
            official = media_service.lookup_instant_official(cam.get('Brand', ''), cam.get('Model', ''))
            cam['image_url'] = official.get('museum_image_url')
            cam['backup_image_url'] = None
            cam['wiki_url'] = None
            cam['official_url'] = official['official_url']
            cam['official_label'] = official['official_label']
        cam['review_summary'] = review_summaries.get(cid, {'avg_rating': 0.0, 'review_count': 0})
    return cameras


# ==============================================================================
# Web Application Routes
# ==============================================================================

@app.route('/')
def index():
    """Serves the main single-page application."""
    return render_template('index.html')


# ==============================================================================
# REST API Endpoints
# ==============================================================================

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Returns dataset summary statistics and distributions."""
    df = data_loader.df
    stats = {
        "total_cameras": int(len(df)),
        "total_brands": int(df['Brand'].nunique()),
        "year_min": int(df['Release date'].min()),
        "year_max": int(df['Release date'].max()),
        "price_min": float(df['Price'].min()),
        "price_max": float(df['Price'].max()),
        "price_avg": round(float(df['Price'].mean()), 1),
        "price_median": float(df['Price'].median()),
        "mp_min": float(df['Effective pixels'].min()),
        "mp_max": float(df['Effective pixels'].max()),
        "mp_avg": round(float(df['Effective pixels'].mean()), 1),
        "zoom_max": float(df['Zoom_Ratio'].max()),
        "zoom_avg": round(float(df['Zoom_Ratio'].mean()), 1),
        "rf_r2_score": price_predictor.metrics['r2_score'],
        "rf_rmse": price_predictor.metrics['rmse'],
        "cluster_silhouette": cluster_model.silhouette,
        "pca_variance": cluster_model.explained_variance
    }
    return jsonify({"status": "success", "data": stats})


@app.route('/api/brands', methods=['GET'])
def get_brands():
    """Returns list of all brands with camera counts."""
    brand_counts = data_loader.df['Brand'].value_counts().to_dict()
    brands = [{"brand": k, "count": int(v)} for k, v in brand_counts.items()]
    return jsonify({"status": "success", "data": brands})


@app.route('/api/cameras', methods=['GET'])
def search_cameras():
    """Search, filter, paginate, and sort camera catalog."""
    query = request.args.get('q', '').strip()
    brand = request.args.get('brand', 'all').strip()
    min_price = request.args.get('min_price', None)
    max_price = request.args.get('max_price', None)
    min_year = request.args.get('min_year', None)
    max_year = request.args.get('max_year', None)
    sort_by = request.args.get('sort_by', 'Release date')
    sort_order = request.args.get('sort_order', 'desc')
    limit = int(request.args.get('limit', 24))
    offset = int(request.args.get('offset', 0))

    cameras, total = data_loader.search_cameras(
        query=query,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        min_year=min_year,
        max_year=max_year,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
        offset=offset
    )
    _enrich_cameras(cameras)

    return jsonify({
        "status": "success",
        "data": cameras,
        "total": total,
        "limit": limit,
        "offset": offset
    })


@app.route('/api/camera/<int:camera_id>', methods=['GET'])
def get_camera_detail(camera_id):
    """Retrieves full specifications, predicted price, official links, media, and reviews for a single camera."""
    cam = data_loader.get_camera_by_id(camera_id)
    if not cam:
        return jsonify({"status": "error", "message": "Camera not found"}), 404

    # Calculate fair price and deal rating
    deal = price_predictor.evaluate_deal(cam['Price'], cam)
    cam['deal_evaluation'] = deal
    cam['cluster_info'] = cluster_model.CLUSTER_METADATA.get(cam.get('cluster_id', 0), {})
    _enrich_cameras([cam])
    review_data = review_store.get_reviews(camera_id)
    cam['reviews'] = review_data['reviews']
    cam['review_summary'] = review_data['summary']

    return jsonify({"status": "success", "data": cam})


@app.route('/api/recommend/by-model', methods=['POST'])
def recommend_by_model():
    """
    Finds top similar cameras to a selected model using KNN and Cosine distance.
    Body JSON: { "camera_id": int, "model_name": str, "top_k": int, "same_brand": bool, "max_price": float }
    """
    data = request.get_json(force=True, silent=True) or {}
    camera_id = data.get('camera_id')
    model_name = data.get('model_name')
    top_k = int(data.get('top_k', 6))
    same_brand = bool(data.get('same_brand', False))
    max_price = data.get('max_price')

    recs = content_recommender.recommend_similar(
        camera_id=camera_id,
        model_name=model_name,
        top_k=top_k,
        same_brand_only=same_brand,
        max_price=float(max_price) if max_price else None
    )
    _enrich_cameras(recs)

    return jsonify({
        "status": "success",
        "query": model_name or camera_id,
        "count": len(recs),
        "data": recs
    })


@app.route('/api/recommend/by-persona', methods=['POST'])
def recommend_by_persona():
    """
    Recommends cameras based on a predefined photography persona using TOPSIS.
    Body JSON: { "persona": str, "top_k": int, "brand": str, "max_price": float, "min_year": int }
    """
    data = request.get_json(force=True, silent=True) or {}
    persona_key = data.get('persona', 'travel')
    top_k = int(data.get('top_k', 6))
    brand = data.get('brand', 'all')
    max_price = data.get('max_price')
    min_year = data.get('min_year')

    recs = persona_recommender.recommend_by_persona(
        persona_key=persona_key,
        top_k=top_k,
        brand=brand,
        max_price=float(max_price) if max_price else None,
        min_year=int(min_year) if min_year else None
    )
    _enrich_cameras(recs)

    persona_info = persona_recommender.PERSONAS.get(persona_key, {})

    return jsonify({
        "status": "success",
        "persona": persona_info,
        "count": len(recs),
        "data": recs
    })


@app.route('/api/recommend/by-criteria', methods=['POST'])
def recommend_by_criteria():
    """
    Recommends cameras based on custom user slider weights using TOPSIS.
    Body JSON: { "weights": { "Price": -0.4, "Resolution_Score": 0.3, ... }, "brand": str, ... }
    """
    data = request.get_json(force=True, silent=True) or {}
    weights = data.get('weights', {})
    top_k = int(data.get('top_k', 6))
    brand = data.get('brand', 'all')
    max_price = data.get('max_price')
    min_year = data.get('min_year')

    recs = persona_recommender.recommend_by_custom_weights(
        weights_dict=weights,
        top_k=top_k,
        brand=brand,
        max_price=float(max_price) if max_price else None,
        min_year=int(min_year) if min_year else None
    )
    _enrich_cameras(recs)

    return jsonify({
        "status": "success",
        "count": len(recs),
        "data": recs
    })


@app.route('/api/predict/price', methods=['POST'])
def predict_price():
    """
    Machine Learning Price Estimation endpoint.
    Body JSON: { "Effective pixels": float, "Zoom wide (W)": float, ... }
    """
    data = request.get_json(force=True, silent=True) or {}
    predicted_price = price_predictor.predict_price(data)
    
    actual_price = data.get('Price', data.get('actual_price'))
    deal_assessment = None
    if actual_price is not None:
        deal_assessment = price_predictor.evaluate_deal(float(actual_price), data)

    return jsonify({
        "status": "success",
        "predicted_price": predicted_price,
        "deal_assessment": deal_assessment,
        "top_feature_importances": price_predictor.feature_importances[:5]
    })


@app.route('/api/clusters', methods=['GET'])
def get_clusters():
    """Returns 2D PCA cluster coordinates, cluster summaries, and metrics for interactive chart."""
    data = cluster_model.get_cluster_points()
    return jsonify({"status": "success", "data": data})


@app.route('/api/compare', methods=['POST'])
def compare_cameras():
    """
    Compares 2 to 4 cameras side-by-side and determines winner badges per category.
    Body JSON: { "camera_ids": [int, int, ...] }
    """
    data = request.get_json(force=True, silent=True) or {}
    camera_ids = data.get('camera_ids', [])
    if not camera_ids:
        return jsonify({"status": "error", "message": "No camera IDs provided"}), 400

    cameras = []
    for cid in camera_ids:
        cam = data_loader.get_camera_by_id(cid)
        if cam:
            deal = price_predictor.evaluate_deal(cam['Price'], cam)
            cam['deal_evaluation'] = deal
            cameras.append(cam)

    if not cameras:
        return jsonify({"status": "error", "message": "No valid cameras found"}), 404

    _enrich_cameras(cameras)

    # Determine category winners
    winners = {
        "highest_resolution": max(cameras, key=lambda c: c['Effective pixels'])['id'],
        "longest_zoom": max(cameras, key=lambda c: c['Zoom_Ratio'])['id'],
        "lightest_weight": min(cameras, key=lambda c: c['Weight (inc. batteries)'] if c['Weight (inc. batteries)'] > 0 else 9999)['id'],
        "lowest_price": min(cameras, key=lambda c: c['Price'])['id'],
        "best_macro": min(cameras, key=lambda c: c['Macro focus range'] if c['Macro focus range'] > 0 else 999)['id']
    }

    return jsonify({
        "status": "success",
        "cameras": cameras,
        "winners": winners
    })


@app.route('/api/cameras/media', methods=['POST'])
def get_cameras_media_batch():
    """Resolves and caches camera photos and official site metadata for a batch of IDs."""
    data = request.get_json(force=True, silent=True) or {}
    camera_ids = data.get('camera_ids', [])[:30]
    cameras = []
    for cid in camera_ids:
        try:
            cam = data_loader.get_camera_by_id(int(cid))
            if cam:
                cameras.append(cam)
        except (TypeError, ValueError):
            continue

    resolved = media_service.resolve_batch(cameras, max_fetch=12)
    return jsonify({
        "status": "success",
        "data": {str(k): v for k, v in resolved.items()}
    })


@app.route('/api/camera/<int:camera_id>/media', methods=['GET'])
def get_single_camera_media(camera_id):
    """Resolves and caches photo + official link metadata for a single camera."""
    cam = data_loader.get_camera_by_id(camera_id)
    if not cam:
        return jsonify({"status": "error", "message": "Camera not found"}), 404
    media = media_service.resolve_camera_media(cam)
    return jsonify({"status": "success", "data": media})


@app.route('/api/camera/<int:camera_id>/reviews', methods=['GET', 'POST'])
def camera_reviews(camera_id):
    """Gets all reviews for a camera or submits a new review."""
    cam = data_loader.get_camera_by_id(camera_id)
    if not cam:
        return jsonify({"status": "error", "message": "Camera not found"}), 404

    if request.method == 'GET':
        data = review_store.get_reviews(camera_id)
        return jsonify({"status": "success", "data": data})

    payload = request.get_json(force=True, silent=True) or {}
    try:
        result = review_store.add_review(
            camera_id=camera_id,
            reviewer_name=payload.get('reviewer_name', ''),
            rating=payload.get('rating'),
            comment=payload.get('comment', ''),
            title=payload.get('title', '')
        )
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400

    return jsonify({"status": "success", "data": result}), 201


# ==============================================================================
# Entry Point Launcher
# ==============================================================================

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print(f"[+] Camera Recommendation System server starting at http://127.0.0.1:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
