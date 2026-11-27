"""
Automated Backend & ML API Testing Suite for Camera Recommendation System.
"""
import sys
import os
import unittest
import json

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import app

class TestCameraRecommendationAPI(unittest.TestCase):
    def setUp(self):
        self.app = app.test_client()
        self.app.testing = True

    def test_01_index_page(self):
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'OptiCam', response.data)

    def test_02_get_stats(self):
        response = self.app.get('/api/stats')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(data['data']['total_cameras'], 1038)
        self.assertEqual(data['data']['total_brands'], 21)
        self.assertGreater(data['data']['rf_r2_score'], 0.65)

    def test_03_get_brands(self):
        response = self.app.get('/api/brands')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['data']), 21)

    def test_04_search_cameras_and_pagination(self):
        response = self.app.get('/api/cameras?q=Canon&limit=10&offset=0')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['data']), 10)
        self.assertGreater(data['total'], 100)

    def test_05_camera_detail(self):
        response = self.app.get('/api/camera/10')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertIn('deal_evaluation', data['data'])
        self.assertIn('cluster_info', data['data'])

    def test_06_recommend_by_model_knn(self):
        payload = {"camera_id": 50, "top_k": 5}
        response = self.app.post('/api/recommend/by-model', json=payload)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['data']), 5)
        self.assertIn('similarity_score', data['data'][0])
        self.assertIn('explanations', data['data'][0])

    def test_07_recommend_by_persona_topsis(self):
        payload = {"persona": "travel", "top_k": 6}
        response = self.app.post('/api/recommend/by-persona', json=payload)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['data']), 6)
        self.assertIn('match_score', data['data'][0])

    def test_08_recommend_by_custom_criteria(self):
        payload = {
            "weights": {
                "Price": -0.5,
                "Resolution_Score": 0.3,
                "Portability_Score": 0.2
            },
            "top_k": 4
        }
        response = self.app.post('/api/recommend/by-criteria', json=payload)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['data']), 4)

    def test_09_predict_price_regression(self):
        payload = {
            "Effective pixels": 10.0,
            "Max resolution": 3648,
            "Zoom wide (W)": 35,
            "Zoom tele (T)": 210,
            "Weight (inc. batteries)": 250,
            "Dimensions": 98,
            "Macro focus range": 1,
            "Release date": 2007,
            "actual_price": 399
        }
        response = self.app.post('/api/predict/price', json=payload)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertGreater(data['predicted_price'], 50)
        self.assertIn('deal_assessment', data)
        self.assertIn('deal_rating', data['deal_assessment'])

    def test_10_get_clusters_pca(self):
        response = self.app.get('/api/clusters')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['data']['points']), 1038)
        self.assertEqual(len(data['data']['summaries']), 5)
        self.assertEqual(len(data['data']['variance_explained']), 2)

    def test_11_compare_cameras(self):
        payload = {"camera_ids": [10, 20, 30]}
        response = self.app.post('/api/compare', json=payload)
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['cameras']), 3)
        self.assertIn('winners', data)

    def test_12_official_links_and_enrichment(self):
        response = self.app.get('/api/cameras?limit=5&offset=0')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        cam = data['data'][0]
        self.assertTrue(cam['official_url'].startswith('https://'))
        self.assertIn('official_label', cam)
        self.assertIn('review_summary', cam)

    def test_13_reviews_crud_and_validation(self):
        from app import review_store

        # Invalid rating should fail with 400
        bad_res = self.app.post('/api/camera/10/reviews', json={"rating": 8, "comment": "Great"})
        self.assertEqual(bad_res.status_code, 400)

        # Valid review submission
        post_res = self.app.post('/api/camera/10/reviews', json={
            "reviewer_name": "Unit Tester",
            "rating": 5,
            "title": "Crisp lens",
            "comment": "Reliable classic camera."
        })
        self.assertEqual(post_res.status_code, 201)
        post_data = json.loads(post_res.data)['data']
        created_id = post_data['review']['id']

        try:
            get_res = self.app.get('/api/camera/10/reviews')
            self.assertEqual(get_res.status_code, 200)
            get_data = json.loads(get_res.data)['data']
            self.assertTrue(any(r['id'] == created_id for r in get_data['reviews']))
            self.assertGreaterEqual(get_data['summary']['review_count'], 1)
        finally:
            review_store.delete_review(created_id)

    def test_14_media_batch_endpoint(self):
        response = self.app.post('/api/cameras/media', json={"camera_ids": [10, 50]})
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertIn('10', data['data'])
        self.assertIn('official_url', data['data']['10'])

if __name__ == '__main__':
    unittest.main()
