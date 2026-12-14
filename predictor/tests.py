from django.test import TestCase
from django.urls import reverse

from . import views


class PageTests(TestCase):
    """Check that the main pages open without errors."""

    def test_home_page_loads(self):
        response = self.client.get(reverse('predictor:home'), secure=True)
        self.assertEqual(response.status_code, 200)

    def test_single_prediction_page_loads(self):
        response = self.client.get(reverse('predictor:single_prediction'), secure=True)
        self.assertEqual(response.status_code, 200)

    def test_batch_prediction_page_loads(self):
        response = self.client.get(reverse('predictor:batch_prediction'), secure=True)
        self.assertEqual(response.status_code, 200)


class ModelAssetTests(TestCase):
    """Check that the saved model files load when the app starts."""

    def test_model_files_are_loaded(self):
        self.assertIsNotNone(views.model)
        self.assertIsNotNone(views.scaler)
        self.assertIsNotNone(views.label_encoder)


class PreprocessInputTests(TestCase):
    """Check the helper that turns form answers into a model input row."""

    def test_values_are_mapped_and_converted(self):
        features = ['Current_smoking_Reason', 'Gender']
        name_map = {'Current_smoking_Reason': 'Current_Smoking_Reason', 'Gender': 'Gender'}
        form_data = {'Current_Smoking_Reason': '3', 'Gender': '1'}

        df = views.preprocess_input(form_data, features, name_map)

        self.assertEqual(list(df.columns), features)
        self.assertEqual(df.iloc[0]['Current_smoking_Reason'], 3)
        self.assertEqual(df.iloc[0]['Gender'], 1)

    def test_missing_value_becomes_nan(self):
        df = views.preprocess_input({}, ['Gender'], {'Gender': 'Gender'})
        self.assertTrue(df.isnull().values.any())


class SinglePredictionFlowTests(TestCase):
    """Fill in all 4 steps of the form and check the prediction and LIME explanation."""

    def test_full_form_gives_prediction_and_explanation(self):
        url = reverse('predictor:single_prediction')
        response = None
        for step, (_, form_class, _) in enumerate(views.FORMS):
            data = {'current_step': step}
            for name, field in form_class().fields.items():
                choices = [value for value, _ in getattr(field, 'choices', []) if value not in ('', None)]
                data[name] = choices[0] if choices else '1'
            if step == len(views.FORMS) - 1:
                data['get_prediction'] = '1'
            response = self.client.post(url, data, secure=True)
            self.assertIn(response.status_code, (200, 302))

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context['error_message'])
        self.assertTrue(response.context['prediction_result_text'])

        explanation = response.context['lime_explanation_list']
        self.assertEqual(len(explanation), 10)
        total_share = sum(share for _, _, share in explanation)
        self.assertAlmostEqual(total_share, 100.0, places=6)
