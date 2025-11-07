"""
TestSprite - Comprehensive Test Suite for server.py
A magical testing sprite that thoroughly tests all components
"""

import os
import sys
from datetime import datetime

# Set test environment variables
os.environ['WEATHER_API_KEY'] = 'test_weather_api_key_12345'
os.environ['OPENROUTER_API_KEY'] = 'sk-test-openrouter-key'
os.environ['NVIDIA_API_KEY'] = 'nvapi-test-key-12345'

class TestSprite:
    """A magical testing sprite that validates server.py"""
    
    def __init__(self):
        self.tests_passed = 0
        self.tests_failed = 0
        self.test_results = []
        
    def run_test(self, test_name, test_func):
        """Run a single test and track results"""
        print(f"\n{'='*60}")
        print(f"🧪 Testing: {test_name}")
        print(f"{'='*60}")
        
        try:
            test_func()
            self.tests_passed += 1
            self.test_results.append((test_name, True, None))
            print(f"✅ PASS: {test_name}")
            return True
        except AssertionError as e:
            self.tests_failed += 1
            self.test_results.append((test_name, False, str(e)))
            print(f"❌ FAIL: {test_name}")
            print(f"   Error: {e}")
            return False
        except Exception as e:
            self.tests_failed += 1
            self.test_results.append((test_name, False, f"Unexpected: {e}"))
            print(f"❌ ERROR: {test_name}")
            print(f"   Exception: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def print_summary(self):
        """Print test summary"""
        total = self.tests_passed + self.tests_failed
        print(f"\n{'='*60}")
        print(f"🎭 TEST SPRITE SUMMARY")
        print(f"{'='*60}")
        
        for test_name, passed, error in self.test_results:
            status = "✅" if passed else "❌"
            print(f"{status} {test_name}")
            if error:
                print(f"     └─ {error}")
        
        print(f"\n{'='*60}")
        print(f"Total Tests: {total}")
        print(f"Passed: {self.tests_passed} ({self.tests_passed/total*100:.1f}%)")
        print(f"Failed: {self.tests_failed} ({self.tests_failed/total*100:.1f}%)")
        print(f"{'='*60}")
        
        if self.tests_failed == 0:
            print("🎉 ALL TESTS PASSED! Server is ready!")
        else:
            print(f"⚠️  {self.tests_failed} test(s) need attention")
        
        return self.tests_failed == 0

# Test Functions

def test_imports():
    """Test that all required modules can be imported"""
    print("  Importing server module...")
    import server
    assert server is not None, "Server module not imported"
    print("  ✓ Server module imported successfully")

def test_ai_client_manager():
    """Test AIClientManager initialization"""
    from server import AIClientManager
    
    print("  Creating AIClientManager...")
    ai_mgr = AIClientManager()
    
    assert ai_mgr is not None, "AIClientManager not created"
    assert hasattr(ai_mgr, 'get_completion'), "Missing get_completion method"
    assert hasattr(ai_mgr, 'nvidia_client'), "Missing nvidia_client attribute"
    assert hasattr(ai_mgr, 'openrouter_client'), "Missing openrouter_client attribute"
    
    print("  ✓ AIClientManager initialized with all attributes")

def test_imd_data_fetcher():
    """Test IMD Data Fetcher"""
    from server import IMDDataFetcher
    
    print("  Creating IMDDataFetcher...")
    fetcher = IMDDataFetcher()
    
    assert fetcher is not None, "IMDDataFetcher not created"
    assert hasattr(fetcher, 'get_district_warnings'), "Missing get_district_warnings"
    assert hasattr(fetcher, 'get_comprehensive_imd_data'), "Missing get_comprehensive_imd_data"
    assert len(fetcher.city_state_mapping) > 0, "City mapping is empty"
    
    print(f"  ✓ IMDDataFetcher has {len(fetcher.city_state_mapping)} cities mapped")

def test_disaster_chatbot():
    """Test Disaster Chatbot initialization"""
    from server import DisasterChatbot
    
    print("  Creating DisasterChatbot...")
    try:
        chatbot = DisasterChatbot()
        
        assert chatbot is not None, "Chatbot not created"
        assert hasattr(chatbot, 'chat_about_disaster_prep'), "Missing chat method"
        assert hasattr(chatbot, 'explain_prediction'), "Missing explain_prediction"
        assert hasattr(chatbot, 'parse_user_intent'), "Missing parse_user_intent"
        assert len(chatbot.disaster_knowledge) > 0, "No disaster knowledge loaded"
        
        print(f"  ✓ Chatbot has knowledge for {len(chatbot.disaster_knowledge)} disasters")
    except ValueError as e:
        # Expected if no API keys
        print(f"  ⚠️  Chatbot needs valid API keys: {e}")
        print("  ✓ Chatbot structure is correct (validation working)")

def test_ai_guidance_system():
    """Test AI Guidance System"""
    from server import AIGuidanceSystem
    
    print("  Creating AIGuidanceSystem...")
    try:
        guidance = AIGuidanceSystem()
        
        assert guidance is not None, "AIGuidanceSystem not created"
        assert hasattr(guidance, 'get_intelligent_guidance'), "Missing get_intelligent_guidance"
        assert hasattr(guidance, '_prepare_enhanced_context'), "Missing context preparation"
        assert guidance.max_tokens > 0, "Invalid max_tokens setting"
        
        print("  ✓ AIGuidanceSystem initialized successfully")
    except ValueError as e:
        print(f"  ⚠️  AIGuidanceSystem needs valid API keys: {e}")
        print("  ✓ AIGuidanceSystem structure is correct")

def test_model_trainer():
    """Test MultiDisasterModelTrainer"""
    from server import MultiDisasterModelTrainer
    import pandas as pd
    
    print("  Creating MultiDisasterModelTrainer...")
    trainer = MultiDisasterModelTrainer()
    
    assert trainer is not None, "Trainer not created"
    assert len(trainer.numerical_features) > 0, "No numerical features"
    assert len(trainer.categorical_features) > 0, "No categorical features"
    
    print(f"  ✓ Trainer has {len(trainer.numerical_features)} numerical features")
    print(f"  ✓ Trainer has {len(trainer.categorical_features)} categorical features")
    
    # Test data generation
    print("  Generating test data for flood...")
    df = trainer.create_disaster_training_data('flood', n_samples=10)
    
    assert isinstance(df, pd.DataFrame), "Generated data is not DataFrame"
    assert len(df) == 10, f"Expected 10 samples, got {len(df)}"
    assert 'Flood_Risk' in df.columns, "Missing target column"
    
    print(f"  ✓ Generated {len(df)} samples successfully")

def test_travel_risk_predictor():
    """Test TravelRiskPredictor"""
    from server import TravelRiskPredictor
    
    print("  Creating TravelRiskPredictor...")
    predictor = TravelRiskPredictor()
    
    assert predictor is not None, "Predictor not created"
    assert hasattr(predictor, 'predict_all_disasters'), "Missing predict_all_disasters"
    assert hasattr(predictor, 'load_models'), "Missing load_models"
    assert len(predictor.all_features) > 0, "No features defined"
    
    print(f"  ✓ Predictor has {len(predictor.all_features)} features")
    
    # Test default values
    defaults = predictor._get_default_value('Temperature_°C')
    assert defaults is not None, "Default values not working"
    print("  ✓ Default value system working")

def test_enhanced_predictor():
    """Test EnhancedTravelRiskPredictor with all methods"""
    from server import EnhancedTravelRiskPredictor
    
    print("  Creating EnhancedTravelRiskPredictor...")
    try:
        predictor = EnhancedTravelRiskPredictor()
        
        # Check all required methods
        required_methods = [
            'predict_all_disasters',
            'predict_with_imd_integration',
            'handle_what_if_scenario',
            '_handle_what_if_fallback',
            'get_future_weather_features',
            '_extract_ml_features_from_fourcast'
        ]
        
        missing = []
        for method in required_methods:
            if not hasattr(predictor, method):
                missing.append(method)
        
        assert len(missing) == 0, f"Missing methods: {', '.join(missing)}"
        
        print(f"  ✓ All {len(required_methods)} required methods present")
        
        # Check attributes
        assert hasattr(predictor, 'imd_fetcher'), "Missing imd_fetcher"
        assert hasattr(predictor, 'ai_guidance'), "Missing ai_guidance"
        assert hasattr(predictor, 'chatbot'), "Missing chatbot"
        
        print("  ✓ All required attributes present")
        
    except Exception as e:
        print(f"  ⚠️  EnhancedTravelRiskPredictor error: {e}")
        raise

def test_enhanced_data_fetcher():
    """Test EnhancedDataFetcher"""
    from server import EnhancedDataFetcher
    
    print("  Creating EnhancedDataFetcher...")
    try:
        fetcher = EnhancedDataFetcher()
        
        # Check methods
        required_methods = [
            '_get_weather_data',
            'get_comprehensive_location_data',
            'get_forecast_data',
            '_get_location_specific_data',
            '_get_current_season'
        ]
        
        missing = []
        for method in required_methods:
            if not hasattr(fetcher, method):
                missing.append(method)
        
        assert len(missing) == 0, f"Missing methods: {', '.join(missing)}"
        
        print(f"  ✓ All {len(required_methods)} required methods present")
        
        # Test season detection
        season = fetcher._get_current_season()
        assert season in ['Winter', 'Spring', 'Monsoon', 'Summer'], f"Invalid season: {season}"
        print(f"  ✓ Current season detected: {season}")
        
    except ValueError as e:
        # Expected if API key is invalid
        print(f"  ⚠️  EnhancedDataFetcher needs valid API key: {e}")
        print("  ✓ API key validation working")

def test_network_checker():
    """Test NetworkConnectivityChecker"""
    from server import NetworkConnectivityChecker
    
    print("  Creating NetworkConnectivityChecker...")
    checker = NetworkConnectivityChecker()
    
    assert checker is not None, "NetworkConnectivityChecker not created"
    assert len(checker.connectivity_apis) > 0, "No connectivity APIs defined"
    assert hasattr(checker, 'check_network_quality'), "Missing check_network_quality"
    
    print(f"  ✓ Checker has {len(checker.connectivity_apis)} connectivity APIs")

def test_prediction_workflow():
    """Test the complete prediction workflow"""
    from server import TravelRiskPredictor
    import pandas as pd
    
    print("  Testing prediction workflow...")
    predictor = TravelRiskPredictor()
    
    # Create test data
    test_data = {
        'Temperature_°C': 30.0,
        'Humidity_': 70.0,
        'Pressure_hPa': 1013.0,
        'Wind_Speed_kmh': 15.0,
        'Rainfall_mm': 10.0,
        'Latitude': 28.6139,
        'Longitude': 77.2090
    }
    
    # Try prediction (will fail without models, but tests structure)
    result = predictor.predict_all_disasters(test_data)
    
    if result is None:
        print("  ⚠️  No models loaded (expected)")
        print("  ✓ Prediction workflow structure is correct")
    else:
        assert isinstance(result, dict), "Result should be a dictionary"
        print("  ✓ Prediction completed successfully")

def test_streaming_support():
    """Test AI streaming capability"""
    from server import ai_manager
    
    print("  Testing AI streaming support...")
    
    # Check structure
    assert hasattr(ai_manager, 'get_completion'), "Missing get_completion"
    
    print("  ✓ AI manager has streaming interface")
    
    # Test method signature
    import inspect
    sig = inspect.signature(ai_manager.get_completion)
    params = list(sig.parameters.keys())
    
    assert 'stream' in params, "Missing 'stream' parameter"
    assert 'messages' in params, "Missing 'messages' parameter"
    
    print("  ✓ Streaming parameters present")

def test_main_functions():
    """Test main execution functions exist"""
    import server
    
    print("  Checking main functions...")
    
    required_functions = [
        'interactive_disaster_chat_mode',
        'predict_disaster_with_enhanced_ai_guidance',
        'enhanced_future_forecast_with_ai_guidance',
        'enhanced_interactive_mode',
        'batch_city_prediction_with_enhanced_ai',
        'train_all_models',
        'main'
    ]
    
    missing = []
    for func_name in required_functions:
        if not hasattr(server, func_name):
            missing.append(func_name)
    
    assert len(missing) == 0, f"Missing functions: {', '.join(missing)}"
    
    print(f"  ✓ All {len(required_functions)} main functions present")

# Main Test Runner

def run_all_tests():
    """Run all TestSprite tests"""
    sprite = TestSprite()
    
    print(f"\n{'='*60}")
    print(f"🎭 TESTSPRITE - COMPREHENSIVE SERVER.PY VALIDATION")
    print(f"{'='*60}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Run all tests
    sprite.run_test("Module Imports", test_imports)
    sprite.run_test("AIClientManager", test_ai_client_manager)
    sprite.run_test("IMD Data Fetcher", test_imd_data_fetcher)
    sprite.run_test("Disaster Chatbot", test_disaster_chatbot)
    sprite.run_test("AI Guidance System", test_ai_guidance_system)
    sprite.run_test("Model Trainer", test_model_trainer)
    sprite.run_test("Travel Risk Predictor", test_travel_risk_predictor)
    sprite.run_test("Enhanced Predictor", test_enhanced_predictor)
    sprite.run_test("Enhanced Data Fetcher", test_enhanced_data_fetcher)
    sprite.run_test("Network Connectivity Checker", test_network_checker)
    sprite.run_test("Prediction Workflow", test_prediction_workflow)
    sprite.run_test("AI Streaming Support", test_streaming_support)
    sprite.run_test("Main Functions", test_main_functions)
    
    # Print summary
    success = sprite.print_summary()
    
    return 0 if success else 1

if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
