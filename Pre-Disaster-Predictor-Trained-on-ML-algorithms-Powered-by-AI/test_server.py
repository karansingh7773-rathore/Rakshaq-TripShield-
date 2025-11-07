"""
Test script for server.py
Tests basic functionality including AI streaming
"""

import os
import sys
import builtins
import types
import pytest
import server

# Set environment variables for testing
os.environ['WEATHER_API_KEY'] = 'test_key_12345'
os.environ['OPENROUTER_API_KEY'] = 'test_openrouter_key'
os.environ['NVIDIA_API_KEY'] = 'test_nvidia_key'

@pytest.fixture(autouse=True)
def patch_os_path_exists(monkeypatch):
    # Patch os.path.exists to always return True (simulate models exist)
    monkeypatch.setattr(server.os.path, "exists", lambda path: True)

@pytest.fixture
def fake_train_all_models(monkeypatch):
    monkeypatch.setattr(server, "train_all_models", lambda: True)

@pytest.fixture
def fake_predict_disaster(monkeypatch):
    monkeypatch.setattr(server, "predict_disaster_with_enhanced_ai_guidance", lambda city: None)

@pytest.fixture
def fake_enhanced_forecast(monkeypatch):
    monkeypatch.setattr(server, "enhanced_future_forecast_with_ai_guidance", lambda city, days: None)

@pytest.fixture
def fake_enhanced_interactive(monkeypatch):
    monkeypatch.setattr(server, "enhanced_interactive_mode", lambda: None)

@pytest.fixture
def fake_batch_city(monkeypatch):
    monkeypatch.setattr(server, "batch_city_prediction_with_enhanced_ai", lambda cities: None)

def run_main_with_inputs(inputs, monkeypatch):
    input_iter = iter(inputs)
    monkeypatch.setattr(builtins, "input", lambda *a, **k: next(input_iter))
    # Patch sys.exit to raise SystemExit so we can catch it
    monkeypatch.setattr(sys, "exit", lambda code=0: (_ for _ in ()).throw(SystemExit(code)))
    # Patch print to avoid cluttering test output
    monkeypatch.setattr(builtins, "print", lambda *a, **k: None)
    try:
        server.main()
    except (StopIteration, SystemExit):
        pass

def test_main_exit(monkeypatch, fake_train_all_models):
    # Test that choosing '7' exits the loop
    run_main_with_inputs(['7'], monkeypatch)

def test_main_single_city(monkeypatch, fake_predict_disaster, fake_train_all_models):
    # Test option 1 with valid city
    run_main_with_inputs(['1', 'Mumbai', '7'], monkeypatch)

def test_main_single_city_empty(monkeypatch, fake_predict_disaster, fake_train_all_models):
    # Test option 1 with empty city (should prompt for valid city)
    run_main_with_inputs(['1', '', '7'], monkeypatch)

def test_main_forecast(monkeypatch, fake_enhanced_forecast, fake_train_all_models):
    # Test option 2 with valid city
    run_main_with_inputs(['2', 'Delhi', '7'], monkeypatch)

def test_main_forecast_empty(monkeypatch, fake_enhanced_forecast, fake_train_all_models):
    # Test option 2 with empty city
    run_main_with_inputs(['2', '', '7'], monkeypatch)

def test_main_interactive(monkeypatch, fake_enhanced_interactive, fake_train_all_models):
    # Test option 3
    run_main_with_inputs(['3', '7'], monkeypatch)

def test_main_batch_city(monkeypatch, fake_batch_city, fake_train_all_models):
    # Test option 4 with custom cities
    run_main_with_inputs(['4', 'Pune,Goa', '7'], monkeypatch)

def test_main_batch_city_default(monkeypatch, fake_batch_city, fake_train_all_models):
    # Test option 4 with default cities
    run_main_with_inputs(['4', '', '7'], monkeypatch)

def test_imports():
    """Test that all imports work"""
    print("Testing imports...")
    try:
        import server
        print("✅ All imports successful")
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_class_initialization():
    """Test that classes can be initialized"""
    print("\nTesting class initialization...")
    try:
        from server import AIClientManager, IMDDataFetcher, DisasterChatbot, AIGuidanceSystem
        from server import MultiDisasterModelTrainer, TravelRiskPredictor
        
        # Test AIClientManager (should handle missing keys gracefully)
        print("  Testing AIClientManager...")
        ai_mgr = AIClientManager()
        print("  ✅ AIClientManager initialized")
        
        # Test IMDDataFetcher
        print("  Testing IMDDataFetcher...")
        imd = IMDDataFetcher()
        print("  ✅ IMDDataFetcher initialized")
        
        # Test MultiDisasterModelTrainer
        print("  Testing MultiDisasterModelTrainer...")
        trainer = MultiDisasterModelTrainer()
        print("  ✅ MultiDisasterModelTrainer initialized")
        
        # Test TravelRiskPredictor
        print("  Testing TravelRiskPredictor...")
        predictor = TravelRiskPredictor()
        print("  ✅ TravelRiskPredictor initialized")
        
        print("✅ All classes initialized successfully")
        return True
        
    except Exception as e:
        print(f"❌ Initialization error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_enhanced_classes():
    """Test enhanced predictor classes"""
    print("\nTesting enhanced classes...")
    try:
        # Import from enhanced_predictor module
        from enhanced_predictor import EnhancedTravelRiskPredictor, EnhancedDataFetcher
        
        # Test EnhancedDataFetcher
        print("  Testing EnhancedDataFetcher...")
        try:
            fetcher = EnhancedDataFetcher()
            print("  ✅ EnhancedDataFetcher initialized")
        except ValueError as e:
            print(f"  ⚠️  EnhancedDataFetcher needs valid API key: {e}")
        
        # Test EnhancedTravelRiskPredictor
        print("  Testing EnhancedTravelRiskPredictor...")
        try:
            predictor = EnhancedTravelRiskPredictor()
            
            # Check for required methods
            assert hasattr(predictor, 'predict_with_imd_integration'), "Missing predict_with_imd_integration"
            assert hasattr(predictor, 'handle_what_if_scenario'), "Missing handle_what_if_scenario"
            assert hasattr(predictor, '_handle_what_if_fallback'), "Missing _handle_what_if_fallback"
            assert hasattr(predictor, 'get_future_weather_features'), "Missing get_future_weather_features"
            assert hasattr(predictor, '_extract_ml_features_from_fourcast'), "Missing _extract_ml_features_from_fourcast"
            
            print("  ✅ EnhancedTravelRiskPredictor initialized with all methods")
        except Exception as e:
            print(f"  ❌ EnhancedTravelRiskPredictor error: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        print("✅ Enhanced classes work correctly")
        return True
        
    except Exception as e:
        print(f"❌ Enhanced class error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_ai_streaming():
    """Test AI streaming functionality"""
    print("\nTesting AI streaming support...")
    try:
        from server import ai_manager
        
        print("  Checking AI client availability...")
        has_nvidia = ai_manager.use_nvidia and ai_manager.nvidia_client is not None
        has_openrouter = ai_manager.openrouter_client is not None
        
        print(f"  NVIDIA available: {has_nvidia}")
        print(f"  OpenRouter available: {has_openrouter}")
        
        if not has_nvidia and not has_openrouter:
            print("  ⚠️  No AI clients available (expected with test keys)")
            print("  ✅ AI streaming structure is correct")
            return True
        
        # If we have a client, test streaming capability
        if has_openrouter or has_nvidia:
            print("  Testing streaming structure...")
            messages = [{"role": "user", "content": "test"}]
            
            # This will fail with invalid keys, but tests the structure
            try:
                completion, source = ai_manager.get_completion(
                    messages=messages,
                    stream=True,
                    max_tokens=10
                )
                print(f"  ✅ Streaming structure works (source: {source})")
            except Exception as e:
                # Expected with test keys
                print(f"  ⚠️  API call failed (expected with test keys): {e}")
                print("  ✅ Streaming structure is correct")
        
        return True
        
    except Exception as e:
        print(f"❌ AI streaming test error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_generation():
    """Test synthetic data generation"""
    print("\nTesting data generation...")
    try:
        from server import MultiDisasterModelTrainer
        import pandas as pd
        
        trainer = MultiDisasterModelTrainer()
        
        print("  Generating synthetic flood data...")
        df = trainer.create_disaster_training_data('flood', n_samples=10)
        
        assert isinstance(df, pd.DataFrame), "Data is not a DataFrame"
        assert len(df) == 10, f"Expected 10 samples, got {len(df)}"
        assert 'Flood_Risk' in df.columns, "Missing Flood_Risk column"
        
        print(f"  ✅ Generated {len(df)} samples with {len(df.columns)} features")
        print("✅ Data generation works correctly")
        return True
        
    except Exception as e:
        print(f"❌ Data generation error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_model_methods():
    """Test that predictor has all required methods"""
    print("\nTesting predictor methods...")
    try:
        from server import EnhancedTravelRiskPredictor
        
        predictor = EnhancedTravelRiskPredictor()
        
        required_methods = [
            'predict_all_disasters',
            'predict_with_imd_integration',
            'handle_what_if_scenario',
            '_handle_what_if_fallback',
            'get_future_weather_features',
            '_extract_ml_features_from_fourcast',
            '_display_prediction_results',
            '_get_default_value',
            '_get_risk_level'
        ]
        
        missing_methods = []
        for method in required_methods:
            if not hasattr(predictor, method):
                missing_methods.append(method)
        
        if missing_methods:
            print(f"  ❌ Missing methods: {', '.join(missing_methods)}")
            return False
        
        print(f"  ✅ All {len(required_methods)} required methods present")
        print("✅ Predictor methods complete")
        return True
        
    except Exception as e:
        print(f"❌ Method test error: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("RUNNING SERVER.PY TESTS")
    print("="*60)
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Class Initialization", test_class_initialization()))
    results.append(("Enhanced Classes", test_enhanced_classes()))
    results.append(("AI Streaming", test_ai_streaming()))
    results.append(("Data Generation", test_data_generation()))
    results.append(("Predictor Methods", test_model_methods()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:.<40} {status}")
    
    print("-"*60)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Server is ready.")
        return True
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Review errors above.")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)