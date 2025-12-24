import requests
import json
import time

BASE_URL = "http://localhost:5000"

def test_api():
    print("=" * 50)
    print("TESTING MEDICAL DIAGNOSIS API")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/api/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test 2: Get symptoms
    print("\n2. Getting all symptoms...")
    response = requests.get(f"{BASE_URL}/api/symptoms")
    data = response.json()
    print(f"   Found {data['count']} symptoms")
    print(f"   First 5 symptoms: {data['symptoms'][:5]}")
    
    # Test 3: Get diseases
    print("\n3. Getting all diseases...")
    response = requests.get(f"{BASE_URL}/api/diseases")
    data = response.json()
    print(f"   Found {data['count']} diseases")
    print(f"   First 5 diseases: {data['diseases'][:5]}")
    
    # Test 4: Create a test patient (common cold symptoms)
    print("\n4. Creating test patient (Common Cold symptoms)...")
    
    # First get all symptoms to create proper array
    response = requests.get(f"{BASE_URL}/api/symptoms")
    all_symptoms = response.json()['symptoms']
    
    # Create symptoms array: all 0s except for cold symptoms
    symptoms_array = [0] * len(all_symptoms)
    
    # Set cold symptoms to 1
    cold_symptoms = ["cough", "runny_nose", "mild_fever", "headache"]
    for symptom in cold_symptoms:
        if symptom in all_symptoms:
            idx = all_symptoms.index(symptom)
            symptoms_array[idx] = 1
            print(f"   ✓ Added symptom: {symptom}")
    
    print(f"   Total symptoms present: {sum(symptoms_array)}")
    
    # Test 5: Get diagnosis
    print("\n5. Getting diagnosis...")
    payload = {"symptoms": symptoms_array}
    
    start_time = time.time()
    response = requests.post(f"{BASE_URL}/api/diagnose", json=payload)
    end_time = time.time()
    
    print(f"   Status: {response.status_code}")
    print(f"   Response time: {(end_time - start_time)*1000:.2f}ms")
    
    if response.status_code == 200:
        data = response.json()
        print(f"   Primary Diagnosis: {data['diagnosis']['primary_disease']}")
        print(f"   Confidence: {data['diagnosis']['confidence']*100:.1f}%")
        
        print("\n   Top 5 Predictions:")
        for pred in data['diagnosis']['top_predictions']:
            print(f"     - {pred['disease']}: {pred['percentage']:.1f}%")
        
        print(f"\n   Present Symptoms: {len(data['symptoms_analysis']['present_symptoms'])}")
        print(f"   Key Contributors: {[s['name'] for s in data['symptoms_analysis']['key_contributors']]}")
    
    # Test 6: Batch diagnosis
    print("\n6. Testing batch diagnosis...")
    
    # Create multiple patients
    patients = [
        symptoms_array,  # Common cold
        [1 if s == "headache" else 0 for s in all_symptoms],  # Just headache
        [1 if "fever" in s else 0 for s in all_symptoms],  # All fever symptoms
    ]
    
    payload = {"patients": patients}
    response = requests.post(f"{BASE_URL}/api/batch-diagnose", json=payload)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   Processed {data['total_patients']} patients")
        print(f"   Successful: {data['successful_predictions']}")
        
        for result in data['batch_results']:
            if 'error' not in result:
                print(f"   Patient {result['patient_id']}: {result['diagnosis']} ({result['confidence']*100:.1f}%)")
    
    # Test 7: Symptom check
    print("\n7. Testing symptom search...")
    payload = {"symptom_query": "pain"}
    response = requests.post(f"{BASE_URL}/api/symptom-check", json=payload)
    
    if response.status_code == 200:
        data = response.json()
        print(f"   Query: '{data['query']}'")
        print(f"   Found {data['match_count']} matches")
        print(f"   Matches: {data['exact_matches'][:5]}...")

def interactive_test():
    """Interactive mode for testing"""
    print("\n" + "=" * 50)
    print("INTERACTIVE API TESTING")
    print("=" * 50)
    
    # Get all symptoms first
    response = requests.get(f"{BASE_URL}/api/symptoms")
    all_symptoms = response.json()['symptoms']
    
    print(f"Available symptoms: {len(all_symptoms)}")
    print("Type symptom names (comma separated) or 'quit' to exit")
    
    while True:
        user_input = input("\nEnter symptoms: ").strip()
        
        if user_input.lower() == 'quit':
            break
        
        if not user_input:
            continue
        
        # Parse symptoms
        input_symptoms = [s.strip().lower() for s in user_input.split(',')]
        
        # Create symptoms array
        symptoms_array = [0] * len(all_symptoms)
        found_symptoms = []
        not_found = []
        
        for symptom in input_symptoms:
            # Try exact match
            if symptom in all_symptoms:
                idx = all_symptoms.index(symptom)
                symptoms_array[idx] = 1
                found_symptoms.append(symptom)
            else:
                # Try partial match
                matches = [s for s in all_symptoms if symptom in s.lower()]
                if matches:
                    idx = all_symptoms.index(matches[0])
                    symptoms_array[idx] = 1
                    found_symptoms.append(matches[0])
                else:
                    not_found.append(symptom)
        
        print(f"\n✓ Found: {', '.join(found_symptoms)}")
        if not_found:
            print(f"✗ Not found: {', '.join(not_found)}")
        
        if found_symptoms:
            print("Getting diagnosis...")
            payload = {"symptoms": symptoms_array}
            response = requests.post(f"{BASE_URL}/api/diagnose", json=payload)
            
            if response.status_code == 200:
                data = response.json()
                print(f"\n🔍 Diagnosis: {data['diagnosis']['primary_disease']}")
                print(f"   Confidence: {data['diagnosis']['confidence']*100:.1f}%")
                
                print("\n📊 Top predictions:")
                for pred in data['diagnosis']['top_predictions']:
                    if pred['percentage'] > 5:
                        print(f"   • {pred['disease']}: {pred['percentage']:.1f}%")
    
    print("\nInteractive test complete!")

if __name__ == "__main__":
    try:
        # First, test if server is running
        response = requests.get(f"{BASE_URL}/api/health", timeout=2)
        if response.status_code == 200:
            print("✅ Server is running!")
            
            choice = input("\nChoose test mode:\n1. Full automated test\n2. Interactive test\n3. Both\nEnter choice (1-3): ")
            
            if choice == '1':
                test_api()
            elif choice == '2':
                interactive_test()
            elif choice == '3':
                test_api()
                interactive_test()
            else:
                print("Invalid choice, running automated test...")
                test_api()
        else:
            print(f"❌ Server returned status {response.status_code}")
    except requests.ConnectionError:
        print(f"❌ Cannot connect to server at {BASE_URL}")
        print("Please start the Flask server first:")
        print("  python app.py")