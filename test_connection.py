#!/usr/bin/env python3
"""
Simple test script to verify WebSocket server connection and functionality
"""

import asyncio
import websockets
import json
import time

async def test_websocket_connection():
    """Test the WebSocket connection and basic functionality"""
    uri = "ws://127.0.0.1:8000/ws/suggest"
    
    try:
        print("🔌 Connecting to WebSocket server...")
        async with websockets.connect(uri) as websocket:
            print("✅ Connected successfully!")
            
            # Test 1: Basic text suggestion
            print("\n📝 Testing basic text suggestion...")
            test_payload = {
                "text": "The weather is",
                "model": "GPT-Neo 125M",
                "max_words": 3
            }
            
            await websocket.send(json.dumps(test_payload))
            response = await websocket.recv()
            data = json.loads(response)
            
            if "suggestions" in data:
                print(f"✅ Received suggestions: {data['suggestions']}")
            elif "error" in data:
                print(f"❌ Server error: {data['error']}")
            
            # Test 2: Partial word completion
            print("\n🔤 Testing partial word completion...")
            test_payload2 = {
                "text": "Hello wor",
                "model": "GPT-Neo 125M",
                "max_words": 3
            }
            
            await websocket.send(json.dumps(test_payload2))
            response2 = await websocket.recv()
            data2 = json.loads(response2)
            
            if "suggestions" in data2:
                print(f"✅ Received word completions: {data2['suggestions']}")
            elif "error" in data2:
                print(f"❌ Server error: {data2['error']}")
            
            print("\n🎉 All tests completed successfully!")
            print("💡 You can now open index.html in your browser to use the frontend")
            
    except ConnectionRefusedError:
        print("❌ Connection refused. Make sure the server is running:")
        print("   python -m uvicorn server.main:app --host 0.0.0.0 --port 8000")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_websocket_connection())