from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import json
import uvicorn
import sys
import os

# Add the parent directory to the path so we can import from server
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server.model_handler import predict_next_words


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.websocket("/ws/suggest")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            try:
                payload = json.loads(data)
                text = payload.get("text", "")
                model_name = payload.get("model")
                max_words = payload.get("max_words", 5)
                if not model_name:
                    await websocket.send_json({"error": "Model name must be specified in the payload."})
                    continue
            except Exception:
                # fallback for plain text
                await websocket.send_json({"error": "Payload must be JSON with 'text' and 'model' fields."})
                continue
            suggestions = predict_next_words(text, model_name=model_name, max_words=max_words)
            await websocket.send_json({"suggestions": suggestions})
    except WebSocketDisconnect:
        print("Client disconnected")  # just log it, no need to close again
    except Exception as e:
        print(f"Error: {e}")
        # if connection is still open, optionally send error
        if websocket.client_state.name == "CONNECTED":
            await websocket.send_json({"error": str(e)})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)