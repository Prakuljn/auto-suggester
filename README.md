# 🤖 AI Auto-Complete Assistant

A modern, intelligent auto-complete and next-word prediction system powered by local LLM models. Features a beautiful web interface with real-time suggestions, Tab key acceptance, and seamless WebSocket integration.

## ✨ Features

- **Intelligent Word Completion**: Completes partial words as you type
- **Next-Word Prediction**: Suggests the most likely next words after completing a word
- **Tab Key Acceptance**: Press Tab to quickly accept the top suggestion
- **Real-Time Suggestions**: Low-latency WebSocket-based communication
- **Multiple AI Models**: Support for GPT-Medium, GPT-Neo 125M, and BLOOM-560M
- **Beautiful UI**: Modern, responsive design with gradient backgrounds and smooth animations
- **Connection Status**: Real-time connection monitoring with visual indicators
- **Statistics**: Track suggestions made, accepted, and average response times
- **Keyboard Accessibility**: Full keyboard navigation support

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip or uv package manager

### Installation

1. **Clone or download this repository**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   # or if using uv:
   uv sync
   ```

### Running the Application

#### Option 1: Using Startup Scripts (Recommended)

**Windows:**
```bash
start_server.bat
```

**Linux/Mac:**
```bash
chmod +x start_server.sh
./start_server.sh
```

#### Option 2: Manual Server Start
```bash
python -m uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
```

#### Option 3: Using the Original Streamlit Interface
```bash
streamlit run main.py
```

### Using the Web Interface

1. **Start the server** using one of the methods above
2. **Open `index.html`** in your web browser
3. **Select your preferred AI model** from the dropdown
4. **Start typing** in the text area
5. **Accept suggestions** by:
   - Clicking on any suggestion
   - Pressing **Tab** for the top suggestion
   - Pressing **Enter** or **Space** on a focused suggestion

## 🏗️ Architecture

### WebSocket Server (`server/main.py`)
- FastAPI-based WebSocket server
- Handles real-time communication with the frontend
- Integrates with local LLM models via `model_handler.py`

### Model Handler (`server/model_handler.py`)
- Manages multiple AI model loading and caching
- Implements intelligent word completion logic
- Optimized for low-latency responses

### Web Frontend (`index.html`)
- Modern HTML5/CSS3/JavaScript interface
- WebSocket client for real-time communication
- Responsive design with beautiful animations
- Accessibility features and keyboard shortcuts

## 🎯 How It Works

1. **Partial Word Detection**: The system detects when you're typing a word (no trailing space)
2. **Word Completion**: For partial words, the LLM suggests completions
3. **Next-Word Prediction**: For completed words, the LLM predicts likely next words
4. **Real-Time Updates**: Suggestions update as you type with debounced requests
5. **Quick Acceptance**: Tab key instantly accepts the top suggestion

## 📊 Performance Features

- **Model Caching**: Models are loaded once and cached in memory
- **Debounced Requests**: Reduces server load with intelligent request throttling
- **Fast Token Generation**: Optimized generation parameters for speed
- **Response Time Tracking**: Monitor average response times
- **Connection Management**: Automatic reconnection with exponential backoff

## 🔧 Configuration

### Available Models
- **GPT-Medium (1.3B)**: Best quality, moderate speed
- **GPT-Neo 125M**: Fastest, good for real-time typing
- **BLOOM-560M**: Multilingual support

### Customization
- Modify `server/model_handler.py` to add new models
- Adjust debounce timing in `index.html` (default: 300ms)
- Change WebSocket port in `server/main.py` and `index.html`

## 🛠️ Development

### Project Structure
```
auto-suggest/
├── server/
│   ├── __init__.py
│   ├── main.py          # WebSocket server
│   └── model_handler.py # LLM integration
├── index.html           # Web frontend
├── main.py              # Original Streamlit app
├── requirements.txt     # Python dependencies
├── start_server.bat     # Windows startup script
├── start_server.sh      # Linux/Mac startup script
└── README.md           # This file
```

### Adding New Models
1. Add model name and HuggingFace path to `MODEL_NAMES` in `model_handler.py`
2. Update the model selector in `index.html`
3. Test with the new model

## 🐛 Troubleshooting

### Common Issues

**"Connection failed" error:**
- Ensure the server is running on port 8000
- Check if another process is using port 8000
- Verify all dependencies are installed

**Slow response times:**
- Try switching to GPT-Neo 125M for faster responses
- Check your system's available RAM (models require 2-8GB)
- Consider using a GPU for faster inference

**Models not loading:**
- Ensure internet connection for initial model download
- Check available disk space (models are 500MB-2.5GB each)
- Verify transformers library is properly installed

### Port Conflicts
If port 8000 is in use, modify the port in:
- `server/main.py` (line 49)
- `index.html` (WebSocket URL)
- `start_server.bat` and `start_server.sh`

## 📝 License

This project is open source. Feel free to modify and distribute according to your needs.

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional AI model support
- UI/UX enhancements
- Performance optimizations
- Mobile responsiveness improvements
- Multi-language support

---

**Enjoy your intelligent auto-complete experience! 🚀**
