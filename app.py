"""
Simple web server for Depression/Stress Detection and Mental Health Chatbot
Uses Python's built-in http.server - no external dependencies
"""
import http.server
import socketserver
import json
import urllib.parse
from simple_model import SimpleTextClassifier
from chatbot import MentalHealthChatbot


class PredictionHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        self.model = None
        self.chatbot = MentalHealthChatbot()
        super().__init__(*args, **kwargs)
    
    def load_model(self):
        if self.model is None:
            try:
                self.model = SimpleTextClassifier()
                self.model.load("simple_model.pkl")
            except FileNotFoundError:
                print("Warning: Model file not found. Prediction feature disabled.")
                self.model = None
    
    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            with open('index.html', 'r', encoding='utf-8') as f:
                self.wfile.write(f.read().encode())
        else:
            super().do_GET()
    
    def do_POST(self):
        if self.path == '/predict':
            self.load_model()
            
            if self.model is None:
                self.send_response(503)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': 'Model not available. Please train the model first using python simple_model.py'}).encode())
                return
            
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                text = data.get('text', '')
                
                prediction, confidence, probs = self.model.predict(text)
                
                response = {
                    'prediction': prediction,
                    'confidence': confidence,
                    'probabilities': probs
                }
                
                self.send_response(200)
                self.send_header('Content-type', '.application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())
        
        elif self.path == '/chat':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode('utf-8'))
                user_message = data.get('message', '')
                
                bot_response = self.chatbot.get_response(user_message)
                
                response = {
                    'response': bot_response,
                    'is_crisis': self.chatbot.detect_crisis(user_message)
                }
                
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode())


def run_server(port=8000):
    with socketserver.TCPServer(("", port), PredictionHandler) as httpd:
        print(f"Server running at http://localhost:{port}")
        print("Press Ctrl+C to stop")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    run_server()
