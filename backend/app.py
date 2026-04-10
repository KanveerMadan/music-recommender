from flask import Flask, jsonify, request
from flask_cors import CORS
import os, sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))

sys.path.insert(0, BASE_DIR)
from model import collaborative_filtering, content_based, hybrid, SONGS, RATINGS

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/api/recommend/<user_id>")
def recommend(user_id):
    if user_id not in RATINGS.index:
        return jsonify({"error": "User not found"}), 404
    method = request.args.get("method", "hybrid")
    top_n  = int(request.args.get("n", 5))
    if method == "cf":
        df = collaborative_filtering(user_id, top_n)
    elif method == "cb":
        top_song_id = int(RATINGS.loc[user_id].idxmax()[1:])
        seed = SONGS[SONGS["song_id"] == top_song_id].iloc[0]["title"]
        df = content_based(seed, top_n)
    else:
        df = hybrid(user_id, top_n)
    return jsonify({"user_id": user_id, "method": method, "recommendations": df.to_dict(orient="records")})

@app.route("/api/similar/<song_title>")
def similar(song_title):
    top_n = int(request.args.get("n", 5))
    df = content_based(song_title, top_n)
    if df.empty:
        return jsonify({"error": "Song not found"}), 404
    return jsonify({"seed": song_title, "similar": df.to_dict(orient="records")})

@app.route("/api/users")
def users():
    return jsonify({"users": list(RATINGS.index)})

@app.route("/api/songs")
def songs():
    return jsonify({"songs": SONGS[["song_id","title","artist","genre"]].to_dict(orient="records")})

@app.route("/api/rate", methods=["POST"])
def rate():
    data = request.get_json()
    user_id = data.get("user_id")
    song_id = data.get("song_id")
    rating  = data.get("rating")
    if not all([user_id, song_id, rating]):
        return jsonify({"error": "user_id, song_id and rating are required"}), 400
    col = f"s{song_id}"
    if col not in RATINGS.columns:
        return jsonify({"error": "Song not found"}), 404
    RATINGS.loc[user_id, col] = rating
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    print(f"\n🎵 Server starting...")
    print(f"   Frontend: {FRONTEND_DIR}")
    print(f"   index.html exists: {os.path.exists(os.path.join(FRONTEND_DIR, 'index.html'))}")
    print(f"   Open: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)