# 🎵 Music Recommendation System

A machine learning based music recommendation system built with Python, Flask, and vanilla JavaScript.

## How it works
- **Collaborative Filtering** — recommends songs based on what similar users liked
- **Content-Based Filtering** — recommends songs with similar audio features (tempo, energy, mood)
- **Hybrid** — combines both for best results

## Tech Stack
- **Backend:** Python, Flask, scikit-learn, pandas, numpy
- **Frontend:** HTML, CSS, JavaScript

## Run Locally

1. Clone the repo
```bash
   git clone https://github.com/YOUR_USERNAME/music-recommender.git
   cd music-recommender
```

2. Create virtual environment
```bash
   python3 -m venv venv
   source venv/bin/activate
```

3. Install dependencies
```bash
   pip install -r backend/requirements.txt
```

4. Run the server
```bash
   python3 backend/app.py
```

5. Open browser at `http://localhost:5000`

## Project Structure
```
music-recommender/
├── backend/
│   ├── model.py        ← ML recommendation engine
│   ├── app.py          ← Flask API
│   └── requirements.txt
├── frontend/
│   └── index.html      ← UI
├── .gitignore
└── README.md
```