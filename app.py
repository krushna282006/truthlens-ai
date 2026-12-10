
import os
import sqlite3
import requests
import joblib

from dotenv import load_dotenv
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from functools import wraps

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv(
    "SECRET_KEY", "truthlens_demo_secret_key"
)

DATABASE = "truthlens.db"
MODEL_PATH = "models/fake_news_model.pkl"

# ==========================================
# LOAD AI MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run python train_model.py"
    )

model = joblib.load(MODEL_PATH)

print("TruthLens AI model loaded successfully!")

# ==========================================
# APPROVED PUBLISHERS
# ==========================================

TRUSTED_DOMAINS = [
    "nasa.gov",
    "who.int",
    "cdc.gov",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "un.org",
    "pib.gov.in",
    "gov.in",
    "wikipedia.org",
    "thehindu.com",
    "indianexpress.com",
    "ndtv.com",
    "hindustantimes.com",
    "timesofindia.indiatimes.com",
    "theguardian.com",
    "cnn.com",
    "aljazeera.com"
]


def is_trusted_domain(domain):
    domain = domain.lower().rstrip(".")

    return any(
        domain == trusted or domain.endswith("." + trusted)
        for trusted in TRUSTED_DOMAINS
    )


# ==========================================
# DATABASE
# ==========================================

def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            headline TEXT,
            result TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    connection.commit()
    connection.close()


# ==========================================
# ARTICLE EXTRACTION
# ==========================================

def fetch_source_article(source_url):

    try:
        parsed = urlparse(source_url.strip())

        domain = (parsed.hostname or "").lower()

        if parsed.scheme != "https" or not domain:
            return None, None, "Please enter a valid HTTPS URL."

        if parsed.username or parsed.password:
            return None, None, "Invalid source URL."

        if parsed.port not in (None, 443):
            return None, None, "Source URL is not permitted."

        # Check publisher
        if not is_trusted_domain(domain):
            return (
                None,
                None,
                f"Publisher is not approved: {domain}"
            )

        print("Fetching article:", source_url)

        response = requests.get(
            source_url,
            timeout=15,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
                )
            },
            allow_redirects=False
        )

        if response.status_code in (301, 302, 303, 307, 308):
            return (
                None,
                None,
                "Publisher redirected the URL. Try its final article URL."
            )

        if response.status_code != 200:
            return (
                None,
                None,
                f"Website returned HTTP {response.status_code}."
            )

        if "text/html" not in response.headers.get(
            "Content-Type", ""
        ):
            return None, None, "URL is not an HTML article."

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unwanted HTML elements
        for element in soup([
            "script", "style", "nav", "footer",
            "header", "aside", "noscript",
            "form", "iframe"
        ]):
            element.decompose()

        # Extract headline
        title = ""

        if soup.find("h1"):
            title = soup.find("h1").get_text(
                " ", strip=True
            )

        elif soup.title:
            title = soup.title.get_text(
                " ", strip=True
            )

        # Extract article paragraphs
        paragraphs = [
            p.get_text(" ", strip=True)
            for p in soup.find_all("p")
        ]

        article_text = " ".join(paragraphs)

        article_text = article_text[:30000]

        if not title:
            title = "News Article"

        if len(article_text.split()) < 30:
            return (
                None,
                None,
                "Not enough article text found. "
                "Try another article URL."
            )

        print("Article extracted successfully!")
        print("Headline:", title)
        print("Words:", len(article_text.split()))

        return (
            title,
            article_text,
            "Article successfully extracted."
        )

    except requests.Timeout:
        return None, None, "Website request timed out."

    except requests.RequestException as e:
        print("REQUEST ERROR:", str(e))
        return None, None, "Unable to connect to publisher."

    except Exception as e:
        print("EXTRACTION ERROR:", str(e))
        return None, None, "Article extraction failed."


# ==========================================
# GOOGLE FACT CHECK API
# ==========================================

def search_google_fact_checks(article_text):

    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY")

    if not api_key:
        return [], "Google API key not found."

    url = (
        "https://factchecktools.googleapis.com/"
        "v1alpha1/claims:search"
    )

    params = {
        "query": article_text[:300],
        "languageCode": "en",
        "pageSize": 5,
        "key": api_key
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        reviews = []

        for claim in data.get("claims", []):

            for review in claim.get("claimReview", []):

                reviews.append({
                    "claim": claim.get("text", ""),
                    "publisher": review.get(
                        "publisher", {}
                    ).get("name", "Unknown"),
                    "rating": review.get(
                        "textualRating", "Not specified"
                    ),
                    "title": review.get("title", ""),
                    "url": review.get("url", ""),
                    "date": review.get("reviewDate", "")
                })

        return reviews, None

    except requests.RequestException as e:
        print("FACT CHECK ERROR:", str(e))
        return [], "Google Fact Check service unavailable."

    except Exception as e:
        print("FACT CHECK ERROR:", str(e))
        return [], "Unable to process fact-check results."


# ==========================================
# LOGIN REQUIRED
# ==========================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# ==========================================
# HOME
# ==========================================

@app.route("/")
def home():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


# ==========================================
# REGISTER
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Please fill in all fields.")
            return redirect(url_for("register"))

        if len(password) < 6:
            flash("Password must contain at least 6 characters.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        connection = get_db()

        try:
            connection.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (name, email, hashed_password)
            )

            connection.commit()

            flash("Registration successful. Please log in.")

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash("This email is already registered.")

            return redirect(url_for("register"))

        finally:
            connection.close()

    return render_template("register.html")


# ==========================================
# LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        connection = get_db()

        user = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        connection.close()

        if user and check_password_hash(
            user["password"], password
        ):

            session.clear()

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.")

    return render_template("login.html")


# ==========================================
# DASHBOARD AND NEWS ANALYSIS
# ==========================================

@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():

    result = None
    confidence = None
    headline = ""
    article = ""
    source_url = ""

    ml_prediction = None
    verification_note = None

    fact_checks = []
    fact_check_error = None

    if request.method == "POST":

        print("\n========== NEWS ANALYSIS STARTED ==========")

        source_url = request.form.get(
            "source_url", ""
        ).strip()

        print("SOURCE URL:", source_url)

        if not source_url:

            flash("Please enter a news article URL.")

        else:

            try:
                # STEP 1: Extract article
                headline, article, verification_note = (
                    fetch_source_article(source_url)
                )

                if not headline or not article:

                    flash(verification_note)

                    print("EXTRACTION FAILED:", verification_note)

                else:

                    print("EXTRACTION SUCCESSFUL")

                    # STEP 2: Prepare article
                    content = (
                        headline + " " + article
                    ).strip()

                    # STEP 3: AI MODEL PREDICTION
                    prediction = int(
                        model.predict([content])[0]
                    )

                    probabilities = model.predict_proba(
                        [content]
                    )[0]

                    # Model labels:
                    # 0 = FAKE NEWS
                    # 1 = REAL NEWS

                    ml_prediction = (
                        "REAL NEWS"
                        if prediction == 1
                        else "FAKE NEWS"
                    )

                    result = ml_prediction

                    confidence = round(
                        float(max(probabilities)) * 100,
                        2
                    )

                    print("AI PREDICTION:", result)
                    print("MODEL SCORE:", confidence)

                    # STEP 4: GOOGLE FACT CHECK
                    fact_checks, fact_check_error = (
                        search_google_fact_checks(headline)
                    )

                    # STEP 5: DATABASE SAVE
                    connection = get_db()

                    connection.execute(
                        """
                        INSERT INTO analyses
                        (user_id, headline, result, confidence)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            session["user_id"],
                            headline,
                            result,
                            confidence
                        )
                    )

                    connection.commit()
                    connection.close()

                    verification_note = (
                        "Article extracted and AI analysis completed."
                    )

                    flash("News analysis completed successfully!")

            except Exception as e:

                print("ANALYSIS ERROR:", str(e))

                flash(
                    "Analysis failed: " + str(e)
                )

        print("========== ANALYSIS FINISHED ==========\n")

    # STEP 6: ANALYSIS HISTORY
    connection = get_db()

    history = connection.execute(
        """
        SELECT * FROM analyses
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT 10
        """,
        (session["user_id"],)
    ).fetchall()

    connection.close()

    # STEP 7: DISPLAY DASHBOARD
    return render_template(
        "dashboard.html",
        result=result,
        confidence=confidence,
        headline=headline or "",
        article=article or "",
        source_url=source_url,
        ml_prediction=ml_prediction,
        verification_note=verification_note,
        fact_checks=fact_checks,
        fact_check_error=fact_check_error,
        history=history,
        user_name=session.get("user_name")
    )


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    return redirect(url_for("login"))


# ==========================================
# RUN APPLICATION
# ==========================================

init_db()

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHLENS AI STARTED")
    print("AI MODEL READY")
    print("DATABASE READY")
    print("================================\n")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
