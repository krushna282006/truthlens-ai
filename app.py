
import os
import requests
import joblib

from pathlib import Path
from functools import wraps
from urllib.parse import urlparse

from dotenv import load_dotenv
from bs4 import BeautifulSoup

import psycopg
from psycopg.rows import dict_row

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")
GOOGLE_FACT_CHECK_API_KEY = os.getenv("GOOGLE_FACT_CHECK_API_KEY")

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)

app.secret_key = os.getenv(
    "SECRET_KEY",
    "truthlens-local-development-key"
)

MODEL_PATH = BASE_DIR / "models" / "fake_news_model.pkl"

# Load trained machine learning model
model = joblib.load(MODEL_PATH)


# ==========================================
# 2. TRUSTED NEWS DOMAINS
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

    if not domain:
        return False

    domain = domain.lower().rstrip(".")

    return any(
        domain == trusted or domain.endswith("." + trusted)
        for trusted in TRUSTED_DOMAINS
    )


# ==========================================
# 3. SUPABASE DATABASE CONNECTION
# ==========================================

def get_db():

    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is missing from .env")

    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
        sslmode="require"
    )


# ==========================================
# 4. CREATE DATABASE TABLES
# ==========================================

def init_db():

    with get_db() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id BIGSERIAL PRIMARY KEY,

                name TEXT NOT NULL,

                email TEXT UNIQUE NOT NULL,

                password TEXT NOT NULL

            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (

                id BIGSERIAL PRIMARY KEY,

                user_id BIGINT NOT NULL
                    REFERENCES users(id) ON DELETE CASCADE,

                headline TEXT,

                result TEXT NOT NULL,

                confidence DOUBLE PRECISION NOT NULL,

                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP

            )
        """)


# Initialize database on application startup/import
init_db()


# ==========================================
# 5. LOGIN REQUIRED DECORATOR
# ==========================================

def login_required(func):

    @wraps(func)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:

            flash("Please login first.", "warning")

            return redirect(url_for("login"))

        return func(*args, **kwargs)

    return wrapper


# ==========================================
# 6. GOOGLE FACT CHECK API
# ==========================================

def search_google_fact_checks(article_text):

    if not GOOGLE_FACT_CHECK_API_KEY:

        return [], "Google Fact Check API key is missing."

    try:

        api_url = (
            "https://factchecktools.googleapis.com/v1alpha1/claims:search"
        )

        params = {
            "query": article_text[:500],
            "key": GOOGLE_FACT_CHECK_API_KEY,
            "languageCode": "en"
        }

        response = requests.get(
            api_url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        reviews = []

        for claim in data.get("claims", []):

            for review in claim.get("claimReview", []):

                reviews.append({

                    "claim": claim.get("text", "Not available"),

                    "publisher": review.get(
                        "publisher", {}
                    ).get("name", "Unknown"),

                    "rating": review.get(
                        "textualRating", "Not available"
                    ),

                    "title": review.get(
                        "title", "Fact Check"
                    ),

                    "url": review.get("url", "#"),

                    "date": review.get(
                        "reviewDate", "Not available"
                    )

                })

        return reviews, None

    except requests.RequestException as error:

        return [], str(error)

    except Exception as error:

        return [], str(error)


# ==========================================
# 7. EXTRACT NEWS ARTICLE FROM URL
# ==========================================

def fetch_source_article(source_url):

    try:

        parsed_url = urlparse(source_url)

        if parsed_url.scheme != "https":

            return None, "Please enter a valid HTTPS news URL."

        domain = parsed_url.hostname

        if not is_trusted_domain(domain):

            return None, "This website is not in the approved domain list."

        response = requests.get(

            source_url,

            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
                )
            },

            timeout=20,

            allow_redirects=False

        )

        if 300 <= response.status_code < 400:

            return None, "The article URL redirected. Please use its final HTTPS URL."

        response.raise_for_status()

        final_domain = urlparse(response.url).hostname

        if not is_trusted_domain(final_domain):

            return None, "The article redirected to an unapproved website."

        content_type = response.headers.get("Content-Type", "")

        if "html" not in content_type.lower():

            return None, "The URL does not contain an HTML article."

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unwanted elements
        for element in soup([
            "script",
            "style",
            "nav",
            "header",
            "footer",
            "aside",
            "form",
            "noscript"
        ]):

            element.decompose()

        # Extract headline
        headline = None

        h1 = soup.find("h1")

        if h1:

            headline = h1.get_text(
                separator=" ",
                strip=True
            )

        if not headline and soup.title:

            headline = soup.title.get_text(strip=True)

        # Extract article content
        article = soup.find("article")

        if article:

            paragraphs = article.find_all("p")

        else:

            paragraphs = soup.find_all("p")

        article_text = " ".join(

            paragraph.get_text(
                separator=" ",
                strip=True
            )

            for paragraph in paragraphs

        )

        article_text = " ".join(article_text.split())

        if len(article_text.split()) < 30:

            return None, (
                "Could not extract enough article text. "
                "Try another news article URL."
            )

        return {

            "headline": headline or "News Article",

            "article": article_text

        }, None

    except requests.RequestException as error:

        return None, f"Unable to fetch article: {error}"

    except Exception as error:

        return None, f"Article extraction error: {error}"


# ==========================================
# 8. HOME PAGE
# ==========================================

@app.route("/")
def home():

    if "user_id" in session:

        return redirect(url_for("dashboard"))

    return redirect(url_for("login"))


# ==========================================
# 9. REGISTER PAGE
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = (
            request.form.get("name")
            or request.form.get("full_name")
            or ""
        ).strip()

        email = request.form.get("email", "").strip().lower()

        password = request.form.get("password", "")

        if not name or not email or not password:

            flash("Please fill in all fields.", "danger")

            return redirect(url_for("register"))

        if len(password) < 6:

            flash(
                "Password must contain at least 6 characters.",
                "danger"
            )

            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        try:

            with get_db() as conn:

                existing_user = conn.execute(

                    "SELECT id FROM users WHERE email = %s",

                    (email,)

                ).fetchone()

                if existing_user:

                    flash("Email already registered.", "danger")

                    return redirect(url_for("register"))

                conn.execute(

                    """
                    INSERT INTO users (name, email, password)
                    VALUES (%s, %s, %s)
                    """,

                    (name, email, hashed_password)

                )

            flash(
                "Registration successful. Please login.",
                "success"
            )

            return redirect(url_for("login"))

        except Exception as error:

            app.logger.exception("Registration failed")

            flash("Registration failed. Please try again.", "danger")

    return render_template("register.html")


# ==========================================
# 10. LOGIN PAGE
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()

        password = request.form.get("password", "")

        try:

            with get_db() as conn:

                user = conn.execute(

                    "SELECT * FROM users WHERE email = %s",

                    (email,)

                ).fetchone()

            if user and check_password_hash(
                user["password"],
                password
            ):

                session.clear()

                session["user_id"] = user["id"]

                session["user_name"] = user["name"]

                session["user_email"] = user["email"]

                flash("Login successful.", "success")

                return redirect(url_for("dashboard"))

            flash("Invalid email or password.", "danger")

        except Exception:

            app.logger.exception("Login failed")

            flash("Unable to login. Please try again.", "danger")

    return render_template("login.html")


# ==========================================
# 11. DASHBOARD AND NEWS DETECTION
# ==========================================

@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():

    result = None

    confidence = None

    headline = None

    article = None

    reviews = []

    fact_check_error = None

    error = None

    if request.method == "POST":

        source_url = (
            request.form.get("source_url")
            or request.form.get("url")
            or ""
        ).strip()

        if not source_url:

            error = "Please enter a news article URL."

        else:

            extracted, extraction_error = fetch_source_article(
                source_url
            )

            if extraction_error:

                error = extraction_error

            else:

                headline = extracted["headline"]

                article = extracted["article"]

                try:

                    # Machine learning prediction
                    prediction = model.predict([article])

                    predicted_label = int(prediction[0])

                    # Calculate confidence
                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(
                            [article]
                        )[0]

                        classes = list(model.classes_)

                        predicted_index = classes.index(
                            prediction[0]
                        )

                        confidence = round(
                            float(probabilities[predicted_index]) * 100,
                            2
                        )

                    else:

                        confidence = 0.0

                    # Dataset labels:
                    # 0 = Fake News
                    # 1 = Real News

                    if predicted_label == 1:

                        result = "REAL NEWS"

                    else:

                        result = "FAKE NEWS"

                    # Google Fact Check
                    reviews, fact_check_error = (
                        search_google_fact_checks(
                            headline + " " + article
                        )
                    )

                    # Save analysis in Supabase
                    with get_db() as conn:

                        conn.execute(

                            """
                            INSERT INTO analyses
                            (user_id, headline, result, confidence)
                            VALUES (%s, %s, %s, %s)
                            """,

                            (
                                session["user_id"],
                                headline,
                                result,
                                confidence
                            )

                        )

                except Exception:

                    app.logger.exception("News analysis failed")

                    error = (
                        "Unable to analyze this article. "
                        "Please try again."
                    )

    # Fetch analysis history
    try:

        with get_db() as conn:

            history = conn.execute(

                """
                SELECT id, headline, result, confidence, created_at
                FROM analyses
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT 10
                """,

                (session["user_id"],)

            ).fetchall()

    except Exception:

        app.logger.exception("History retrieval failed")

        history = []

        if not error:

            error = "Unable to load analysis history."

    return render_template(

        "dashboard.html",

        result=result,

        confidence=confidence,

        headline=headline,

        article=article,

        reviews=reviews,

        fact_checks=reviews,

        fact_check_error=fact_check_error,

        error=error,

        history=history,

        user_name=session.get("user_name")

    )


# ==========================================
# 12. LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("login"))


# ==========================================
# 13. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("TRUTHLENS AI STARTED")
    print("AI MODEL READY")
    print("SUPABASE DATABASE READY")
    print("================================\n")

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )
