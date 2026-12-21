import os
import re
import json
import uuid
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional

import joblib
import pandas as pd
import jwt

from pwdlib import PasswordHash
from fastapi import FastAPI, HTTPException, Request, Query, Depends, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

app = FastAPI(
    title="Sentinel AI API",
    description="AI-powered fraud detection and transaction monitoring",
    version="3.0.0"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "fraud_model.pkl"
DATABASE_FILE = Path(
    os.getenv("SENTINEL_DATABASE_PATH", str(BASE_DIR / "sentinel_ai.db"))
)
REPORTS_FILE = BASE_DIR / "prediction_history.json"

API_KEY = os.getenv("SENTINEL_API_KEY")
JWT_SECRET = os.getenv("SENTINEL_JWT_SECRET")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 60 * 24  # 24 hours

if not API_KEY:
    raise RuntimeError("SENTINEL_API_KEY environment variable is not set")

if not JWT_SECRET or len(JWT_SECRET) < 32:
    raise RuntimeError(
        "SENTINEL_JWT_SECRET must be set and contain at least 32 characters"
    )

if not MODEL_FILE.exists():
    raise RuntimeError("Fraud detection model file was not found")

password_hash = PasswordHash.recommended()


# =====================================================
# 2. API KEY SECURITY
# =====================================================

@app.middleware("http")
async def api_key_protection(request: Request, call_next):
    request_path = request.url.path.rstrip("/") or "/"

    # Swagger and health information remain public.
    # Registration and login still require the API key.
    public_paths = {"/", "/docs", "/openapi.json", "/redoc"}

    if request_path in public_paths or request.method == "OPTIONS":
        return await call_next(request)

    provided_key = request.headers.get("X-API-Key")

    if not provided_key or provided_key != API_KEY:
        return JSONResponse(
            status_code=401,
            content={"detail": "Unauthorized: Invalid or missing API key"}
        )

    return await call_next(request)


# =====================================================
# 3. LOAD MACHINE LEARNING MODEL
# =====================================================

model_package = joblib.load(MODEL_FILE)
model = model_package["model"]
FRAUD_THRESHOLD = float(model_package["threshold"])
MODEL_NAME = model_package["model_name"]
MODEL_METRICS = model_package.get("metrics", {})


# =====================================================
# 4. REQUEST MODELS
# =====================================================

class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Name cannot be empty")
        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        value = value.strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("Enter a valid email address")
        return value


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        return value.strip().lower()


class Transaction(BaseModel):
    amount: float = Field(gt=0, le=100000000)
    time: str
    transaction_type: str = Field(min_length=1, max_length=50)
    location: str = Field(min_length=1, max_length=100)

    @field_validator("time")
    @classmethod
    def validate_time(cls, value):
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("Time must be in HH:MM format")
        return value

    @field_validator("transaction_type", "location")
    @classmethod
    def validate_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be empty")
        return value


class PostTransactionRequest(Transaction):
    payment_status: str = "COMPLETED"
    source: str = "MANUAL"

    @field_validator("payment_status")
    @classmethod
    def validate_payment_status(cls, value):
        value = value.strip().upper()
        allowed = ["COMPLETED", "PENDING", "FAILED", "REFUNDED"]
        if value not in allowed:
            raise ValueError("Invalid payment status")
        return value

    @field_validator("source")
    @classmethod
    def validate_source(cls, value):
        value = value.strip().upper()
        allowed = ["MANUAL", "CSV_IMPORT", "AUTHORIZED_INTEGRATION"]
        if value not in allowed:
            raise ValueError("Invalid transaction source")
        return value


class WhatIfRequest(BaseModel):
    original_transaction: Transaction
    modified_transaction: Transaction



class NumberTransactionCheckRequest(BaseModel):
    check_type: str = Field(min_length=1, max_length=30)
    value: str = Field(min_length=1, max_length=100)

    @field_validator("check_type")
    @classmethod
    def validate_check_type(cls, value):
        value = value.strip().upper()
        if value not in ["MOBILE_NUMBER", "TRANSACTION_ID"]:
            raise ValueError(
                "Check type must be MOBILE_NUMBER or TRANSACTION_ID"
            )
        return value

    @field_validator("value")
    @classmethod
    def validate_value(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Value cannot be empty")
        return value


# =====================================================
# 5. DATABASE CONNECTION AND MIGRATION
# =====================================================

def get_connection():
    connection = sqlite3.connect(DATABASE_FILE, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    DATABASE_FILE.parent.mkdir(parents=True, exist_ok=True)

    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id TEXT PRIMARY KEY,
                amount REAL NOT NULL,
                time TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                location TEXT NOT NULL,
                status TEXT NOT NULL,
                fraud_probability REAL NOT NULL,
                record_type TEXT NOT NULL,
                payment_status TEXT,
                source TEXT,
                timestamp TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS system_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        # Add user_id to an existing transactions table without deleting data.
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(transactions)"
            ).fetchall()
        }

        if "user_id" not in columns:
            connection.execute(
                "ALTER TABLE transactions ADD COLUMN user_id TEXT"
            )

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_transactions_user_timestamp
            ON transactions(user_id, timestamp)
        """)

        connection.commit()


def migrate_old_history():
    if not REPORTS_FILE.exists():
        return

    with get_connection() as connection:
        migration = connection.execute(
            "SELECT value FROM system_metadata WHERE key = 'json_history_migrated'"
        ).fetchone()

        if migration:
            return

        try:
            with open(REPORTS_FILE, "r", encoding="utf-8") as file:
                old_history = json.load(file)
            if not isinstance(old_history, list):
                old_history = []
        except (json.JSONDecodeError, OSError):
            old_history = []

        for item in old_history:
            try:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO transactions
                    (
                        id, amount, time, transaction_type, location,
                        status, fraud_probability, record_type,
                        payment_status, source, timestamp, user_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        str(uuid.uuid4()),
                        float(item["amount"]),
                        item["time"],
                        item["transaction_type"],
                        item["location"],
                        item["status"],
                        float(item["fraud_probability"]),
                        "LEGACY_PREDICTION",
                        None,
                        "LEGACY",
                        item.get(
                            "timestamp",
                            datetime.now().astimezone().isoformat()
                        )
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue

        connection.execute(
            """
            INSERT OR REPLACE INTO system_metadata (key, value)
            VALUES (?, ?)
            """,
            ("json_history_migrated", "true")
        )
        connection.commit()


initialize_database()
migrate_old_history()


# =====================================================
# 6. JWT AUTHENTICATION HELPERS
# =====================================================

def create_access_token(user_id: str):
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_MINUTES)
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Login required: missing Bearer token"
        )

    scheme, separator, token = authorization.partition(" ")

    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="Invalid authorization header. Use Bearer token."
        )

    try:
        payload = jwt.decode(
            token.strip(),
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM]
        )
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid access token")
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Access token has expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid access token")

    with get_connection() as connection:
        user = connection.execute(
            "SELECT id, name, email, created_at FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()

    if not user:
        raise HTTPException(status_code=401, detail="User account not found")

    return dict(user)


# =====================================================
# 7. REGISTRATION AND LOGIN
# =====================================================

@app.post("/register", status_code=201)
def register(request: RegisterRequest):
    user_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    hashed_password = password_hash.hash(request.password)

    try:
        with get_connection() as connection:
            connection.execute(
                """
                INSERT INTO users (id, name, email, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    request.name,
                    request.email,
                    hashed_password,
                    created_at
                )
            )
            connection.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists"
        )

    return {
        "message": "Registration successful. Please log in.",
        "user": {
            "id": user_id,
            "name": request.name,
            "email": request.email
        }
    }


@app.post("/login")
def login(request: LoginRequest):
    with get_connection() as connection:
        user = connection.execute(
            "SELECT * FROM users WHERE email = ? COLLATE NOCASE",
            (request.email,)
        ).fetchone()

    # Use the same response for unknown email and wrong password.
    if not user or not password_hash.verify(
        request.password,
        user["password_hash"]
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )

    token = create_access_token(user["id"])

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_MINUTES * 60,
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"]
        }
    }


@app.get("/me")
def get_my_account(current_user: dict = Depends(get_current_user)):
    return {"user": current_user}


# =====================================================
# 8. SAVE AND LOAD USER TRANSACTIONS
# =====================================================

def save_record(
    transaction,
    result,
    record_type,
    user_id,
    payment_status=None,
    source=None
):
    record = {
        "id": str(uuid.uuid4()),
        "amount": transaction.amount,
        "time": transaction.time,
        "transaction_type": transaction.transaction_type,
        "location": transaction.location,
        "status": result["status"],
        "fraud_probability": result["fraud_probability"],
        "record_type": record_type,
        "payment_status": payment_status,
        "source": source,
        "timestamp": datetime.now().astimezone().isoformat(),
        "user_id": user_id
    }

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO transactions
            (
                id, amount, time, transaction_type, location, status,
                fraud_probability, record_type, payment_status,
                source, timestamp, user_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["amount"],
                record["time"],
                record["transaction_type"],
                record["location"],
                record["status"],
                record["fraud_probability"],
                record["record_type"],
                record["payment_status"],
                record["source"],
                record["timestamp"],
                user_id
            )
        )
        connection.commit()

    return record


def load_history(user_id, record_type=None):
    with get_connection() as connection:
        if record_type:
            rows = connection.execute(
                """
                SELECT * FROM transactions
                WHERE user_id = ? AND record_type = ?
                ORDER BY timestamp DESC
                """,
                (user_id, record_type)
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT * FROM transactions
                WHERE user_id = ?
                ORDER BY timestamp DESC
                """,
                (user_id,)
            ).fetchall()

    return [dict(row) for row in rows]


# =====================================================
# 9. MACHINE LEARNING AND RECOMMENDATION
# =====================================================

def get_prediction(transaction):
    hour = int(transaction.time.split(":")[0])

    features = pd.DataFrame([{
        "amount": transaction.amount,
        "hour": hour,
        "transaction_type": transaction.transaction_type,
        "location": transaction.location
    }])

    probability = float(model.predict_proba(features)[0][1])
    prediction = probability >= FRAUD_THRESHOLD

    return {
        "status": "FRAUDULENT" if prediction else "GENUINE",
        "fraud_probability": round(probability * 100, 2)
    }


def get_recommendation(result):
    if result["status"] == "FRAUDULENT":
        return {
            "risk_level": "High Risk",
            "recommendation": (
                "Do not proceed without verification. "
                "Check the recipient and payment details."
            )
        }

    return {
        "risk_level": "Lower Model-Estimated Risk",
        "recommendation": (
            "No high-risk prediction was produced. "
            "Still verify the recipient before paying."
        )
    }


# =====================================================
# 10. HOME AND MODEL INFORMATION
# =====================================================

@app.get("/")
def home():
    return {
        "message": "Sentinel AI API is running",
        "model": MODEL_NAME,
        "fraud_threshold": FRAUD_THRESHOLD,
        "status": "ONLINE"
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_NAME,
        "fraud_threshold": FRAUD_THRESHOLD,
        "fraud_threshold_percentage": round(FRAUD_THRESHOLD * 100, 2),
        "metrics": MODEL_METRICS,
        "model_description": (
            "Gradient Boosting machine-learning model "
            "for transaction fraud-risk prediction."
        )
    }


# =====================================================
# 11. PRE-TRANSACTION SAFETY CHECK
# =====================================================

@app.post("/pre-check")
def pre_transaction_check(
    transaction: Transaction,
    current_user: dict = Depends(get_current_user)
):
    try:
        result = get_prediction(transaction)
        recommendation = get_recommendation(result)
        record = save_record(
            transaction,
            result,
            record_type="PRE_CHECK",
            user_id=current_user["id"],
            payment_status="NOT_PAID",
            source="MANUAL"
        )

        return {
            "message": "Pre-transaction safety check completed",
            "transaction_id": record["id"],
            "transaction_stage": "BEFORE_PAYMENT",
            "status": result["status"],
            "fraud_probability": result["fraud_probability"],
            "risk_level": recommendation["risk_level"],
            "recommendation": recommendation["recommendation"],
            "payment_completed": False,
            "disclaimer": (
                "This is an AI risk estimate, not a guarantee. "
                "Sentinel AI does not authorize or block payments."
            )
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Pre-transaction check failed"
        )


# =====================================================
# 12. POST-TRANSACTION MONITORING
# =====================================================

@app.post("/post-transaction")
def post_transaction_monitoring(
    request: PostTransactionRequest,
    current_user: dict = Depends(get_current_user)
):
    try:
        transaction = Transaction.model_validate(
            request.model_dump(exclude={"payment_status", "source"})
        )
        result = get_prediction(transaction)
        recommendation = get_recommendation(result)
        record = save_record(
            transaction,
            result,
            record_type="POST_TRANSACTION",
            user_id=current_user["id"],
            payment_status=request.payment_status,
            source=request.source
        )

        return {
            "message": "Post-transaction analysis completed",
            "transaction_id": record["id"],
            "transaction_stage": "AFTER_PAYMENT",
            "payment_status": request.payment_status,
            "source": request.source,
            "status": result["status"],
            "fraud_probability": result["fraud_probability"],
            "risk_level": recommendation["risk_level"],
            "recommendation": recommendation["recommendation"],
            "disclaimer": (
                "This analysis does not reverse, block, or verify the payment. "
                "Contact your bank if you suspect unauthorized activity."
            )
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Post-transaction analysis failed"
        )


# =====================================================
# 13. EXISTING FRAUD DETECTION / PREDICTION
# =====================================================

@app.post("/predict")
def predict(
    transaction: Transaction,
    current_user: dict = Depends(get_current_user)
):
    try:
        result = get_prediction(transaction)
        record = save_record(
            transaction,
            result,
            record_type="LEGACY_PREDICTION",
            user_id=current_user["id"],
            source="EXISTING_PREDICTION"
        )
        result["transaction_id"] = record["id"]
        return result
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again."
        )


# =====================================================
# 14. RISK ANALYSIS
# =====================================================

@app.post("/risk-analysis")
def risk_analysis(
    transaction: Transaction,
    current_user: dict = Depends(get_current_user)
):
    hour = int(transaction.time.split(":")[0])
    score = 0
    reasons = []

    if transaction.amount > 50000:
        score += 60
        reasons.append("High transaction amount detected (+60)")

    if hour < 5:
        score += 40
        reasons.append("Unusual transaction time detected (+40)")

    if score >= 80:
        risk_level = "High Risk"
    elif score >= 40:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    if not reasons:
        reasons.append("No unusual transaction patterns detected")

    return {
        "risk_score": score,
        "risk_level": risk_level,
        "reasons": reasons,
        "disclaimer": (
            "This is a rule-based risk assessment, separate from the ML prediction."
        )
    }


# =====================================================
# 15. WHAT-IF FRAUD SIMULATION
# =====================================================

@app.post("/what-if-simulation")
def what_if_simulation(
    request: WhatIfRequest,
    current_user: dict = Depends(get_current_user)
):
    try:
        original_result = get_prediction(request.original_transaction)
        modified_result = get_prediction(request.modified_transaction)

        return {
            "original_transaction": original_result,
            "modified_transaction": modified_result,
            "original_amount": request.original_transaction.amount,
            "modified_amount": request.modified_transaction.amount,
            "message": "What-If simulation completed successfully"
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="What-if simulation failed"
        )


# =====================================================
# 16. USER-SPECIFIC TRANSACTION HISTORY
# =====================================================

@app.get("/transaction-history")
def transaction_history(
    record_type: Optional[str] = Query(
        default=None,
        description="PRE_CHECK, POST_TRANSACTION or LEGACY_PREDICTION"
    ),
    current_user: dict = Depends(get_current_user)
):
    allowed_types = ["PRE_CHECK", "POST_TRANSACTION", "LEGACY_PREDICTION"]

    if record_type:
        record_type = record_type.strip().upper()
        if record_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail="Invalid transaction record type"
            )

    history = load_history(current_user["id"], record_type)

    return {
        "total_records": len(history),
        "history": history
    }


# =====================================================
# 17. NUMBER AND TRANSACTION ID CHECKER
# =====================================================

@app.post("/number-transaction-check")
def number_transaction_check(
    request_data: NumberTransactionCheckRequest,
    current_user: dict = Depends(get_current_user)
):
    value = request_data.value.strip()

    # MOBILE NUMBER FORMAT CHECK ONLY
    if request_data.check_type == "MOBILE_NUMBER":
        digits = re.sub(r"[\s-]", "", value)

        valid = bool(
            re.fullmatch(r"(?:\+91)?[6-9]\d{9}", digits)
        )

        return {
            "valid_format": valid,
            "verified_reports_available": False,
            "risk_level": "Unknown",
            "status": "FORMAT VALID" if valid else "INVALID FORMAT",
            "message": (
                "The Indian mobile number format is valid. "
                "This does not verify the owner, active status, "
                "fraud history or safety."
                if valid else
                "The mobile number does not match the expected "
                "Indian mobile number format."
            )
        }

    # SEARCH ONLY THE LOGGED-IN USER'S RECORDS
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM transactions
                WHERE id = ? AND user_id = ?
                LIMIT 1
                """,
                (value, current_user["id"])
            ).fetchone()

        if row is None:
            return {
                "found": False,
                "status": "NOT FOUND",
                "message": (
                    "No matching transaction record was found "
                    "in your Sentinel AI account. This does not "
                    "prove the transaction is genuine or fraudulent."
                )
            }

        record = dict(row)
        probability = float(record["fraud_probability"])

        if probability >= 70:
            risk_level = "High Risk"
        elif probability >= 40:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        return {
            "found": True,
            "status": record["status"],
            "risk_level": risk_level,
            "fraud_probability": probability,
            "transaction_id": record["id"],
            "payment_status": record["payment_status"],
            "record_type": record["record_type"],
            "timestamp": record["timestamp"],
            "message": (
                "A matching transaction record was found in your "
                "Sentinel AI account. This is not independent "
                "verification from a bank or payment provider."
            )
        }

    except sqlite3.Error:
        raise HTTPException(
            status_code=500,
            detail="Unable to search transaction history"
        )


# =====================================================
# 17. USER-SPECIFIC VISUAL REPORTS
# =====================================================

@app.get("/reports")
def visual_reports(current_user: dict = Depends(get_current_user)):
    history = load_history(current_user["id"])

    actual_transactions = [
        item for item in history
        if item["record_type"] in ["POST_TRANSACTION", "LEGACY_PREDICTION"]
    ]
    pre_checks = [
        item for item in history
        if item["record_type"] == "PRE_CHECK"
    ]

    total = len(actual_transactions)
    fraud_cases = sum(
        1 for item in actual_transactions if item["status"] == "FRAUDULENT"
    )
    genuine_cases = sum(
        1 for item in actual_transactions if item["status"] == "GENUINE"
    )
    completed_count = sum(
        1 for item in actual_transactions
        if item["record_type"] == "POST_TRANSACTION"
        and item["payment_status"] == "COMPLETED"
    )

    fraud_rate = round((fraud_cases / total) * 100, 2) if total else 0

    return {
        "total_transactions": total,
        "fraud_cases": fraud_cases,
        "genuine_cases": genuine_cases,
        "fraud_rate": fraud_rate,
        "pre_checks": len(pre_checks),
        "completed_transactions": completed_count,
        "history": history[:20],
        "model_name": MODEL_NAME
    }


# =====================================================
# 18. USER-SPECIFIC REAL-TIME MONITORING
# =====================================================

@app.get("/monitoring")
def real_time_monitoring(current_user: dict = Depends(get_current_user)):
    history = load_history(current_user["id"])

    actual_transactions = [
        item for item in history
        if item["record_type"] in ["POST_TRANSACTION", "LEGACY_PREDICTION"]
    ]
    fraud_transactions = [
        item for item in actual_transactions if item["status"] == "FRAUDULENT"
    ]
    genuine_transactions = [
        item for item in actual_transactions if item["status"] == "GENUINE"
    ]

    return {
        "monitoring_status": "ACTIVE",
        "total_transactions": len(actual_transactions),
        "fraud_cases": len(fraud_transactions),
        "genuine_cases": len(genuine_transactions),
        "pre_checks": sum(
            1 for item in history if item["record_type"] == "PRE_CHECK"
        ),
        "fraud_rate": round(
            (len(fraud_transactions) / len(actual_transactions)) * 100, 2
        ) if actual_transactions else 0,
        "recent_alerts": fraud_transactions[:10],
        "recent_transactions": history[:20]
    }
