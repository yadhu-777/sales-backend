from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
import json
import io
import os
import jwt
import bcrypt
import uuid
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

app = FastAPI(title="SalesCast API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SECRET_KEY = "salescast_secret_2024_xk92"
ALGORITHM = "HS256"
security = HTTPBearer(auto_error=False)

# In-memory DB
users_db = {
    "admin": {
        "id": "admin-001",
        "username": "admin",
        "password": bcrypt.hashpw("admin123".encode(), bcrypt.gensalt()).decode(),
        "role": "admin",
        "email": "admin@salescast.com",
        "shop_name": "Admin",
        "created_at": datetime.now().isoformat()
    },
    "demo": {
        "id": "user-001",
        "username": "demo",
        "password": bcrypt.hashpw("demo123".encode(), bcrypt.gensalt()).decode(),
        "role": "user",
        "email": "demo@shop.com",
        "shop_name": "Demo Store",
        "created_at": datetime.now().isoformat()
    }
}

forecasts_db = {}

class LoginRequest(BaseModel):
    username: str
    password: str

class RegisterRequest(BaseModel):
    username: str
    password: str
    email: str
    shop_name: str

class UserUpdate(BaseModel):
    email: Optional[str] = None
    shop_name: Optional[str] = None
    role: Optional[str] = None
    password: Optional[str] = None

def create_token(user_id: str, username: str, role: str):
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "exp": datetime.utcnow() + timedelta(hours=24)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    if not credentials:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except:
        raise HTTPException(status_code=401, detail="Invalid token")

def get_admin_user(user=Depends(get_current_user)):
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user

@app.post("/api/login")
def login(req: LoginRequest):
    user = users_db.get(req.username)
    if not user or not bcrypt.checkpw(req.password.encode(), user["password"].encode()):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token(user["id"], user["username"], user["role"])
    return {"token": token, "user": {k: v for k, v in user.items() if k != "password"}}

@app.post("/api/register")
def register(req: RegisterRequest):
    if req.username in users_db:
        raise HTTPException(status_code=400, detail="Username already exists")
    uid = str(uuid.uuid4())
    users_db[req.username] = {
        "id": uid,
        "username": req.username,
        "password": bcrypt.hashpw(req.password.encode(), bcrypt.gensalt()).decode(),
        "role": "user",
        "email": req.email,
        "shop_name": req.shop_name,
        "created_at": datetime.now().isoformat()
    }
    token = create_token(uid, req.username, "user")
    return {"token": token, "user": {k: v for k, v in users_db[req.username].items() if k != "password"}}

@app.get("/api/me")
def get_me(user=Depends(get_current_user)):
    uname = user.get("username")
    u = users_db.get(uname, {})
    return {k: v for k, v in u.items() if k != "password"}

# Admin routes
@app.get("/api/admin/users")
def list_users(admin=Depends(get_admin_user)):
    return [{"id": v["id"], "username": k, "email": v["email"], "role": v["role"], "shop_name": v["shop_name"], "created_at": v["created_at"]} for k, v in users_db.items()]

@app.put("/api/admin/users/{username}")
def update_user(username: str, update: UserUpdate, admin=Depends(get_admin_user)):
    if username not in users_db:
        raise HTTPException(status_code=404, detail="User not found")
    if update.email:
        users_db[username]["email"] = update.email
    if update.shop_name:
        users_db[username]["shop_name"] = update.shop_name
    if update.role:
        users_db[username]["role"] = update.role
    if update.password:
        users_db[username]["password"] = bcrypt.hashpw(update.password.encode(), bcrypt.gensalt()).decode()
    return {"message": "User updated"}

@app.delete("/api/admin/users/{username}")
def delete_user(username: str, admin=Depends(get_admin_user)):
    if username == "admin":
        raise HTTPException(status_code=400, detail="Cannot delete admin")
    if username not in users_db:
        raise HTTPException(status_code=404, detail="User not found")
    del users_db[username]
    return {"message": "User deleted"}

@app.post("/api/forecast")
async def run_forecast(
    file: UploadFile = File(...),
    model: str = Form("prophet"),
    years: int = Form(2),
    user=Depends(get_current_user)
):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Normalize columns
        df.columns = [c.strip().lower() for c in df.columns]
        date_col = next((c for c in df.columns if "date" in c or "time" in c or "month" in c), df.columns[0])
        sales_col = next((c for c in df.columns if "sale" in c or "revenue" in c or "amount" in c or "qty" in c or "quantity" in c), df.columns[1])

        df = df[[date_col, sales_col]].dropna()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])
        df["y"] = pd.to_numeric(df["y"], errors="coerce").fillna(0)
        df = df.sort_values("ds").reset_index(drop=True)

        periods = years * 12

        if model == "prophet":
            result = run_prophet(df, periods)
        else:
            result = run_xgboost(df, periods)

        # Stats
        historical_total = float(df["y"].sum())
        historical_avg = float(df["y"].mean())
        forecast_total = float(sum(r["predicted"] for r in result["forecast"]))
        forecast_avg = forecast_total / len(result["forecast"]) if result["forecast"] else 0
        growth_rate = ((result["forecast"][-1]["predicted"] - df["y"].iloc[-1]) / max(df["y"].iloc[-1], 1)) * 100 if not df.empty else 0

        forecast_id = str(uuid.uuid4())[:8]
        forecasts_db[forecast_id] = {
            "id": forecast_id,
            "user": user["username"],
            "model": model,
            "years": years,
            "created_at": datetime.now().isoformat(),
            "result": result,
            "stats": {
                "historical_total": round(historical_total, 2),
                "historical_avg": round(historical_avg, 2),
                "forecast_total": round(forecast_total, 2),
                "forecast_avg": round(forecast_avg, 2),
                "growth_rate": round(growth_rate, 1),
                "data_points": len(df),
                "forecast_points": len(result["forecast"])
            }
        }

        return {
            "forecast_id": forecast_id,
            "model": model,
            "historical": result["historical"],
            "forecast": result["forecast"],
            "stats": forecasts_db[forecast_id]["stats"],
            "components": result.get("components", {})
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Forecast error: {str(e)}")


def run_prophet(df, periods):
    try:
        from prophet import Prophet
        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, interval_width=0.95)
        m.fit(df)
        future = m.make_future_dataframe(periods=periods, freq="MS")
        forecast = m.predict(future)

        historical = []
        for _, row in df.iterrows():
            historical.append({"date": row["ds"].strftime("%Y-%m-%d"), "actual": round(float(row["y"]), 2)})

        fcast = []
        fut_df = forecast[forecast["ds"] > df["ds"].max()]
        for _, row in fut_df.iterrows():
            fcast.append({
                "date": row["ds"].strftime("%Y-%m-%d"),
                "predicted": round(float(row["yhat"]), 2),
                "lower": round(float(row["yhat_lower"]), 2),
                "upper": round(float(row["yhat_upper"]), 2)
            })

        components = {}
        if "trend" in forecast.columns:
            components["trend"] = [{"date": r["ds"].strftime("%Y-%m"), "value": round(float(r["trend"]), 2)} for _, r in forecast.iterrows()]

        return {"historical": historical, "forecast": fcast, "components": components}
    except ImportError:
        return run_simple_forecast(df, periods, "prophet")


def run_xgboost(df, periods):
    try:
        from xgboost import XGBRegressor
        data = df.copy()
        data["month"] = data["ds"].dt.month
        data["year"] = data["ds"].dt.year
        data["quarter"] = data["ds"].dt.quarter
        window = 3
        for i in range(1, window + 1):
            data[f"lag_{i}"] = data["y"].shift(i)
        data = data.dropna()

        features = ["month", "year", "quarter"] + [f"lag_{i}" for i in range(1, window + 1)]
        X = data[features]
        y = data["y"]

        model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
        model.fit(X, y)

        historical = []
        for _, row in df.iterrows():
            historical.append({"date": row["ds"].strftime("%Y-%m-%d"), "actual": round(float(row["y"]), 2)})

        fcast = []
        last_values = list(df["y"].values[-window:])
        last_date = df["ds"].max()

        for i in range(periods):
            next_date = last_date + pd.DateOffset(months=i + 1)
            feat = {
                "month": next_date.month,
                "year": next_date.year,
                "quarter": (next_date.month - 1) // 3 + 1,
            }
            for j in range(1, window + 1):
                feat[f"lag_{j}"] = last_values[-j] if j <= len(last_values) else 0

            feat_df = pd.DataFrame([feat])
            pred = float(model.predict(feat_df)[0])
            pred = max(0, pred)
            std = float(np.std(y)) * 0.15
            fcast.append({
                "date": next_date.strftime("%Y-%m-%d"),
                "predicted": round(pred, 2),
                "lower": round(max(0, pred - 1.96 * std), 2),
                "upper": round(pred + 1.96 * std, 2)
            })
            last_values.append(pred)

        return {"historical": historical, "forecast": fcast, "components": {}}
    except ImportError:
        return run_simple_forecast(df, periods, "xgboost")


def run_simple_forecast(df, periods, model_name):
    """Fallback linear + seasonal forecast"""
    historical = [{"date": r["ds"].strftime("%Y-%m-%d"), "actual": round(float(r["y"]), 2)} for _, r in df.iterrows()]
    y = df["y"].values
    n = len(y)
    x = np.arange(n)
    slope, intercept = np.polyfit(x, y, 1)
    seasonal = []
    for m in range(1, 13):
        mask = df["ds"].dt.month == m
        seasonal.append(float(df.loc[mask, "y"].mean()) if mask.any() else float(np.mean(y)))
    global_mean = float(np.mean(y))
    seasonal_factors = [s / global_mean if global_mean != 0 else 1.0 for s in seasonal]
    fcast = []
    last_date = df["ds"].max()
    std = float(np.std(y))
    for i in range(periods):
        next_date = last_date + pd.DateOffset(months=i + 1)
        base = intercept + slope * (n + i)
        sf = seasonal_factors[next_date.month - 1]
        pred = max(0, base * sf)
        fcast.append({
            "date": next_date.strftime("%Y-%m-%d"),
            "predicted": round(pred, 2),
            "lower": round(max(0, pred - 1.96 * std), 2),
            "upper": round(pred + 1.96 * std, 2)
        })
    return {"historical": historical, "forecast": fcast, "components": {}}


@app.get("/api/forecasts")
def get_my_forecasts(user=Depends(get_current_user)):
    return [{"id": v["id"], "model": v["model"], "years": v["years"], "created_at": v["created_at"], "stats": v["stats"]} for v in forecasts_db.values() if v["user"] == user["username"]]


@app.get("/api/forecasts/{forecast_id}")
def get_forecast(forecast_id: str, user=Depends(get_current_user)):
    f = forecasts_db.get(forecast_id)
    if not f or (f["user"] != user["username"] and user["role"] != "admin"):
        raise HTTPException(status_code=404, detail="Forecast not found")
    return f


@app.get("/api/forecasts/{forecast_id}/download")
def download_forecast(forecast_id: str, user=Depends(get_current_user)):
    f = forecasts_db.get(forecast_id)
    if not f:
        raise HTTPException(status_code=404, detail="Not found")
    rows = []
    for h in f["result"]["historical"]:
        rows.append({"date": h["date"], "type": "actual", "value": h["actual"], "lower": "", "upper": ""})
    for p in f["result"]["forecast"]:
        rows.append({"date": p["date"], "type": "predicted", "value": p["predicted"], "lower": p["lower"], "upper": p["upper"]})
    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=forecast_{forecast_id}.csv"})


@app.get("/api/admin/forecasts")
def admin_all_forecasts(admin=Depends(get_admin_user)):
    return [{"id": v["id"], "user": v["user"], "model": v["model"], "years": v["years"], "created_at": v["created_at"]} for v in forecasts_db.values()]


@app.get("/")
def root():
    return {"message": "SalesCast API running", "version": "1.0.0"}
