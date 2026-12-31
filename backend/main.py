
import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.database.connection import test_database_connection
from backend.routes.predictions import router as prediction_router

# Load environment configuration
load_dotenv()

# Initialize FastAPI application
app = FastAPI(
    title="Bank Fraud Detection API",
    description="Backend API for bank transaction fraud detection.",
    version="1.0.0"
)
app.include_router(prediction_router)

# Root endpoint
@app.get("/")
def root():
    return {
        "application": "Bank Fraud Detection System",
        "message": "Backend is running successfully",
        "version": "1.0.0"
    }


# Backend health check
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Bank Fraud Detection System"
    }


# Database health check
@app.get("/health/database")
def database_health():

    result = test_database_connection()

    if result["status"] != "connected":
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "database": result
            }
        )

    return {
        "status": "healthy",
        "database": result
    }
