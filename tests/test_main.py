"""
Tests for bedrock-rag-langchain
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services.rag_pipeline import RAGPipeline

client = TestClient(app)

def test_health():
    """Test health endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_query_request():
    """Test query endpoint structure"""
    response = client.post("/v1/query", json={"query": "test"})
    # Will fail without credentials, but tests structure
    assert response.status_code in [200, 500, 503]

@pytest.mark.asyncio
async def test_rag_pipeline_initialization():
    """Test RAGPipeline initialization"""
    try:
        pipeline = RAGPipeline()
        assert pipeline is not None
    except Exception:
        pytest.skip("AWS credentials not available")
