"""API utilities"""

from fastapi.responses import JSONResponse
from typing import Any

def success_response(data: Any, status_code: int = 200) -> JSONResponse:
    """Create success response"""
    return JSONResponse(
        status_code=status_code,
        content={"success": True, "data": data}
    )

def error_response(error: str, status_code: int = 500) -> JSONResponse:
    """Create error response"""
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": error}
    )
