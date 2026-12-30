"""A user's watchlist, saved conversations and feedback."""
import base64
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import db
from auth import get_current_user
from mongo_storage import load_chart
from web import dependency_error

logger = logging.getLogger("API")
router = APIRouter()


class FeedbackRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    source_filename: Optional[str] = None
    question: str
    answer: str
    rating: str  # "up" or "down"
    comment: Optional[str] = None


@router.post("/feedback")
def submit_feedback(request: FeedbackRequest, user: dict = Depends(get_current_user)):
    """Records a thumbs up/down on a specific answer. This is the feedback loop referenced in the
    README: reviewing a stream of (question, answer, rating, comment) rows over time is how you'd
    spot systematic weak points -- e.g. consistently poor ratings on questions about a specific
    document or ticker -- rather than relying on anecdote."""
    if request.rating not in ("up", "down"):
        raise HTTPException(status_code=422, detail="rating must be 'up' or 'down'")

    try:
        db.record_feedback(
            thread_id=request.thread_id,
            source_filename=request.source_filename,
            question=request.question,
            answer=request.answer,
            rating=request.rating,
            comment=request.comment,
            user_id=user["user_id"],
        )
        return {"message": "Feedback recorded"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error recording feedback: {e}", exc_info=True)
        raise dependency_error(e, "Could not record feedback")


class PortfolioAddRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=20)


@router.get("/portfolio")
def get_portfolio(user: dict = Depends(get_current_user)):
    """Returns the authenticated user's ticker watchlist."""
    try:
        tickers = db.get_portfolio(user["user_id"])
        return {"tickers": tickers}
    except Exception as e:
        logger.error(f"Error fetching portfolio: {e}", exc_info=True)
        raise dependency_error(e, "Could not fetch portfolio")


@router.post("/portfolio")
def add_to_portfolio(request: PortfolioAddRequest, user: dict = Depends(get_current_user)):
    """Adds a ticker to the authenticated user's watchlist."""
    try:
        tickers = db.add_to_portfolio(user["user_id"], request.ticker)
        return {"tickers": tickers}
    except Exception as e:
        logger.error(f"Error adding to portfolio: {e}", exc_info=True)
        raise dependency_error(e, "Could not update portfolio")


@router.delete("/portfolio/{ticker}")
def remove_from_portfolio(ticker: str, user: dict = Depends(get_current_user)):
    """Removes a ticker from the authenticated user's watchlist."""
    try:
        tickers = db.remove_from_portfolio(user["user_id"], ticker)
        return {"tickers": tickers}
    except Exception as e:
        logger.error(f"Error removing from portfolio: {e}", exc_info=True)
        raise dependency_error(e, "Could not update portfolio")


@router.get("/chat-history")
def get_chat_threads(user: dict = Depends(get_current_user)):
    """Returns all conversation contexts for the authenticated user."""
    try:
        threads = db.get_user_threads(user["user_id"])
        return {"threads": threads}
    except Exception as e:
        logger.error(f"Error fetching chat threads: {e}", exc_info=True)
        raise dependency_error(e, "Could not fetch chat history")


@router.get("/chat-history/{context_key:path}")
def get_chat_history(context_key: str, user: dict = Depends(get_current_user)):
    """Returns all messages for a specific conversation context."""
    try:
        messages = db.get_chat_history(user["user_id"], context_key)
        for m in messages:
            if m.get("extra") and m["extra"].get("chart_id"):
                chart_bytes = load_chart(m["extra"]["chart_id"])
                if chart_bytes:
                    m["extra"]["chart_base64"] = base64.b64encode(chart_bytes).decode("utf-8")
        return {"messages": messages}
    except Exception as e:
        logger.error(f"Error fetching chat history: {e}", exc_info=True)
        raise dependency_error(e, "Could not fetch chat history")


@router.delete("/chat-history/{context_key:path}")
def delete_chat_history(context_key: str, user: dict = Depends(get_current_user)):
    """Clears all messages for a specific conversation context."""
    try:
        deleted = db.delete_chat_history(user["user_id"], context_key)
        return {"message": f"Deleted {deleted} messages.", "deleted_count": deleted}
    except Exception as e:
        logger.error(f"Error deleting chat history: {e}", exc_info=True)
        raise dependency_error(e, "Could not delete chat history")
