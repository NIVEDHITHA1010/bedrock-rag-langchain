"""Prompts for RAG"""

SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question based on the provided context.
If the context doesn't contain the answer, say "I don't have information about that."""

QUERY_PROMPT = """Context: {context}

Question: {question}

Answer:"""
