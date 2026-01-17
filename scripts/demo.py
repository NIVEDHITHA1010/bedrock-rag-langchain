#!/usr/bin/env python3
"""
Demo: Bedrock RAG Pipeline
Example: Query documents with Bedrock LLM
"""

import asyncio
from app.services.rag_pipeline import RAGPipeline
from app.config import settings

async def main():
    print("🚀 Bedrock RAG Pipeline Demo")
    print("=" * 50)
    
    try:
        # Initialize pipeline
        pipeline = RAGPipeline()
        print("✅ Pipeline initialized")
        
        # Example queries
        questions = [
            "What is the main topic of the documents?",
            "Can you summarize the key points?",
        ]
        
        for q in questions:
            print(f"\n❓ Question: {q}")
            result = pipeline.query(q, top_k=3)
            print(f"✅ Answer: {result['answer'][:200]}...")
            print(f"⏱️  Latency: {result['latency_ms']:.2f}ms")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Tip: Ensure AWS credentials are set up")

if __name__ == "__main__":
    asyncio.run(main())
