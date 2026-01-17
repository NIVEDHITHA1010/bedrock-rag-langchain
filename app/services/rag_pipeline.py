"""
RAG Pipeline Service - Core business logic
"""

import time
import logging
from typing import List, Dict, Any
from langchain.embeddings import BedrockEmbeddings
from langchain.llms.bedrock import Bedrock
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from app.config import settings

logger = logging.getLogger(__name__)

class RAGPipeline:
    """Enterprise RAG pipeline using AWS Bedrock"""
    
    def __init__(self):
        """Initialize RAG pipeline"""
        try:
            # Initialize embeddings
            self.embeddings = BedrockEmbeddings(
                region_name=settings.aws_region,
                model_id=settings.bedrock_embedding_model_id
            )
            
            # Initialize LLM
            self.llm = Bedrock(
                region_name=settings.aws_region,
                model_id=settings.bedrock_model_id,
                model_kwargs={"temperature": 0.7}
            )
            
            # Load or create vector store
            self.vector_store = self._init_vector_store()
            
            # Create QA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vector_store.as_retriever(
                    search_kwargs={"k": 5}
                ),
                return_source_documents=True
            )
            
            logger.info("RAG Pipeline initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG Pipeline: {e}")
            raise
    
    def _init_vector_store(self):
        """Initialize vector store"""
        try:
            # Try to load existing index
            vector_store = FAISS.load_local(
                settings.faiss_index_path,
                self.embeddings
            )
            logger.info("Loaded existing FAISS index")
        except:
            # Create new index with dummy data
            dummy_texts = ["Sample document for initialization"]
            vector_store = FAISS.from_texts(
                dummy_texts,
                self.embeddings
            )
            logger.info("Created new FAISS index")
        
        return vector_store
    
    def query(
        self,
        question: str,
        top_k: int = 5,
        temperature: float = 0.7,
        include_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            question: User query
            top_k: Number of documents to retrieve
            temperature: LLM temperature
            include_sources: Include source documents
        
        Returns:
            Dictionary with answer and sources
        """
        start_time = time.time()
        
        try:
            # Update temperature if needed
            if temperature != 0.7:
                self.llm.model_kwargs["temperature"] = temperature
            
            # Run query
            result = self.qa_chain({"query": question})
            
            # Process sources
            sources = []
            if include_sources and "source_documents" in result:
                sources = [
                    {
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    }
                    for doc in result["source_documents"]
                ]
            
            processing_time = (time.time() - start_time) * 1000
            
            return {
                "answer": result["result"],
                "sources": sources,
                "processing_time_ms": processing_time
            }
        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise
    
    def ingest(self, documents: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ingest documents into the system
        
        Args:
            documents: Dictionary with document data
        
        Returns:
            Ingestion result
        """
        try:
            # Extract texts
            texts = documents.get("texts", [])
            
            if not texts:
                return {"status": "error", "message": "No texts provided"}
            
            # Add to vector store
            self.vector_store.add_texts(texts)
            
            # Save index
            self.vector_store.save_local(settings.faiss_index_path)
            
            logger.info(f"Ingested {len(texts)} documents")
            
            return {
                "status": "success",
                "documents_ingested": len(texts)
            }
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            raise
