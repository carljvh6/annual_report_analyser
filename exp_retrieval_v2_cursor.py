#!/usr/bin/env python3
"""
Enhanced Retrieval System for Nedbank Annual Reports
Implements hierarchical chunking, multi-level retrieval, and better context management
"""

import os
import json
import logging
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class Chunk:
    """Represents a document chunk with metadata"""
    id: str
    content: str
    metadata: Dict[str, Any]
    hierarchy_level: int
    parent_sections: List[str]

class HierarchicalChunker:
    """Creates hierarchical chunks that preserve document structure"""
    
    def __init__(self, min_chunk_size: int = 50, max_chunk_size: int = 1000):
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
    
    def json_to_markdown(self, content: Dict[str, Any], level: int = 0) -> str:
        """Convert JSON structure to readable markdown text"""
        lines = []
        indent = "  " * level
        
        for key, value in content.items():
            if isinstance(value, dict):
                lines.append(f"{indent}## {key}")
                lines.append(self.json_to_markdown(value, level + 1))
            elif isinstance(value, list):
                lines.append(f"{indent}### {key}")
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        lines.append(f"{indent}- Item {i+1}:")
                        lines.append(self.json_to_markdown(item, level + 2))
                    else:
                        lines.append(f"{indent}- {item}")
            else:
                lines.append(f"{indent}**{key}**: {value}")
        
        return "\n".join(lines)
    
    def extract_hierarchical_chunks(self, content: Dict[str, Any], 
                                  file: str, page: int, 
                                  parent_sections: List[str] = None) -> List[Chunk]:
        """Extract chunks while preserving hierarchy"""
        if parent_sections is None:
            parent_sections = []
        
        chunks = []
        
        for key, value in content.items():
            current_sections = parent_sections + [key]
            
            if isinstance(value, dict):
                # Check if this section has substantial content
                text_content = self.json_to_markdown(value)
                if len(text_content.strip()) >= self.min_chunk_size:
                    chunk_id = f"{file}_p{page}_{'_'.join(current_sections)}"
                    chunks.append(Chunk(
                        id=chunk_id,
                        content=f"# {' > '.join(current_sections)}\n\n{text_content}",
                        metadata={
                            "file": file,
                            "page": page,
                            "section": key,
                            "full_path": " > ".join(current_sections),
                            "hierarchy_level": len(current_sections),
                            "content_type": "section"
                        },
                        hierarchy_level=len(current_sections),
                        parent_sections=current_sections
                    ))
                
                # Recursively process sub-sections
                sub_chunks = self.extract_hierarchical_chunks(value, file, page, current_sections)
                chunks.extend(sub_chunks)
            
            elif isinstance(value, list):
                # Handle lists as potential chunks
                list_text = "\n".join([f"- {item}" for item in value if isinstance(item, str)])
                if len(list_text.strip()) >= self.min_chunk_size:
                    chunk_id = f"{file}_p{page}_{'_'.join(current_sections)}_list"
                    chunks.append(Chunk(
                        id=chunk_id,
                        content=f"# {' > '.join(current_sections)}\n\n{list_text}",
                        metadata={
                            "file": file,
                            "page": page,
                            "section": key,
                            "full_path": " > ".join(current_sections),
                            "hierarchy_level": len(current_sections),
                            "content_type": "list"
                        },
                        hierarchy_level=len(current_sections),
                        parent_sections=current_sections
                    ))
            
            else:
                # Handle leaf values
                if isinstance(value, str) and len(value.strip()) >= self.min_chunk_size:
                    chunk_id = f"{file}_p{page}_{'_'.join(current_sections)}_text"
                    chunks.append(Chunk(
                        id=chunk_id,
                        content=f"# {' > '.join(current_sections)}\n\n{value}",
                        metadata={
                            "file": file,
                            "page": page,
                            "section": key,
                            "full_path": " > ".join(current_sections),
                            "hierarchy_level": len(current_sections),
                            "content_type": "text"
                        },
                        hierarchy_level=len(current_sections),
                        parent_sections=current_sections
                    ))
        
        return chunks

class EnhancedRetrievalSystem:
    """Multi-level retrieval system with semantic search and page-level fallback"""
    
    def __init__(self, json_path: str = "parsed_pdf.json", 
                 persist_dir: str = "nedbank_chroma_v2",
                 model_name: str = "answerdotai/ModernBERT-base"):
        
        self.json_path = json_path
        self.persist_dir = persist_dir
        self.model_name = model_name
        
        # Load data
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        
        # Create page index for quick lookup
        self.page_index = {entry["page"]: entry for entry in self.data}
        
        # Initialize components
        self.model = SentenceTransformer(model_name)
        self.chunker = HierarchicalChunker()
        
        # Initialize ChromaDB
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name="nedbank_reports_v2")
        
        # Initialize OpenAI
        load_dotenv()
        self.openai_client = OpenAI()
        
        logger.info(f"Initialized retrieval system with {len(self.data)} pages")
    
    def build_vector_index(self):
        """Build the vector index with hierarchical chunks"""
        # Check if collection already has data
        try:
            count = self.collection.count()
            if count > 0:
                logger.info(f"Vector index already exists with {count} chunks. Skipping rebuild.")
                return
        except:
            pass
        
        logger.info("Building hierarchical vector index...")
        
        all_chunks = []
        for entry in self.data:
            chunks = self.chunker.extract_hierarchical_chunks(
                entry["content"], 
                entry["file"], 
                entry["page"]
            )
            all_chunks.extend(chunks)
        
        logger.info(f"Generated {len(all_chunks)} hierarchical chunks")
        
        # Prepare data for ChromaDB
        ids = [chunk.id for chunk in all_chunks]
        documents = [chunk.content for chunk in all_chunks]
        metadatas = [chunk.metadata for chunk in all_chunks]
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = self.model.encode(documents, batch_size=2, show_progress_bar=True)
        
        # Add to ChromaDB
        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas
        )
        
        logger.info(f"Added {len(all_chunks)} chunks to vector database")
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict]:
        """Perform semantic search on chunks"""
        query_embedding = self.model.encode([query])
        
        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k
        )
        
        return [
            {
                "document": doc,
                "metadata": meta,
                "distance": dist
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )
        ]
    
    def get_page_content(self, page_num: int) -> Dict[str, Any]:
        """Get full page content by page number"""
        return self.page_index.get(page_num, {})
    
    def hybrid_retrieval(self, query: str, top_k_chunks: int = 5, 
                        top_k_pages: int = 3) -> Tuple[List[Dict], List[Dict]]:
        """Hybrid retrieval combining chunk-level and page-level results"""
        
        # Level 1: Semantic search on chunks
        chunk_results = self.semantic_search(query, top_k_chunks)
        
        # Level 2: Extract pages from chunk results
        page_nums = set()
        for result in chunk_results:
            page_nums.add(result["metadata"]["page"])
        
        # Level 3: Get full page content for relevant pages
        page_results = []
        for page_num in sorted(page_nums)[:top_k_pages]:
            page_content = self.get_page_content(page_num)
            if page_content:
                page_results.append({
                    "page": page_num,
                    "content": page_content,
                    "relevance_score": 1.0  # Could be improved with scoring
                })
        
        return chunk_results, page_results
    
    def generate_answer(self, query: str, chunk_results: List[Dict], 
                       page_results: List[Dict]) -> str:
        """Generate answer using both chunk and page-level context"""
        
        # Prepare context from chunks
        chunk_context = ""
        for i, result in enumerate(chunk_results, 1):
            chunk_context += f"[Chunk {i}] Page {result['metadata']['page']}, Section: {result['metadata']['full_path']}\n"
            chunk_context += f"{result['document']}\n\n"
        
        # Prepare context from pages
        page_context = ""
        for i, result in enumerate(page_results, 1):
            page_content_text = self.chunker.json_to_markdown(result["content"]["content"])
            page_context += f"[Page {result['page']} Full Content]\n{page_content_text}\n\n"
        
        # Create comprehensive prompt
        prompt = f"""You are analyzing Nedbank's Integrated Report to answer financial and business questions.

Question: {query}

Context from relevant chunks:
{chunk_context}

Additional context from full pages:
{page_context}

Instructions:
1. Answer the question comprehensively using the provided context
2. Include specific numbers, facts, and details when available
3. Cite which page(s) and sections your information comes from
4. If the information is incomplete, mention what additional details would be helpful
5. Be precise and factual in your response

Answer:"""

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a financial analyst expert at analyzing annual reports."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return f"Error generating answer: {e}"
    
    def query(self, question: str, top_k_chunks: int = 5, top_k_pages: int = 3) -> Dict[str, Any]:
        """Main query interface"""
        logger.info(f"Processing query: {question}")
        
        # Perform hybrid retrieval
        chunk_results, page_results = self.hybrid_retrieval(
            question, top_k_chunks, top_k_pages
        )
        
        # Generate answer
        answer = self.generate_answer(question, chunk_results, page_results)
        
        return {
            "question": question,
            "answer": answer,
            "chunk_results": chunk_results,
            "page_results": page_results,
            "retrieval_stats": {
                "chunks_retrieved": len(chunk_results),
                "pages_retrieved": len(page_results),
                "total_context_length": sum(len(r["document"]) for r in chunk_results)
            }
        }

def main():
    """Main function for testing"""
    
    # Initialize the retrieval system
    retrieval_system = EnhancedRetrievalSystem()
    
    # Build the vector index (only needed once)
    retrieval_system.build_vector_index()
    
    # Hard-coded test query
    test_query = "What is Nedbank's total assets?"
    
    print(f"\n{'='*80}")
    print(f"TESTING ENHANCED RETRIEVAL SYSTEM")
    print(f"{'='*80}")
    print(f"Query: {test_query}")
    print(f"{'='*80}\n")
    
    # Perform query
    result = retrieval_system.query(test_query, top_k_chunks=8, top_k_pages=3)
    
    # Display results
    print("RETRIEVAL STATISTICS:")
    print(f"- Chunks retrieved: {result['retrieval_stats']['chunks_retrieved']}")
    print(f"- Pages retrieved: {result['retrieval_stats']['pages_retrieved']}")
    print(f"- Total context length: {result['retrieval_stats']['total_context_length']} characters")
    
    print(f"\n{'='*80}")
    print("RETRIEVED CHUNKS:")
    print(f"{'='*80}")
    for i, chunk in enumerate(result['chunk_results'], 1):
        print(f"\n[Chunk {i}]")
        print(f"Page: {chunk['metadata']['page']}")
        print(f"Section: {chunk['metadata']['full_path']}")
        print(f"Content Type: {chunk['metadata']['content_type']}")
        print(f"Content Preview: {chunk['document'][:200]}...")
    
    print(f"\n{'='*80}")
    print("RETRIEVED PAGES:")
    print(f"{'='*80}")
    for page in result['page_results']:
        print(f"Page {page['page']}: {len(page['content']['content'])} content keys")
    
    print(f"\n{'='*80}")
    print("FINAL ANSWER:")
    print(f"{'='*80}")
    print(result['answer'])
    print(f"{'='*80}\n")

if __name__ == "__main__":
    main()
