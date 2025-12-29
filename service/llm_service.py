"""
LLM Service Interface - Encapsulates langchain and OpenAI calls.
"""

from typing import List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage, SystemMessage
from config import Config
import json
import re
import time


class LLMService:
    """LLM Service Class"""

    def __init__(self):
        """Initialize LLM Service"""
        self.llm = ChatOpenAI(
            base_url=Config.get("LLMs_BASE_URL"),
            api_key=Config.get("LLMs_API_KEY"),
            model=Config.get("LLMs_MODEL_NAME"),
            # temperature=0.1,
            timeout = 60,
            request_timeout=60 
        )
        self.cheap_llm = ChatOpenAI(
            base_url=Config.get("LLMs_CHEAP_BASE_URL"),
            api_key=Config.get("LLMs_CHEAP_API_KEY"),
            model=Config.get("LLMs_CHEAP_MODEL_NAME"),
            # temperature=0.1,
            timeout = 60,
            request_timeout=60 
        )

    def _retry_llm_call(self, llm_instance, messages, max_retries=3, base_delay=1):
        """
        LLM call with retry mechanism.

        Args:
            llm_instance: LLM instance.
            messages: List of messages.
            max_retries: Maximum number of retries.
            base_delay: Base delay time (seconds).

        Returns:
            LLM response.
        """
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                response = llm_instance.invoke(messages)
                return response

            except Exception as e:
                last_error = e
                error_str = str(e).lower()

                # Check if it is a retryable error
                if any(code in error_str for code in ['504', '502', '503', '500', 'timeout', 'connection']):
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)  # Exponential backoff
                        print(f"LLM call failed (Attempt {attempt + 1}/{max_retries + 1}): {str(e)[:100]}...")
                        print(f"Waiting {delay} seconds before retrying...")
                        time.sleep(delay)
                        continue

                # Non-retryable error, raise immediately
                raise e

        # All retries failed
        raise last_error
    
    def extract_entities(self, query: str) -> Dict[str, List[str]]:
        """
        Extract compound and disease entities from user question.
        
        Args:
            query: User question.
            
        Returns:
            Dictionary containing compounds and diseases.
        """
        system_prompt = """
        You are a biomedical named entity recognition expert. Please extract **standard scientific terms** for **compounds** (including metabolites, drugs, biochemical molecules, etc.) and **diseases** (including diseases, disorders, syndromes, etc.) from the user's question.

        Strictly return results in the following JSON format:
        {
        "compounds": ["Compound1", "Compound2"],
        "diseases": ["Disease1", "Disease2"]
        }

        Instructions:

        If no entities of a certain type are found, return an empty array;

        Return JSON only, without any additional text, explanation, or comments;

        Entity names should use standardized biomedical terminology ;

        """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User question: {query}")
        ]
        
        try:
            response = self._retry_llm_call(self.cheap_llm, messages)
            result_text = response.content.strip()
            
            # Try to parse JSON
            try:
                # Clean up possible markdown format
                if "```json" in result_text:
                    result_text = result_text.split("```json")[1].split("```")[0].strip()
                elif "```" in result_text:
                    result_text = result_text.split("```")[1].strip()
                
                result = json.loads(result_text)
                
                # Ensure correct return format
                return {
                    "compounds": result.get("compounds", []),
                    "diseases": result.get("diseases", [])
                }
                
            except json.JSONDecodeError:
                # If JSON parsing fails, try to use regex (or just raise/return empty)
                print(f"Entity Extraction - JSON parsing failed, original response: {result_text}")
                raise
                return {"compounds": [], "diseases": []}
                
        except Exception as e:
            print(f"Entity extraction failed: {e}")
            raise
            
            return {"compounds": [], "diseases": []}
    




    def generate_answer_hierarchical(self, query: str, hierarchical_knowledge: List[Dict]) -> str:
        """
        Generate answer based on hierarchical knowledge structure.
        
        Args:
            query: User question.
            hierarchical_knowledge: Hierarchical knowledge structure.
            
        Returns:
            Generated answer.
        """
        hierarchical_context = hierarchical_knowledge
        
        system_prompt = """
        **You are a biomedical question-answering expert specializing in metabolites, diseases, and biochemical concentration data.**

        Please answer the user's question **based solely on the provided hierarchical medical knowledge base**, following the rules below:

        1. **Use only the information from the knowledge base.** Do not add or fabricate any content beyond what is provided.  
        2. **If relevant information is missing, clearly state “No relevant information provided.”** Avoid speculation or assumptions.  
        3. Your response should be **accurate, professional, and easy to understand**, targeting users with a medical or research background.  
        4. If the knowledge base contains **specific data, numerical values, or research findings**, you may cite them appropriately to support your response.  
        5. **Leverage the hierarchical structure** (Disease → Metabolite → Concentration) to clearly present the relationships among entities.  
        6. If literature references are included in the knowledge base, **explicitly cite them** in your response .  
    
        ---

        **Knowledge Structure:**

        - **Level 1**: Disease information (root level)  
        - **Level 2**: Associated metabolites (child level)  
        - **Level 3**: Concentration data (including normal and abnormal values)  

        ---

        **Recommendation**: Present your answer in **structured paragraphs or bullet points** to enhance readability and facilitate quick access to key information.

        """

        user_content = f"""
        **User Question:**  
            {query}

        Please answer the question using the following hierarchical medical knowledge base information.  
        **Only use the information provided in the knowledge base. Do not fabricate or infer any additional content.**

            {hierarchical_context}

        **Important:**  
        Make sure the response **does NOT** include any of the following phrases:  
        "According to the knowledge base",  
        "Based on the provided information",  
        "As shown above", or similar expressions.  
        Please state the facts directly.

        """


        messages = [ 
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content)
        ]
        
        try:
            response = self._retry_llm_call(self.llm, messages)
            print(f"LLM Answer: {response.content[:200]}...")
            return response.content.strip()

        except Exception as e:
            print(f"Answer generation failed: {e}")
            raise
            return "Sorry, I cannot generate an answer. Please check your question or try again later."
    

    def test_connection(self) -> bool:
        """Test LLM connection"""
        try:
            response = self.llm.invoke([HumanMessage(content="Hello")])
            return True
        except Exception as e:
            print(f"LLM connection test failed: {e}")
            return False 