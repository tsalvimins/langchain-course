from dotenv import load_dotenv

load_dotenv()

from typing import List
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

import httpx

# from tavily import TavilyClient
# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query: The query to search for
#     Returns:
#         The search result
#     """
#     print(f"Searching for {query}")
#     return tavily.search(query=query)


# llm = ChatOllama(
#     model="mistral",
#     temperature=0.6
# )

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="Source URL")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and source"""
    answer:str = Field(description="Answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used by the agent")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.6,
    http_client=httpx.Client(verify=False),
)
tools = [TavilySearch()]

agent = create_agent(
    model=llm,
    tools=tools,
    response_format=AgentResponse
)


def main():
    print("Hello from search-agent!")
    result = agent.invoke({"messages": HumanMessage(
        content="search for 3 job posting for an ai engineer using langchain in the bay area on linkeding and list their details")})
    print(result)


if __name__ == "__main__":
    main()